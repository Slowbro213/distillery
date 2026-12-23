"""Stages 4 and 5. Choose when to abstain on dev photos, freeze it, then look at test photos once.

Three kinds of evidence are kept apart, because they answer different questions:
  review   somebody looked at this photo through `distillery review`
  public   a label that came with the dataset
  teacher  the student agrees with the large model, which may itself be wrong
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import metrics
from .config import BACKGROUND, UNKNOWN, Config
from .decision import score
from .errors import DistilleryError
from .images import open_image, to_input
from .label import contact_sheet, load_scores, references
from .prepare import AMBIGUOUS, load_manifest
from .store import Stage, digest, file_digest, read_json, require, write_json, write_text
from .student import run, session
from .targets import BACKGROUND_ROW, build, sigmoid, softmax

KINDS = {
    "review": "Labels given by a person in `distillery review`",
    "public": "Labels published with the dataset, which may name something other than the one prominent object",
    "teacher": "Agreement with the teacher, not accuracy",
}


def teacher_answers(cfg: Config, raw: np.ndarray, ids: list[str], how: str | None = None) -> dict:
    """The teacher abstains on its own scale: absolute match strength, with background as a veto."""
    t = build(raw, ids, cfg, how)
    veto = (
        t["background_logit"] >= t["class_logits"].max(1)
        if t["background_logit"] is not None
        else np.zeros(len(raw), bool)
    )
    return {"top": [cfg.class_ids[k] for k in t["top"]], "score": sigmoid(t["class_logits"].max(1)), "veto": veto}


def student_answers(cfg: Config, path, outputs: list[str], inputs) -> dict:
    sess = session(path)
    p = softmax(np.concatenate([run(sess, x) for x in inputs]))
    top, s = score(p, outputs, cfg.decision.rule)
    return {
        "top": [outputs[k] for k in top],
        "score": s,
        "veto": np.array([outputs[k] == BACKGROUND for k in p.argmax(1)]),
    }


def reference_sets(cfg: Config, rows: list[dict], teacher: dict, status) -> dict[str, dict[str, str]]:
    refs = references(cfg, rows)
    pseudo = {
        r["id"]: UNKNOWN if s == BACKGROUND_ROW else c
        for r, c, s in zip(rows, teacher["top"], status, strict=True)
        if s in ("keep", BACKGROUND_ROW)
    }
    return {
        "review": {i: v for i, (v, who) in refs.items() if who == "review" and v != AMBIGUOUS},
        "public": {r["id"]: r["reference_label"] for r in rows if r.get("reference_label")},
        "teacher": pseudo,
    }


def tuning_labels(sets: dict, rows: list[dict], reviewed_ambiguous: set[str]) -> dict[str, tuple[str, str]]:
    """The best available label for each dev photo: a person, else the dataset, else the teacher."""
    out = {}
    for r in rows:
        if r["id"] in reviewed_ambiguous:
            continue
        for kind in KINDS:
            if r["id"] in sets[kind]:
                out[r["id"]] = (sets[kind][r["id"]], kind)
                break
    return out


def stress_variants() -> dict:
    """What a phone does to a photo. True means there is nothing left to recognize, so only unknown is right."""
    from PIL import Image, ImageEnhance, ImageFilter

    def blur(share):
        return lambda im: im.filter(ImageFilter.GaussianBlur(min(im.size) * share))

    def far(im):  # the object at a third of the size, on the photo's average colour
        out = Image.new("RGB", im.size, im.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0)))
        small = im.resize((max(1, im.width // 3), max(1, im.height // 3)))
        out.paste(small, ((im.width - small.width) // 2, (im.height - small.height) // 2))
        return out

    return {
        "as taken": (False, lambda im: im),
        "dim light (25%)": (False, lambda im: ImageEnhance.Brightness(im).enhance(0.25)),
        "out of focus (blur of 1% of its width)": (False, blur(0.01)),
        "on its side": (False, lambda im: im.transpose(Image.Transpose.ROTATE_90)),
        "upside down": (False, lambda im: im.transpose(Image.Transpose.ROTATE_180)),
        "held far away": (False, far),
        "covered lens (3%)": (True, lambda im: ImageEnhance.Brightness(im).enhance(0.03)),
        "blurred beyond recognition": (True, blur(0.15)),
        "blank wall": (True, lambda im: im.resize((1, 1), Image.Resampling.BOX).resize((256, 256))),
    }


def stress(cfg: Config, path, outputs: list[str], rows: list[dict], threshold: float, limit: int = 120) -> dict:
    """Damages test photos the student gets right as taken, by the teacher's label, and asks again."""
    labels = {}
    for line in (cfg.run_dir / "label" / "targets-test.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["status"] == "keep":
            labels[t["id"]] = t["top"]
    known = sorted((r for r in rows if r["id"] in labels), key=lambda r: digest([cfg.seed, "stress", r["id"]]))
    by_class = {c: [r for r in known if labels[r["id"]] == c][: -(-limit // len(cfg.class_ids))] for c in cfg.class_ids}
    chosen = [r for group in by_class.values() for r in group]
    size, out = (cfg.student.resolution, cfg.student.mean, cfg.student.std), {}
    images = [open_image(r["file"], cfg.data.max_pixels) for r in chosen]
    right = None
    for name, (hopeless, change) in stress_variants().items():
        with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
            inputs = list(pool.map(lambda im, f=change: to_input(f(im), *size), images))
        a = student_answers(cfg, path, outputs, inputs)
        said = [
            t if s >= threshold and not v else UNKNOWN for t, s, v in zip(a["top"], a["score"], a["veto"], strict=True)
        ]
        if right is None:
            right = [s == labels[r["id"]] for s, r in zip(said, chosen, strict=True)]
        kept = [(s, labels[r["id"]]) for s, r, ok in zip(said, chosen, right, strict=True) if ok]
        out[name] = {
            "only_unknown_is_right": hopeless,
            "still_right": metrics.rate(sum(s == want for s, want in kept), len(kept)),
            "unknown": metrics.rate(sum(s == UNKNOWN for s, _ in kept), len(kept)),
            "other_class": metrics.rate(sum(s not in (UNKNOWN, want) for s, want in kept), len(kept)),
        }
    return out


def latency(path, size: int, threads: int, runs: int = 60, warmup: int = 10) -> dict:
    t = time.perf_counter()
    sess = session(path, threads)
    x = np.random.default_rng(0).normal(size=(1, 3, size, size)).astype(np.float32)
    run(sess, x)
    cold, times = time.perf_counter() - t, []
    for i in range(warmup + runs):
        t = time.perf_counter()
        run(sess, x)
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return {
        "backend": "onnxruntime CPU",
        "threads": threads,
        "batch": 1,
        "runs": runs,
        "warmup": warmup,
        "load_and_first_ms": round(cold * 1000, 2),
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def evaluate(cfg: Config, replace: bool = False, log=print) -> dict:
    labelled = require(cfg.run_dir, "label")
    trained = {n: require(cfg.run_dir, f"train/{n}") for n in cfg.recipes}
    rows = {s: [r for r in load_manifest(cfg) if r["split"] == s] for s in ("dev", "test")}
    notes = cfg.data.annotations
    stage = Stage(
        cfg.run_dir,
        "evaluate",
        {
            "label": labelled["fingerprint"],
            "students": {n: t["fingerprint"] for n, t in trained.items()},
            "models": {n: file_digest(cfg.run_dir / "train" / n / "model.onnx") for n in trained},
            "decision": cfg.decision.model_dump(mode="json"),
            "release": cfg.released,
            "annotations": file_digest(notes) if notes and notes.exists() else None,
        },
    )
    if replace:
        stage.set_aside()
    elif stage.finished():
        log(f"evaluate: already done ({stage.dir})")
        return read_json(stage.dir / "metrics.json")
    out = stage.begin()

    answers: dict[str, dict[str, dict]] = {"dev": {}, "test": {}}
    sets, tuning = {}, {}
    for s in ("dev", "test"):
        ids, raw = [r["id"] for r in rows[s]], load_scores(cfg, s, rows[s])
        answers[s]["teacher"] = teacher_answers(cfg, raw, ids)
        answers[s]["teacher_first_prompt_only"] = teacher_answers(cfg, raw, ids, "first")
        sets[s] = reference_sets(cfg, rows[s], answers[s]["teacher"], build(raw, ids, cfg)["status"])
        size = (cfg.student.resolution, cfg.student.mean, cfg.student.std)
        with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
            inputs = list(pool.map(lambda r, z=size: to_input(open_image(r["file"], cfg.data.max_pixels), *z), rows[s]))
        for name, t in trained.items():
            folder = cfg.run_dir / "train" / name
            for file, suffix in (("model.onnx", ""), ("model-int8.onnx", ":int8")):
                if (folder / file).exists():
                    answers[s][name + suffix] = student_answers(cfg, folder / file, t["summary"]["outputs"], inputs)
        log(f"evaluate: scored {len(ids)} {s} photos with {len(answers[s])} models")

    refs = references(cfg, rows["dev"])
    labels = tuning_labels(sets["dev"], rows["dev"], {i for i, v in refs.items() if v[0] == AMBIGUOUS})
    if not labels:
        raise DistilleryError("no dev photo has a usable label, so no threshold can be chosen")
    at = {r["id"]: n for n, r in enumerate(rows["dev"])}
    pick, truth = [at[i] for i in labels], [v[0] for v in labels.values()]
    report: dict = {
        "run": cfg.run,
        "released_student": cfg.released,
        "evidence": KINDS,
        "models": {},
        "dataset": require(cfg.run_dir, "prepare")["summary"]["splits"],
        "threshold_labels": {
            "photos": len(labels),
            "sources": dict(Counter(v[1] for v in labels.values())),
            "unknown": sum(t == UNKNOWN for t in truth),
        },
    }
    sweeps = {}
    for name in answers["dev"]:
        a = answers["dev"][name]
        rule = "match" if name.startswith("teacher") else cfg.decision.rule
        evidence = (truth, [a["top"][i] for i in pick], a["score"][pick], a["veto"][pick])
        chosen = metrics.pick_threshold(*evidence, cfg.decision.max_unknown_accept)
        if cfg.decision.threshold is not None and rule != "match":
            chosen = {"threshold": cfg.decision.threshold, "met": None, "why": "Set by hand in the configuration."}
        sweeps[name] = metrics.sweep(*evidence, sorted({*metrics.THRESHOLDS, chosen["threshold"]}))
        tuning[name] = {"rule": rule, **chosen}
        m = report["models"][name] = {"operating_point": tuning[name], "dev": {}, "test": {}}
        for s in ("dev", "test"):
            a = answers[s][name]
            ok = (a["score"] >= chosen["threshold"]) & ~a["veto"]
            where = {r["id"]: n for n, r in enumerate(rows[s])}
            for kind, labelled_as in sets[s].items():
                if not labelled_as:
                    m[s][kind] = {"missing": "no labels of this kind"}
                elif kind == "teacher" and name == "teacher":
                    m[s][kind] = {"missing": "a model always agrees with itself"}
                else:
                    n = [where[i] for i in labelled_as]
                    m[s][kind] = metrics.evaluate(
                        list(labelled_as.values()), [a["top"][i] for i in n], ok[n], cfg.class_ids
                    )
    for name, t in trained.items():
        for file, suffix in (("model.onnx", ""), ("model-int8.onnx", ":int8")):
            path = cfg.run_dir / "train" / name / file
            if path.exists():
                report["models"][name + suffix] |= {
                    "parameters": t["summary"]["parameters"],
                    "bytes": path.stat().st_size,
                    "latency": [latency(path, cfg.student.resolution, n) for n in (1, 4)],
                }
    report["models"]["teacher"]["parameters"] = labelled["summary"]["teacher"].get("parameters")
    report["quantization"] = promote(cfg, report)
    released = trained[cfg.released]["summary"]["outputs"], rows["test"], tuning[cfg.released]["threshold"]
    report["stress"] = stress(cfg, cfg.run_dir / "train" / cfg.released / "model.onnx", *released)
    log("evaluate: finished the stress test")
    report["mistakes"] = mistakes(cfg, rows["test"], sets["test"], answers["test"], tuning)
    report["readiness"] = readiness(cfg, report)
    write_json(out / "sweep.json", sweeps)
    write_json(out / "operating-points.json", tuning)
    for s in ("dev", "test"):
        write_text(
            out / f"predictions-{s}.jsonl",
            "".join(
                json.dumps(
                    {
                        "id": r["id"],
                        "labels": {k: v[r["id"]] for k, v in sets[s].items() if r["id"] in v},
                        "models": {
                            m: {
                                "top": a["top"][n],
                                "score": round(float(a["score"][n]), 6),
                                "decision": a["top"][n]
                                if a["score"][n] >= tuning[m]["threshold"] and not a["veto"][n]
                                else UNKNOWN,
                            }
                            for m, a in answers[s].items()
                        },
                    }
                )
                + "\n"
                for n, r in enumerate(rows[s])
            ),
        )
    by_id = {r["id"]: r for r in rows["test"]}
    for kind, items in report["mistakes"].items():
        contact_sheet(
            [by_id[x["id"]] for x in items["examples"]],
            [f"{x['label'][:11]}>{x['decision'][:11]}" for x in items["examples"]],
            out / "sheets" / f"{kind}.jpg",
        )
    write_json(out / "metrics.json", report)
    from .report import render

    write_text(
        out / "report.md",
        render(cfg, report, sweeps[cfg.released], labelled["summary"], {n: t["summary"] for n, t in trained.items()}),
    )
    stage.finish({"released": cfg.released, "operating_point": tuning[cfg.released], "readiness": report["readiness"]})
    log(f"evaluate: {out / 'report.md'}")
    return report


def best_kind(report: dict, split: str) -> str:
    models = report["models"][report["released_student"]][split]
    return next(k for k in KINDS if "missing" not in models[k])


def promote(cfg: Config, report: dict) -> dict:
    """int8 ships only if dev photos show it is as good as the float model."""
    small = report["models"].get(cfg.released + ":int8")
    if not small:
        return {"tried": False, "promoted": False}
    kind = best_kind(report, "dev")
    a, b = report["models"][cfg.released]["dev"][kind], small["dev"][kind]
    drop = a["known_correct_and_accepted"]["value"] - b["known_correct_and_accepted"]["value"]
    unknown = (b["unknown_awarded"]["value"] or 0) - (a["unknown_awarded"]["value"] or 0)
    limit = cfg.export.max_quantized_drop
    return {
        "tried": True,
        "promoted": drop <= limit and unknown <= limit,
        "judged_on": f"dev/{kind}",
        "known_correct_drop": round(drop, 4),
        "unknown_awarded_increase": round(unknown, 4),
        "limit": limit,
    }


def mistakes(cfg: Config, rows, sets, answers, tuning) -> dict:
    """Test photos where teacher and student part ways, judged by the best labels available."""
    kind = next(k for k in KINDS if sets[k])
    where = {r["id"]: n for n, r in enumerate(rows)}

    def said(model, n):
        a = answers[model]
        return a["top"][n] if a["score"][n] >= tuning[model]["threshold"] and not a["veto"][n] else UNKNOWN

    groups: dict[str, list] = {"student-only": [], "teacher-only": [], "both": [], "unknown-awarded": []}
    for i, truth in sets[kind].items():
        n = where[i]
        s, t = said(cfg.released, n), said("teacher", n)
        item = {
            "id": i,
            "label": truth,
            "decision": s,
            "teacher": t,
            "score": round(float(answers[cfg.released]["score"][n]), 4),
        }
        if truth == UNKNOWN and s != UNKNOWN:
            groups["unknown-awarded"].append(item)
        if s != truth:
            groups["both" if t != truth else "student-only"].append(item)
        elif t != truth:
            groups["teacher-only"].append({**item, "decision": t})
    return {
        k: {"judged_by": kind, "count": len(v), "examples": sorted(v, key=lambda x: -x["score"])[:24]}
        for k, v in groups.items()
    }


def readiness(cfg: Config, report: dict) -> dict:
    """Plain statements about what has not been shown. An empty list is not a guarantee either."""
    m, gaps = report["models"][cfg.released], []
    kind = best_kind(report, "test")
    if kind != "review":
        gaps.append("No person has reviewed the test photos, so there is no human accuracy figure for this task.")
    if kind == "teacher":
        gaps.append("Test results only show agreement with the teacher.")
    if not m["operating_point"].get("met"):
        gaps.append("Rejection did not reach its target on dev: " + m["operating_point"]["why"])
    t = m["test"][kind]
    if t["unknown"] and t["unknown_awarded"]["value"] > cfg.decision.max_unknown_accept:
        gaps.append(
            f"On test, {t['unknown_awarded']['value']:.1%} of unknown photos were awarded something, "
            f"above the {cfg.decision.max_unknown_accept:.0%} limit chosen on dev."
        )
    if not t["unknown"]:
        gaps.append("There are no labelled out-of-collection test photos.")
    few = [c for c, v in t["per_class"].items() if v["count"] < 50]
    if few:
        gaps.append(
            "Fewer than 50 labelled test photos: " + ", ".join(f"{c} ({t['per_class'][c]['count']})" for c in few)
        )
    gaps.append("Not measured on a phone by this command.")
    return {"judged_by": kind, "open_points": gaps}
