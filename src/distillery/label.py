"""Stage 2. Run the teacher once, keep its raw scores, then derive targets from them."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from .config import UNKNOWN, Config
from .images import center_square, open_image
from .prepare import SPLITS, load_manifest, read_annotations
from .store import Stage, require, write_json, write_text
from .targets import BACKGROUND_ROW, KEEP, build, prompt_list
from .teacher import embed_images, embed_prompts, load_teacher, logits


def device_for(cfg: Config) -> str:
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def references(cfg: Config, rows: list[dict]) -> dict[str, tuple[str, str]]:
    """id -> (label, who said so). A person's review replaces a public label."""
    out = {r["id"]: (r["reference_label"], r["reference_source"]) for r in rows if r.get("reference_label")}
    for i, a in read_annotations(cfg, {r["id"] for r in rows}).items():
        out[i] = (a["label"], "review")
    return out


def prompt_comparison(cfg: Config, rows: list[dict], raw: np.ndarray) -> dict:
    """A single prompt against the ensemble, on dev photos that somebody has labelled."""
    refs = {i: v for i, v in references(cfg, rows).items() if v[0] in cfg.class_ids}
    pick = [n for n, r in enumerate(rows) if r["id"] in refs]
    if not pick:
        return {"note": "no labelled dev photos of known objects"}
    truth = np.array([cfg.class_ids.index(refs[rows[n]["id"]][0]) for n in pick])
    ids = [rows[n]["id"] for n in pick]
    out = {"photos": len(pick), "label_sources": dict(Counter(refs[i][1] for i in ids))}
    for how in ("first", "mean", "max"):
        top = build(raw[pick], ids, cfg, how)["top"]
        out[how] = {
            "top1": round(float((top == truth).mean()), 4),
            "per_class": {
                c: round(float((top[truth == k] == k).mean()), 4)
                for k, c in enumerate(cfg.class_ids)
                if (truth == k).any()
            },
        }
    return out


def contact_sheet(rows: list[dict], captions: list[str], path, cols=8, size=150) -> None:
    if not rows:
        return
    sheet = Image.new("RGB", (cols * size, -(-len(rows) // cols) * (size + 24)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (r, text) in enumerate(zip(rows, captions, strict=True)):
        x, y = n % cols * size, n // cols * (size + 24)
        sheet.paste(center_square(open_image(r["file"])).resize((size - 4, size - 4)), (x, y))
        draw.text((x + 2, y + size - 3), text[:25], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)


def write_sheets(cfg: Config, rows: list[dict], t: dict, folder) -> None:
    """Strongest matches and closest calls per class: the fastest way to spot a bad prompt."""
    for k, c in enumerate(cfg.class_ids):
        mine = [i for i in range(len(rows)) if t["top"][i] == k and t["status"][i] != BACKGROUND_ROW]
        for name, order in (
            ("strongest", sorted(mine, key=lambda i: -t["class_logits"][i, k])),
            ("closest-calls", sorted(mine, key=lambda i: t["margin"][i])),
        ):
            pick = order[:24]
            contact_sheet(
                [rows[i] for i in pick],
                [f"m{t['top_match'][i]:.2f} p{t['confidence'][i]:.2f} {t['status'][i][:8]}" for i in pick],
                folder / f"{c}-{name}.jpg",
            )
    if t["background_logit"] is not None:
        bg = [i for i in range(len(rows)) if t["status"][i] == BACKGROUND_ROW]
        # The background photos closest to being accepted as something.
        bg.sort(key=lambda i: t["background_logit"][i] - t["class_logits"][i].max())
        contact_sheet(
            [rows[i] for i in bg[:24]],
            [f"near {cfg.class_ids[t['top'][i]]}" for i in bg[:24]],
            folder / "background-closest-calls.jpg",
        )


def score_split(cfg: Config, teacher, rows: list[dict], log) -> tuple[np.ndarray, dict]:
    prompts, _ = prompt_list(cfg)
    found = embed_images(teacher, cfg.teacher, rows, cfg.cache, cfg.data.max_pixels, log)
    images = np.stack([found["embeddings"][r["digest"]] for r in rows])
    return logits(teacher, images, embed_prompts(teacher, prompts, cfg.cache)), found["stats"]


def tally(cfg: Config, t: dict) -> dict:
    return {
        c: dict(Counter(str(s) for s, k in zip(t["status"], t["top"], strict=True) if k == n))
        for n, c in enumerate(cfg.class_ids)
    }


def probe(cfg: Config, log=print) -> dict:
    """Try the prompts on dev photos only, before spending time on the whole collection."""
    require(cfg.run_dir, "prepare")
    rows = [r for r in load_manifest(cfg) if r["split"] == "dev"]
    teacher = load_teacher(cfg.teacher, device_for(cfg))
    raw, _ = score_split(cfg, teacher, rows, log)
    t = build(raw, [r["id"] for r in rows], cfg)
    folder = cfg.run_dir / "probe"
    write_sheets(cfg, rows, t, folder)
    out = {
        "prompt_comparison": prompt_comparison(cfg, rows, raw),
        "status_by_top_class": tally(cfg, t),
        "unknown_flagged": unknown_flagged(cfg, rows, t),
    }
    write_json(folder / "probe.json", out)
    log(json.dumps(out, indent=1))
    log(f"probe: contact sheets in {folder}")
    return out


def unknown_flagged(cfg, rows, t) -> dict:
    refs = references(cfg, rows)
    flagged = {r["id"]: s == BACKGROUND_ROW for r, s in zip(rows, t["status"], strict=True)}
    unknown = [i for i, v in refs.items() if v[0] == UNKNOWN]
    known = [i for i, v in refs.items() if v[0] in cfg.class_ids]
    return {
        "reference_unknown_called_background": [sum(flagged[i] for i in unknown), len(unknown)],
        "reference_known_called_background": [sum(flagged[i] for i in known), len(known)],
    }


def label(cfg: Config, replace: bool = False, log=print) -> dict:
    source = require(cfg.run_dir, "prepare")
    teacher = None
    inputs = {
        "prepare": source["fingerprint"],
        "dataset": source["summary"]["dataset_fingerprint"],
        "teacher": cfg.teacher.model_dump(mode="json", exclude={"batch_size", "shard_size"}),
        "device_kind": device_for(cfg),
        "classes": [c.model_dump(mode="json", include={"id", "prompts"}) for c in cfg.classes],
        "background_prompts": cfg.background_prompts,
        "targets": cfg.targets.model_dump(mode="json"),
        "seed": cfg.seed,
    }
    stage = Stage(cfg.run_dir, "label", inputs)
    if replace:
        stage.set_aside()
    elif stage.finished():
        log(f"label: already done ({stage.dir})")
        return require(cfg.run_dir, "label")["summary"]
    out, everything = stage.begin(), load_manifest(cfg)
    teacher = load_teacher(cfg.teacher, device_for(cfg))
    prompts, _ = prompt_list(cfg)
    summary: dict = {"teacher": teacher.identity, "scoring": teacher.scoring, "timing": {}, "splits": {}}
    for split in SPLITS:
        rows = [r for r in everything if r["split"] == split]
        raw, summary["timing"][split] = score_split(cfg, teacher, rows, log)
        ids = [r["id"] for r in rows]
        t = build(raw, ids, cfg)
        # Raw scores stand alone, so the filter can be revisited without the teacher.
        with (out / f"scores-{split}.npz").open("wb") as fh:
            np.savez(
                fh,
                ids=np.array(ids),
                digests=np.array([r["digest"] for r in rows]),
                logits=raw,
                prompts=np.array(prompts),
                classes=np.array(cfg.class_ids),
            )
        lines = []
        for n, i in enumerate(ids):
            lines.append(
                json.dumps(
                    {
                        "id": i,
                        "top": cfg.class_ids[t["top"][n]],
                        "status": str(t["status"][n]),
                        "match": {c: round(float(v), 6) for c, v in zip(cfg.class_ids, t["match"][n], strict=True)},
                        "probability": {
                            c: round(float(v), 6) for c, v in zip(cfg.class_ids, t["probability"][n], strict=True)
                        },
                        "margin": round(float(t["margin"][n]), 6),
                    }
                )
                + "\n"
            )
        write_text(out / f"targets-{split}.jsonl", "".join(lines))
        summary["splits"][split] = {
            "photos": len(rows),
            "status_by_top_class": tally(cfg, t),
            "status": dict(Counter(map(str, t["status"]))),
        }
        if split != "test":  # nobody should tune prompts by looking at test photos
            write_sheets(cfg, rows, t, out / "sheets" / split)
        if split == "dev":
            summary["prompt_comparison"] = prompt_comparison(cfg, rows, raw)
            summary["unknown_flagged"] = unknown_flagged(cfg, rows, t)
    summary["conversion"] = {
        "class_logit": f"{cfg.targets.aggregate} of the class prompts' raw logits",
        "match": "sigmoid(class_logit), independent per class",
        "probability": "softmax(class_logits), which assumes exactly one class is present",
        "discarded_by_softmax": "how well the best class matches in absolute terms; kept separately as `match`",
    }
    kept = summary["splits"]["train"]["status"].get(KEEP, 0)
    stage.finish(summary)
    log(f"label: {kept} of {summary['splits']['train']['photos']} training photos kept")
    return summary


def load_scores(cfg: Config, split: str, rows: list[dict]) -> np.ndarray:
    from .errors import DistilleryError

    with np.load(cfg.run_dir / "label" / f"scores-{split}.npz", allow_pickle=False) as z:
        if z["classes"].tolist() != cfg.class_ids or z["prompts"].tolist() != prompt_list(cfg)[0]:
            raise DistilleryError("the stored teacher scores use other classes or prompts. Run `distillery label`.")
        if z["ids"].tolist() != [r["id"] for r in rows] or z["digests"].tolist() != [r["digest"] for r in rows]:
            raise DistilleryError("the stored teacher scores belong to other photos. Run `distillery label`.")
        return z["logits"]
