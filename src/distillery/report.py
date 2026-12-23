"""Readable versions of metrics.json: the evaluation report and the model card."""

from __future__ import annotations

from .config import BACKGROUND, Config


def pct(r: dict | None) -> str:
    if not r or r.get("value") is None:
        return "not measured"
    return f"{r['value']:.1%} ({r['hits']}/{r['of']})"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + " --- |" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows),
        ]
    )


def title(kind: str) -> str:
    return {
        "review": "Judged by a person's review",
        "public": "Judged by the dataset's published labels",
        "teacher": "Agreement with the teacher (not accuracy)",
    }[kind]


def comparison(report: dict, split: str, kind: str) -> str:
    rows = []
    for name, m in report["models"].items():
        r = m[split][kind]
        if "missing" in r:
            rows.append([f"`{name}`", *["—"] * 6])
            continue
        rows.append(
            [
                f"`{name}`",
                pct(r["known_top1_ignoring_abstentions"]),
                pct(r["known_correct_and_accepted"]),
                pct(r["known_rejected"]),
                pct(r["unknown_awarded"]),
                pct(r["accuracy_when_accepted"]),
                r["macro_f1"],
            ]
        )
    return table(
        [
            "Model",
            "Known: right if forced to answer",
            "Known: right and accepted",
            "Known: rejected",
            "Unknown: wrongly awarded",
            "Right when it answers",
            "Macro F1",
        ],
        rows,
    )


def render(cfg: Config, report: dict, sweep: list[dict], labelled: dict, trained: dict) -> str:
    name = cfg.released
    m, out = report["models"][name], [f"# Evaluation of `{cfg.run}`", ""]
    kind = report["readiness"]["judged_by"]
    out += [
        "## What this does and does not show",
        "",
        *[f"- {g}" for g in report["readiness"]["open_points"]],
        "",
        f"Released student: `{name}`. Threshold {m['operating_point']['threshold']} on "
        f"{m['operating_point']['rule']}, chosen on {report['threshold_labels']['photos']} dev photos "
        f"(label sources: {report['threshold_labels']['sources']}). {m['operating_point']['why']}",
        "",
    ]
    for k in ("review", "public", "teacher"):
        if "missing" in m["test"][k]:
            out += [f"## Test photos — {title(k)}", "", "No labels of this kind.", ""]
            continue
        out += [f"## Test photos — {title(k)}", "", comparison(report, "test", k), ""]
    r = m["test"][kind]
    out += [
        f"## `{name}` per class on test ({title(kind).lower()})",
        "",
        table(
            ["Class", "Photos", "Precision", "Recall", "F1"],
            [[c, v["count"], pct(v["precision"]), pct(v["recall"]), v["f1"]] for c, v in r["per_class"].items()],
        ),
        "",
        "Rows are the reference, columns the decision.",
        "",
        table(
            ["", *r["confusion"]["labels"]],
            [[f"**{a}**", *row] for a, row in zip(r["confusion"]["labels"], r["confusion"]["counts"], strict=True)],
        ),
        "",
        r["macro_f1_note"],
        "",
    ]
    out += [
        "## Threshold sweep on dev",
        "",
        table(
            ["Threshold", "Unknown awarded", "Known right", "Known wrong"],
            [
                [s["threshold"], pct(s["unknown_awarded"]), pct(s["known_correct"]), pct(s["known_wrong"])]
                for s in sweep
                if s["threshold"] in (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)
                or s["threshold"] == m["operating_point"]["threshold"]
            ],
        ),
        "",
    ]
    out += [
        "## Stress test",
        "",
        f"Test photos `{name}` gets right as taken, by the teacher's label, damaged and asked again. "
        "For the last three, `unknown` is the only right answer.",
        "",
        table(
            ["Photo", "Still right", "Says unknown", "Awards the wrong thing"],
            [
                [
                    k,
                    "should not be" if v["only_unknown_is_right"] else pct(v["still_right"]),
                    pct(v["unknown"]),
                    pct(
                        {
                            **v["other_class"],
                            "value": (v["other_class"]["hits"] + v["still_right"]["hits"]) / v["still_right"]["of"],
                            "hits": v["other_class"]["hits"] + v["still_right"]["hits"],
                        }
                    )
                    if v["only_unknown_is_right"] and v["still_right"]["of"]
                    else pct(v["other_class"]),
                ]
                for k, v in report["stress"].items()
            ],
        ),
        "",
    ]
    out += [
        "## Size and speed",
        "",
        "Measured on the machine that ran the evaluation, one photo at a time, "
        "without preprocessing. This is not a phone or browser figure.",
        "",
        table(
            ["Model", "Parameters", "File", "1 thread median / p95", "4 threads median / p95"],
            [
                [
                    f"`{n}`",
                    f"{x['parameters']:,}" if x.get("parameters") else "—",
                    f"{x['bytes'] / 1e6:.1f} MB" if x.get("bytes") else "—",
                    *(
                        [f"{t['median_ms']} / {t['p95_ms']} ms" for t in x["latency"]]
                        if "latency" in x
                        else ["not measured"] * 2
                    ),
                ]
                for n, x in report["models"].items()
                if n != "teacher_first_prompt_only"
            ],
        ),
        "",
    ]
    q = report["quantization"]
    if q["tried"]:
        out += [
            f"int8 was {'promoted' if q['promoted'] else 'not promoted'}: on {q['judged_on']}, known photos right "
            f"and accepted changed by {-q['known_correct_drop']:+.1%} and awarded unknowns by "
            f"{q['unknown_awarded_increase']:+.1%}. The limit is {q['limit']:.1%}.",
            "",
        ]
    out += [
        "## Training",
        "",
        table(
            [
                "Student",
                "Objective",
                "Background output",
                "Photos",
                "Best epoch",
                "Dev agreement (macro)",
                "Seconds",
                "Peak GPU memory",
            ],
            [
                [
                    f"`{n}`",
                    t["recipe"]["objective"],
                    t["recipe"]["background"],
                    t["photos"],
                    t["best_epoch"],
                    f"{t['best']['dev_teacher_agreement_macro']:.1%}",
                    t["seconds"],
                    f"{t['peak_gpu_memory_mb']} MB" if t["peak_gpu_memory_mb"] else "—",
                ]
                for n, t in trained.items()
            ],
        ),
        "",
    ]
    p = labelled.get("prompt_comparison", {})
    if "mean" in p:
        out += [
            f"Teacher prompts on {p['photos']} labelled dev photos of known objects: first prompt only "
            f"{p['first']['top1']:.1%}, averaged {p['mean']['top1']:.1%}, best of each {p['max']['top1']:.1%}.",
            "",
        ]
    out += [
        f"## Mistakes (judged by {kind})",
        "",
        *[f"- **{k}**: {v['count']}. Examples in `sheets/{k}.jpg`." for k, v in report["mistakes"].items()],
        "",
    ]
    return "\n".join(out)


def model_card(cfg: Config, release, report, prepared, labelled, trained, decision, fixtures) -> str:
    name = cfg.released
    m, kind = report["models"][name], report["readiness"]["judged_by"]
    t = m["test"][kind]
    names = ", ".join(f"{c.name} (`{c.id}`)" for c in cfg.classes)
    lines = [
        f"# {release}",
        "",
        f"A small image classifier for one prominent object: {names}. "
        "It answers `unknown` when it is not sure. It runs without a network, a teacher or prompts.",
        "",
        "## Use",
        "",
        "Read `preprocess.json` and `decision.json`; do not guess either. Scores are not calibrated "
        "probabilities, so do not show them as confidence.",
        "",
        f"The rule is {decision['rule']} ≥ {decision['threshold']}."
        + (f" A `{BACKGROUND}` output also leads to `unknown`." if decision["background_output"] else ""),
        "",
        "Not for identifying people, safety decisions, or anything where a wrong answer matters. "
        "Several objects in one photo, drawings, and objects on screens are outside what it was built for.",
        "",
        "## How it was made",
        "",
        f"- Student: `{cfg.student.model}`, {trained['parameters']:,} parameters, {cfg.student.resolution}px, "
        + (
            f"started from `timm/{cfg.student.model}` at `{cfg.student.revision}`."
            if cfg.student.pretrained and cfg.student.backend == "timm"
            else "started from random weights."
        ),
        f"- Teacher: `{labelled['teacher']['model']}` at `{labelled['teacher']['revision']}`. "
        "Not needed to use the model.",
        f"- Objective: {trained['recipe']['objective']}, {trained['photos']} photos, "
        f"best of {trained['recipe']['epochs']} epochs.",
        "- Training labels came from the teacher. No person labelled the training photos.",
        "",
        "## Results on test photos",
        "",
        f"{title(kind)}. {t['photos']} photos, {t['unknown']} of them outside the collection.",
        "",
        f"- Known objects recognized and accepted: {pct(t['known_correct_and_accepted'])}",
        f"- Known objects rejected: {pct(t['known_rejected'])}",
        f"- Other subjects wrongly given a class: {pct(t['unknown_awarded'])}",
        f"- Right when it gives an answer: {pct(t['accuracy_when_accepted'])}",
        "",
        table(
            ["Class", "Photos", "Precision", "Recall"],
            [[c, v["count"], pct(v["precision"]), pct(v["recall"])] for c, v in t["per_class"].items()],
        ),
        "",
        "## Open points",
        "",
        *[f"- {g}" for g in report["readiness"]["open_points"]],
        "",
        "## Data and licences",
        "",
        *[f"- {n} photos: {lic}" for lic, n in sorted(prepared["licenses"].items(), key=lambda x: -x[1])],
        "- Photos are not included, except the credited fixtures below.",
        "- The code licence does not cover these photos or the upstream weights.",
        "",
        "## Fixture credits",
        "",
        *[f"- `{f['file']}`: {f['attribution']}" for f in fixtures],
        "",
    ]
    return "\n".join(lines)
