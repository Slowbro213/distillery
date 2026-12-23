"""Counting. Every rate is reported with its numerator and denominator."""

from __future__ import annotations

import math

import numpy as np

from .config import UNKNOWN

THRESHOLDS = [round(x, 2) for x in np.linspace(0, 0.99, 100)] + [0.995, 0.998, 0.999, 0.9995, 0.9999]


def rate(hits: int, total: int) -> dict:
    """A proportion with a 95% Wilson interval, which stays honest for small counts."""
    hits, total = int(hits), int(total)
    if not total:
        return {"value": None, "hits": 0, "of": 0, "low": None, "high": None}
    z, p = 1.96, hits / total
    mid = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return {
        "value": round(p, 4),
        "hits": hits,
        "of": total,
        "low": round(max(0.0, mid - half), 4),
        "high": round(min(1.0, mid + half), 4),
    }


def evaluate(reference: list[str], top: list[str], accepted, classes: list[str]) -> dict:
    """`top` is the best known class, `accepted` whether the rule let it through."""
    ref, top, ok = np.array(reference, object), np.array(top, object), np.asarray(accepted, bool)
    decision = np.where(ok, top, UNKNOWN)
    known, unknown = ref != UNKNOWN, ref == UNKNOWN
    per_class, f1 = {}, []
    for c in classes:
        tp = int(((decision == c) & (ref == c)).sum())
        said, real = int((decision == c).sum()), int((ref == c).sum())
        r = {
            "count": real,
            "precision": rate(tp, said),
            "recall": rate(tp, real),
            "top1_ignoring_abstentions": rate(((top == c) & (ref == c)).sum(), real),
        }
        r["f1"] = round(2 * tp / (said + real), 4) if real else None
        if real:
            f1.append(r["f1"])
        per_class[c] = r
    labels = [*classes, UNKNOWN]
    return {
        "photos": len(ref),
        "known": int(known.sum()),
        "unknown": int(unknown.sum()),
        "known_top1_ignoring_abstentions": rate((top == ref)[known].sum(), known.sum()),
        "known_correct_and_accepted": rate(((decision == ref) & known).sum(), known.sum()),
        "known_rejected": rate((~ok & known).sum(), known.sum()),
        "unknown_awarded": rate((ok & unknown).sum(), unknown.sum()),
        "coverage": rate(ok.sum(), len(ref)),
        "accuracy_when_accepted": rate(((decision == ref) & ok).sum(), ok.sum()),
        "macro_f1": round(float(np.mean(f1)), 4) if f1 else None,
        "macro_f1_note": "Abstaining on a known object is a miss. Accepting an unknown one is a false positive. "
        "Averaged over classes that have reference photos.",
        "per_class": per_class,
        "confusion": {
            "rows": "reference",
            "columns": "decision",
            "labels": labels,
            "counts": [[int(((ref == a) & (decision == b)).sum()) for b in labels] for a in labels],
        },
    }


def sweep(reference: list[str], top: list[str], scores, vetoed, thresholds=tuple(THRESHOLDS)) -> list[dict]:
    ref, top = np.array(reference, object), np.array(top, object)
    scores, vetoed = np.asarray(scores, float), np.asarray(vetoed, bool)
    known, unknown = ref != UNKNOWN, ref == UNKNOWN
    rows = []
    for t in thresholds:
        ok = (scores >= t) & ~vetoed
        rows.append(
            {
                "threshold": t,
                "unknown_awarded": rate((ok & unknown).sum(), unknown.sum()),
                "known_correct": rate((ok & (top == ref) & known).sum(), known.sum()),
                "known_wrong": rate((ok & (top != ref) & known).sum(), known.sum()),
            }
        )
    return rows


def lowest_threshold(unknown_scores, total: int, limit: float) -> float:
    """The lowest threshold at which at most `limit` of `total` unknown photos still score high enough.

    `unknown_scores` leaves out photos that are rejected regardless. Worked out from the scores themselves,
    since a confident student crowds everything into the last thousandth below 1.
    """
    s = np.sort(np.asarray(unknown_scores, float))[::-1]
    allowed = math.floor(limit * total + 1e-9)
    if len(s) <= allowed:
        return 0.0
    return min(1.0, math.floor(s[allowed] * 1e6 + 1) / 1e6)  # just above the first one too many


def pick_threshold(reference: list[str], top: list[str], scores, vetoed, limit: float) -> dict:
    """Keep wrongly awarded unknowns within the limit while losing as few known objects as possible."""
    unknown, veto = np.array(reference, object) == UNKNOWN, np.asarray(vetoed, bool)
    if not unknown.any():
        return {
            "threshold": 0.0,
            "met": False,
            "why": "No out-of-collection dev photos, so rejection could not be tuned or measured.",
        }
    t = lowest_threshold(np.asarray(scores, float)[unknown & ~veto], int(unknown.sum()), limit)
    at = sweep(reference, top, scores, vetoed, [t])[0]
    if at["unknown_awarded"]["value"] > limit + 1e-4:
        met, why = False, f"No threshold kept awarded unknowns within {limit:.0%}."
    elif not at["known_correct"]["hits"]:
        met, why = False, "The limit is only reached by rejecting every known object."
    else:
        met, why = True, f"Lowest threshold awarding at most {limit:.0%} of unknown dev photos."
    return {"threshold": t, "met": met, "at": at, "why": why}
