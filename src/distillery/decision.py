"""The rule that turns model outputs into an answer. The browser follows the same steps."""

from __future__ import annotations

import numpy as np

from .config import BACKGROUND, UNKNOWN
from .errors import DistilleryError
from .targets import softmax


class InvalidOutput(DistilleryError):
    """The model returned something that is not a score. That is an error, never 'unknown'."""


def score(probability: np.ndarray, outputs: list[str], rule: str) -> tuple[np.ndarray, np.ndarray]:
    """Best known class per row and how strongly it won. `margin` compares it to every other output."""
    p = np.asarray(probability, np.float64)
    known = [i for i, o in enumerate(outputs) if o != BACKGROUND]
    top = np.asarray(known)[p[:, known].argmax(1)]
    best = p[np.arange(len(p)), top]
    if rule == "probability":
        return top, best
    rest = p.copy()
    rest[np.arange(len(p)), top] = -np.inf
    return top, best - rest.max(1)


def decide(raw, outputs: list[str], rule: str, threshold: float, temperature: float = 1.0) -> dict:
    """One photo. Accepts when the score reaches the threshold; exact ties for first place abstain."""
    raw = np.asarray(raw, np.float64).reshape(-1)
    if raw.shape != (len(outputs),):
        raise InvalidOutput(f"expected {len(outputs)} outputs, the model returned {raw.size}")
    if not np.isfinite(raw).all():
        raise InvalidOutput("the model returned a value that is not a number")
    p = softmax(raw[None] / temperature)
    top, s = score(p, outputs, rule)
    top, s = int(top[0]), float(s[0])
    if (p[0] == p[0].max()).sum() > 1:
        reason = "tie"
    elif outputs[int(p[0].argmax())] == BACKGROUND:
        reason = "background"
    elif s < threshold:
        reason = "below_threshold"
    else:
        reason = None
    return {
        "decision": UNKNOWN if reason else outputs[top],
        "reason": reason,
        "top": outputs[top],
        "score": s,
        "probabilities": {o: float(v) for o, v in zip(outputs, p[0], strict=True)},
    }
