"""From raw matching logits to training targets. Pure arithmetic, so it is cheap to repeat.

Two different quantities appear here, and are never mixed up:

  match        sigmoid(logit): does this photo match this text? Independent per class, and all
               of them can be low. This is what SigLIP was trained to say.
  probability  softmax over the classes: *given* that the photo is exactly one of them, which?
               It always picks a winner, even for an empty room.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .config import Config

KEEP, BACKGROUND_ROW = "keep", "background"


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60)))


def softmax(x, axis=-1):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def prompt_list(cfg: Config) -> tuple[list[str], list[slice]]:
    """All prompts in a fixed order, and where each class (then background) sits in it."""
    prompts, spans = [], []
    for group in [*(c.prompts for c in cfg.classes), cfg.background_prompts]:
        spans.append(slice(len(prompts), len(prompts) + len(group)))
        prompts += group
    return prompts, spans


def class_logits(raw: np.ndarray, spans: list[slice], how: str) -> np.ndarray:
    """[photos, prompts] -> [photos, classes]. Averaging logits is averaging cosines, as scale and bias are fixed."""
    pick = {"mean": lambda x: x.mean(1), "max": lambda x: x.max(1), "first": lambda x: x[:, 0]}[how]
    return np.stack([pick(raw[:, s]) for s in spans[:-1]], 1)


def background_logit(raw: np.ndarray, spans: list[slice], max_match: float) -> np.ndarray | None:
    """The score to beat. Background prompts describe unrelated things, so the best one counts.
    `background_max_match` adds a floor: with no class above it, the photo is background."""
    parts = []
    if spans[-1].stop > spans[-1].start:
        parts.append(raw[:, spans[-1]].max(1))
    if max_match > 0:
        m = min(max(max_match, 1e-9), 1 - 1e-9)
        parts.append(np.full(len(raw), np.log(m / (1 - m)), raw.dtype))
    return np.max(parts, 0) if parts else None


def build(raw: np.ndarray, ids: list[str], cfg: Config, how: str | None = None) -> dict:
    """Targets and the reason each photo was kept or left out."""
    spec = cfg.targets
    _, spans = prompt_list(cfg)
    z = class_logits(raw, spans, how or spec.aggregate)
    bg = background_logit(raw, spans, spec.background_max_match)
    p, match = softmax(z), sigmoid(z)
    top = p.argmax(1)
    best = p[np.arange(len(p)), top]
    second = np.sort(p, 1)[:, -2]
    status = np.full(len(z), KEEP, dtype=object)
    top_match = match[np.arange(len(p)), top]
    status[best - second < spec.min_margin] = "low_margin"
    status[top_match < spec.min_match] = "low_match"
    if bg is not None:
        status[bg >= z.max(1)] = BACKGROUND_ROW
    if spec.max_per_class:
        for c in range(z.shape[1]):
            rows = [i for i in range(len(z)) if top[i] == c and status[i] == KEEP]
            # Dropped at random, not by confidence, so hard examples survive.
            rows.sort(key=lambda i: hashlib.sha256(f"{cfg.seed}:cap:{ids[i]}".encode()).hexdigest())
            for i in rows[spec.max_per_class :]:
                status[i] = "over_class_cap"
    return {
        "class_logits": z,
        "background_logit": bg,
        "probability": p,
        "match": match,
        "top": top,
        "confidence": best,
        "margin": best - second,
        "top_match": top_match,
        "status": status,
    }
