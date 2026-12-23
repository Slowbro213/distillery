"""The large model. Turns photos and prompts into raw matching logits, and remembers the slow part.

Image embeddings are cached, not scores. A new prompt therefore costs one text encoding and
can never pick up an old target, and a changed photo has a new digest and is always encoded again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from .config import TeacherSpec
from .errors import DistilleryError
from .images import center_square, open_image
from .store import digest, write_json

VIEW = "exif-upright/rgb-over-white/center-square/v1"


class FakeTeacher:
    """A deterministic stand-in for tests. A prompt naming a colour matches photos of that colour."""

    COLORS = {
        "red": (1, 0, 0),
        "green": (0, 1, 0),
        "blue": (0, 0, 1),
        "yellow": (1, 1, 0),
        "purple": (1, 0, 1),
        "cyan": (0, 1, 1),
        "gray": (0.5, 0.5, 0.5),
    }
    dim = 4
    scoring = {"formula": "20 * (image . text) - 14", "scale": 20.0, "bias": -14.0}

    def __init__(self, spec: TeacherSpec, device: str):
        self.identity = {"backend": "fake", "model": spec.model, "revision": spec.revision}

    @staticmethod
    def _unit(rgb):
        v = np.array([*(np.asarray(rgb, float) - 0.5), 0.15])
        return v / np.linalg.norm(v)

    def images(self, batch):
        return np.stack([self._unit(np.asarray(i.resize((8, 8)), float).mean((0, 1)) / 255) for i in batch]).astype(
            np.float32
        )

    def texts(self, prompts):
        gray = self.COLORS["gray"]
        return np.stack(
            [self._unit(next((c for n, c in self.COLORS.items() if n in p), gray)) for p in prompts]
        ).astype(np.float32)


class SiglipTeacher:
    """SigLIP or SigLIP 2 through Transformers, following the checkpoint's own convention:
    logit = exp(logit_scale) * cosine(image, text) + logit_bias, read through a sigmoid."""

    def __init__(self, spec: TeacherSpec, device: str):
        import torch
        import transformers

        self.torch, self.device = torch, device
        # Half precision is slow and poorly supported on CPUs.
        precision = spec.precision if device == "cuda" else "float32"
        try:
            self.processor = transformers.AutoProcessor.from_pretrained(spec.model, revision=spec.revision)
            self.model = (
                transformers.AutoModel.from_pretrained(
                    spec.model, revision=spec.revision, dtype=getattr(torch, precision)
                )
                .to(device)
                .eval()
            )
        except OSError as e:
            raise DistilleryError(f"could not load the teacher {spec.model}@{spec.revision}: {e}") from None
        self.dim = self.model.config.vision_config.hidden_size
        self.max_length = self.model.config.text_config.max_position_embeddings
        scale, bias = self.model.logit_scale.float().exp().item(), self.model.logit_bias.float().item()
        self.scoring = {"formula": "exp(logit_scale) * cosine + logit_bias", "scale": scale, "bias": bias}
        ip = self.processor.image_processor
        self.identity = {
            "backend": "siglip",
            "model": spec.model,
            "revision": spec.revision,
            "precision": precision,
            "architecture": type(self.model).__name__,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "image_processor": {
                k: getattr(ip, k, None) for k in ("size", "resample", "image_mean", "image_std", "rescale_factor")
            },
            "text": {
                "tokenizer": type(self.processor.tokenizer).__name__,
                "lowercase": True,
                "padding": "max_length",
                "max_length": self.max_length,
            },
        }
        self.identity = _plain(self.identity)

    def _features(self, out):
        # Transformers 5 wraps the pooled features; version 4 returns them directly.
        x = getattr(out, "pooler_output", out).float()
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    def images(self, batch):
        x = self.processor.image_processor(images=batch, return_tensors="pt")["pixel_values"]
        with self.torch.inference_mode():
            return self._features(self.model.get_image_features(pixel_values=x.to(self.device, self.model.dtype)))

    def texts(self, prompts):
        # The published zero-shot recipe lowercases text and pads to the full length.
        x = self.processor.tokenizer(
            [p.lower() for p in prompts],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            return self._features(self.model.get_text_features(input_ids=x["input_ids"].to(self.device)))


def _plain(x):
    if dataclasses.is_dataclass(x) or type(x).__name__ == "SizeDict":
        return {k: _plain(v) for k, v in vars(x).items() if v is not None}
    if isinstance(x, dict) or hasattr(x, "items"):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x if isinstance(x, str | int | float | bool | type(None)) else str(x)


def load_teacher(spec: TeacherSpec, device: str):
    return (FakeTeacher if spec.backend == "fake" else SiglipTeacher)(spec, device)


class EmbeddingCache:
    """Append-only shards of `digest -> embedding`, in a folder named after everything that affects them."""

    def __init__(self, root: Path, identity: dict, kind: str):
        self.identity = {**identity, "kind": kind, "view": VIEW if kind == "images" else None}
        self.dir = Path(root) / "teacher" / digest(self.identity)[:24]
        self.dir.mkdir(parents=True, exist_ok=True)
        if not (self.dir / "identity.json").exists():
            write_json(self.dir / "identity.json", self.identity)
        self.known: dict[str, np.ndarray] = {}
        self.damaged = 0
        for path in sorted(self.dir.glob("*.npz")):
            try:
                with np.load(path, allow_pickle=False) as z:
                    keys, values = z["keys"], z["values"]
                if len(keys) != len(values) or not np.isfinite(values).all():
                    raise ValueError
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                self.damaged += 1  # recomputed below, never trusted
                path.unlink()
                continue
            self.known.update(zip(keys.tolist(), values, strict=True))

    def add(self, keys: list[str], values: np.ndarray) -> None:
        if not np.isfinite(values).all():
            raise DistilleryError("the teacher produced invalid numbers. Try teacher.precision: float32.")
        name = hashlib.sha256("".join(keys).encode()).hexdigest()[:24]
        tmp = self.dir / f"{name}.tmp"
        with tmp.open("wb") as fh:
            np.savez(fh, keys=np.array(keys), values=values)
        os.replace(tmp, self.dir / f"{name}.npz")
        self.known.update(zip(keys, values, strict=True))


def embed_images(teacher, spec: TeacherSpec, rows: list[dict], cache_root: Path, max_pixels: int, log=print) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    cache = EmbeddingCache(cache_root, teacher.identity, "images")
    todo = list({r["digest"]: r for r in rows if r["digest"] not in cache.known}.values())
    log(f"label: {len(rows) - len(todo)} photos already encoded, {len(todo)} to go")
    started, encoding = time.time(), 0.0

    def load(row):
        # Hash what is actually read, so an edited file cannot be stored under its old digest.
        data = Path(row["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["digest"]:
            raise DistilleryError(f"{row['id']} changed after `prepare`. Run prepare again.")
        return center_square(open_image(row["file"], max_pixels))

    with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
        for start in range(0, len(todo), spec.shard_size):
            shard, parts = todo[start : start + spec.shard_size], []
            for i in range(0, len(shard), spec.batch_size):
                images = list(pool.map(load, shard[i : i + spec.batch_size]))
                t = time.time()
                parts.append(teacher.images(images))
                encoding += time.time() - t
            cache.add([r["digest"] for r in shard], np.concatenate(parts))
            done = start + len(shard)
            if done % (spec.shard_size * 8) < spec.shard_size or done == len(todo):
                log(f"label: {done}/{len(todo)} encoded, {done / (time.time() - started):.1f} photos/s")
    return {
        "embeddings": cache.known,
        "stats": {
            "encoded_now": len(todo),
            "reused": len(rows) - len(todo),
            "damaged_shards_discarded": cache.damaged,
            "seconds": round(time.time() - started, 2),
            "encoder_seconds": round(encoding, 2),
        },
    }


def embed_prompts(teacher, prompts: list[str], cache_root: Path) -> np.ndarray:
    cache = EmbeddingCache(cache_root, {**teacher.identity, "text_version": 1}, "texts")
    todo = [p for p in prompts if p not in cache.known]
    if todo:
        cache.add(todo, teacher.texts(todo))
    return np.stack([cache.known[p] for p in prompts])


def logits(teacher, images: np.ndarray, texts: np.ndarray) -> np.ndarray:
    return (images @ texts.T * teacher.scoring["scale"] + teacher.scoring["bias"]).astype(np.float32)
