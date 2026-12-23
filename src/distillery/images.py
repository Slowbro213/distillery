"""Turning a file into pixels. The browser harness implements exactly these steps."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import DistilleryError

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


class UnreadableImage(DistilleryError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode(data: bytes, max_pixels: int = 60_000_000) -> Image.Image:
    """First frame, upright, RGB, transparency over white. Colour profiles are ignored."""
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > max_pixels:
            raise UnreadableImage("too_many_pixels", f"{img.width}x{img.height}")
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode.startswith("I;16") or img.mode in ("I", "F"):
            # Pillow clips 16-bit greys instead of scaling them.
            a = np.asarray(img, dtype=np.float64)
            img = Image.fromarray((a / (65535 if a.max() > 255 else 255) * 255).round().clip(0, 255).astype("uint8"))
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            img = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
        return img.convert("RGB")
    except UnreadableImage:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as e:
        raise UnreadableImage("unreadable", type(e).__name__) from None


def open_image(path: Path, max_pixels: int = 60_000_000) -> Image.Image:
    return decode(Path(path).read_bytes(), max_pixels)


def center_square(img: Image.Image) -> Image.Image:
    """The one view shared by teacher, student and browser, so a label describes what was seen."""
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


def resize_weights(source: int, target: int) -> np.ndarray:
    """Triangle filter, widened when shrinking (what Pillow calls BILINEAR)."""
    scale = source / target
    support = max(scale, 1.0)
    centers = (np.arange(target) + 0.5) * scale
    x = np.arange(source) + 0.5
    w = np.clip(1 - np.abs(x[None] - centers[:, None]) / support, 0, None)
    return w / w.sum(1, keepdims=True)


def to_input(img: Image.Image, size: int, mean, std) -> np.ndarray:
    """Upright RGB image -> float32 [1, 3, size, size]. No rounding between steps."""
    a = np.asarray(center_square(img), dtype=np.float64)
    w = resize_weights(a.shape[0], size)
    a = np.tensordot(w, a, (1, 0))  # rows
    a = np.tensordot(a, w, (1, 1)).transpose(0, 2, 1)  # columns
    a = (a / 255 - np.asarray(mean)) / np.asarray(std)
    return a.transpose(2, 0, 1)[None].astype(np.float32)
