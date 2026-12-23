"""Draw a tiny, freely shareable photo set, so the whole pipeline can be tried offline in a minute.

python examples/toy/make_photos.py data/toy
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

COLORS = {
    "red": (205, 45, 40),
    "green": (40, 170, 70),
    "blue": (45, 70, 205),
    "yellow": (225, 205, 50),
    "purple": (190, 50, 195),
    "cyan": (50, 200, 205),
    "gray": (128, 128, 128),
}


def photo(color, rng, size=96):
    """A coloured thing on a dull background, with noise so no two are alike."""
    w, h = (int(x) for x in rng.integers(size, size * 1.6, 2))
    base = np.array(COLORS[color], float)
    img = Image.new("RGB", (w, h), tuple(int(v) for v in base * 0.55 + 128 * 0.45 + rng.normal(0, 6, 3)))
    d = ImageDraw.Draw(img)
    r = min(w, h) * rng.uniform(0.3, 0.45)
    cx, cy = w / 2 + rng.normal(0, 3), h / 2 + rng.normal(0, 3)
    fill = tuple(int(np.clip(v, 0, 255)) for v in base + rng.normal(0, 14, 3))
    (d.ellipse if rng.random() < 0.5 else d.rectangle)([cx - r, cy - r, cx + r, cy + r], fill=fill)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    noise = rng.normal(0, 5, (h, w, 3))
    return Image.fromarray(np.clip(np.asarray(img, float) + noise, 0, 255).astype(np.uint8))


def make(out: Path, colors=("red", "green", "blue"), per_color=60, unknown=60, seed=7) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for color, count in [*((c, per_color) for c in colors), ("gray", unknown)]:
        for n in range(count):
            name = f"{color}-{n:03}.png"
            photo(color, rng).save(out / name)
            split = "train" if n < count * 0.6 else "dev" if n < count * 0.8 else "test"
            rows.append(
                {
                    "path": name,
                    "split": split,
                    "group": f"{color}-{n // 2}",
                    "source": "toy",
                    "origin": "examples/toy/make_photos.py",
                    "license": "CC0",
                    "author": "Distillery",
                    "reference_label": "" if split == "train" else "unknown" if color == "gray" else color,
                    "reference_source": "" if split == "train" else "drawn that way",
                }
            )
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "data/toy"))
