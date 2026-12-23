"""Time the teacher and the student on the same processor, one photo at a time.

    python scripts/benchmark.py --config examples/possessions/config.yaml [--runs 8]

Only the image side is timed, without decoding or resizing. The teacher's text side runs once per
prompt list, not per photo, so it is left out.
"""

import argparse
import json
import platform
import time

import numpy as np
import torch

from distillery.config import load_config
from distillery.store import write_json
from distillery.student import run, session
from distillery.teacher import SiglipTeacher


def timed(call, runs, warmup=2):
    times = []
    for i in range(runs + warmup):
        t = time.perf_counter()
        call()
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return {
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "runs": runs,
    }


def processor():
    try:
        with open("/proc/cpuinfo") as fh:
            return next(ln.split(":")[1].strip() for ln in fh if ln.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--runs", type=int, default=8)
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
cfg = load_config(a.config)
torch.set_num_threads(a.threads)
folder = cfg.run_dir / "train" / cfg.released
x = np.random.default_rng(0).normal(size=(1, 3, cfg.student.resolution, cfg.student.resolution)).astype(np.float32)
out = {"processor": processor(), "threads": a.threads, "batch": 1, "models": {}}
for name in ("model.onnx", "model-int8.onnx"):
    if (folder / name).exists():
        s = session(folder / name, a.threads)
        out["models"][f"student {name}"] = {
            "runtime": "onnxruntime CPU float32" if "int8" not in name else "onnxruntime CPU int8",
            **timed(lambda s=s: run(s, x), a.runs * 20),
        }
teacher = SiglipTeacher(cfg.teacher, "cpu")
side = teacher.model.config.vision_config.image_size
pixels = torch.zeros(1, 3, side, side)
with torch.inference_mode():
    out["models"]["teacher, image side"] = {
        "runtime": "PyTorch CPU float32",
        **timed(lambda: teacher.model.get_image_features(pixel_values=pixels), a.runs, 1),
    }
out["note"] = "Same processor and thread count, different runtimes."
write_json(cfg.run_dir / "benchmark.json", out)
print(json.dumps(out, indent=2))
