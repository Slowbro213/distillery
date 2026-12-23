"""Run folders. A stage is finished only once its receipt is written, and is never overwritten."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

from . import __version__
from .errors import DistilleryError

STAGES = ["prepare", "label", "train", "evaluate", "export"]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_digest(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # two commands may share a run
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment() -> dict:
    versions = {}
    for name in ("numpy", "pillow", "torch", "torchvision", "timm", "transformers", "onnx", "onnxruntime"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[name] = metadata.version(name)
    root = Path(__file__).parent

    def git(*args):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            return subprocess.run(
                ["git", "-C", root, *args], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        return None

    return {
        "distillery": __version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": versions,
        "code_revision": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--", root)),
        "source_digest": digest({p.name: file_digest(p) for p in sorted(root.glob("*.py"))}),
    }


class Stage:
    """One step of a run: `runs/<run>/<stage>/`, with a receipt describing how it was made."""

    def __init__(self, run_dir: Path, name: str, inputs: dict):
        self.dir, self.name, self.inputs = Path(run_dir) / name, name, inputs
        self.fingerprint = digest(inputs)
        self.receipt = self.dir / "stage.json"

    def finished(self) -> bool:
        """True if this exact stage is done. Raises rather than replace a different result."""
        if not self.receipt.exists():
            return False
        old = read_json(self.receipt)
        if old["fingerprint"] != self.fingerprint:
            changed = sorted(
                k for k in {*old["inputs"], *self.inputs} if digest(old["inputs"].get(k)) != digest(self.inputs.get(k))
            )
            raise DistilleryError(
                f"{self.dir} already holds a finished result made with different {', '.join(changed)}.\n"
                "Choose a new `run` name, or set the old result aside with "
                f"`distillery {self.name.split('/')[0]} --replace`."
            )
        gone = [n for n, d in old["outputs"].items() if not (self.dir / n).exists() or file_digest(self.dir / n) != d]
        if gone:
            raise DistilleryError(
                f"{self.dir}: finished, but these files changed since: {', '.join(gone)}.\n"
                f"Rebuild it with `distillery {self.name.split('/')[0]} --replace`."
            )
        return True

    def set_aside(self) -> Path | None:
        if not self.dir.exists():
            return None
        n = 1
        while (target := self.dir.with_name(f"{self.dir.name}.old-{n}")).exists():
            n += 1
        shutil.move(self.dir, target)
        return target

    def begin(self) -> Path:
        """Open the folder. Work left by an interrupted attempt with other inputs is discarded."""
        started = self.dir / "started.json"
        if self.dir.exists() and (not started.exists() or read_json(started)["fingerprint"] != self.fingerprint):
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(started, {"fingerprint": self.fingerprint, "stage": self.name})
        self.t0 = time.time()
        return self.dir

    def finish(self, summary: dict) -> None:
        outputs = {
            str(p.relative_to(self.dir)): file_digest(p)
            for p in sorted(self.dir.rglob("*"))
            if p.is_file() and p.name not in ("started.json", "stage.json") and p.suffix != ".tmp"
        }
        write_json(
            self.receipt,
            {
                "stage": self.name,
                "fingerprint": self.fingerprint,
                "inputs": self.inputs,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "seconds": round(time.time() - self.t0, 2),
                "environment": environment(),
                "summary": summary,
                "outputs": outputs,
            },
        )
        (self.dir / "started.json").unlink(missing_ok=True)


def require(run_dir: Path, name: str) -> dict:
    """The receipt of an earlier stage this one depends on."""
    path = Path(run_dir) / name / "stage.json"
    if not path.exists():
        raise DistilleryError(f"{path.parent} is not finished. Run `distillery {name.split('/')[0]}` first.")
    return read_json(path)
