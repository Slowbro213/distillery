import copy
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples" / "toy"))

from make_photos import make  # noqa: E402

from distillery.config import load_config  # noqa: E402

BASE = yaml.safe_load((ROOT / "examples" / "toy" / "config.yaml").read_text())


def quiet(*_, **__):
    pass


class Workspace:
    """A throwaway project: photos, a config file and helpers to change it."""

    def __init__(self, root: Path, colors=("red", "green", "blue"), per_color=30, unknown=30):
        self.root, self.raw = root, copy.deepcopy(BASE)
        make(root / "photos", colors, per_color, unknown)
        self.raw |= {"output": "runs", "cache": "cache"}
        self.raw["data"] = {"manifests": ["photos/manifest.csv"], "annotations": "annotations.csv"}
        self.raw["classes"] = [
            {"id": c, "name": c.title(), "include": c, "prompts": [f"a {c} thing", f"something {c}"]} for c in colors
        ]
        self.raw["train"] = {**self.raw["train"], "epochs": 3}
        self.raw["export"] = {"quantize": False}

    def config(self, *sets):
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.raw))
        return load_config(path, list(sets))


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path)


@pytest.fixture(scope="session")
def finished(tmp_path_factory):
    """One complete run shared by tests that only read it."""
    from distillery.evaluate import evaluate
    from distillery.export import export
    from distillery.label import label
    from distillery.prepare import prepare
    from distillery.train import train

    w = Workspace(tmp_path_factory.mktemp("finished"), per_color=40, unknown=40)
    w.raw["train"]["epochs"] = 10
    w.raw["export"] = {"quantize": True, "calibration_images": 16, "max_quantized_drop": 1.0}
    cfg = w.config()
    prepare(cfg, log=quiet)
    label(cfg, log=quiet)
    train(cfg, log=quiet)
    evaluate(cfg, log=quiet)
    w.cfg, w.bundle = cfg, export(cfg, "toy-v1", w.root / "releases", log=quiet)
    return w
