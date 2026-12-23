"""Checks against the real checkpoints. Run with: pytest -m real"""

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, quiet
from distillery.config import load_config
from distillery.errors import DistilleryError

pytestmark = pytest.mark.real
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def cfg():
    try:
        return load_config(ROOT / "examples/possessions/config.yaml")
    except DistilleryError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def teacher(cfg):
    from distillery.label import device_for
    from distillery.teacher import SiglipTeacher

    return SiglipTeacher(cfg.teacher, device_for(cfg))


def picture():
    y, x = np.mgrid[0:300, 0:300]
    return Image.fromarray(np.stack([x * 255 // 299, y * 255 // 299, (x + y) % 256], -1).astype(np.uint8))


def test_our_logits_follow_the_checkpoints_own_scoring(teacher):
    from distillery.teacher import logits

    texts = ["a photo of a cat", "a photo of a mug"]
    ours = logits(teacher, teacher.images([picture()]), teacher.texts(texts))
    batch = teacher.processor(
        images=[picture()], text=texts, padding="max_length", max_length=teacher.max_length, return_tensors="pt"
    )
    with torch.inference_mode():
        theirs = (
            teacher.model(
                input_ids=batch["input_ids"].to(teacher.device),
                pixel_values=batch["pixel_values"].to(teacher.device, teacher.model.dtype),
            )
            .logits_per_image.float()
            .cpu()
            .numpy()
        )
    assert np.abs(ours - theirs).max() < 0.15  # half precision rounds a scale of about 100
    assert teacher.scoring["scale"] > 10 and teacher.scoring["bias"] < 0


def test_the_checkpoint_has_the_size_we_report(teacher):
    assert teacher.identity["image_processor"]["size"] == {"height": 384, "width": 384}
    assert teacher.identity["parameters"] > 1e9 and teacher.max_length == 64


def test_the_pretrained_student_exports_faithfully(cfg, tmp_path):
    from distillery.student import build, export_onnx, parameters, run, session

    model = build(cfg.student, 6).eval()
    assert 2e6 < parameters(model) < 4e6
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    with torch.inference_mode():
        want = model(torch.from_numpy(x)).numpy()
    export_onnx(model, cfg.student, tmp_path / "m.onnx", cfg.export.opset)
    assert np.abs(run(session(tmp_path / "m.onnx"), x) - want).max() < 1e-3
    assert quiet
