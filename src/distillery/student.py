"""The small model: how it is built, exported and shrunk."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np

from .config import StudentSpec
from .errors import DistilleryError

INPUT, OUTPUT = "pixels", "logits"


def build(spec: StudentSpec, outputs: int, pretrained: bool | None = None):
    import torch
    from torch import nn

    pretrained = spec.pretrained if pretrained is None else pretrained
    if spec.backend == "tiny":  # a test double, small enough to train on a CPU in seconds

        def block(a, b):
            return [nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

        return nn.Sequential(
            *block(3, 16), *block(16, 32), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, outputs)
        )
    import timm

    if pretrained and not spec.revision:
        raise DistilleryError("student.revision: pin the pretrained checkpoint to a commit")
    try:
        model = timm.create_model(
            spec.model,
            pretrained=pretrained,
            num_classes=outputs,
            **({"pretrained_cfg_overlay": {"hf_hub_id": f"timm/{spec.model}@{spec.revision}"}} if pretrained else {}),
        )
    except (RuntimeError, OSError) as e:
        raise DistilleryError(f"could not build the student {spec.model}: {e}") from None
    if pretrained:
        cfg = model.pretrained_cfg
        for ours, theirs, name in ((spec.mean, cfg["mean"], "mean"), (spec.std, cfg["std"], "std")):
            if not np.allclose(ours, theirs, atol=1e-3):
                raise DistilleryError(f"student.{name} is {list(ours)}, but the checkpoint expects {list(theirs)}")
    return model.to(memory_format=torch.channels_last)


def parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def export_onnx(model, spec: StudentSpec, path: Path, opset: int) -> None:
    import torch

    model = model.cpu().eval().to(memory_format=torch.contiguous_format)
    example = torch.zeros(1, 3, spec.resolution, spec.resolution)
    tmp = path.with_suffix(".tmp")
    quiet = logging.getLogger("torch.onnx")
    level = quiet.level
    quiet.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model,
                (example,),
                str(tmp),
                input_names=[INPUT],
                output_names=[OUTPUT],
                opset_version=opset,
                dynamo=True,
                external_data=False,
                verbose=False,
            )
    finally:
        quiet.setLevel(level)
    import onnx

    m = onnx.load(str(tmp))
    onnx.checker.check_model(m)
    # The exporter embeds source paths from this machine. They do not belong in a shared file.
    for node in m.graph.node:
        del node.metadata_props[:]
        node.doc_string = ""
    for v in [*m.graph.value_info, *m.graph.input, *m.graph.output]:
        del v.metadata_props[:]
    del m.graph.metadata_props[:], m.metadata_props[:]
    del m.functions[:]
    m.producer_name, m.graph.name, m.graph.doc_string, m.doc_string = "distillery", "student", "", ""
    onnx.save(m, str(tmp))
    tmp.replace(path)


def quantize_onnx(source: Path, target: Path, inputs: list[np.ndarray]) -> None:
    """Static int8 with ranges measured on training photos."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(inputs)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {INPUT: x}

    prepared, tmp = target.with_suffix(".prep.tmp"), target.with_suffix(".tmp")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)
    try:
        quantize_static(
            str(prepared),
            str(tmp),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,  # unsigned activations round differently in browsers
            weight_type=QuantType.QInt8,
        )
    finally:
        root.setLevel(level)
        prepared.unlink(missing_ok=True)
    tmp.replace(target)


def session(path: Path | str | bytes, threads: int = 0):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.log_severity_level = 3
    return ort.InferenceSession(path if isinstance(path, bytes) else str(path), o, providers=["CPUExecutionProvider"])


def run(sess, x: np.ndarray) -> np.ndarray:
    return sess.run([OUTPUT], {INPUT: x})[0]
