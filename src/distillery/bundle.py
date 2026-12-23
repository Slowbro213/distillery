"""The handoff folder. Everything a consumer needs, checked before a single pixel is classified.

Reading, validating and running a bundle needs no PyTorch and no teacher.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .config import BACKGROUND, UNKNOWN
from .decision import decide
from .errors import DistilleryError
from .images import decode, to_input

SCHEMA = 1
REQUIRED = ["model.onnx", "preprocess.json", "decision.json", "metrics.json", "MODEL_CARD.md", "fixtures/index.json"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class FileEntry(Strict):
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class Tensor(Strict):
    name: str
    shape: list[int]
    dtype: Literal["float32"]
    meaning: str


class ClassEntry(Strict):
    id: str
    name: str
    index: int


class ModelEntry(Strict):
    architecture: str
    parameters: int
    initialized_from: str
    teacher: str
    files: dict[Literal["float32", "int8"], str]
    default: Literal["float32", "int8"]
    opset: int
    input: Tensor
    output: Tensor


class Manifest(Strict):
    schema_version: Literal[1]
    release: str
    distillery_version: str
    created_at: str
    tested_runtimes: dict[str, str]
    model: ModelEntry
    classes: list[ClassEntry] = Field(min_length=2)
    outputs: list[str] = Field(description="What each position of the output tensor means")
    provenance: dict[str, str | None]
    files: dict[str, FileEntry]

    @model_validator(mode="after")
    def _consistent(self):
        ids = [c.id for c in self.classes]
        if len(set(ids)) != len(ids) or UNKNOWN in ids:
            raise ValueError("class IDs must be unique, and 'unknown' is reserved")
        if [c.index for c in self.classes] != list(range(len(ids))):
            raise ValueError("class indexes must follow the output order")
        if self.outputs != ids and self.outputs != [*ids, BACKGROUND]:
            raise ValueError("outputs do not match the class order")
        if self.model.output.shape != [1, len(self.outputs)]:
            raise ValueError("output shape does not match the number of outputs")
        if "float32" not in self.model.files or self.model.default not in self.model.files:
            raise ValueError("the float32 model must always be present")
        for name in [*REQUIRED, *self.model.files.values()]:
            if name not in self.files:
                raise ValueError(f"{name} is not listed in files")
        return self


class Preprocess(Strict):
    schema_version: Literal[1]
    steps: list[str]
    orientation: Literal["apply_exif"]
    color: Literal["rgb_ignore_profile"]
    alpha: Literal["composite_over_white"]
    frame: Literal["first"]
    crop: Literal["center_square"]
    interpolation: Literal["triangle_antialiased"]
    size: int
    max_pixels: int
    input_range: tuple[float, float]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    layout: Literal["NCHW"]
    rounding: Literal["none"]


class Decision(Strict):
    schema_version: Literal[1]
    transform: Literal["softmax"]
    temperature: float = Field(gt=0)
    calibrated: bool
    rule: Literal["probability", "margin"]
    threshold: float = Field(ge=0, le=1)
    accept_when: Literal["score >= threshold"]
    ties: Literal["unknown"]
    invalid_output: Literal["error"]
    background_output: str | None
    unknown_id: Literal["unknown"]
    outputs: list[str]


class Expected(Strict):
    logits: list[float]
    top: str
    score: float
    decision: str


class Fixture(Strict):
    file: str
    about: str
    attribution: str
    input_sha256: str
    input_samples: dict[str, float]
    lossless: bool
    expected: dict[str, Expected]


class DecisionCase(Strict):
    about: str
    logits: list[float]
    decision: str
    reason: Literal["tie", "background", "below_threshold"] | None


class Fixtures(Strict):
    schema_version: Literal[1]
    decisions: list[DecisionCase] = Field(description="Exact inputs to the decision rule, around its threshold")
    tolerance: dict[str, float]
    fixtures: list[Fixture] = Field(min_length=1)


SCHEMAS = {
    "manifest.json": Manifest,
    "preprocess.json": Preprocess,
    "decision.json": Decision,
    "fixtures/index.json": Fixtures,
}


class InvalidBundle(DistilleryError):
    pass


def _safe(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if name.startswith("/") or not path.is_relative_to(root.resolve()):
        raise InvalidBundle(f"{name}: points outside the bundle")
    return path


class Bundle:
    def __init__(self, root: Path | str, precision: str | None = None):
        self.root = Path(root)
        if not (self.root / "manifest.json").exists():
            raise InvalidBundle(f"{self.root}: no manifest.json, so this is not a bundle")
        self.manifest: Manifest = self._load("manifest.json")
        self._digests()
        self.preprocess: Preprocess = self._load("preprocess.json")
        self.decision: Decision = self._load("decision.json")
        self.fixtures: Fixtures = self._load("fixtures/index.json")
        m = self.manifest
        if self.decision.outputs != m.outputs:
            raise InvalidBundle("decision.json lists the outputs in a different order than manifest.json")
        if self.decision.background_output != (BACKGROUND if BACKGROUND in m.outputs else None):
            raise InvalidBundle("decision.json and manifest.json disagree about the background output")
        if m.model.input.shape != [1, 3, self.preprocess.size, self.preprocess.size]:
            raise InvalidBundle("preprocess.json produces a different size than the model accepts")
        self.precision = precision or m.model.default
        if self.precision not in m.model.files:
            raise InvalidBundle(f"this bundle has no {self.precision} model")
        self.session = self._open(_safe(self.root, m.model.files[self.precision]))

    def _load(self, name: str):
        try:
            raw = json.loads(_safe(self.root, name).read_text("utf-8"))
        except (OSError, ValueError) as e:
            raise InvalidBundle(f"{name}: cannot be read ({type(e).__name__})") from None
        if isinstance(raw, dict) and raw.get("schema_version") != SCHEMA:
            raise InvalidBundle(f"{name}: schema version {raw.get('schema_version')!r}, this tool reads {SCHEMA}")
        try:
            return SCHEMAS[name].model_validate(raw)
        except ValidationError as e:
            x = e.errors()[0]
            raise InvalidBundle(f"{name}: {'.'.join(map(str, x['loc'])) or 'content'}: {x['msg']}") from None

    def _digests(self) -> None:
        for name, entry in self.manifest.files.items():
            path = _safe(self.root, name)
            if not path.is_file():
                raise InvalidBundle(f"{name}: missing")
            data = path.read_bytes()
            if len(data) != entry.bytes or hashlib.sha256(data).hexdigest() != entry.sha256:
                raise InvalidBundle(f"{name}: does not match its digest, so the bundle is damaged or edited")
        actual = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        if extra := sorted(actual - set(self.manifest.files) - {"manifest.json"}):
            raise InvalidBundle(f"{extra[0]}: not listed in manifest.json")

    def _open(self, path: Path):
        import onnxruntime as ort

        try:
            o = ort.SessionOptions()
            o.log_severity_level = 3
            s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        except Exception as e:  # onnxruntime raises many unrelated types
            raise InvalidBundle(f"{path.name}: onnxruntime cannot open it ({type(e).__name__})") from None
        for found, want in ((s.get_inputs(), self.manifest.model.input), (s.get_outputs(), self.manifest.model.output)):
            if (
                len(found) != 1
                or found[0].name != want.name
                or list(found[0].shape) != want.shape
                or found[0].type != "tensor(float)"
            ):
                raise InvalidBundle(f"{path.name}: its tensors differ from manifest.json")
        return s

    def prepare(self, data: bytes) -> np.ndarray:
        p = self.preprocess
        return to_input(decode(data, p.max_pixels), p.size, p.mean, p.std)

    def predict(self, data: bytes) -> dict:
        d, m = self.decision, self.manifest.model
        logits = self.session.run([m.output.name], {m.input.name: self.prepare(data)})[0][0]
        return {
            **decide(logits, d.outputs, d.rule, d.threshold, d.temperature),
            "logits": [float(v) for v in logits],
            "calibrated": d.calibrated,
            "release": self.manifest.release,
            "precision": self.precision,
        }


def validate(root: Path | str, log=print) -> dict:
    """Check structure and digests, then replay every fixture with every included model."""
    worst: dict[str, float] = {}
    first = Bundle(root)
    count, d = 0, first.decision
    for case in first.fixtures.decisions:
        got = decide(case.logits, d.outputs, d.rule, d.threshold, d.temperature)
        if (got["decision"], got["reason"]) != (case.decision, case.reason):
            raise InvalidBundle(f"decision rule, {case.about}: got {got['decision']!r}, expected {case.decision!r}")
        count += 1
    for precision in first.manifest.model.files:
        b = Bundle(root, precision)
        limit = b.fixtures.tolerance[f"python_{precision}"]
        for f in b.fixtures.fixtures:
            got, want = b.predict(_safe(b.root, f"fixtures/{f.file}").read_bytes()), f.expected[precision]
            gap = float(np.abs(np.array(got["logits"]) - np.array(want.logits)).max())
            worst[precision] = max(worst.get(precision, 0.0), gap)
            if gap > limit:
                raise InvalidBundle(f"{f.file} ({precision}): outputs differ by {gap:.3g}, more than {limit:g}")
            if got["decision"] != want.decision or got["top"] != want.top:
                raise InvalidBundle(f"{f.file} ({precision}): decided {got['decision']!r}, expected {want.decision!r}")
            count += 1
    log(f"valid: {first.manifest.release}, {len(first.manifest.files)} files, {count} fixture checks")
    return {"release": first.manifest.release, "fixture_checks": count, "largest_difference": worst}


def schemas() -> dict[str, dict]:
    return {n.replace("/", "-"): m.model_json_schema() for n, m in SCHEMAS.items()}
