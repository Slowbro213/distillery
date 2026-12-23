"""The versioned configuration. Everything about a task lives here, never in the code."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .errors import DistilleryError

UNKNOWN = "unknown"  # a decision, never a trained class
BACKGROUND = "__background__"  # the optional extra output, documented in the bundle
ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
Fraction = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class ClassSpec(Strict):
    id: str
    name: str
    include: str = Field(description="What counts, for the people reviewing labels")
    exclude: str = ""
    prompts: list[str] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not ID.match(v):
            raise ValueError(f"class ID {v!r} must be lowercase letters, digits and underscores")
        if v == UNKNOWN:
            raise ValueError(f"{UNKNOWN!r} is reserved for the abstain decision")
        return v

    @field_validator("prompts")
    @classmethod
    def _prompts(cls, v: list[str]) -> list[str]:
        if any(not p.strip() for p in v):
            raise ValueError("prompts must not be empty")
        if len(set(v)) != len(v):
            raise ValueError("prompts must not repeat")
        return v


class DataSpec(Strict):
    images: list[Path] = Field(default=[], description="Folders searched recursively")
    manifests: list[Path] = Field(default=[], description="CSV files listing photos and their origin")
    duplicate_groups: Path | None = None
    annotations: Path | None = Field(None, description="CSV written by `distillery review`")
    max_pixels: int = Field(60_000_000, gt=0)
    min_side: int = Field(32, gt=0)
    keep_duplicates: Literal["representative", "all"] = "representative"


class SplitSpec(Strict):
    policy: Literal["hash", "manifest"] = "hash"
    dev: Fraction = 0.15
    test: Fraction = 0.15
    # Only for policy: manifest. A family of photos listed in two splits is a leak.
    on_conflict: Literal["error", "exclude"] = "error"

    @model_validator(mode="after")
    def _sum(self):
        if self.dev + self.test >= 1:
            raise ValueError("split.dev + split.test must leave photos for training")
        return self


class TeacherSpec(Strict):
    backend: Literal["siglip", "fake"] = "siglip"
    model: str
    revision: str
    precision: Literal["float32", "float16"] = "float16"
    batch_size: int = Field(16, gt=0)
    shard_size: int = Field(256, gt=0)


class TargetSpec(Strict):
    aggregate: Literal["mean", "max", "first"] = "max"
    temperature: float = Field(1.0, gt=0, description="Divides teacher logits for the stored distribution")
    min_match: Fraction = Field(0.0, description="Lowest sigmoid match probability to keep")
    min_margin: Fraction = Field(0.0, description="Lowest gap between the top two class probabilities")
    background_max_match: Fraction = Field(0.0, description="Below this for every class: background")
    max_per_class: int | None = Field(None, gt=0)


class AugmentSpec(Strict):
    min_crop: Annotated[float, Field(gt=0, le=1)] = 0.7
    flip: bool = True
    color: Fraction = 0.2


class StudentSpec(Strict):
    backend: Literal["timm", "tiny"] = "timm"
    model: str
    revision: str = ""
    pretrained: bool = True
    resolution: int = Field(224, ge=16, le=1024)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class TrainSpec(Strict):
    objective: Literal["hard", "distill"] = "distill"
    background: Literal["none", "logit"] = "none"
    temperature: float = Field(2.0, gt=0)
    hard_weight: Fraction = 0.0
    epochs: int = Field(10, gt=0)
    batch_size: int = Field(64, gt=0)
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(0.05, ge=0)
    warmup_epochs: float = Field(1.0, ge=0)
    balance: bool = True
    augment: AugmentSpec = AugmentSpec()
    workers: int = Field(8, ge=0)
    amp: bool = True
    train_fraction: Annotated[float, Field(gt=0, le=1)] = 1.0
    use_filter: bool = Field(True, description="False trains on photos the target filter rejected too")


class DecisionSpec(Strict):
    rule: Literal["probability", "margin"] = "probability"
    # The operating point is chosen on dev data only: the most coverage whose
    # rate of rewarding an out-of-collection photo stays under this limit.
    max_unknown_accept: Fraction = 0.10
    threshold: Fraction | None = Field(None, description="Set by hand to skip the search")


class ExportSpec(Strict):
    opset: int = Field(18, ge=17, le=21)
    quantize: bool = False
    calibration_images: int = Field(256, gt=0)
    max_quantized_drop: Fraction = 0.01
    fixtures: list[Path] = []


class Config(Strict):
    schema_version: Literal[1] = 1
    run: str = Field(description="Names the output folder")
    output: Path = Path("runs")
    cache: Path = Path("cache")
    seed: int = 0
    device: Literal["auto", "cpu", "cuda"] = "auto"
    classes: list[ClassSpec] = Field(min_length=2)
    background_prompts: list[str] = []
    data: DataSpec
    split: SplitSpec = SplitSpec()
    teacher: TeacherSpec
    targets: TargetSpec = TargetSpec()
    student: StudentSpec
    train: TrainSpec = TrainSpec()
    # Named variations on `train`, compared on the same split. `release` is the one exported.
    students: dict[str, dict] = {}
    release: str | None = None
    decision: DecisionSpec = DecisionSpec()
    export: ExportSpec = ExportSpec()

    @field_validator("run")
    @classmethod
    def _run(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", v):
            raise ValueError("run must be a plain folder name")
        return v

    @model_validator(mode="after")
    def _whole(self):
        ids = [c.id for c in self.classes]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ValueError(f"class IDs repeat: {', '.join(repeated)}")
        owner: dict[str, str] = {}
        for c in self.classes:
            for p in c.prompts:
                if p in owner:
                    raise ValueError(f"prompt {p!r} belongs to both {owner[p]} and {c.id}")
                owner[p] = c.id
        clash = [p for p in self.background_prompts if p in owner]
        if clash:
            raise ValueError(f"prompt {clash[0]!r} is both a class and a background prompt")
        if not self.data.images and not self.data.manifests:
            raise ValueError("data needs at least one entry in images or manifests")
        for name in self.students:
            if not ID.match(name):
                raise ValueError(f"students: {name!r} must be lowercase letters, digits and underscores")
        if self.background_prompts and self.targets.aggregate != "max":
            # The best of many background prompts would beat the average of a few class prompts,
            # and discard clear photos of known objects.
            raise ValueError("targets.aggregate must be max when there are background_prompts")
        recipes = self.recipes  # also validates every variation
        if self.release and self.release not in recipes:
            raise ValueError(f"release: {self.release!r} is not one of {', '.join(recipes)}")
        if len(recipes) > 1 and not self.release:
            raise ValueError("release: name the student to export")
        if any(r.background == "logit" for r in recipes.values()) and not (
            self.background_prompts or self.targets.background_max_match > 0
        ):
            raise ValueError(
                "train.background: logit needs background_prompts or "
                "targets.background_max_match to find background photos"
            )
        return self

    @property
    def recipes(self) -> dict[str, TrainSpec]:
        base = self.train.model_dump()
        return {
            name: TrainSpec.model_validate(_merge(base, change))
            for name, change in (self.students or {"student": {}}).items()
        }

    @property
    def released(self) -> str:
        return self.release or next(iter(self.recipes))

    @property
    def class_ids(self) -> list[str]:
        return [c.id for c in self.classes]

    @property
    def run_dir(self) -> Path:
        return self.output / self.run


PATHS = [
    ("output",),
    ("cache",),
    ("data", "images"),
    ("data", "manifests"),
    ("data", "duplicate_groups"),
    ("data", "annotations"),
    ("export", "fixtures"),
]


class _UniqueLoader(yaml.SafeLoader):
    """YAML quietly keeps the last of two equal keys. A config should not."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            k = self.construct_object(key, deep=True)
            if k in seen:
                raise DistilleryError(
                    f"{node.start_mark.name}: key {k!r} appears twice (line {key.start_mark.line + 1})"
                )
            seen.add(k)
        return super().construct_mapping(node, deep)


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise DistilleryError(f"{path}: `extends` loops back to itself")
    try:
        with path.open(encoding="utf-8") as fh:
            raw = yaml.load(fh, _UniqueLoader)
    except FileNotFoundError:
        raise DistilleryError(f"config not found: {path}") from None
    except yaml.YAMLError as e:
        raise DistilleryError(f"{path}: not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise DistilleryError(f"{path}: expected settings at the top level")
    # Paths are relative to the file that mentions them.
    for keys in PATHS:
        node = raw
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and node.get(keys[-1]) is not None:
            v = node[keys[-1]]
            node[keys[-1]] = (
                [os.path.normpath(path.parent / p) for p in v]
                if isinstance(v, list)
                else os.path.normpath(path.parent / v)
            )
    parent = raw.pop("extends", None)
    if not parent:
        return raw
    base = _read(path.parent / parent, (*seen, path))
    if "students" in raw:  # a new comparison, not three more entries in the old one
        base.pop("students", None)
        base.pop("release", None)
    return _merge(base, raw)


def load_config(path: Path | str, overrides: list[str] | None = None) -> Config:
    raw = _read(Path(path))
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise DistilleryError(f"--set {item!r}: use key=value, for example train.epochs=3")
        node = raw
        *parents, last = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise DistilleryError(f"--set {item!r}: {k} is not a section")
        node[last] = yaml.safe_load(value)
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as e:
        lines = [f"  {'.'.join(map(str, x['loc'])) or 'config'}: {x['msg']}" for x in e.errors()]
        raise DistilleryError(f"{path}: invalid configuration\n" + "\n".join(lines)) from None
    d = cfg.data
    needed = [*d.images, *d.manifests, *cfg.export.fixtures, *([d.duplicate_groups] if d.duplicate_groups else [])]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise DistilleryError(f"{path}: files not found:\n  " + "\n  ".join(missing))
    return cfg
