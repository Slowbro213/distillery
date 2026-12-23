import hashlib
import json
import shutil

import numpy as np
import pytest

from conftest import ROOT, Workspace, quiet
from distillery.bundle import Bundle, InvalidBundle, schemas, validate
from distillery.cli import main
from distillery.errors import DistilleryError
from distillery.export import export


@pytest.fixture
def copy(finished, tmp_path):
    shutil.copytree(finished.bundle, tmp_path / "b")
    return tmp_path / "b"


def rewrite(root, name, change, fix_digest=True):
    path = root / name
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))
    if fix_digest and name != "manifest.json":

        def update(m):
            m["files"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

        rewrite(root, "manifest.json", update)


def test_bundle_is_complete_and_replays_its_fixtures(finished):
    r = validate(finished.bundle, log=quiet)
    assert r["fixture_checks"] >= 6
    for name in ("model.onnx", "manifest.json", "preprocess.json", "decision.json", "metrics.json", "MODEL_CARD.md"):
        assert (finished.bundle / name).exists()


def test_the_trained_student_works_and_abstains(finished):
    b = Bundle(finished.bundle)
    photos = finished.root / "photos"
    for color in ("red", "green", "blue"):
        got = [b.predict((photos / f"{color}-{n:03}.png").read_bytes())["decision"] for n in range(32, 40)]
        assert got.count(color) >= 6, got
    gray = [b.predict((photos / f"gray-{n:03}.png").read_bytes())["decision"] for n in range(32, 40)]
    assert gray.count("unknown") >= 6, gray


def test_no_local_paths_or_user_names_leak_into_the_bundle(finished):
    needles = [str(finished.root).encode(), str(ROOT).encode(), b"/home/", b"site-packages"]
    for path in finished.bundle.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert not [n for n in needles if n in data], path


@pytest.mark.parametrize("name", ["model.onnx", "decision.json", "MODEL_CARD.md", "fixtures/synthetic-dark.png"])
def test_missing_and_damaged_files_are_refused(copy, name):
    data = bytearray((copy / name).read_bytes())
    data[len(data) // 2] ^= 1
    (copy / name).write_bytes(data)
    with pytest.raises(InvalidBundle, match="digest"):
        Bundle(copy)
    (copy / name).unlink()
    with pytest.raises(InvalidBundle, match="missing"):
        Bundle(copy)


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("manifest.json", lambda m: m.update(schema_version=2), "schema version 2"),
        ("manifest.json", lambda m: m.update(surprise=1), "surprise"),
        ("manifest.json", lambda m: m["outputs"].reverse(), "class order"),
        ("manifest.json", lambda m: m["files"].pop("decision.json"), "not listed"),
        (
            "manifest.json",
            lambda m: m["files"].update({"../../etc/passwd": {"sha256": "0" * 64, "bytes": 1}}),
            "outside",
        ),
        ("manifest.json", lambda m: m["model"]["input"].update(name="image"), "tensors differ"),
        ("decision.json", lambda d: d["outputs"].reverse(), "different order"),
        ("decision.json", lambda d: d.update(threshold=2), "threshold"),
        ("preprocess.json", lambda p: p.update(size=64), "different size"),
        ("preprocess.json", lambda p: p.update(alpha="black"), "alpha"),
    ],
)
def test_incompatible_bundles_are_refused(copy, name, change, message):
    rewrite(copy, name, change)
    with pytest.raises(InvalidBundle, match=message):
        Bundle(copy)


def test_unlisted_files_are_refused(copy):
    (copy / "notes.txt").write_text("hello")
    with pytest.raises(InvalidBundle, match="not listed"):
        Bundle(copy)


def test_consistently_swapped_labels_are_caught_by_the_fixtures(copy):
    """Every file agrees on the wrong order, so only replaying a fixture can notice."""

    def swap(names):
        names[0], names[1] = names[1], names[0]

    rewrite(copy, "decision.json", lambda d: swap(d["outputs"]))

    def manifest(m):
        swap(m["outputs"])
        a, b = m["classes"][:2]
        a["id"], b["id"] = b["id"], a["id"]

    rewrite(copy, "manifest.json", manifest)
    Bundle(copy)
    with pytest.raises(InvalidBundle, match=r"expected .red."):
        validate(copy, log=quiet)


def test_releases_are_never_replaced(finished):
    with pytest.raises(DistilleryError, match="never replaced"):
        export(finished.cfg, "toy-v1", finished.root / "releases", log=quiet)


def test_published_schemas_are_frozen():
    for name, schema in schemas().items():
        assert json.loads((ROOT / "schemas" / name).read_text()) == schema, f"{name}: rerun scripts/write_schemas.py"


def test_report_keeps_kinds_of_evidence_apart(finished):
    m = json.loads((finished.cfg.run_dir / "evaluate/metrics.json").read_text())
    test = m["models"]["distilled"]["test"]
    assert "missing" in test["review"] and test["public"]["photos"] == 32
    assert any("No person has reviewed" in g for g in m["readiness"]["open_points"])
    text = (finished.cfg.run_dir / "evaluate/report.md").read_text()
    assert "Agreement with the teacher (not accuracy)" in text


def test_int8_is_measured_on_the_same_photos(finished):
    m = json.loads((finished.cfg.run_dir / "evaluate/metrics.json").read_text())["models"]
    assert m["distilled:int8"]["test"]["public"]["photos"] == m["distilled"]["test"]["public"]["photos"]


def test_another_vocabulary_needs_only_configuration(tmp_path, capsys):
    ws = Workspace(tmp_path, colors=("yellow", "purple", "cyan"))
    ws.raw["students"], ws.raw["release"] = {}, ""
    ws.raw["train"]["epochs"] = 6
    ws.config()
    args = ["run", "--config", str(tmp_path / "config.yaml"), "--release", "v1", "--releases", str(tmp_path / "rel")]
    assert main(args) == 0
    assert main(args) == 0  # everything is finished, so nothing is redone or replaced
    assert "left alone" in capsys.readouterr().out
    photo = str(tmp_path / "photos/yellow-029.png")
    assert main(["predict", "--bundle", str(tmp_path / "rel/v1"), "--image", photo]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["top"] == "yellow" and set(r["probabilities"]) == {"yellow", "purple", "cyan"}


def test_command_line_explains_errors(tmp_path, capsys):
    assert main(["prepare", "--config", str(tmp_path / "none.yaml")]) == 1
    assert "config not found" in capsys.readouterr().err
    assert main(["validate", str(tmp_path)]) == 1


def test_bundle_reader_needs_no_training_libraries():
    import subprocess
    import sys

    code = (
        "import sys; import distillery.bundle, distillery.cli; "
        "sys.exit(any(m in sys.modules for m in ('torch','timm','transformers')))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    assert np


def test_stress_test_separates_hopeless_photos_from_hard_ones(finished):
    stress = json.loads((finished.cfg.run_dir / "evaluate/metrics.json").read_text())["stress"]
    assert stress["as taken"]["still_right"]["value"] == 1.0
    assert {k for k, v in stress.items() if v["only_unknown_is_right"]} == {
        "covered lens (3%)",
        "blurred beyond recognition",
        "blank wall",
    }
    assert "## Stress test" in (finished.cfg.run_dir / "evaluate/report.md").read_text()
