import pytest

from conftest import ROOT
from distillery.config import load_config
from distillery.errors import DistilleryError


def test_examples_are_valid_apart_from_undownloaded_photos():
    for path in sorted((ROOT / "examples").glob("*/config*.yaml")):
        try:
            load_config(path)
        except DistilleryError as e:
            assert "files not found" in str(e), path


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(typo=1), "typo"),
        (lambda r: r["train"].update(learning_rate=1), "train.learning_rate"),
        (lambda r: r["classes"].append(dict(r["classes"][0], prompts=["other"])), "class IDs repeat: red"),
        (lambda r: r["classes"][0].update(id="unknown"), "reserved"),
        (lambda r: r["classes"][0].update(id="Red Thing"), "lowercase"),
        (lambda r: r["classes"][0].update(prompts=[]), "prompts"),
        (lambda r: r["classes"][0].update(prompts=["a green thing"]), "belongs to both"),
        (lambda r: r.update(background_prompts=["a red thing"]), "both a class and a background"),
        (lambda r: r["train"].update(lr=-1), "train.lr"),
        (lambda r: r["train"].update(epochs=0), "train.epochs"),
        (
            lambda r: r["targets"].update(min_match=3) if "targets" in r else r.update(targets={"min_match": 3}),
            "targets.min_match",
        ),
        (lambda r: r["split"].update(dev=0.6, test=0.5), "leave photos for training"),
        (lambda r: r["data"].update(manifests=["nowhere.csv"]), "files not found"),
        (lambda r: r.update(run="../escape"), "plain folder name"),
        (lambda r: r.update(release="nobody"), "not one of"),
        (lambda r: r.update(release=""), "name the student"),
        (lambda r: r["students"].update(bad={"objective": "magic"}), "objective"),
        (lambda r: r.update(background_prompts=[]), "needs background_prompts"),
        (lambda r: r.update(targets={"aggregate": "mean"}), "must be max"),
    ],
)
def test_mistakes_are_explained(ws, change, message):
    change(ws.raw)
    with pytest.raises(DistilleryError, match=message):
        ws.config()


def test_repeated_keys_are_refused(tmp_path):
    (tmp_path / "c.yaml").write_text("run: a\nrun: b\n")
    with pytest.raises(DistilleryError, match="appears twice"):
        load_config(tmp_path / "c.yaml")


def test_extends_overrides_and_keeps_paths_relative_to_each_file(ws):
    ws.config()
    (ws.root / "sub").mkdir()
    (ws.root / "sub" / "c.yaml").write_text("extends: ../config.yaml\nrun: second\ntrain: {epochs: 7}\n")
    cfg = load_config(ws.root / "sub" / "c.yaml", ["train.lr=0.5"])
    assert (cfg.run, cfg.train.epochs, cfg.train.lr, cfg.train.batch_size) == ("second", 7, 0.5, 16)
    assert cfg.output == ws.root / "runs" and sorted(cfg.recipes) == ["distilled", "hard"]
    (ws.root / "sub" / "c.yaml").write_text("extends: ../config.yaml\nstudents: {slow: {lr: 0.0001}}\n")
    cfg = load_config(ws.root / "sub" / "c.yaml")
    assert list(cfg.recipes) == ["slow"] and cfg.released == "slow"
