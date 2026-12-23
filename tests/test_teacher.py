import json

import numpy as np
import pytest
from PIL import Image

from conftest import quiet
from distillery import label as label_module
from distillery import teacher as T
from distillery.label import label
from distillery.prepare import load_manifest, prepare
from distillery.targets import build, class_logits, prompt_list, sigmoid, softmax


@pytest.fixture
def counting(monkeypatch):
    seen = {"images": 0, "texts": []}

    class Counting(T.FakeTeacher):
        def images(self, batch):
            seen["images"] += len(batch)
            return super().images(batch)

        def texts(self, prompts):
            seen["texts"] += prompts
            return super().texts(prompts)

    monkeypatch.setattr(label_module, "load_teacher", lambda spec, device: Counting(spec, device))
    return seen


def test_prompt_aggregation():
    raw = np.array([[1.0, 3.0, 10.0, -5.0], [0.0, 2.0, 4.0, 8.0]], np.float32)
    spans = [slice(0, 2), slice(2, 3), slice(3, 4)]
    assert class_logits(raw, spans, "mean").tolist() == [[2, 10], [1, 4]]
    assert class_logits(raw, spans, "max").tolist() == [[3, 10], [2, 4]]
    assert class_logits(raw, spans, "first").tolist() == [[1, 10], [0, 4]]


def test_match_and_probability_are_different_things(ws):
    """An empty room matches nothing, yet a softmax still names a winner."""
    cfg = ws.config("background_prompts=[]", "targets.background_max_match=0.5", "students={}", "release=")
    prompts, _ = prompt_list(cfg)
    raw = np.full((1, len(prompts)), -9.0, np.float32)
    raw[0, :2] = -5
    t = build(raw, ["empty-room"], cfg)
    assert t["match"].max() < 0.01 and t["probability"].max() > 0.9
    assert t["status"][0] == "background"


def test_filters_give_reasons(ws):
    ws.raw["targets"] = {"min_match": 0.5, "min_margin": 0.3, "max_per_class": 1}
    cfg = ws.config()
    raw = np.full((5, len(prompt_list(cfg)[0])), -9.0, np.float32)
    raw[0, 0:2] = 4  # clear
    raw[1, 0:2] = 4  # clear, but one too many
    raw[2, 0:4] = 4  # red or green?
    raw[3, 0:2] = -2  # weak
    raw[4, -1] = 5  # background prompt
    status = build(raw, list("abcde"), cfg)["status"].tolist()
    assert sorted(status[:2]) == ["keep", "over_class_cap"]
    assert status[2:] == ["low_margin", "low_match", "background"]


def test_softmax_and_sigmoid_survive_extremes():
    assert np.isfinite(softmax([[1e4, -1e4]])).all() and np.isfinite(sigmoid([1e9, -1e9])).all()


def test_scores_are_reused_when_only_the_filter_changes(ws, counting):
    prepare(ws.config(), log=quiet)
    label(ws.config(), log=quiet)
    assert counting["images"] == 120
    label(ws.config("targets.min_margin=0.4"), replace=True, log=quiet)
    assert counting["images"] == 120


def test_a_new_prompt_is_encoded_and_changes_targets(ws, counting):
    prepare(ws.config(), log=quiet)
    label(ws.config(), log=quiet)
    before = (ws.config().run_dir / "label/targets-train.jsonl").read_text()
    counting["texts"].clear()
    ws.raw["classes"][0]["prompts"] = ["a purple thing"]
    label(ws.config(), replace=True, log=quiet)
    assert counting["texts"] == ["a purple thing"] and counting["images"] == 120
    assert (ws.config().run_dir / "label/targets-train.jsonl").read_text() != before


def test_a_changed_photo_or_teacher_is_never_served_from_cache(ws, counting):
    prepare(ws.config(), log=quiet)
    label(ws.config(), log=quiet)
    path = ws.root / "photos/red-000.png"
    Image.new("RGB", (90, 90), (10, 10, 240)).save(path)
    prepare(ws.config(), replace=True, log=quiet)
    label(ws.config(), replace=True, log=quiet)
    assert counting["images"] == 121
    first = json.loads((ws.config().run_dir / "label/targets-train.jsonl").read_text().splitlines()[0])
    label(ws.config("teacher.revision='2'"), replace=True, log=quiet)
    assert counting["images"] == 241 and first


def test_photo_edited_after_prepare_is_refused(ws, counting):
    prepare(ws.config(), log=quiet)
    Image.new("RGB", (90, 90)).save(ws.root / "photos/red-000.png")
    with pytest.raises(Exception, match="changed after `prepare`"):
        label(ws.config(), log=quiet)


def test_interrupted_labelling_continues_from_finished_shards(ws, monkeypatch):
    cfg, calls = ws.config(), {"n": 0}
    prepare(cfg, log=quiet)

    class Flaky(T.FakeTeacher):
        def images(self, batch):
            calls["n"] += len(batch)
            if calls["n"] == 48:  # partway through the second shard of 32
                raise KeyboardInterrupt
            return super().images(batch)

    monkeypatch.setattr(label_module, "load_teacher", lambda s, d: Flaky(s, d))
    with pytest.raises(KeyboardInterrupt):
        label(cfg, log=quiet)
    assert not (cfg.run_dir / "label/stage.json").exists()
    summary = label(cfg, log=quiet)
    assert sum(t["reused"] for t in summary["timing"].values()) == 32


def test_damaged_shard_is_recomputed(ws):
    cfg = ws.config()
    prepare(cfg, log=quiet)
    label(cfg, log=quiet)
    shard = max(cfg.cache.glob("teacher/*/*.npz"), key=lambda p: p.stat().st_size)
    shard.write_bytes(shard.read_bytes()[:200])
    summary = label(cfg, replace=True, log=quiet)
    assert sum(t["encoded_now"] for t in summary["timing"].values()) > 0


def test_test_split_is_kept_apart(ws):
    cfg = ws.config()
    prepare(cfg, log=quiet)
    label(cfg, log=quiet)
    ids = {r["id"]: r["split"] for r in load_manifest(cfg)}
    for s in ("train", "dev", "test"):
        got = [json.loads(x)["id"] for x in (cfg.run_dir / f"label/targets-{s}.jsonl").read_text().splitlines()]
        assert got and {ids[i] for i in got} == {s}
