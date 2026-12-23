import json

import numpy as np
import pytest

from conftest import quiet
from distillery.config import BACKGROUND, StudentSpec
from distillery.errors import DistilleryError
from distillery.label import label, load_scores
from distillery.prepare import load_manifest, prepare
from distillery.train import augment, dev_set, distill_loss, right_at_limit, train, training_set

torch = pytest.importorskip("torch")


def ready(ws, *sets):
    cfg = ws.config(*sets)
    prepare(cfg, log=quiet)
    label(cfg, log=quiet)
    return cfg


def test_distillation_loss_matches_the_formula_and_direction():
    s, t = torch.tensor([[1.0, 0.0, -1.0]]), torch.tensor([[2.0, 1.0, -3.0]])
    T = 3.0
    pt, ps = np.exp(t.numpy() / T), np.exp(s.numpy() / T)
    pt, ps = pt / pt.sum(), ps / ps.sum()
    by_hand = T**2 * (pt * (np.log(pt) - np.log(ps))).sum()
    got = distill_loss(s, t, torch.tensor([0]), "distill", T, 0.0).item()
    assert got == pytest.approx(by_hand, rel=1e-5)
    assert distill_loss(t, t, torch.tensor([0]), "distill", T, 0.0).item() == pytest.approx(0, abs=1e-6)
    ce = distill_loss(s, t, torch.tensor([0]), "hard", T, 0.0).item()
    mixed = distill_loss(s, t, torch.tensor([0]), "distill", T, 0.25).item()
    assert mixed == pytest.approx(0.75 * by_hand + 0.25 * ce, rel=1e-5)


def test_gradient_size_does_not_collapse_at_high_temperature():
    grads = []
    for T in (4.0, 16.0):
        s = torch.zeros(1, 3, requires_grad=True)
        distill_loss(s, torch.tensor([[1.0, 0.0, -1.0]]), torch.tensor([0]), "distill", T, 0.0).backward()
        grads.append(s.grad.norm().item())
    assert grads[0] == pytest.approx(grads[1], rel=0.1)
    s = torch.zeros(1, 3, requires_grad=True)
    distill_loss(s, torch.tensor([[1.0, 0.0, -1.0]]), torch.tensor([0]), "distill", 2.0, 0.0).backward()
    assert s.grad[0, 0] < 0 < s.grad[0, 2]  # raise the teacher's favourite, lower its least likely


def test_a_tiny_clean_batch_can_be_memorized():
    from distillery.student import build

    torch.manual_seed(0)
    spec = StudentSpec(backend="tiny", model="t", pretrained=False, resolution=32)
    model, x, y = build(spec, 3), torch.randn(9, 3, 32, 32), torch.arange(9) % 3
    opt = torch.optim.AdamW(model.parameters(), 0.02)
    for _ in range(80):
        opt.zero_grad()
        loss = distill_loss(model(x), torch.eye(3)[y] * 10, y, "hard", 1.0, 0.0)
        loss.backward()
        opt.step()
    model.eval()
    assert loss.item() < 0.05 and (model(x).argmax(1) == y).all()


def test_augmentation_keeps_shape_range_and_most_of_the_picture(ws):
    spec = ws.config("train.augment.min_crop=0.7").train.augment
    x = torch.full((16, 3, 40, 40), 200, dtype=torch.uint8)
    x[:, :, 12:28, 12:28] = 0  # the object
    out = augment(x, spec, 32, torch.Generator().manual_seed(0))
    assert out.shape == (16, 3, 32, 32) and out.min() >= 0 and out.max() <= 1
    dark = (out.mean(1) < 0.35).float().mean((1, 2))
    assert (dark > 0.14).all()  # 16% of the frame before; no crop may lose it


def test_training_selection_follows_the_recipe(ws):
    cfg = ready(ws, "targets.min_margin=0.97")
    rows = [r for r in load_manifest(cfg) if r["split"] == "train"]
    raw = load_scores(cfg, "train", rows)
    hard, soft = cfg.recipes["hard"], cfg.recipes["distilled"]
    plain, with_bg = training_set(cfg, hard, rows, raw), training_set(cfg, soft, rows, raw)
    assert plain["z"].shape[1] == 3 and with_bg["z"].shape[1] == 4
    assert (with_bg["hard"] == 3).sum() == len(with_bg["pick"]) - len(plain["pick"]) > 0
    unfiltered = training_set(cfg, hard.model_copy(update={"use_filter": False}), rows, raw)
    assert len(unfiltered["pick"]) >= len(plain["pick"])
    half = training_set(cfg, hard.model_copy(update={"train_fraction": 0.5}), rows, raw)["pick"]
    most = training_set(cfg, hard.model_copy(update={"train_fraction": 0.8}), rows, raw)["pick"]
    assert set(half) < set(most) < set(plain["pick"])


def test_interrupted_training_ends_exactly_where_an_uninterrupted_run_does(ws):
    cfg = ready(ws)
    train(cfg, only=["distilled"], log=quiet)
    folder = cfg.run_dir / "train/distilled"
    straight = torch.load(folder / "best.pt", weights_only=True)["model"]
    history = json.loads((folder / "history.json").read_text())
    folder.rename(folder.with_name("straight"))
    with pytest.raises(KeyboardInterrupt):
        train(cfg, only=["distilled"], log=quiet, stop_after=1)
    assert (folder / "last.pt").exists() and not (folder / "stage.json").exists()
    train(cfg, only=["distilled"], log=quiet)
    again = torch.load(folder / "best.pt", weights_only=True)["model"]
    assert all(torch.equal(straight[k], again[k]) for k in straight)
    resumed = json.loads((folder / "history.json").read_text())
    assert [{**h, "seconds": 0} for h in history] == [{**h, "seconds": 0} for h in resumed]


def test_resume_state_from_another_class_order_is_refused(ws):
    cfg = ready(ws)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, only=["hard"], log=quiet, stop_after=1)
    last = cfg.run_dir / "train/hard/last.pt"
    state = torch.load(last, weights_only=True)
    state["outputs"] = state["outputs"][::-1]
    torch.save(state, last)
    with pytest.raises(DistilleryError, match="class order"):
        train(cfg, only=["hard"], log=quiet)


def test_scores_with_another_class_order_are_refused(ws):
    cfg = ready(ws)
    rows = [r for r in load_manifest(cfg) if r["split"] == "train"]
    ws.raw["classes"].reverse()
    with pytest.raises(DistilleryError, match="other classes or prompts"):
        load_scores(ws.config(), "train", rows)


def test_a_class_nobody_found_stops_training_with_advice(ws):
    ws.raw["classes"].append({"id": "cyan", "name": "Cyan", "include": "x", "prompts": ["a cyan thing"]})
    with pytest.raises(DistilleryError, match="labelled cyan"):
        train(ready(ws), log=quiet)


def test_background_is_documented_as_an_extra_output(finished):
    receipt = json.loads((finished.cfg.run_dir / "train/distilled/stage.json").read_text())
    assert receipt["summary"]["outputs"] == ["red", "green", "blue", BACKGROUND]
    assert receipt["environment"]["packages"]["torch"] and receipt["summary"]["parameters"] > 0


def test_checkpoint_goal_counts_known_objects_kept_within_the_limit():
    raw = np.array([[5.0, 0], [4, 0], [0, 5], [3, 0], [1, 0]])  # two reds, a green, two background photos
    truth = np.array([0, 0, 1, -1, -1])
    assert right_at_limit(raw, truth, ["red", "green"], "probability", 0.0) == 1.0
    assert right_at_limit(raw[:, ::-1], truth, ["red", "green"], "probability", 0.0) == 0.0
    raw[4] = [4.5, 0]  # now a background photo beats one red
    assert right_at_limit(raw, truth, ["red", "green"], "probability", 0.0) == 0.75
    assert right_at_limit(raw[:3], truth[:3], ["red", "green"], "probability", 0.0) is None


def test_dev_photos_always_include_background(ws):
    cfg = ready(ws)
    rows = [r for r in load_manifest(cfg) if r["split"] == "dev"]
    for name, own in (("hard", -1), ("distilled", 3)):
        d = dev_set(cfg, cfg.recipes[name], rows, load_scores(cfg, "dev", rows))
        assert (d["truth"] == -1).sum() > 0 and set(d["hard"][d["truth"] == -1]) == {own}
