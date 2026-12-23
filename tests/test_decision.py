import numpy as np
import pytest

from distillery.config import BACKGROUND
from distillery.decision import InvalidOutput, decide
from distillery.metrics import evaluate, pick_threshold, rate, sweep

OUT = ["mug", "cat", "book"]


def logits_for(*p):
    return np.log(np.array(p))


def test_threshold_boundary_accepts_exactly_at_the_threshold():
    raw = logits_for(0.5, 0.3, 0.2)
    s = decide(raw, OUT, "probability", 0.1)["score"]
    assert decide(raw, OUT, "probability", s)["decision"] == "mug"
    r = decide(raw, OUT, "probability", np.nextafter(s, 1))
    assert (r["decision"], r["reason"], r["top"]) == ("unknown", "below_threshold", "mug")


def test_margin_rule():
    raw = logits_for(0.5, 0.3, 0.2)
    assert decide(raw, OUT, "margin", 0.19)["decision"] == "mug"
    assert decide(raw, OUT, "margin", 0.21)["decision"] == "unknown"


def test_ties_abstain_even_without_a_threshold():
    r = decide([2.0, 2.0, 1.0], OUT, "probability", 0.0)
    assert (r["decision"], r["reason"]) == ("unknown", "tie")


def test_background_output_vetoes_but_is_never_the_answer():
    r = decide([1.0, 0.0, 0.0, 3.0], [*OUT, BACKGROUND], "probability", 0.0)
    assert (r["decision"], r["reason"], r["top"]) == ("unknown", "background", "mug")


@pytest.mark.parametrize("bad", [[np.nan, 0, 0], [np.inf, 0, 0], [1.0, 2.0]])
def test_invalid_outputs_are_errors_not_unknown(bad):
    with pytest.raises(InvalidOutput):
        decide(bad, OUT, "probability", 0.5)


def test_metrics_by_hand():
    ref = ["mug", "mug", "cat", "unknown", "unknown"]
    top = ["mug", "cat", "cat", "mug", "book"]
    m = evaluate(ref, top, [True, True, False, True, False], OUT)
    assert m["known_top1_ignoring_abstentions"]["hits"] == 2
    assert (m["known_correct_and_accepted"]["hits"], m["known_correct_and_accepted"]["of"]) == (1, 3)
    assert (m["unknown_awarded"]["hits"], m["unknown_awarded"]["of"]) == (1, 2)
    assert m["known_rejected"]["hits"] == 1
    assert m["per_class"]["mug"]["precision"]["value"] == 0.5
    assert m["confusion"]["counts"] == [[1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 1]]
    assert m["per_class"]["book"]["f1"] is None  # no reference photos, so no made-up score


def test_small_samples_get_wide_intervals():
    assert rate(3, 3)["low"] < 0.5 and rate(300, 300)["low"] > 0.98
    assert rate(0, 0)["value"] is None


def test_threshold_choice_uses_the_limit_and_admits_failure():
    ref = ["mug"] * 4 + ["unknown"] * 4
    rows = sweep(ref, ["mug"] * 8, [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1], [False] * 8)
    got = pick_threshold(rows, 0.0)
    assert got["met"] and got["threshold"] == 0.61 and got["at"]["known_correct"]["hits"] == 3
    hopeless = sweep(ref, ["mug"] * 8, [0.1] * 4 + [1.0] * 4, [False] * 8)
    assert not pick_threshold(hopeless, 0.1)["met"]
    assert "could not be tuned" in pick_threshold(sweep(["mug"], ["mug"], [1], [False]), 0.1)["why"]
