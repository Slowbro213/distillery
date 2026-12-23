import csv
import json
import threading
import urllib.error
import urllib.request

import pytest

from conftest import quiet
from distillery.evaluate import evaluate
from distillery.review import server


@pytest.fixture
def site(finished):
    s = server(finished.cfg, ["dev", "test"], port=0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    finished.cfg.data.annotations.unlink(missing_ok=True)


def post(url, body, kind="application/json"):
    return urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": kind}))


def test_review_saves_labels_that_evaluation_then_uses(finished, site):
    assert b"Review labels" in urllib.request.urlopen(site).read()
    items = json.loads(urllib.request.urlopen(site + "/items").read())
    assert {i["label"] for i in items} == {None}
    assert urllib.request.urlopen(site + "/photo/0").headers["Content-Type"] == "image/jpeg"
    for x in items:
        post(site + "/save", {"id": x["id"], "label": x["teacher"]})
    post(site + "/save", {"id": items[0]["id"], "label": "ambiguous"})  # changed their mind
    with finished.cfg.data.annotations.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(items) and sum(r["label"] == "ambiguous" for r in rows) == 1
    report = evaluate(finished.cfg, replace=True, log=quiet)
    assert report["readiness"]["judged_by"] == "review"
    counts = [report["models"]["distilled"][s]["review"]["photos"] for s in ("dev", "test")]
    assert sum(counts) == len(items) - 1


def test_review_refuses_bad_or_cross_site_input(site):
    for body, kind in (
        ({"id": "nope", "label": "red"}, "application/json"),
        ({"id": "x"}, "application/json"),
        ({"id": "x", "label": "red"}, "text/plain"),
    ):
        with pytest.raises(urllib.error.HTTPError):
            post(site + "/save", body, kind)
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(site + "/photo/99999")
