import csv
import json
import shutil

import pytest

from conftest import quiet
from distillery.errors import DistilleryError
from distillery.prepare import Families, check_disjoint, hashed_split, load_manifest, prepare


def edit(ws, change):
    path = ws.root / "photos" / "manifest.csv"
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows = change(rows) or rows
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


def test_families_join_through_a_chain():
    f = Families()
    f.join("a", "b")
    f.join("c", "d")
    f.join("b", "c")
    assert len({f.find(x) for x in "abcd"}) == 1 and f.find("e") == "e"


def test_split_is_stable_and_proportional():
    got = [hashed_split(str(i), 3, 0.2, 0.1) for i in range(5000)]
    assert got == [hashed_split(str(i), 3, 0.2, 0.1) for i in range(5000)]
    assert abs(got.count("dev") / 5000 - 0.2) < 0.02 and abs(got.count("test") / 5000 - 0.1) < 0.02


def test_folder_input_groups_copies_and_reports_bad_files(ws):
    photos = ws.root / "photos"
    (photos / "manifest.csv").unlink()
    shutil.copy(photos / "red-000.png", photos / "zz-copy.png")
    (photos / "broken.jpg").write_bytes(b"nope")
    ws.raw["data"] = {"images": ["photos"]}
    ws.raw["split"] = {"policy": "hash", "dev": 0.2, "test": 0.2}
    cfg = ws.config()
    s = prepare(cfg, log=quiet)
    assert s["excluded"] == {"duplicate": 1, "unreadable": 1} and s["kept"] == 120
    excluded = [json.loads(x) for x in (cfg.run_dir / "prepare/excluded.jsonl").read_text().splitlines()]
    assert {r["id"]: r.get("duplicate_of") for r in excluded}["photos/zz-copy.png"] == "photos/red-000.png"
    assert "root" not in excluded[0]


def test_no_family_crosses_splits(ws):
    cfg = ws.config()
    prepare(cfg, log=quiet)
    seen = {}
    for r in load_manifest(cfg):
        assert seen.setdefault(r["family"], r["split"]) == r["split"]


def test_group_listed_in_two_splits_is_a_leak(ws):
    def change(rows):
        rows[0]["group"] = rows[-1]["group"] = "same-mug"

    edit(ws, change)
    with pytest.raises(DistilleryError, match="listed in test and train"):
        prepare(ws.config(), log=quiet)
    s = prepare(ws.config("split.on_conflict=exclude"), log=quiet)
    assert s["excluded"] == {"related_to_test": 1}


def test_duplicate_mapping_joins_families_and_validates_ids(ws):
    ws.raw["data"]["duplicate_groups"] = "dups.csv"
    dups = ws.root / "dups.csv"
    dups.write_text("id,group\nred-000.png,x\nred-005.png,x\n")
    cfg = ws.config()
    s = prepare(cfg, log=quiet)
    assert s["excluded"] == {"duplicate": 1} and s["duplicates"]["mapping_supplied"]
    dups.write_text("id,group\nghost.png,x\n")
    with pytest.raises(DistilleryError, match=r"no photo has the ID 'ghost.png'"):
        prepare(ws.config(), log=quiet)


def test_tampered_manifest_is_caught_on_load(ws):
    cfg = ws.config()
    prepare(cfg, log=quiet)
    path = cfg.run_dir / "prepare/manifest.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    twin = next(r for r in rows if r["split"] == "train")
    rows.append({**twin, "id": "sneaky", "split": "test"})
    with pytest.raises(DistilleryError, match="leak"):
        check_disjoint(rows)


def test_finished_result_is_reused_then_protected(ws):
    cfg = ws.config()
    prepare(cfg, log=quiet)
    receipt = cfg.run_dir / "prepare/stage.json"
    before = receipt.read_text()
    prepare(cfg, log=quiet)
    assert receipt.read_text() == before
    with pytest.raises(DistilleryError, match="different seed"):
        prepare(ws.config("seed=9"), log=quiet)
    prepare(ws.config("seed=9"), replace=True, log=quiet)
    assert (cfg.run_dir / "prepare.old-1/stage.json").read_text() == before


def test_reference_labels_need_a_known_class_and_a_source(ws):
    edit(ws, lambda rows: rows[-1].update(reference_label="chartreuse"))
    with pytest.raises(DistilleryError, match="chartreuse"):
        prepare(ws.config(), log=quiet)
    edit(ws, lambda rows: rows[-1].update(reference_label="red", reference_source=""))
    with pytest.raises(DistilleryError, match="who made the label"):
        prepare(ws.config(), log=quiet)
