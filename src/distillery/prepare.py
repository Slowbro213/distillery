"""Stage 1. Read every photo once, find copies, keep families together and split them."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import UNKNOWN, Config
from .errors import DistilleryError
from .images import EXTENSIONS, UnreadableImage, decode, sha256
from .store import Stage, digest, file_digest, write_json, write_text

SPLITS = ("train", "dev", "test")
AMBIGUOUS = "ambiguous"  # reviewers may set a photo aside; it is left out of every score
COLUMNS = {
    "path",
    "id",
    "split",
    "group",
    "source",
    "origin",
    "license",
    "author",
    "title",
    "reference_label",
    "reference_source",
}


def _csv(path: Path, required: set[str], allowed: set[str] | None = None) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        have = set(reader.fieldnames or [])
        if missing := required - have:
            raise DistilleryError(f"{path}: missing column {', '.join(sorted(missing))}")
        if allowed is not None and (extra := have - allowed):
            raise DistilleryError(f"{path}: unknown column {', '.join(sorted(extra))}")
        return [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]


def listing(cfg: Config) -> list[dict]:
    """Every photo the configuration mentions, before reading any of them."""
    rows, allowed = [], {*cfg.class_ids, UNKNOWN, ""}
    for root in cfg.data.images:
        found = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        rows += [
            {
                "id": f"{root.name}/{p.relative_to(root).as_posix()}",
                "root": str(root),
                "path": p.relative_to(root).as_posix(),
                "source": root.name,
            }
            for p in found
        ]
    for manifest in cfg.data.manifests:
        for n, row in enumerate(_csv(manifest, {"path"}, COLUMNS), 2):
            if row.get("split", "") not in ("", *SPLITS):
                raise DistilleryError(f"{manifest}:{n}: split must be one of {', '.join(SPLITS)}")
            if row.get("reference_label", "") not in allowed:
                raise DistilleryError(
                    f"{manifest}:{n}: reference_label {row['reference_label']!r} is not a class ID or 'unknown'"
                )
            if row.get("reference_label") and not row.get("reference_source"):
                raise DistilleryError(f"{manifest}:{n}: say who made the label in reference_source")
            row = {k: v for k, v in row.items() if v}
            rows.append({"id": row["path"], "source": manifest.stem, **row, "root": str(manifest.parent)})
    if not rows:
        raise DistilleryError("no photos found. Check data.images and data.manifests.")
    repeated = [i for i, n in Counter(r["id"] for r in rows).items() if n > 1]
    if repeated:
        raise DistilleryError(f"sample ID used twice: {repeated[0]} ({len(repeated)} in total)")
    return sorted(rows, key=lambda r: r["id"])


def read_groups(path: Path | None, ids: set[str]) -> dict[str, str]:
    """An optional `id,group` CSV from any near-duplicate tool."""
    if path is None:
        return {}
    out: dict[str, str] = {}
    for n, row in enumerate(_csv(path, {"id", "group"}, {"id", "group"}), 2):
        if row["id"] not in ids:
            raise DistilleryError(f"{path}:{n}: no photo has the ID {row['id']!r}")
        if not row["group"]:
            raise DistilleryError(f"{path}:{n}: empty group")
        if out.setdefault(row["id"], row["group"]) != row["group"]:
            raise DistilleryError(f"{path}:{n}: {row['id']!r} is listed in two groups")
    return out


class Families:
    """Union-find. Anything sharing a copy, a group or a duplicate family ends up together."""

    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def hashed_split(key: str, seed: int, dev: float, test: float) -> str:
    x = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8]) / 2**64
    return "test" if x < test else "dev" if x < test + dev else "train"


def assign(rows: list[dict], cfg: Config, duplicates: dict[str, str]) -> None:
    """Fill in `family`, `split` and `excluded` on readable rows."""
    families = Families()
    for r in rows:
        me = ("id", r["id"])
        families.find(me)
        families.join(me, ("bytes", r["digest"]))
        families.join(me, ("pixels", r["pixels"]))
        if r.get("group"):
            families.join(me, ("group", r["group"]))
        if r["id"] in duplicates:
            families.join(me, ("dup", duplicates[r["id"]]))
    members = defaultdict(list)
    for r in rows:
        members[families.find(("id", r["id"]))].append(r)
    for group in members.values():
        key = min(r["id"] for r in group)
        listed = {r["split"] for r in group if r.get("split")}
        if cfg.split.policy == "manifest":
            if any(not r.get("split") for r in group):
                raise DistilleryError(f"split.policy is manifest, but {key!r} or a relative has no split")
            if len(listed) > 1 and cfg.split.on_conflict == "error":
                raise DistilleryError(
                    f"related photos are listed in {' and '.join(sorted(listed))}, starting with {key!r}.\n"
                    "Fix the manifest, or set split.on_conflict: exclude to keep only the evaluation copies."
                )
            # Evaluation photos win, so nothing related to them is ever trained on.
            split = next(s for s in ("test", "dev", "train") if s in listed)
        else:
            split = hashed_split(key, cfg.seed, cfg.split.dev, cfg.split.test)
        for r in group:
            r["family"] = "f-" + hashlib.sha256(key.encode()).hexdigest()[:16]
            if cfg.split.policy == "manifest" and r["split"] != split:
                r["excluded"] = f"related_to_{split}"
            r["split"] = split
    # Exact copies, plus copies named by the optional mapping, keep one representative.
    first: dict = {}
    for r in rows:
        if "excluded" in r:
            continue
        keys = [("bytes", r["digest"]), ("pixels", r["pixels"])]
        if r["id"] in duplicates:
            keys.append(("dup", duplicates[r["id"]]))
        twin = next((first[k] for k in keys if k in first), None)
        for k in keys:
            first.setdefault(k, twin or r["id"])
        if twin:
            r["duplicate_of"] = twin
            if cfg.data.keep_duplicates == "representative" or r["split"] != "train":
                r["excluded"] = "duplicate"


def check_disjoint(rows: list[dict]) -> None:
    """The guarantee everything else rests on. Checked again whenever a manifest is loaded."""
    where: dict[tuple, str] = {}
    for r in rows:
        for key in (("family", r["family"]), ("bytes", r["digest"]), ("pixels", r["pixels"])):
            if where.setdefault(key, r["split"]) != r["split"]:
                raise DistilleryError(f"leak: photos related to {r['id']!r} are in both {where[key]} and {r['split']}")


def read(row: dict, cfg: Config) -> dict:
    try:
        data = (Path(row["root"]) / row["path"]).read_bytes()
        img = decode(data, cfg.data.max_pixels)
    except UnreadableImage as e:
        return {**row, "excluded": e.reason, "detail": str(e)}
    except OSError as e:
        return {**row, "excluded": "missing", "detail": type(e).__name__}
    out = {
        **row,
        "digest": sha256(data),
        "pixels": sha256(repr(img.size).encode() + img.tobytes()),
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
    }
    if min(img.size) < cfg.data.min_side:
        out["excluded"] = "too_small"
    return out


def fingerprint(cfg: Config, rows: list[dict]) -> dict:
    stats = [
        (r["id"], (s := os.stat(p)).st_size, s.st_mtime_ns)
        if (p := Path(r["root"]) / r["path"]).exists()
        else (r["id"], None)
        for r in rows
    ]
    return {
        "data": cfg.data.model_dump(mode="json", exclude={"annotations"}),
        "split": cfg.split.model_dump(mode="json"),
        "seed": cfg.seed,
        "classes": cfg.class_ids,
        "listing": digest([{k: v for k, v in r.items() if k != "root"} for r in rows]),
        "files": digest(stats),
        "duplicate_groups": file_digest(cfg.data.duplicate_groups) if cfg.data.duplicate_groups else None,
    }


def prepare(cfg: Config, replace: bool = False, log=print) -> dict:
    rows = listing(cfg)
    duplicates = read_groups(cfg.data.duplicate_groups, {r["id"] for r in rows})
    stage = Stage(cfg.run_dir, "prepare", fingerprint(cfg, rows))
    if replace:
        stage.set_aside()
    elif stage.finished():
        log(f"prepare: already done ({stage.dir})")
        return json.loads((stage.dir / "summary.json").read_text())
    out = stage.begin()
    log(f"prepare: reading {len(rows)} photos")
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
        rows = list(pool.map(lambda r: read(r, cfg), rows))
    unreadable = [r for r in rows if "excluded" in r]
    good = [r for r in rows if "excluded" not in r]
    assign(good, cfg, duplicates)
    kept = [r for r in good if "excluded" not in r]
    check_disjoint(kept)
    for need in SPLITS:
        if not any(r["split"] == need for r in kept):
            raise DistilleryError(f"no photos ended up in {need}. Add photos or change `split`.")
    excluded = unreadable + [r for r in good if "excluded" in r]
    private = {"root"}
    write_json(
        out / "roots.json", {"note": "Local paths. Not for sharing.", "roots": {r["id"]: r["root"] for r in rows}}
    )
    write_text(
        out / "manifest.jsonl",
        "".join(json.dumps({k: v for k, v in r.items() if k not in private}, ensure_ascii=False) + "\n" for r in kept),
    )
    write_text(
        out / "excluded.jsonl",
        "".join(
            json.dumps({k: v for k, v in r.items() if k not in private}, ensure_ascii=False) + "\n"
            for r in sorted(excluded, key=lambda r: r["id"])
        ),
    )
    summary = {
        "listed": len(rows),
        "kept": len(kept),
        "excluded": dict(Counter(r["excluded"] for r in excluded)),
        "splits": {
            s: {
                "photos": sum(r["split"] == s for r in kept),
                "families": len({r["family"] for r in kept if r["split"] == s}),
                "reference_labels": dict(
                    Counter(r["reference_label"] for r in kept if r["split"] == s and r.get("reference_label"))
                ),
            }
            for s in SPLITS
        },
        "sources": {
            s: dict(Counter(r["split"] for r in kept if r["source"] == s)) for s in sorted({r["source"] for r in kept})
        },
        "licenses": dict(Counter(r.get("license", "not recorded") for r in kept)),
        "duplicates": {
            "exact_or_pixel_identical_or_mapped": sum("duplicate_of" in r for r in good),
            "mapping_supplied": bool(duplicates),
            "limitation": None
            if duplicates
            else "Only byte-identical and pixel-identical copies were found. Resized, cropped or "
            "recompressed copies are kept together only when they share a `group`.",
        },
        "dataset_fingerprint": digest([(r["id"], r["digest"], r["split"]) for r in kept]),
    }
    write_json(out / "summary.json", summary)
    stage.finish(summary)
    log(
        f"prepare: kept {len(kept)} of {len(rows)}: "
        + ", ".join(f"{s} {summary['splits'][s]['photos']}" for s in SPLITS)
    )
    return summary


def load_manifest(cfg: Config) -> list[dict]:
    """Kept photos with a usable `file` path. Re-checks that no family crosses splits."""
    folder = cfg.run_dir / "prepare"
    roots = json.loads((folder / "roots.json").read_text())["roots"]
    rows = [json.loads(ln) for ln in (folder / "manifest.jsonl").read_text("utf-8").splitlines()]
    check_disjoint(rows)
    for r in rows:
        r["file"] = str(Path(roots[r["id"]]) / r["path"])
    return rows


def read_annotations(cfg: Config, ids: set[str]) -> dict[str, dict]:
    """Labels people gave with `distillery review`. The last word on a photo wins."""
    path = cfg.data.annotations
    if path is None or not path.exists():
        return {}
    allowed, out = {*cfg.class_ids, UNKNOWN, AMBIGUOUS}, {}
    for n, row in enumerate(_csv(path, {"id", "label"}), 2):
        if row["label"] not in allowed:
            raise DistilleryError(f"{path}:{n}: {row['label']!r} is not one of {', '.join(sorted(allowed))}")
        if row["id"] in ids:
            out[row["id"]] = row
    return out
