"""Collect a permitted photo set from Open Images V7 and write a Distillery manifest.

    python scripts/fetch_openimages.py index    --spec SPEC --out DIR   # labels, authors, licences
    python scripts/fetch_openimages.py download --spec SPEC --out DIR   # photos + manifest.csv

Both steps resume. The label files are large (about 5 GB is read), so they are
streamed in parallel ranges and only the rows that matter are kept.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

BASE = "https://storage.googleapis.com/openimages/"
PHOTO_HOST, PHOTO_PATH = "open-images-dataset.s3.amazonaws.com", "/{split}/{id}.jpg"
# That mirror lacks many training photos. The dataset also lists a 640px copy at the source.
FALLBACK_HOST = "live.staticflickr.com"
FALLBACK = re.compile(r"https?://[^/]+/(?:\d+/)?(\d+/\d+_\w+\.jpg)")
AGENT = {"User-Agent": "distillery-dataset-recipe"}
FILES = {
    "train": (
        "v7/oidv7-train-annotations-human-imagelabels.csv",
        "2018_04/train/train-images-with-labels-with-rotation.csv",
    ),
    "dev": ("v7/oidv7-val-annotations-human-imagelabels.csv", "2018_04/validation/validation-images-with-rotation.csv"),
    "test": ("v7/oidv7-test-annotations-human-imagelabels.csv", "2018_04/test/test-images-with-rotation.csv"),
}
REMOTE_SPLIT = {"train": "train", "dev": "validation", "test": "test"}
REFERENCE = "openimages-v7-human-verified-image-level"


def request(url, headers=None, method="GET", timeout=60):
    req = urllib.request.Request(url, headers={**AGENT, **(headers or {})}, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


class PhotoHost(threading.local):
    """One connection per thread, kept open. Looking the host up for every photo is the slow part."""

    connection = None

    def __init__(self, name):
        self.name = name

    def get(self, path):
        for fresh in (False, True):
            if self.connection is None or fresh:
                self.connection = http.client.HTTPSConnection(self.name, timeout=40)
            try:
                self.connection.request("GET", path, headers=AGENT)
                r = self.connection.getresponse()
                data = r.read()
            except (OSError, http.client.HTTPException):
                self.connection.close()
                self.connection = None
                if fresh:
                    raise
                continue
            if r.status != 200:
                raise urllib.error.HTTPError(path, r.status, r.reason, r.headers, None)
            return data


def stream_lines(path, keep, workers=16, chunk=32 << 20):
    """Read a remote CSV in parallel ranges and return the lines `keep` accepts."""
    url = BASE + path
    size = int(request(url, method="HEAD").headers["Content-Length"])
    spans = [(a, min(a + chunk, size) - 1) for a in range(0, size, chunk)]

    def part(span):
        for attempt in range(5):
            try:
                with request(url, {"Range": f"bytes={span[0]}-{span[1]}"}, timeout=120) as r:
                    data = r.read()
                if len(data) != span[1] - span[0] + 1:
                    raise OSError("short read")
                break
            except (OSError, urllib.error.URLError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        first, last = data.find(b"\n"), data.rfind(b"\n")
        # The pieces around each boundary are joined with their neighbours below.
        middle = data[first + 1 : last + 1]
        return data[: first + 1], [ln for ln in middle.splitlines() if keep(ln)], data[last + 1 :]

    kept, tail = [], b""
    with ThreadPoolExecutor(workers) as pool:
        for i, (head, middle, rest) in enumerate(pool.map(part, spans)):
            seam = tail + head
            kept += [ln for ln in seam.splitlines() if keep(ln)]
            kept += middle
            tail = rest
            if i % 10 == 9:
                print(f"  {path}: {i + 1}/{len(spans)} parts, {len(kept)} rows kept", flush=True)
    if tail and keep(tail):
        kept.append(tail)
    return kept


def wanted_labels(spec):
    out = {}
    for name, c in spec["classes"].items():
        out.update({m: ("class", name) for m in c["labels"]})
        out.update({m: ("related", name) for m in c["related"]})
    for kind, mids in spec["unknown"].items():
        out.update({m: (kind, m) for m in mids})
    return out


def rank(seed, key):
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def choose(labels, spec, split):
    """Pick photos for one split, deterministically. Returns {image_id: row}."""
    wanted, limits, seed = wanted_labels(spec), spec["limits"][split], spec["seed"]
    positive, negative = defaultdict(set), defaultdict(set)
    for image, mid, confidence in labels:
        (positive if confidence > 0 else negative)[image].add(mid)
    buckets = defaultdict(list)
    for image, mids in positive.items():
        found = {wanted[m] for m in mids if m in wanted}
        classes = {n for k, n in found if k == "class"}
        related = {n for k, n in found if k == "related"}
        if classes:
            reference = next(iter(classes)) if len(classes) == 1 and related <= classes else ""
            # The rarest class decides the bucket, so scarce subjects are not crowded out.
            for name in classes:
                buckets["class", name].append((image, reference))
        elif related:
            for name in related:
                buckets["related", name].append((image, ""))
        else:
            for kind, mid in found:
                buckets[kind, mid].append((image, "unknown"))
    chosen = {}
    kinds = {"class": [("class", n) for n in spec["classes"]], "related": [("related", n) for n in spec["classes"]]}
    for kind, mids in spec["unknown"].items():
        kinds[kind] = [(kind, m) for m in mids]
    for kind, keys in kinds.items():
        for key in sorted(keys, key=lambda k: len(buckets[k])):
            # Limits are per class for class/related, and shared out for the unknowns.
            limit = limits[kind] if kind in ("class", "related") else -(-limits[kind] // len(keys))
            taken = 0
            for image, reference in sorted(buckets[key], key=lambda x: rank(seed, x[0])):
                if taken >= limit:
                    break
                if image not in chosen:
                    chosen[image] = {"bucket": f"{key[0]}:{key[1]}", "reference": reference}
                    taken += 1
    return chosen


def index(spec, out):
    out.mkdir(parents=True, exist_ok=True)
    mids = {m.encode() for m in wanted_labels(spec)}
    key = hashlib.sha256(json.dumps(sorted(m.decode() for m in mids)).encode()).hexdigest()[:12]

    def one(split):
        label_path, info_path = FILES[split]
        cached = out / f"labels-{split}-{key}.csv"
        if not cached.exists():
            rows = stream_lines(label_path, lambda ln: ln.split(b",")[2:3] and ln.split(b",")[2] in mids)
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(b"\n".join(rows) + b"\n")
            tmp.replace(cached)
        labels = []
        for ln in cached.read_text().splitlines():
            image, _, mid, confidence = ln.split(",")
            labels.append((image, mid, float(confidence)))
        info = out / f"info-{split}-{key}.csv"
        if not info.exists():
            ids = {image.encode() for image, _, c in labels if c > 0}
            rows = stream_lines(info_path, lambda ln: ln[:16] in ids)
            tmp = info.with_suffix(".tmp")
            tmp.write_bytes(b"\n".join(rows) + b"\n")
            tmp.replace(info)
        authors = {}
        for r in csv.reader(io.StringIO(info.read_text("utf-8"))):
            if len(r) >= 8:
                authors[r[0]] = {
                    "page": r[3],
                    "license": r[4],
                    "author_url": r[5],
                    "author": r[6],
                    "title": r[7],
                    "small": r[10] if len(r) > 10 else "",
                }
        # Only photos with an author and licence on record are eligible.
        chosen = choose([x for x in labels if x[0] in authors], spec, split)
        return split, {i: {**row, **authors[i]} for i, row in chosen.items()}

    with ThreadPoolExecutor(3) as pool:
        result = dict(pool.map(one, FILES))
    (out / "selection.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    for split, rows in result.items():
        kinds = Counter(
            r["bucket"] if r["bucket"].split(":")[0] in ("class", "related") else r["bucket"].split(":")[0]
            for r in rows.values()
        )
        print(split, len(rows), dict(sorted(kinds.items())))


def download(spec, out, workers):
    selection = json.loads((out / "selection.json").read_text())
    jobs = [(s, i) for s in ("test", "dev", "train") for i in sorted(selection[s], key=lambda i: rank(spec["seed"], i))]
    budget, used, lock = spec["max_download_gb"] * 1e9, 0, threading.Lock()
    failed, stop = {}, threading.Event()
    host, fallback, polite = PhotoHost(PHOTO_HOST), PhotoHost(FALLBACK_HOST), threading.Semaphore(12)

    def fetch(job):
        nonlocal used
        split, image = job
        target = out / "photos" / split / f"{image}.jpg"
        if target.exists():
            with lock:
                used += target.stat().st_size
            return
        if stop.is_set():
            failed[image] = "download budget reached"
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        small = None
        for attempt in range(5):
            try:
                if small is None:
                    data = host.get(PHOTO_PATH.format(split=REMOTE_SPLIT[split], id=image))
                else:
                    with polite:
                        data = fallback.get("/" + small)
                break
            except (OSError, http.client.HTTPException) as e:
                code = getattr(e, "code", 0)
                listed = FALLBACK.match(selection[split][image].get("small", ""))
                if code == 404 and small is None and listed:
                    small = listed[1]
                    continue
                # A redirect here means the author has since removed the photo. Respect that.
                if attempt == 4 or code in (301, 302, 403, 404, 410):
                    failed[image] = "no longer available" if code else str(e)
                    return
                time.sleep(2**attempt)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        with lock:
            used += len(data)
            if used > budget:
                stop.set()

    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for n, f in enumerate(as_completed([pool.submit(fetch, j) for j in jobs]), 1):
            f.result()
            if n % 2000 == 0:
                print(f"  {n}/{len(jobs)} photos, {used / 1e9:.2f} GB, {time.time() - started:.0f}s", flush=True)

    fields = [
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
    ]
    rows = 0
    with (out / "manifest.tmp").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        for split, image in sorted(jobs):
            r = selection[split][image]
            path = Path("photos") / split / f"{image}.jpg"
            if not (out / path).exists():
                continue
            rows += 1
            w.writerow(
                {
                    "path": path,
                    "id": f"oi-{image}",
                    "split": split,
                    # One photographer often shoots the same object repeatedly, so an author is one group.
                    "group": "author-" + hashlib.sha256(r["author_url"].encode()).hexdigest()[:16],
                    "source": f"openimages-v7/{r['bucket']}",
                    "origin": r["page"],
                    "license": r["license"],
                    "author": r["author"],
                    "title": r["title"],
                    "reference_label": "" if split == "train" else r["reference"],
                    "reference_source": REFERENCE if split != "train" and r["reference"] else "",
                }
            )
    (out / "manifest.tmp").replace(out / "manifest.csv")
    (out / "failed.json").write_text(json.dumps(failed, indent=1, sort_keys=True))
    print(f"{rows} photos, {used / 1e9:.2f} GB, {len(failed)} not downloaded -> {out / 'manifest.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["index", "download"])
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    spec = yaml.safe_load(a.spec.read_text())
    index(spec, a.out) if a.step == "index" else download(spec, a.out, a.workers)


if __name__ == "__main__":
    sys.exit(main())
