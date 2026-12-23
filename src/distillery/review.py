"""A local page for checking labels. Shows what the teacher said and records what a person says."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import UNKNOWN, Config
from .errors import DistilleryError
from .images import center_square, open_image
from .prepare import AMBIGUOUS, load_manifest, read_annotations
from .store import digest

FIELDS = ["id", "label", "teacher", "blind", "reviewed_at"]
PAGE = Path(__file__).with_name("review.html")


def queue(cfg: Config, splits: list[str], limit: int | None) -> list[dict]:
    """A fixed order that takes turns between the teacher's answers, so stopping early leaves every class covered.
    It is a balanced sample, not a picture of how often each answer occurs."""
    said = {}
    for s in splits:
        path = cfg.run_dir / "label" / f"targets-{s}.jsonl"
        if not path.exists():
            raise DistilleryError("run `distillery label` first, so there is something to review")
        for line in path.read_text().splitlines():
            t = json.loads(line)
            said[t["id"]] = UNKNOWN if t["status"] == "background" else t["top"]
    rows = [{**r, "teacher": said[r["id"]]} for r in load_manifest(cfg) if r["split"] in splits]
    groups: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: digest([cfg.seed, "review", r["id"]])):
        groups.setdefault(f"{r['split']}/{r['teacher']}", []).append(r)
    mixed = []
    while any(groups.values()):
        mixed += [g.pop(0) for _, g in sorted(groups.items()) if g]
    return mixed[:limit]


def save(path: Path, entry: dict) -> None:
    rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            rows = {r["id"]: r for r in csv.DictReader(fh)}
    rows[entry["id"]] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[i] for i in sorted(rows))
    os.replace(tmp, path)


def server(cfg: Config, splits: list[str], limit: int | None = None, blind: bool = False, port: int = 8765):
    if cfg.data.annotations is None:
        raise DistilleryError("set data.annotations to the CSV that should receive the labels")
    items, by_id = queue(cfg, splits, limit), {}
    done = read_annotations(cfg, {r["id"] for r in items})
    by_id = {r["id"]: r for r in items}
    choices = [{"id": c.id, "name": c.name, "help": c.include} for c in cfg.classes]
    choices += [
        {"id": UNKNOWN, "name": "None of these", "help": ""},
        {"id": AMBIGUOUS, "name": "Unclear, leave it out", "help": "Two objects compete, or it cannot be seen"},
    ]
    allowed = {c["id"] for c in choices}
    page = (
        PAGE.read_text("utf-8")
        .replace("__CLASSES__", json.dumps(choices).replace("<", "\\u003c"))
        .replace("__BLIND__", json.dumps(blind))
    )

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(page.encode(), "text/html; charset=utf-8")
            elif self.path == "/items":
                self.reply(
                    json.dumps(
                        [
                            {"id": r["id"], "teacher": r["teacher"], "label": done.get(r["id"], {}).get("label")}
                            for r in items
                        ]
                    ).encode(),
                    "application/json",
                )
            elif self.path.startswith("/photo/") and self.path[7:].isdigit() and int(self.path[7:]) < len(items):
                # Exactly the square the models see.
                img = center_square(open_image(items[int(self.path[7:])]["file"], cfg.data.max_pixels))
                img.thumbnail((900, 900))
                b = io.BytesIO()
                img.save(b, "JPEG", quality=88)
                self.reply(b.getvalue(), "image/jpeg")
            else:
                self.reply(b"not found", "text/plain", 404)

        def do_POST(self):
            # JSON only, so another website cannot post a form to this local server.
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json" or size > 10_000:
                return self.reply(b"refused", "text/plain", 400)
            try:
                got = json.loads(self.rfile.read(size))
                row = by_id[got["id"]]
                if got["label"] not in allowed:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.reply(html.escape("unknown photo or label").encode(), "text/plain", 400)
            entry = {
                "id": row["id"],
                "label": got["label"],
                "teacher": row["teacher"],
                "blind": str(blind).lower(),
                "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            save(cfg.data.annotations, entry)
            done[row["id"]] = entry
            self.reply(b"saved", "text/plain")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
