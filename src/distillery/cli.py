"""Command line. Each stage can run alone, resume, or be part of `distillery run`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .errors import DistilleryError


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="distillery", description="Teach a small image classifier with a large one.")
    sub = p.add_subparsers(dest="command", required=True)

    def stage(name, text, replace=True):
        s = sub.add_parser(name, help=text, description=text)
        s.add_argument("--config", type=Path, required=True)
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting")
        if replace:
            s.add_argument("--replace", action="store_true", help="set a finished result aside and redo this stage")
        return s

    stage("check", "Validate a configuration without running anything", replace=False)
    stage("prepare", "Read photos, find copies, split by family")
    stage("probe", "Try the prompts on dev photos only", replace=False)
    stage("label", "Score every photo with the teacher and derive targets")
    s = stage("train", "Train the student or students")
    s.add_argument("--only", action="append", metavar="NAME", help="train just this student")
    stage("evaluate", "Choose the threshold on dev, then measure on test")
    for name, text in (("export", "Package the released student"), ("run", "All stages, skipping finished ones")):
        s = stage(name, text, replace=False)
        s.add_argument("--release", help="bundle name (default: the run name)")
        s.add_argument("--releases", type=Path, default=Path("releases"), help="folder that holds bundles")
    s = stage("review", "Check labels in a local page", replace=False)
    s.add_argument("--split", action="append", choices=["dev", "test", "train"], help="default: dev and test")
    s.add_argument("--limit", type=int)
    s.add_argument("--blind", action="store_true", help="hide the teacher's answer, for unanchored labels")
    s.add_argument("--port", type=int, default=8765)
    s = sub.add_parser("validate", help="Check a bundle and replay its fixtures")
    s.add_argument("bundle", type=Path)
    s = sub.add_parser("predict", help="Classify photos with a bundle")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--image", type=Path, required=True, action="append")
    s.add_argument("--precision", choices=["float32", "int8"])
    return p


def command(a: argparse.Namespace) -> None:
    if a.command == "validate":
        from .bundle import validate

        validate(a.bundle)
        return
    if a.command == "predict":
        from .export import predict

        for r in predict(a.bundle, a.image, a.precision):
            print(json.dumps(r, indent=2))
        return
    cfg = load_config(a.config, a.set)
    if a.command == "check":
        from .prepare import listing

        print(f"ok: {len(cfg.classes)} classes, {len(listing(cfg))} photos listed, students: {', '.join(cfg.recipes)}")
        return
    if a.command == "review":
        from .review import server

        s = server(cfg, a.split or ["dev", "test"], a.limit, a.blind, a.port)
        print(
            f"Review labels at http://127.0.0.1:{s.server_port}\n"
            f"Answers go to {cfg.data.annotations}. Stop with Ctrl+C.",
            flush=True,
        )
        s.serve_forever()
        return
    from .evaluate import evaluate
    from .export import export
    from .label import label, probe
    from .prepare import prepare
    from .store import write_json
    from .train import train

    if a.command != "probe":
        write_json(cfg.run_dir / "config.resolved.json", cfg.model_dump(mode="json"))
    if a.command == "prepare":
        prepare(cfg, a.replace)
    elif a.command == "probe":
        probe(cfg)
    elif a.command == "label":
        label(cfg, a.replace)
    elif a.command == "train":
        if a.only and (wrong := set(a.only) - set(cfg.recipes)):
            raise DistilleryError(f"no student is called {', '.join(sorted(wrong))}")
        train(cfg, a.replace, a.only)
    elif a.command == "evaluate":
        evaluate(cfg, a.replace)
    elif a.command == "export":
        export(cfg, a.release, a.releases)
    elif a.command == "run":
        prepare(cfg)
        label(cfg)
        train(cfg)
        evaluate(cfg)
        target = a.releases / (a.release or cfg.run)
        if target.exists():
            print(f"export: {target} already exists and is left alone")
        else:
            export(cfg, a.release, a.releases)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # progress shows up in log files too
    try:
        command(parser().parse_args(argv))
    except DistilleryError as e:
        print(f"distillery: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to continue.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
