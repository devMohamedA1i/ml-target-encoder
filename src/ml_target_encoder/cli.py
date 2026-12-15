"""CLI for ml-target-encoder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import FrequencyEncoder, TargetEncoder


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-target-encoder", description="Demo target/frequency encoding on a JSONL dataset."
    )
    p.add_argument("data", nargs="?", default="-", type=Path)
    p.add_argument("--category", default="category")
    p.add_argument("--target", default="target")
    p.add_argument("--smoothing", type=float, default=10)
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if str(args.data) == "-" else args.data.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        categories = [r[args.category] for r in rows]
        targets = [float(r[args.target]) for r in rows]
        encoder = TargetEncoder(smoothing=args.smoothing)
        oof = encoder.fit_transform_oof(categories, targets)
        freq = FrequencyEncoder().fit(categories)
        result = {"global_mean": encoder.global_mean_, "oof": oof, "frequencies": freq.frequencies_}
        print(
            json.dumps(result, indent=2)
            if args.format == "json"
            else f"global_mean={encoder.global_mean_} oof={oof}"
        )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
