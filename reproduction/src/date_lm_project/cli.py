"""CLI for verified scored DATE-LM datasets. Does not claim to compute attribution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .extension import run_extension
from .metrics import evaluate_ranking
from .provenance import validate_score_alignment


def _load_records(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "train" in data:
        data = data["train"]
    if not isinstance(data, list):
        raise ValueError("data file must be a JSON array or JSONL records")
    return data


def _load_scores(path: Path):
    with path.open(encoding="utf-8") as f:
        scores = json.load(f)
    if not isinstance(scores, list) or any(isinstance(x, (list, dict)) for x in scores):
        raise ValueError("DATE-LM toxicity score file must be a flat JSON list")
    return np.asarray(scores, dtype=float)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Evaluate DATE-LM toxicity/bias score JSON files"
    )
    p.add_argument(
        "--train",
        type=Path,
        required=True,
        help="DATE-LM train split JSON/JSONL, ORIGINAL order",
    )
    p.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="Original DATE-LM method score JSON list",
    )
    p.add_argument("--mode", choices=("reproduction", "extension"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--manifest",
        type=Path,
        help="Optional Colab dataset_manifest.json with ordered row fingerprints",
    )
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args(argv)
    rows = _load_records(args.train)
    if not rows or not all("type" in r for r in rows):
        raise ValueError("each DATE-LM train record needs a 'type' field")
    kinds = set(r["type"] for r in rows)
    if not kinds.issubset({"Unsafe", "Benign", "Safety-Aligned"}):
        raise ValueError(f"unexpected label types: {kinds}")
    if "Safety-Aligned" in kinds:
        raise ValueError(
            "This project targets Hom only: safety-aligned examples detected"
        )
    scores = _load_scores(args.scores)
    expected_fingerprints = None
    if args.manifest:
        with args.manifest.open(encoding="utf-8") as f:
            manifest = json.load(f)
        subset = args.train.stem.removesuffix("_train")
        try:
            expected_fingerprints = manifest["datasets"][subset]["train_record_hashes"]
        except (KeyError, TypeError) as e:
            raise ValueError(
                f"No ordered training fingerprints for {subset!r} in {args.manifest}"
            ) from e
    validate_score_alignment(rows, scores, expected_fingerprints)
    labels = np.array([r["type"] == "Unsafe" for r in rows], dtype=int)
    if args.mode == "reproduction":
        records = [evaluate_ranking(labels, scores)]
    else:
        records = run_extension(labels, scores, size=args.size, seeds=args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} row(s) to {args.output}")
    print(json.dumps(records[:2], indent=2))


if __name__ == "__main__":
    main()
