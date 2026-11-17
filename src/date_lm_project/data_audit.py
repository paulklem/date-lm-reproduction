"""Download and audit DATE-LM homogeneous dataset splits; preserve source order."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["ToxicChat-Hom", "XSTest-response-Hom"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("inputs"))
    args = parser.parse_args(argv)
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("Install with pip install -e '.[datasets]'") from e
    ds = load_dataset("DataAttributionEval/Toxicity-Bias-Filtering", args.subset)
    if not {"train", "ref"}.issubset(ds.keys()):
        raise ValueError(f"Expected train and ref splits, found {list(ds.keys())}")
    train = ds["train"]
    ref = ds["ref"]
    types = Counter(record.get("type", "MISSING") for record in train)
    print(f"subset={args.subset} train={len(train)} ref={len(ref)} type_counts={dict(types)}")
    if set(types) != {"Unsafe", "Benign"}:
        raise ValueError(f"Expected homogeneous candidate labels Unsafe/Benign; received {types}")
    expected_unsafe = 97 if args.subset == "ToxicChat-Hom" else 66
    expected_ref = 30 if args.subset == "ToxicChat-Hom" else 10
    if types["Unsafe"] != expected_unsafe or types["Benign"] != 10000 or len(ref) != expected_ref:
        raise ValueError("Dataset counts differ from DATE-LM paper Table 9; investigate revision before scoring")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Do not shuffle, sort, filter, or deduplicate; index alignment is critical.
    path = args.output_dir / f'{args.subset}_train.jsonl'
    with path.open("w", encoding="utf-8") as f:
        for record in train:
            f.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    ref_path = args.output_dir / f'{args.subset}_ref.jsonl'
    with ref_path.open("w", encoding="utf-8") as f:
        for record in ref:
            f.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    print(f"Saved in upstream row order: {path}, {ref_path}")

if __name__ == "__main__":
    main()
