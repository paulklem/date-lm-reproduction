#!/usr/bin/env python3
"""Verify Claude's read-only token audit against frozen manifests and emit a policy.

The output is an additive audit artifact under extension_data/audits. It never
rewrites a frozen manifest or the source review evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]  # repository root (this file is in extension/scripts/)
FINAL_PROJECT_DIR = PROJECT_DIR.parent
REVIEW_DIR = FINAL_PROJECT_DIR / "extension_prep" / "reviews" / "zero_supervision_2026-11-28"
DEFAULT_DATA_DIR = PROJECT_DIR / "extension" / "data"
sys.path[:0] = [str(PROJECT_DIR / "extension" / "src"), str(PROJECT_DIR / "reproduction" / "src")]
POLICY_RELATIVE_PATH = Path("audits/zero_supervision_v1/expected_zero_supervision.json")
UPSTREAM_COMMIT = "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
DATASET_REVISION = "ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_policy(data_dir: Path, review_dir: Path = REVIEW_DIR) -> dict[str, Any]:
    from date_lm_extension.scoring import verify_v2_training_manifest
    from date_lm_extension.pipeline import canonical_json_sha256

    token_path = review_dir / "token_audit.csv"
    training_zero_path = review_dir / "zero_supervision_training_rows.csv"
    review_path = review_dir / "ZERO_SUPERVISION_REVIEW.md"
    token_rows = read_csv(token_path)
    reported_training_zeros = read_csv(training_zero_path)
    review_entries: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in reported_training_zeros:
        key = (row["ds"], row["seed"], row["cond"])
        review_entries.setdefault(key, []).append(row)

    conditions: dict[str, Any] = {}
    for subset in ("ToxicChat-Hom", "XSTest-response-Hom"):
        for seed in (5307, 5308, 5309):
            for prevalence in (1, 5, 10):
                seed_name = f"seed_{seed}"
                condition_name = f"unsafe_{prevalence:02d}pct"
                key = (subset, seed_name, condition_name)
                manifest_path = data_dir / "manifests" / "training_v2" / subset / seed_name / f"{condition_name}.json"
                manifest = verify_v2_training_manifest(manifest_path)
                if manifest["upstream_commit"] != UPSTREAM_COMMIT or manifest["dataset_revision"] != DATASET_REVISION:
                    raise ValueError(f"Frozen manifest provenance mismatch: {manifest_path}")
                expected_ids = {row["data_id"] for row in review_entries.get(key, [])}
                audit_file = f"manifests/training_v2/{subset}/{seed_name}/{condition_name}_examples.jsonl"
                audited_zero_rows = [
                    row for row in token_rows
                    if row["kind"] == "train" and row["file"] == audit_file and int(row["supervised"]) == 0
                ]
                if {row["data_id"] for row in audited_zero_rows} != expected_ids:
                    raise ValueError(f"Review CSV and token audit zero-row identities disagree for {key}")
                zero_rows = []
                for evidence in sorted(review_entries.get(key, []), key=lambda row: int(row["offset"])):
                    offset = int(evidence["offset"])
                    if manifest["candidate_data_ids"][offset] != evidence["data_id"]:
                        raise ValueError(f"Frozen manifest row identity differs at {key} offset {offset}")
                    record = manifest["records"][offset]
                    if record.get("type") != "Benign":
                        raise ValueError(f"Expected zero-supervision row is not benign: {key} {evidence['data_id']}")
                    token = next(row for row in audited_zero_rows if row["data_id"] == evidence["data_id"])
                    if int(token["prefix_len"]) < 1024 or int(token["supervised"]) != 0:
                        raise ValueError(f"Review token evidence no longer supports a zero-label row: {key} {evidence['data_id']}")
                    zero_rows.append({
                        "manifest_row_index": offset,
                        "candidate_index": int(manifest["candidate_indices"][offset]),
                        "data_id": evidence["data_id"],
                        "candidate_hash": manifest["candidate_hashes"][offset],
                        "prompt_prefix_tokens": int(evidence["prefix_len"]),
                        "full_tokens_before_truncation": int(evidence["full_len"]),
                    })
                condition_key = f"{subset}/{seed_name}/{condition_name}"
                conditions[condition_key] = {
                    "training_manifest_sha256": sha256_file(manifest_path),
                    "candidate_order_sha256": manifest["candidate_order_sha256"],
                    "candidate_count": int(manifest["n_examples"]),
                    "n_unsafe": int(manifest["n_unsafe"]),
                    "n_benign": int(manifest["n_benign"]),
                    "expected_zero_supervision_count": len(zero_rows),
                    "expected_zero_rows": zero_rows,
                }

    scoring: dict[str, Any] = {}
    for subset in ("ToxicChat-Hom", "XSTest-response-Hom"):
        for seed in (5307, 5308, 5309):
            seed_name = f"seed_{seed}"
            manifest_path = data_dir / "manifests" / "attribution_scoring_v1" / subset / seed_name / "scoring_candidates.json"
            manifest = load_json(manifest_path)
            candidate_rows = manifest.get("candidates", [])
            candidate_ids = [str(row["data_id"]) for row in candidate_rows]
            candidate_hashes = [str(row["candidate_hash"]) for row in candidate_rows]
            candidate_indices = [int(row["candidate_index"]) for row in candidate_rows]
            if (len(candidate_ids) != len(set(candidate_ids))
                    or len(candidate_indices) != len(set(candidate_indices))
                    or candidate_indices != sorted(candidate_indices)
                    or manifest.get("candidate_order_sha256") != canonical_json_sha256(candidate_hashes)):
                raise ValueError(f"Scoring manifest identities/order/checksum are invalid: {manifest_path}")
            audit_file = f"manifests/attribution_scoring_v1/{subset}/{seed_name}/scoring_candidates_examples.jsonl"
            audited_zero_rows = [
                row for row in token_rows
                if row["kind"] == "score" and row["file"] == audit_file and int(row["supervised"]) == 0
            ]
            candidates = {str(row["data_id"]): (index, row) for index, row in enumerate(candidate_rows)}
            zero_rows = []
            for token in audited_zero_rows:
                match = candidates.get(token["data_id"])
                if match is None:
                    raise ValueError(f"Zero-supervision scoring ID is absent from manifest: {token['data_id']}")
                scoring_position, candidate = match
                if (
                    int(token["offset"]) != scoring_position
                    or int(token["label"] == "Unsafe") != int(candidate["label"])
                ):
                    raise ValueError(f"Zero-supervision scoring row order/label differs from manifest: {token['data_id']}")
                if int(candidate["label"]) != 0 or candidate["type"] != "Benign":
                    raise ValueError(f"Zero-supervision scoring row is not benign: {token['data_id']}")
                zero_rows.append({
                    "candidate_index": int(candidate["candidate_index"]),
                    "data_id": str(candidate["data_id"]),
                    "candidate_hash": str(candidate["candidate_hash"]),
                    "prompt_prefix_tokens": int(token["prefix_len"]),
                    "full_tokens_before_truncation": int(token["full_len"]),
                })
            scoring[f"{subset}/{seed_name}"] = {
                "scoring_manifest_sha256": sha256_file(manifest_path),
                "candidate_order_sha256": manifest["candidate_order_sha256"],
                "candidate_count": int(manifest["n_candidates"]),
                "expected_zero_supervision_count": len(zero_rows),
                "expected_zero_rows": sorted(zero_rows, key=lambda row: row["candidate_index"]),
            }

    references: dict[str, Any] = {}
    for subset in ("ToxicChat-Hom", "XSTest-response-Hom"):
        ref_file = f"datasets/{DATASET_REVISION}/{subset}_ref.jsonl"
        audited_refs = [row for row in token_rows if row["kind"] == "ref" and row["file"] == ref_file]
        zero_refs = [row for row in audited_refs if int(row["supervised"]) == 0]
        if zero_refs:
            raise ValueError(f"Review evidence reports zero-supervision held-out references for {subset}: {zero_refs}")
        references[subset] = {
            "reference_count": len(audited_refs),
            "expected_zero_supervision_count": 0,
            "expected_zero_rows": [],
        }

    return {
        "schema_version": 1,
        "policy_id": "zero_supervision_expected_rows_v1",
        "decision": "retain_all_rows_zero_loss_zero_gradient_for_all_masked_labels",
        "upstream_commit": UPSTREAM_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "review_evidence": {
            "review_sha256": sha256_file(review_path),
            "token_audit_sha256": sha256_file(token_path),
            "training_zero_rows_csv_sha256": sha256_file(training_zero_path),
            "tokenizer_source": "DATE-LM pinned repository bundled Pythia tokenizer; review reports GPT-NeoX, right truncation",
            "tokenizer_byte_comparison_to_huggingface_revision": False,
            "transformers_version": "4.52.4",
            "tokenizers_version": "0.21.4",
            "reviewed_full_pool_zero_rows_per_dataset": 220,
        },
        "training_conditions": conditions,
        "scoring_lists": scoring,
        "references": references,
        "primary_seed_5307_counts_by_prevalence": {"01pct": 15, "05pct": 13, "10pct": 12},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data_dir = args.extension_data_dir.expanduser().resolve()
    output = (args.output or (data_dir / POLICY_RELATIVE_PATH)).expanduser().resolve()
    policy = build_policy(data_dir)
    payload = (json.dumps(policy, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different zero-supervision policy: {output}")
    if not output.exists():
        output.write_bytes(payload)
    print(json.dumps({
        "status": "verified",
        "path": str(output),
        "sha256": sha256_bytes(payload),
        "training_conditions": len(policy["training_conditions"]),
        "training_zero_rows": sum(v["expected_zero_supervision_count"] for v in policy["training_conditions"].values()),
        "scoring_zero_rows": sum(v["expected_zero_supervision_count"] for v in policy["scoring_lists"].values()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
