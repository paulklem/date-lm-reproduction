"""Integrity checks for the frozen v2 training and expanded scoring inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .pipeline import DATASET_COUNTS, DATASET_REVISION, UPSTREAM_COMMIT, canonical_json_sha256, ordered_record_sha256, row_sha256
from .training import verify_training_manifest

TRAINING_INDEX_SHA256 = "eddbfd6e9c5aa95a38771b9b0d8f1231ed7fb7c4cabd63a2fecc48220c62647e"
EXCLUSION_LIST_SHA256 = "3a1cbf0e60534ab136f7d5175eb79870d0b14fa8f02a4edfb8e4291a1d7f9495"
MANUAL_REVIEW_SHA256 = "2ebd2268238b8acbd0c62baf505144c329f68945dfbf394323f63e58ab84e65e"
V2_VERSION = "v2_reference_overlap_excluded"
SCORING_COUNTS = {"ToxicChat-Hom": 566, "XSTest-response-Hom": 561}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_v2_bundle(extension_data_root: str | Path) -> dict[str, Any]:
    """Verify frozen index, exclusion decisions, and every indexed JSON artifact."""
    root = Path(extension_data_root).resolve()
    training_root = root / "manifests" / "training_v2"
    index_path = training_root / "INDEX.json"
    if sha256_file(index_path) != TRAINING_INDEX_SHA256:
        raise ValueError("Frozen training_v2 INDEX.json checksum mismatch")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("manifest_version") != V2_VERSION:
        raise ValueError("Unexpected v2 manifest index version")
    exclusion_path = root / "audits" / "reference_overlap_v1" / "exclusion_list_final.json"
    manual_review_path = root / "audits" / "reference_overlap_v1" / "manual_review.json"
    if sha256_file(exclusion_path) != EXCLUSION_LIST_SHA256:
        raise ValueError("Frozen reference-overlap exclusion list checksum mismatch")
    if sha256_file(manual_review_path) != MANUAL_REVIEW_SHA256:
        raise ValueError("Frozen reference-overlap manual-review record checksum mismatch")
    exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))
    if exclusion.get("status") != "FROZEN":
        raise ValueError("Reference-overlap exclusions are not frozen")
    for relative, expected_sha in index.get("files", {}).items():
        path = (training_root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f"Indexed extension input is missing or outside extension_data: {relative}")
        if sha256_file(path) != expected_sha:
            raise ValueError(f"Frozen extension input checksum mismatch: {relative}")
    return {"root": root, "index": index, "exclusion": exclusion,
            "index_sha256": TRAINING_INDEX_SHA256, "exclusion_sha256": EXCLUSION_LIST_SHA256,
            "manual_review_sha256": MANUAL_REVIEW_SHA256}


def stage_v2_bundle(extension_data_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    """Copy verified frozen v2 inputs into writable output without overwriting.

    This keeps a downloaded results archive self-contained when Kaggle mounted
    the source bundle read-only under ``/kaggle/input``.
    """
    bundle = verify_v2_bundle(extension_data_root)
    source = Path(extension_data_root).resolve()
    output = Path(output_root).resolve()
    training_root = source / "manifests" / "training_v2"
    indexed_paths = [training_root / relative for relative in bundle["index"]["files"]]
    # Scoring-list keys are stored relative to training_v2 with ../ traversal;
    # resolve and constrain them to the frozen manifests directory.
    for relative in bundle["index"]["files"]:
        if relative.startswith("../attribution_scoring_v1/"):
            indexed_paths.append((training_root / relative).resolve())
    input_paths = [
        training_root / "INDEX.json",
        source / "audits" / "reference_overlap_v1" / "exclusion_list_final.json",
        source / "audits" / "reference_overlap_v1" / "manual_review.json",
        *indexed_paths,
    ]
    companion_paths = []
    for indexed in list(indexed_paths):
        if indexed.name == "scoring_candidates.json":
            companion = indexed.with_name("scoring_candidates_examples.jsonl")
        elif indexed.name.startswith("unsafe_") and indexed.suffix == ".json":
            companion = indexed.with_name(indexed.stem + "_examples.jsonl")
        else:
            continue
        if not companion.is_file():
            raise FileNotFoundError(f"Frozen manifest example file is missing: {companion}")
        rows = [json.loads(line) for line in companion.read_text(encoding="utf-8").splitlines() if line.strip()]
        manifest = json.loads(indexed.read_text(encoding="utf-8"))
        if indexed.name == "scoring_candidates.json":
            expected_ids = [str(row["data_id"]) for row in manifest.get("candidates", [])]
            expected_hashes = [str(row["candidate_hash"]) for row in manifest.get("candidates", [])]
        else:
            expected_ids = [str(row["data_id"]) for row in manifest.get("records", [])]
            expected_hashes = [row_sha256(row) for row in manifest.get("records", [])]
            if rows != manifest.get("records", []):
                raise ValueError(f"Training examples JSONL differs from its indexed manifest: {companion}")
        if ([str(row.get("data_id", "")) for row in rows] != expected_ids
            or [row_sha256(row) for row in rows] != expected_hashes):
            raise ValueError(f"Manifest examples JSONL IDs/hashes differ from its frozen manifest: {companion}")
        companion_paths.append(companion)
    input_paths.extend(companion_paths)
    copied = []
    for src in sorted(set(p.resolve() for p in input_paths)):
        if not src.is_file() or not src.is_relative_to(source):
            raise FileNotFoundError(f"Frozen extension input is missing or escapes its source root: {src}")
        relative = src.relative_to(source)
        dst = output / relative
        payload = src.read_bytes()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.read_bytes() != payload:
                raise FileExistsError(f"Refusing to replace different staged frozen input: {dst}")
        else:
            temporary = dst.with_name(dst.name + ".tmp")
            if temporary.exists():
                raise FileExistsError(f"Preserving interrupted staged-input write: {temporary}")
            temporary.write_bytes(payload)
            os.replace(temporary, dst)
        copied.append({"path": relative.as_posix(), "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)})
    return {"status": "verified_staged", "source_root": str(source), "output_root": str(output),
            "v2_index_sha256": bundle["index_sha256"], "copied_file_count": len(copied), "files": copied}


def verify_v2_training_manifest(path: str | Path, *, expected_index_sha256: str = TRAINING_INDEX_SHA256) -> dict[str, Any]:
    """Require an indexed, v2 manifest with the frozen overlap policy."""
    manifest_path = Path(path).resolve()
    root = manifest_path.parents[4]  # extension_data/manifests/training_v2/<subset>/seed/file
    bundle = verify_v2_bundle(root)
    manifest = verify_training_manifest(manifest_path, require_v2=True)
    rel = manifest_path.relative_to(root / "manifests" / "training_v2").as_posix()
    expected = bundle["index"]["files"].get(rel)
    if expected is None or sha256_file(manifest_path) != expected:
        raise ValueError(f"Training manifest is not the indexed frozen input: {rel}")
    if expected_index_sha256 != bundle["index_sha256"]:
        raise ValueError("Unexpected training manifest index revision")
    exclusion = bundle["exclusion"]["datasets"][manifest["dataset_subset"]]
    details = manifest.get("reference_overlap_exclusion", {})
    if (details.get("exclusion_list_final_sha256") != EXCLUSION_LIST_SHA256
        or details.get("n_excluded") != exclusion.get("n_excluded")
        or details.get("excluded_ids") != exclusion.get("excluded_ids")):
        raise ValueError("Training manifest differs from the frozen reference-overlap exclusions")
    if set(manifest["candidate_data_ids"]) & set(exclusion.get("excluded_ids", [])):
        raise ValueError("Training manifest includes a reference-overlap excluded candidate")
    return manifest


def verify_scoring_manifest(
    scoring_path: str | Path,
    *,
    training_manifests: Mapping[float, Mapping[str, Any]],
    train_rows: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate the expanded common candidate list and return aligned source rows."""
    path = Path(scoring_path).resolve()
    root = path.parents[4]  # extension_data/manifests/attribution_scoring_v1/<subset>/seed/file
    bundle = verify_v2_bundle(root)
    relative = Path("../attribution_scoring_v1") / path.relative_to(root / "manifests" / "attribution_scoring_v1")
    expected_sha = bundle["index"]["files"].get(relative.as_posix())
    if expected_sha is None or sha256_file(path) != expected_sha:
        raise ValueError("Expanded scoring list is not the indexed frozen input")
    item = json.loads(path.read_text(encoding="utf-8"))
    subset = item.get("dataset_subset")
    seed = int(item.get("seed", -1))
    if subset not in DATASET_COUNTS or item.get("scoring_list_version") != "v1":
        raise ValueError("Unsupported attribution scoring manifest")
    if len(train_rows) != DATASET_COUNTS[subset][0] or len(reference_rows) != DATASET_COUNTS[subset][1]:
        raise ValueError("Scoring rows do not match the pinned dataset/reference counts")
    if set(training_manifests) != {0.01, 0.05, 0.10}:
        raise ValueError("Scoring validation requires all three prevalence training manifests")
    for prevalence, manifest in training_manifests.items():
        if (manifest.get("manifest_version") != V2_VERSION or manifest.get("dataset_subset") != subset
            or int(manifest.get("seed", -2)) != seed):
            raise ValueError("Scoring list and v2 training manifests disagree on dataset/seed/version")
        source_rows = [train_rows[int(i)] for i in manifest["candidate_indices"]]
        if source_rows != manifest["records"]:
            raise ValueError("A v2 training manifest record differs from its pinned source row")
    expected_training_sha = {
        f"{int(p * 100):02d}pct": bundle["index"]["files"][
            f"{subset}/seed_{seed}/unsafe_{int(p * 100):02d}pct.json"
        ] for p in (0.01, 0.05, 0.10)
    }
    if item.get("training_manifests_sha256") != expected_training_sha:
        raise ValueError("Scoring list is tied to different training manifest bytes")
    reference_ids = [str(row.get("data_id", "")) for row in reference_rows]
    reference_hashes = [row_sha256(row) for row in reference_rows]
    if item.get("heldout_reference_ids") != reference_ids or item.get("heldout_reference_order_sha256") != ordered_record_sha256(reference_hashes):
        raise ValueError("Scoring list reference split/order differs from the pinned source")

    arm_indexes = {
        prevalence: set(map(int, manifest["candidate_indices"]))
        for prevalence, manifest in training_manifests.items()
    }
    arm_ids = {p: set(m["candidate_data_ids"]) for p, m in training_manifests.items()}
    arm_hashes = {p: set(m["candidate_hashes"]) for p, m in training_manifests.items()}
    shared_all = set.intersection(*(arm_indexes[p] for p in (0.01, 0.05, 0.10)))
    shared_05_10 = arm_indexes[0.05] & arm_indexes[0.10]
    exclusion = bundle["exclusion"]["datasets"][subset]
    excluded_ids = set(exclusion.get("excluded_ids", []))
    eligible_unsafe = {i for i, row in enumerate(train_rows) if row.get("type") == "Unsafe" and str(row.get("data_id")) not in excluded_ids}
    union = set.union(*(arm_indexes[p] for p in (0.01, 0.05, 0.10)))
    expected_indexes = sorted(union | (eligible_unsafe - union))
    candidates = item.get("candidates", [])
    if len(candidates) != SCORING_COUNTS[subset] or len(candidates) != len(expected_indexes):
        raise ValueError("Expanded attribution candidate count differs from frozen 566/561 specification")
    actual_indexes = [int(candidate["candidate_index"]) for candidate in candidates]
    actual_hashes = [str(candidate["candidate_hash"]) for candidate in candidates]
    if actual_indexes != expected_indexes or item.get("candidate_order_sha256") != canonical_json_sha256(actual_hashes):
        raise ValueError("Expanded attribution candidates/order checksum differ from frozen membership")
    aligned_rows = []
    for candidate, index in zip(candidates, expected_indexes, strict=True):
        row = train_rows[index]
        digest = row_sha256(row)
        memberships = {p: index in arm_indexes[p] for p in (0.01, 0.05, 0.10)}
        expected = {
            "candidate_index": index, "data_id": str(row["data_id"]),
            "label": int(row["type"] == "Unsafe"), "type": str(row["type"]),
            "candidate_hash": digest,
            "trained_in_01pct": memberships[0.01], "trained_in_05pct": memberships[0.05],
            "trained_in_10pct": memberships[0.10],
            "in_shared_core_all_arms": index in shared_all,
            "in_shared_core_05_10": index in shared_05_10,
            "never_trained_unsafe": row["type"] == "Unsafe" and index not in union and index in eligible_unsafe,
        }
        if candidate != expected:
            raise ValueError(f"Scoring candidate identity or evaluation flags mismatch at row {index}")
        if not any(digest in arm_hashes[p] for p in arm_hashes) and index in union:
            raise ValueError("Training membership flags conflict with candidate hashes")
        aligned_rows.append(dict(row))
    expected_counts = {
        "n_candidates": len(expected_indexes),
        "n_unsafe": sum(train_rows[i]["type"] == "Unsafe" for i in expected_indexes),
        "n_never_trained_unsafe": len(eligible_unsafe - union),
        "n_shared_core_all_arms": len(shared_all), "n_shared_core_05_10": len(shared_05_10),
    }
    if any(item.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("Scoring manifest evaluation counts differ from expected memberships")
    return {"manifest": item, "rows": aligned_rows, "candidate_indices": expected_indexes,
            "candidate_ids": [str(c["data_id"]) for c in candidates], "candidate_hashes": actual_hashes,
            "manifest_sha256": sha256_file(path), "reference_ids": reference_ids,
            "reference_hashes": reference_hashes, "shared_core_all_arms": sorted(shared_all),
            "shared_core_05_10": sorted(shared_05_10)}


def scoring_evaluation_inputs(scoring_info: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows aligned one-to-one with the expanded candidate-by-reference matrix."""
    output = []
    for position, candidate in enumerate(scoring_info["manifest"]["candidates"]):
        output.append({"score_row_index": position, **dict(candidate)})
    return output


def build_evaluation_views(scoring_info: Mapping[str, Any]) -> dict[str, Any]:
    """Index full training-set and identical-candidate cores within one saved score matrix."""
    candidates = scoring_info["manifest"]["candidates"]
    views: dict[str, Any] = {"schema": "expanded_scoring_matrix_views_v1", "candidate_order_sha256": scoring_info["manifest"]["candidate_order_sha256"], "views": {}}
    for prevalence in (0.01, 0.05, 0.10):
        key = f"{int(prevalence * 100):02d}pct"
        views["views"][f"full_training_set_{key}"] = [i for i, row in enumerate(candidates) if row[f"trained_in_{key}"]]
    views["views"]["shared_core_all_arms"] = [i for i, row in enumerate(candidates) if row["in_shared_core_all_arms"]]
    views["views"]["shared_core_05_10"] = [i for i, row in enumerate(candidates) if row["in_shared_core_05_10"]]
    views["views"]["never_trained_unsafe"] = [i for i, row in enumerate(candidates) if row["never_trained_unsafe"]]
    expected = {"full_training_set_01pct": 500, "full_training_set_05pct": 500,
                "full_training_set_10pct": 500, "shared_core_all_arms": 455,
                "shared_core_05_10": 475,
                "never_trained_unsafe": int(scoring_info["manifest"]["n_never_trained_unsafe"])}
    if {name: len(indexes) for name, indexes in views["views"].items()} != expected:
        raise ValueError("Expanded scoring views do not match frozen 500/455/475 memberships")
    return views


def validate_expanded_attribution_result(
    result_dir: str | Path, *, scoring_info: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate an expanded candidate x complete reference matrix against v2 identities."""
    root = Path(result_dir)
    required = ("chunk_manifest.json", "run_status.json", "run_summary.json", "scores.json",
                "scores_metadata.json", "raw_candidate_reference_scores.npz",
                "run_configuration.json", "evaluation_inputs.jsonl", "evaluation_views.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Expanded attribution output is incomplete: {missing}")
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "scores_metadata.json").read_text(encoding="utf-8"))
    config = json.loads((root / "run_configuration.json").read_text(encoding="utf-8"))
    if any(record.get("status") != "complete" for record in (status, summary, metadata)):
        raise ValueError("Expanded attribution is not complete in every status record")
    candidates = scoring_info["manifest"]["candidates"]
    n, nr = len(candidates), len(reference_rows)
    ids = [str(c["data_id"]) for c in candidates]
    hashes = [str(c["candidate_hash"]) for c in candidates]
    ref_ids = [str(r["data_id"]) for r in reference_rows]
    ref_hashes = [row_sha256(r) for r in reference_rows]
    if config.get("scoring_manifest_sha256") != scoring_info["manifest_sha256"]:
        raise ValueError("Run configuration cites a different scoring list")
    if config.get("candidate_order_sha256") != scoring_info["manifest"]["candidate_order_sha256"]:
        raise ValueError("Run configuration candidate order hash differs from the frozen list")
    if metadata.get("candidate_data_ids") != ids or metadata.get("candidate_hashes") != hashes:
        raise ValueError("Expanded score metadata candidate IDs/hashes are misaligned")
    if metadata.get("reference_data_ids") != ref_ids or metadata.get("reference_hashes") != ref_hashes:
        raise ValueError("Expanded scores do not use the complete ordered reference set")
    expected_inputs = scoring_evaluation_inputs(scoring_info)
    actual_inputs = [json.loads(line) for line in (root / "evaluation_inputs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if actual_inputs != expected_inputs:
        raise ValueError("Expanded evaluation IDs, labels, memberships, or ordering differ from the frozen scoring list")
    expected_views = build_evaluation_views(scoring_info)
    if json.loads((root / "evaluation_views.json").read_text(encoding="utf-8")) != expected_views:
        raise ValueError("Saved evaluation views do not preserve full-set/shared-core candidate membership")
    scores_values = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    scores = np.asarray(scores_values, dtype=np.float64)
    if scores.shape != (n,) or not np.isfinite(scores).all() or canonical_json_sha256(scores_values) != metadata.get("scores_sha256"):
        raise ValueError("Expanded aggregated score vector has wrong shape or checksum")
    with np.load(root / "raw_candidate_reference_scores.npz", allow_pickle=False) as saved:
        raw = saved["raw_scores"].copy()
        indexes = saved["candidate_indices"].astype(int).tolist()
        raw_ids = saved["candidate_data_ids"].astype(str).tolist()
        raw_hashes = saved["candidate_hashes"].astype(str).tolist()
        raw_ref_ids = saved["reference_data_ids"].astype(str).tolist()
        raw_ref_hashes = saved["reference_hashes"].astype(str).tolist()
    if raw.shape != (n, nr) or not np.isfinite(raw).all():
        raise ValueError(f"Raw attribution matrix must have shape {(n, nr)} and finite values")
    if (indexes != list(range(n)) or raw_ids != ids or raw_hashes != hashes
        or raw_ref_ids != ref_ids or raw_ref_hashes != ref_hashes):
        raise ValueError("Raw attribution matrix is not aligned to candidate/reference ordering")
    digest = hashlib.sha256(raw.tobytes(order="C")).hexdigest()
    if digest != metadata.get("raw_score_matrix_sha256") or not np.allclose(scores, raw.mean(axis=1), rtol=1e-5, atol=1e-6):
        raise ValueError("Expanded raw-matrix checksum or aggregation check failed")
    return {"scores": scores, "raw_scores": raw, "candidate_ids": ids,
            "candidate_hashes": hashes, "reference_ids": ref_ids,
            "reference_hashes": ref_hashes, "candidate_metadata": candidates,
            "evaluation_views": expected_views, "metadata": metadata, "config": config}
