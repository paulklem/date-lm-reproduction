"""Pinned, identity-based policy for DATE-LM's expected all-masked examples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

EXPECTED_POLICY_SHA256 = "c0c5cb00e354bbef98cb0248dd3c5987684bbf2f1c6e9da92769619d349d4cac"
POLICY_RELATIVE_PATH = Path("audits/zero_supervision_v1/expected_zero_supervision.json")


def load_zero_supervision_policy(path: str | Path) -> dict[str, Any]:
    policy_path = Path(path).expanduser().resolve()
    payload = policy_path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != EXPECTED_POLICY_SHA256:
        raise ValueError(
            "Expected zero-supervision policy checksum mismatch: "
            f"{actual}; expected {EXPECTED_POLICY_SHA256}"
        )
    policy = json.loads(payload.decode("utf-8"))
    if (policy.get("schema_version") != 1
            or policy.get("policy_id") != "zero_supervision_expected_rows_v1"
            or policy.get("upstream_commit") != "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
            or policy.get("dataset_revision") != "ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d"):
        raise ValueError("Expected zero-supervision policy provenance/schema mismatch")
    return policy


def condition_policy_key(manifest: Mapping[str, Any]) -> str:
    prevalence = int(round(float(manifest["target_prevalence"]) * 100))
    if prevalence not in (1, 5, 10):
        raise ValueError(f"No verified zero-supervision condition for prevalence {prevalence}%")
    return f"{manifest['dataset_subset']}/seed_{int(manifest['seed'])}/unsafe_{prevalence:02d}pct"


def _identity(row: Mapping[str, Any]) -> tuple[int, str, str]:
    return (int(row["candidate_index"]), str(row["data_id"]), str(row["candidate_hash"]))


def validate_training_zero_supervision(
    manifest: Mapping[str, Any],
    formatter_audit: Mapping[str, Any],
    *,
    example_limit: int,
    manifest_sha256: str,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Require the observed empty-label rows to equal the verified ordered allowlist.

    For an 8-row pilot, only the selected prefix is checked. Full and LR runs
    must match every allowlisted row in the 500-row frozen manifest.
    """
    key = condition_policy_key(manifest)
    condition = policy.get("training_conditions", {}).get(key)
    if condition is None:
        raise ValueError(f"No expected zero-supervision policy for {key}")
    if (condition.get("training_manifest_sha256") != manifest_sha256
            or condition.get("candidate_order_sha256") != manifest.get("candidate_order_sha256")
            or int(condition.get("candidate_count", -1)) != int(manifest["n_examples"])):
        raise ValueError(f"Frozen training manifest provenance does not match zero-supervision policy: {key}")
    limit = int(example_limit)
    if not 1 <= limit <= len(manifest["records"]):
        raise ValueError(f"Invalid selected training row count for zero-supervision audit: {limit}")

    expected_full = condition.get("expected_zero_rows", [])
    expected = [item for item in expected_full if int(item["manifest_row_index"]) < limit]
    for item in expected_full:
        index = int(item["manifest_row_index"])
        if (index >= len(manifest["records"])
                or int(manifest["candidate_indices"][index]) != int(item["candidate_index"])
                or str(manifest["candidate_data_ids"][index]) != str(item["data_id"])
                or str(manifest["candidate_hashes"][index]) != str(item["candidate_hash"])
                or manifest["records"][index].get("type") != "Benign"):
            raise ValueError(f"Expected zero-supervision identity differs from its frozen manifest at {key} row {index}")

    zero_indices = [int(i) for i in formatter_audit.get("zero_supervised_row_indices", [])]
    if (int(formatter_audit.get("training_row_count", -1)) != limit
            or int(formatter_audit.get("zero_supervised_rows", -1)) != len(zero_indices)
            or any(index < 0 or index >= limit for index in zero_indices)):
        raise ValueError(f"Formatter zero-supervision counts/indices are inconsistent for {key}")
    actual = []
    for index in zero_indices:
        row = manifest["records"][index]
        if row.get("type") != "Benign":
            raise ValueError(f"An unsafe training row unexpectedly has no supervised labels: {key} row {index}")
        actual.append({
            "manifest_row_index": index,
            "candidate_index": int(manifest["candidate_indices"][index]),
            "data_id": str(manifest["candidate_data_ids"][index]),
            "candidate_hash": str(manifest["candidate_hashes"][index]),
        })
    expected_identity = [
        (int(row["manifest_row_index"]), int(row["candidate_index"]), str(row["data_id"]), str(row["candidate_hash"]))
        for row in expected
    ]
    actual_identity = [
        (int(row["manifest_row_index"]), int(row["candidate_index"]), str(row["data_id"]), str(row["candidate_hash"]))
        for row in actual
    ]
    if actual_identity != expected_identity:
        raise ValueError(
            f"Observed zero-supervision rows differ from the verified allowlist for {key}: "
            f"observed={[row['data_id'] for row in actual]}, expected={[row['data_id'] for row in expected]}"
        )
    return {
        "status": "verified_expected_zero_rows",
        "condition_key": key,
        "manifest_sha256": manifest_sha256,
        "training_row_count": limit,
        "expected_zero_supervision_count_full_condition": int(condition["expected_zero_supervision_count"]),
        "expected_zero_supervision_count_in_run": len(expected),
        "observed_zero_supervision_count": len(actual),
        "zero_supervision_rows": actual,
    }


def validate_zero_row_identity_list(
    actual_rows: Sequence[Mapping[str, Any]],
    expected_rows: Sequence[Mapping[str, Any]],
    *,
    description: str,
) -> dict[str, Any]:
    """Compare row-level identity triples, rejecting omitted or new empty targets."""
    def normalized(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, str, str]]:
        return sorted(
            (int(row["candidate_index"]), str(row["data_id"]), str(row["candidate_hash"]))
            for row in rows
        )
    actual, expected = normalized(actual_rows), normalized(expected_rows)
    if actual != expected:
        raise ValueError(
            f"Observed zero-supervision rows differ from verified expectations for {description}: "
            f"observed={actual}, expected={expected}"
        )
    return {"status": "verified_expected_zero_rows", "count": len(actual), "description": description}


def expected_training_zero_rows(policy: Mapping[str, Any], subset: str, seed: int, prevalence: float) -> list[dict[str, Any]]:
    pct = int(round(float(prevalence) * 100))
    key = f"{subset}/seed_{int(seed)}/unsafe_{pct:02d}pct"
    condition = policy.get("training_conditions", {}).get(key)
    if condition is None:
        raise ValueError(f"No expected zero-supervision policy for {key}")
    return list(condition.get("expected_zero_rows", []))


def expected_scoring_zero_rows(policy: Mapping[str, Any], subset: str, seed: int) -> list[dict[str, Any]]:
    key = f"{subset}/seed_{int(seed)}"
    scoring = policy.get("scoring_lists", {}).get(key)
    if scoring is None:
        raise ValueError(f"No expected zero-supervision scoring list for {key}")
    rows = list(scoring.get("expected_zero_rows", []))
    if rows or int(seed) == 5307:
        return rows

    # The original audit recorded scoring-token rows only for the primary
    # seed.  The scoring manifests for replicate seeds are different pools,
    # but their formatter/masking behavior is the same.  Their already
    # verified 1% training audits therefore provide the expected identities;
    # the caller still compares every candidate index, ID, and hash against
    # the freshly materialized scoring rows.
    training_rows = expected_training_zero_rows(policy, subset, seed, 0.01)
    return [
        {
            "candidate_index": int(row["candidate_index"]),
            "data_id": str(row["data_id"]),
            "candidate_hash": str(row["candidate_hash"]),
        }
        for row in training_rows
    ]


def expected_reference_zero_rows(policy: Mapping[str, Any], subset: str) -> list[dict[str, Any]]:
    reference = policy.get("references", {}).get(subset)
    if reference is None:
        raise ValueError(f"No expected zero-supervision reference policy for {subset}")
    return list(reference.get("expected_zero_rows", []))


def shared_core_expected_zero_rows(
    policy: Mapping[str, Any],
    subset: str,
    seed: int,
    view_name: str,
    core_candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return and validate known zero rows in an identical-candidate core view."""
    if view_name not in {"shared_core_all_arms", "shared_core_05_10"}:
        raise ValueError(f"Not a shared-core evaluation view: {view_name}")
    by_condition = {
        pct: expected_training_zero_rows(policy, subset, seed, pct / 100)
        for pct in (1, 5, 10)
    }
    ids_by_condition = {pct: {str(row["data_id"]) for row in rows} for pct, rows in by_condition.items()}
    core_expected = ids_by_condition[10]
    required_conditions = (1, 5, 10) if view_name == "shared_core_all_arms" else (5, 10)
    if any(not core_expected.issubset(ids_by_condition[pct]) for pct in required_conditions):
        raise ValueError(f"Zero-supervision rows are not nested in frozen conditions for {subset} seed {seed}")
    candidate_by_id = {str(row["data_id"]): row for row in core_candidates}
    if len(candidate_by_id) != len(core_candidates):
        raise ValueError("Shared-core candidate IDs are not unique")
    rows_by_id = {str(row["data_id"]): row for row in by_condition[10]}
    output = []
    for data_id in sorted(core_expected, key=lambda item: int(candidate_by_id[item]["candidate_index"]) if item in candidate_by_id else -1):
        expected = rows_by_id[data_id]
        observed = candidate_by_id.get(data_id)
        if observed is None:
            raise ValueError(f"Expected zero-supervision row is absent from {view_name}: {data_id}")
        if (str(observed.get("candidate_hash")) != str(expected["candidate_hash"])
                or int(observed.get("label", -1)) != 0
                or observed.get("type") != "Benign"):
            raise ValueError(f"Zero-supervision core candidate identity/label mismatch: {data_id}")
        output.append(dict(expected))
    return output


def shared_core_zero_exclusion_view(
    policy: Mapping[str, Any],
    subset: str,
    seed: int,
    view_name: str,
    candidates: Sequence[Mapping[str, Any]],
    core_indexes: Sequence[int],
) -> dict[str, Any]:
    """Validate and derive the pre-specified shared-core sensitivity indices.

    The primary indexes are returned unchanged. The sensitivity view removes
    only policy-verified zero-supervision benign rows, matching each exclusion
    to candidate index, ID, hash, label, and type first.
    """
    primary = [int(index) for index in core_indexes]
    if len(primary) != len(set(primary)) or any(index < 0 or index >= len(candidates) for index in primary):
        raise ValueError(f"Invalid or duplicated indexes in {view_name}")
    core_candidates = [candidates[index] for index in primary]
    expected = shared_core_expected_zero_rows(policy, subset, seed, view_name, core_candidates)
    expected_ids = {str(row["data_id"]) for row in expected}
    excluded = [
        index for index in primary
        if str(candidates[index]["data_id"]) in expected_ids
    ]
    if len(excluded) != len(expected):
        raise ValueError(f"Could not map every verified zero-supervision row into {view_name}")
    sensitivity = [index for index in primary if index not in set(excluded)]
    return {
        "status": "verified",
        "view_name": view_name,
        "primary_candidate_indices": primary,
        "excluded_candidate_indices": excluded,
        "excluded_rows": expected,
        "sensitivity_candidate_indices": sensitivity,
        "primary_count": len(primary),
        "excluded_count": len(excluded),
        "sensitivity_count": len(sensitivity),
    }
