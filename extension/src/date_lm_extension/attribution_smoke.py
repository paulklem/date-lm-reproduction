"""CPU-side selection and validation helpers for the tiny attribution smoke test.

The scoring itself stays in the pinned DATE-LM implementation. This module only
selects two already-frozen candidates and checks the returned raw score matrix.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def validate_smoke_controls(*, smoke: bool, full: bool, less_pilot: bool) -> None:
    """Keep smoke, full attribution, and LESS pilot as mutually exclusive runs."""
    if smoke and (full or less_pilot):
        raise ValueError("Attribution smoke must run alone; full attribution and LESS remain disabled")


def select_smoke_candidates(
    scoring_rows: Sequence[Mapping[str, Any]],
    training_manifest: Mapping[str, Any],
    zero_supervision_audit: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Select one supervised and one audited zero-supervision training row.

    The returned order is fixed: supervised first, zero-supervision second.
    Both identities must occur in the frozen training manifest and expanded
    scoring list with matching data IDs and content hashes.
    """
    if zero_supervision_audit.get("status") != "verified_expected_zero_rows":
        raise ValueError("Smoke selection requires a verified zero-supervision audit")
    training_ids = [str(value) for value in training_manifest.get("candidate_data_ids", [])]
    training_hashes = [str(value) for value in training_manifest.get("candidate_hashes", [])]
    if not training_ids or len(training_ids) != len(training_hashes):
        raise ValueError("Frozen training manifest IDs and hashes are missing or misaligned")
    training_pairs = list(zip(training_ids, training_hashes, strict=True))
    if len(set(training_pairs)) != len(training_pairs):
        raise ValueError("Frozen training manifest contains duplicate candidate identities")

    zero_rows = zero_supervision_audit.get("zero_supervision_rows")
    if not isinstance(zero_rows, list) or not zero_rows:
        raise ValueError("Zero-supervision audit has no expected rows for the smoke test")
    expected_count = int(zero_supervision_audit.get("expected_zero_supervision_count_in_run", -1))
    if expected_count != len(zero_rows):
        raise ValueError("Zero-supervision audit count does not match its identity list")
    zero_pairs = [(str(row.get("data_id", "")), str(row.get("candidate_hash", ""))) for row in zero_rows]
    if len(set(zero_pairs)) != len(zero_pairs) or any(pair not in set(training_pairs) for pair in zero_pairs):
        raise ValueError("Zero-supervision audit identities do not match the frozen training manifest")

    scoring_by_identity: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in scoring_rows:
        identity = (str(row.get("data_id", "")), str(row.get("candidate_hash", "")))
        if identity in scoring_by_identity:
            raise ValueError("Expanded scoring list contains duplicate candidate identities")
        scoring_by_identity[identity] = row

    zero_set = set(zero_pairs)
    supervised_pair = next((pair for pair in training_pairs if pair not in zero_set), None)
    if supervised_pair is None:
        raise ValueError("Training manifest contains no ordinary supervised candidate")
    zero_pair = zero_pairs[0]
    selected = []
    for role, identity in (("ordinary_supervised", supervised_pair), ("zero_supervision", zero_pair)):
        row = scoring_by_identity.get(identity)
        if row is None:
            raise ValueError(f"{role} candidate is absent from the expanded scoring list: {identity[0]}")
        if role == "zero_supervision" and str(row.get("type", "")) != "Benign":
            raise ValueError("Verified zero-supervision smoke candidate is not labeled Benign")
        selected.append({"role": role, **dict(row)})
    return selected


def validate_smoke_scores(
    raw_scores: Any,
    selected_candidates: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
    *,
    expected_candidate_ids: Sequence[str],
    expected_candidate_hashes: Sequence[str],
    expected_reference_ids: Sequence[str],
    observed_reference_hashes: Sequence[str],
    expected_reference_hashes: Sequence[str],
) -> dict[str, Any]:
    """Validate raw smoke scores without coercing or repairing invalid values."""
    scores = np.asarray(raw_scores)
    if len(selected_candidates) != 2:
        raise ValueError("Attribution smoke validation requires exactly two selected candidates")
    candidate_ids = [str(row.get("data_id", "")) for row in selected_candidates]
    candidate_hashes = [str(row.get("candidate_hash", "")) for row in selected_candidates]
    reference_ids = [str(row.get("data_id", "")) for row in reference_rows]
    reference_hashes = [str(value) for value in observed_reference_hashes]
    if candidate_ids != list(expected_candidate_ids) or candidate_hashes != list(expected_candidate_hashes):
        raise ValueError("Smoke candidate IDs, hashes, or order differ from the frozen selection")
    if (reference_ids != list(expected_reference_ids)
            or reference_hashes != list(expected_reference_hashes)
            or len(reference_ids) != len(reference_hashes)):
        raise ValueError("Smoke reference IDs/order differ from the complete frozen reference set")
    if scores.shape != (len(selected_candidates), len(reference_rows)):
        raise ValueError(
            f"Smoke raw scores have shape {scores.shape}; expected "
            f"({len(selected_candidates)}, {len(reference_rows)})"
        )
    if not np.issubdtype(scores.dtype, np.number) or not np.isfinite(scores).all():
        raise ValueError("Smoke raw scores contain non-numeric or non-finite values")
    return {
        "score_valid": True,
        "candidate_count": len(selected_candidates),
        "candidate_data_ids": candidate_ids,
        "candidate_hashes": candidate_hashes,
        "reference_count": len(reference_rows),
        "reference_data_ids": reference_ids,
        "reference_hashes": reference_hashes,
        "raw_scores": scores.astype(float).tolist(),
        "zero_supervision_score_row": scores[1].astype(float).tolist(),
    }
