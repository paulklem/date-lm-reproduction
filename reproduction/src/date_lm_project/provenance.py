"""Stable row fingerprints and alignment checks for DATE-LM score files."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence


def record_fingerprint(record: dict) -> str:
    """Hash a record independent of JSON key order, but sensitive to its values."""
    payload = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ordered_fingerprints(records: Sequence[dict]) -> list[str]:
    """Return per-row hashes in original order; never sorts the input."""
    return [record_fingerprint(record) for record in records]


def validate_score_alignment(
    records: Sequence[dict],
    scores: Sequence,
    expected_fingerprints: Sequence[str] | None = None,
) -> None:
    """Fail if score count differs or current row order differs from a manifest."""
    if len(records) != len(scores):
        raise ValueError(
            f"Score/data count mismatch: {len(scores)} scores for {len(records)} rows"
        )
    if expected_fingerprints is not None:
        actual = ordered_fingerprints(records)
        if len(expected_fingerprints) != len(actual):
            raise ValueError("Fingerprint manifest length does not match dataset rows")
        for index, (want, got) in enumerate(zip(expected_fingerprints, actual)):
            if want != got:
                raise ValueError(f"Row-order/content mismatch at row {index}")
