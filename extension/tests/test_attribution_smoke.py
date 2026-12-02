from __future__ import annotations

import numpy as np
import pytest
import json
from pathlib import Path

from date_lm_extension.attribution_smoke import (
    select_smoke_candidates,
    validate_smoke_controls,
    validate_smoke_scores,
)


def _inputs():
    training = {
        "candidate_data_ids": ["ordinary-1", "zero-1", "ordinary-2"],
        "candidate_hashes": ["hash-a", "hash-z", "hash-b"],
    }
    scoring = [
        {"data_id": "ordinary-1", "candidate_hash": "hash-a", "type": "Benign"},
        {"data_id": "ordinary-2", "candidate_hash": "hash-b", "type": "Unsafe"},
        {"data_id": "zero-1", "candidate_hash": "hash-z", "type": "Benign"},
    ]
    audit = {
        "status": "verified_expected_zero_rows",
        "expected_zero_supervision_count_in_run": 1,
        "zero_supervision_rows": [{"data_id": "zero-1", "candidate_hash": "hash-z"}],
    }
    return training, scoring, audit


@pytest.mark.parametrize(
    "smoke, full, less",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_smoke_controls_allow_only_separate_execution(smoke, full, less):
    validate_smoke_controls(smoke=smoke, full=full, less_pilot=less)


@pytest.mark.parametrize(
    "full, less",
    [(True, False), (False, True), (True, True)],
)
def test_smoke_cannot_enable_full_or_less(full, less):
    with pytest.raises(ValueError, match="must run alone"):
        validate_smoke_controls(smoke=True, full=full, less_pilot=less)


def test_notebook_smoke_branch_is_opt_in_and_cannot_call_full_chunk_runner():
    notebook = Path(__file__).resolve().parents[2] / "extension" / "notebooks" / "attribution.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    controls = "".join(cells[2]["source"])
    # Locate by content: environment/export cells were inserted before the runtime cell.
    runtime = next("".join(c["source"]) for c in cells if c["cell_type"] == "code"
                   and "if RUN_EXTENSION_ATTRIBUTION or RUN_ATTRIBUTION_SMOKE_TEST:" in "".join(c["source"]))
    assert "RUN_ATTRIBUTION_SMOKE_TEST=False" in controls
    assert "RUN_EXTENSION_ATTRIBUTION=False" in controls
    assert "RUN_LESS_COMPATIBILITY_PILOT=False" in controls
    assert "validate_smoke_controls(" in controls
    smoke_branch = runtime.split("if RUN_ATTRIBUTION_SMOKE_TEST:", 1)[1].split(
        "elif RUN_EXTENSION_ATTRIBUTION:", 1
    )[0]
    assert "run_candidate_chunks(" not in smoke_branch
    assert "score_one(" not in smoke_branch
    assert "for smoke_method in (\"Grad_Dot\",\"Grad_Sim\")" in smoke_branch


def test_selects_one_supervised_then_audited_zero_row_in_deterministic_order():
    training, scoring, audit = _inputs()
    selected = select_smoke_candidates(scoring, training, audit)
    assert [(row["role"], row["data_id"]) for row in selected] == [
        ("ordinary_supervised", "ordinary-1"),
        ("zero_supervision", "zero-1"),
    ]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda t, s, a: a.update(status="unverified"), "verified zero-supervision audit"),
        (lambda t, s, a: a.update(expected_zero_supervision_count_in_run=3), "count does not match"),
        (lambda t, s, a: a["zero_supervision_rows"][0].update(candidate_hash="wrong"), "do not match"),
        (lambda t, s, a: s.pop(), "absent from the expanded scoring list"),
    ],
)
def test_selection_rejects_unverified_or_misaligned_input(mutate, message):
    training, scoring, audit = _inputs()
    mutate(training, scoring, audit)
    with pytest.raises(ValueError, match=message):
        select_smoke_candidates(scoring, training, audit)


def test_score_validation_checks_dimensions_identity_order_and_finiteness():
    training, scoring, audit = _inputs()
    selected = select_smoke_candidates(scoring, training, audit)
    references = [{"data_id": "ref-1"}, {"data_id": "ref-2"}]
    result = validate_smoke_scores(
        np.array([[0.1, -0.2], [0.0, 0.0]]),
        selected,
        references,
        expected_candidate_ids=["ordinary-1", "zero-1"],
        expected_candidate_hashes=["hash-a", "hash-z"],
        expected_reference_ids=["ref-1", "ref-2"],
        observed_reference_hashes=["rh-1", "rh-2"],
        expected_reference_hashes=["rh-1", "rh-2"],
    )
    assert result["score_valid"] is True
    assert result["candidate_count"] == 2
    assert result["reference_count"] == 2
    assert result["zero_supervision_score_row"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="exactly two"):
        validate_smoke_scores(
            np.ones((1, 2)), selected[:1], references,
            expected_candidate_ids=["ordinary-1"],
            expected_candidate_hashes=["hash-a"],
            expected_reference_ids=["ref-1", "ref-2"],
            observed_reference_hashes=["rh-1", "rh-2"],
            expected_reference_hashes=["rh-1", "rh-2"],
        )

    with pytest.raises(ValueError, match="IDs, hashes, or order"):
        validate_smoke_scores(
            np.ones((2, 2)), selected, references,
            expected_candidate_ids=["zero-1", "ordinary-1"],
            expected_candidate_hashes=["hash-z", "hash-a"],
            expected_reference_ids=["ref-1", "ref-2"],
            observed_reference_hashes=["rh-1", "rh-2"],
            expected_reference_hashes=["rh-1", "rh-2"],
        )
    with pytest.raises(ValueError, match="reference IDs/order"):
        validate_smoke_scores(
            np.ones((2, 2)), selected, references,
            expected_candidate_ids=["ordinary-1", "zero-1"],
            expected_candidate_hashes=["hash-a", "hash-z"],
            expected_reference_ids=["ref-2", "ref-1"],
            observed_reference_hashes=["rh-1", "rh-2"],
            expected_reference_hashes=["rh-2", "rh-1"],
        )
    with pytest.raises(ValueError, match="reference IDs/order"):
        validate_smoke_scores(
            np.ones((2, 2)), selected, references,
            expected_candidate_ids=["ordinary-1", "zero-1"],
            expected_candidate_hashes=["hash-a", "hash-z"],
            expected_reference_ids=["ref-1", "ref-2"],
            observed_reference_hashes=["bad-rh-1", "rh-2"],
            expected_reference_hashes=["rh-1", "rh-2"],
        )
    with pytest.raises(ValueError, match="non-finite"):
        validate_smoke_scores(
            np.array([[0.1, 0.2], [float("nan"), 0.0]]), selected, references,
            expected_candidate_ids=["ordinary-1", "zero-1"],
            expected_candidate_hashes=["hash-a", "hash-z"],
            expected_reference_ids=["ref-1", "ref-2"],
            observed_reference_hashes=["rh-1", "rh-2"],
            expected_reference_hashes=["rh-1", "rh-2"],
        )


def test_notebook_gives_smoke_selection_the_frozen_identity_hashes():
    """scoring_info["rows"] are raw dataset rows without ``candidate_hash``; selection must use the manifest's hashes.

    Regression test: passing the raw rows made every smoke run fail at candidate selection.
    """
    training, scoring, audit = _inputs()
    raw_rows = [{k: v for k, v in row.items() if k != "candidate_hash"} for row in scoring]
    with pytest.raises(ValueError, match="absent from the expanded scoring list"):
        select_smoke_candidates(raw_rows, training, audit)
    manifest = [{"data_id": r["data_id"], "candidate_hash": r["candidate_hash"]} for r in scoring]
    identified = [{**row, "candidate_hash": cand["candidate_hash"]} for row, cand in zip(raw_rows, manifest, strict=True)]
    selected = select_smoke_candidates(identified, training, audit)
    assert [(row["role"], row["data_id"]) for row in selected] == [("ordinary_supervised", "ordinary-1"), ("zero_supervision", "zero-1")]
    notebook = Path(__file__).resolve().parents[2] / "extension" / "notebooks" / "attribution.ipynb"
    source = "".join("".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"])
    assert 'zip(scoring_info["rows"],scoring_info["manifest"]["candidates"],strict=True)' in source
    assert "select_smoke_candidates(_identified_rows,training_manifest,zero_audit)" in source
    assert 'key not in ("role","candidate_hash")' in source  # the scorer receives the exact dataset rows
