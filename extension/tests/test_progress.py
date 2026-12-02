import json
from pathlib import Path

import pytest
from date_lm_extension.progress import AttributionProgress, render_progress_text


def test_progress_uses_actual_candidate_reference_pairs_and_resume_state():
    progress = AttributionProgress(
        dataset="ToxicChat-Hom",
        seed=5308,
        unsafe_percent=5,
        selected_methods=("Grad_Dot", "LESS"),
        candidate_count=5,
        reference_count=3,
        verified_methods=("Grad_Dot",),
    )
    snap = progress.snapshot()
    assert snap.completed_pairs == 15
    assert snap.total_pairs == 30
    assert snap.overall_percent == 50.0

    progress.begin_method("LESS")
    progress.record_chunk(
        "LESS",
        {
            "chunk_index": 0,
            "completed_candidates": 2,
            "total_candidates": 5,
            "status": "complete",
        },
    )
    snap = progress.snapshot()
    assert snap.completed_pairs == 21
    assert snap.overall_percent == 70.0
    assert snap.method_completed_candidates == 2
    assert "chunk 1 complete and verified" in snap.last_checkpoint

    progress.record_chunk(
        "LESS",
        {
            "chunk_index": 1,
            "completed_candidates": 5,
            "total_candidates": 5,
            "status": "reused",
        },
    )
    progress.mark_result_verified("LESS")
    assert progress.snapshot().overall_percent == 99.9
    progress.mark_backup_verified(("Grad_Dot", "LESS"))
    assert progress.snapshot().overall_percent == 100.0
    assert "Grad-Dot: ✓ backup verified" in render_progress_text(progress)
    assert "Grad-Sim: not selected" in render_progress_text(progress)


def test_single_method_run_does_not_count_unselected_methods_or_finish_before_backup():
    progress = AttributionProgress(
        dataset="XSTest-response-Hom",
        seed=5307,
        unsafe_percent=10,
        selected_methods=("Grad_Sim",),
        candidate_count=2,
        reference_count=10,
        verified_methods=("Grad_Sim",),
    )
    snap = progress.snapshot()
    assert snap.total_pairs == 20
    assert snap.completed_pairs == 20
    assert snap.overall_percent == 99.9
    progress.mark_backup_verified(("Grad_Sim",))
    assert progress.snapshot().overall_percent == 100.0
    text = render_progress_text(progress, finalized=True)
    assert "Methods finalized: 1 / 1 selected" in text
    assert "Grad-Dot: not selected" in text
    assert "Grad-Sim: ✓ backup verified" in text
    assert "LESS: not selected" in text


def test_progress_rejects_unverified_or_inaccurate_chunk_events():
    progress = AttributionProgress(
        dataset="ToxicChat-Hom",
        seed=5307,
        unsafe_percent=1,
        selected_methods=("Grad_Dot",),
        candidate_count=4,
        reference_count=30,
    )
    with pytest.raises(ValueError, match="Only persisted"):
        progress.record_chunk(
            "Grad_Dot",
            {"completed_candidates": 2, "total_candidates": 4, "status": "running"},
        )
    with pytest.raises(ValueError, match="total differs"):
        progress.record_chunk(
            "Grad_Dot",
            {"completed_candidates": 2, "total_candidates": 5, "status": "complete"},
        )
    progress.record_chunk(
        "Grad_Dot",
        {"completed_candidates": 2, "total_candidates": 4, "status": "complete"},
    )
    with pytest.raises(RuntimeError, match="before all candidate chunks"):
        progress.mark_result_verified("Grad_Dot")
    with pytest.raises(RuntimeError, match="whose score results"):
        progress.mark_backup_verified(("Grad_Dot",))
    progress.mark_failure("validation failed")
    assert "ERROR: validation failed" in render_progress_text(progress)


def test_attribution_notebook_updates_at_persisted_chunk_and_exports_before_100_percent():
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks" / "attribution.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][9].get("source", []))
    assert "completed_method_result(OUTPUT_DIR" in source
    assert "verified_existing[_method]=_done" in source
    assert "progress_callback=on_chunk_progress" in source
    assert "progress.record_chunk(method,event)" in source
    assert source.index("exported=export_attribution_condition()") < source.index(
        'progress.mark_backup_verified(m for m in exported["methods_included"] if m in SELECTED_METHODS)'
    )
    assert "finalized=_all_finalized" in source
    assert "RUN_EXTENSION_ATTRIBUTION=False" in "".join(
        notebook["cells"][2].get("source", [])
    )
