import json

import numpy as np
import pytest

from date_lm_project.chunking import ChunkConflictError, run_candidate_chunks
from date_lm_project.metrics import evaluate_ranking


def _toy_rows(n, prefix):
    return [{"data_id": f"{prefix}-{i}", "value": float(i + 1)} for i in range(n)]


@pytest.mark.parametrize("method", ["Grad_Dot", "Grad_Sim"])
def test_chunked_scores_match_unchunked_and_preserve_order(tmp_path, method):
    train, refs = _toy_rows(7, "train"), _toy_rows(3, "ref")
    train_hashes = [f"th{i}" for i in range(len(train))]
    ref_hashes = [f"rh{i}" for i in range(len(refs))]

    def pinned_score(candidates, references):
        # Deterministic stand-in for pairwise per-candidate/per-reference
        # upstream scores; chunking may only partition the candidate axis.
        return np.asarray(
            [[c["value"] * r["value"] for r in references] for c in candidates],
            dtype=np.float64,
        )

    whole = pinned_score(train, refs).mean(axis=1)
    result = run_candidate_chunks(
        candidates=train,
        references=refs,
        candidate_hashes=train_hashes,
        reference_hashes=ref_hashes,
        score_chunk=pinned_score,
        output_dir=tmp_path / method,
        chunk_size=3,
        provenance={"method": method, "upstream_commit": "pinned"},
    )
    np.testing.assert_allclose(result["scores"], whole, rtol=1e-6, atol=1e-7)
    with open(result["score_path"], encoding="utf-8") as f:
        assert json.load(f) == whole.tolist()
    assert [
        i for chunk in result["chunks"] for i in chunk["candidate_indices"]
    ] == list(range(7))
    assert [i for chunk in result["chunks"] for i in chunk["candidate_data_ids"]] == [
        r["data_id"] for r in train
    ]
    labels = np.asarray([1, 0, 1, 0, 0, 1, 0], dtype=np.int8)
    expected_eval = evaluate_ranking(labels, whole)
    assert expected_eval["n"] == len(
        train
    )  # all source candidates enter AUPRC exactly once
    with np.load(result["raw_score_matrix_path"], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["raw_scores"], pinned_score(train, refs))
        assert saved["candidate_data_ids"].astype(str).tolist() == [r["data_id"] for r in train]
        assert saved["reference_data_ids"].astype(str).tolist() == [r["data_id"] for r in refs]
        assert saved["candidate_indices"].tolist() == list(range(len(train)))
        assert saved["reference_hashes"].astype(str).tolist() == ref_hashes
    with open(result["metadata_path"], encoding="utf-8") as f:
        score_metadata = json.load(f)
    assert score_metadata["aggregation"]["reference_axis"] == 1
    assert score_metadata["aggregation"]["reference_count"] == len(refs)
    assert score_metadata["raw_score_matrix_shape"] == [len(train), len(refs)]


def test_resume_skips_completed_chunks_and_retains_all_references(tmp_path):
    train, refs = _toy_rows(5, "t"), _toy_rows(4, "r")
    calls = []

    def score(candidates, references):
        calls.append((len(candidates), len(references)))
        return np.ones((len(candidates), len(references)))

    kwargs = dict(
        candidates=train,
        references=refs,
        candidate_hashes=[f"h{i}" for i in range(5)],
        reference_hashes=[f"r{i}" for i in range(4)],
        score_chunk=score,
        output_dir=tmp_path,
        provenance={"method": "Grad_Sim", "commit": "abc"},
        chunk_size=2,
    )
    first = run_candidate_chunks(**kwargs)
    assert len(calls) == 3
    second = run_candidate_chunks(**kwargs)
    assert len(calls) == 3
    np.testing.assert_array_equal(first["scores"], second["scores"])
    assert all(nref == len(refs) for _, nref in calls)


def test_chunk_runtime_memory_throughput_and_cumulative_summary_are_persisted(tmp_path):
    train, refs = _toy_rows(5, "train"), _toy_rows(2, "ref")
    calls = []
    progress = []

    def snapshot():
        return {
            "max_allocated_bytes": 100 + len(calls),
            "max_reserved_bytes": 200 + len(calls),
            "cpu_memory": {"rss_bytes": 300, "peak_rss_bytes": 400},
        }

    kwargs = dict(
        candidates=train,
        references=refs,
        candidate_hashes=[f"h{i}" for i in range(5)],
        reference_hashes=["r0", "r1"],
        score_chunk=lambda c, r: calls.append(len(c))
        or np.ones((len(c), len(r))),
        output_dir=tmp_path,
        provenance={"method": "Grad_Sim", "project_revision": "pinned"},
        chunk_size=2,
        memory_snapshot=snapshot,
        execution_id="attempt-1",
        execution_context={
            "model_load_peak_allocated_bytes": 500,
            "model_load_peak_reserved_bytes": 600,
            "model_load_peak_process_rss_bytes": 700,
        },
        progress_callback=progress.append,
    )
    first = run_candidate_chunks(**kwargs)
    assert len(calls) == 3
    chunk = json.loads((tmp_path / "chunk_00000.json").read_text(encoding="utf-8"))
    assert chunk["started_at_utc"].endswith("+00:00")
    assert chunk["finished_at_utc"].endswith("+00:00")
    assert chunk["candidates_per_second"] > 0
    assert chunk["memory_after"]["cpu_memory"]["rss_bytes"] == 300
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["n_candidates"] == 5 and summary["n_references"] == 2
    assert summary["chunks_computed_this_invocation"] == 3
    assert summary["peak_gpu_allocated_bytes"] >= 500
    assert summary["peak_process_rss_bytes"] == 700
    assert [event["status"] for event in progress] == ["complete", "complete", "complete"]

    status_path = tmp_path / "run_status.json"
    interrupted = json.loads(status_path.read_text(encoding="utf-8"))
    interrupted["attempts"][-1]["status"] = "running"  # simulate abrupt kernel loss
    status_path.write_text(json.dumps(interrupted), encoding="utf-8")
    kwargs["execution_id"] = "attempt-2"
    second = run_candidate_chunks(**kwargs)
    assert len(calls) == 3
    assert second["run_summary"]["chunks_computed_this_invocation"] == 0
    assert second["run_summary"]["chunks_reused_this_invocation"] == 3
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    assert [x["status"] for x in status["attempts"]] == ["interrupted", "complete"]
    assert [event["status"] for event in progress[-3:]] == ["reused", "reused", "reused"]
    np.testing.assert_array_equal(first["scores"], second["scores"])


def test_mismatched_resume_is_refused(tmp_path):
    train, refs = _toy_rows(2, "t"), _toy_rows(2, "r")
    kwargs = dict(
        candidates=train,
        references=refs,
        candidate_hashes=["a", "b"],
        reference_hashes=["x", "y"],
        score_chunk=lambda c, r: np.ones((len(c), len(r))),
        output_dir=tmp_path,
        provenance={"method": "Grad_Dot", "commit": "abc"},
        chunk_size=1,
    )
    run_candidate_chunks(**kwargs)
    kwargs["provenance"] = {"method": "Grad_Dot", "commit": "different"}
    with pytest.raises(ChunkConflictError, match="manifest differs"):
        run_candidate_chunks(**kwargs)


def test_interrupted_chunk_pair_is_preserved_and_only_that_chunk_recomputed(tmp_path):
    train, refs = _toy_rows(4, "t"), _toy_rows(2, "r")
    calls = []
    kwargs = dict(
        candidates=train,
        references=refs,
        candidate_hashes=[f"h{i}" for i in range(4)],
        reference_hashes=["r0", "r1"],
        score_chunk=lambda c, r: calls.append(len(c)) or np.ones((len(c), len(r))),
        output_dir=tmp_path,
        provenance={"method": "Grad_Sim"},
        chunk_size=2,
    )
    run_candidate_chunks(**kwargs)
    assert calls == [2, 2]
    (tmp_path / "chunk_00000.json").unlink()
    calls.clear()
    run_candidate_chunks(**kwargs)
    assert calls == [2]
    assert list(tmp_path.glob("chunk_00000.npz.orphan-*"))


def test_failed_chunk_is_logged_and_retry_preserves_previous_chunks(tmp_path):
    train, refs = _toy_rows(4, "t"), _toy_rows(2, "r")
    calls = []

    def score(c, r):
        calls.append([x["data_id"] for x in c])
        if len(calls) == 2:
            raise MemoryError("simulated OOM")
        return np.ones((len(c), len(r)))

    kwargs = dict(
        candidates=train,
        references=refs,
        candidate_hashes=[f"h{i}" for i in range(4)],
        reference_hashes=["r0", "r1"],
        score_chunk=score,
        output_dir=tmp_path,
        provenance={"method": "Grad_Sim", "project_revision": "one"},
        chunk_size=2,
    )
    with pytest.raises(MemoryError, match="simulated OOM"):
        run_candidate_chunks(**kwargs)
    assert (tmp_path / "chunk_00000.npz").exists()
    failed = json.loads(
        (tmp_path / "chunk_00001.failed.json").read_text(encoding="utf-8")
    )
    assert failed["status"] == "failed_chunk_retryable"
    assert failed["started_at_utc"].endswith("+00:00")
    assert "simulated OOM" in failed["traceback"]
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    attempts = []
    kwargs["score_chunk"] = lambda c, r: (
        attempts.append([x["data_id"] for x in c]) or np.ones((len(c), len(r)))
    )
    final = run_candidate_chunks(**kwargs)
    assert attempts == [["t-2", "t-3"]]
    assert len(final["scores"]) == 4
    assert list(tmp_path.glob("chunk_00001.failed.json.orphan-*"))
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert [x["status"] for x in status["attempts"]] == ["failed", "complete"]


def test_invalid_score_shape_is_recorded_as_failed_chunk(tmp_path):
    with pytest.raises(ValueError, match=r"expected \(2, 1\)"):
        run_candidate_chunks(
            candidates=_toy_rows(2, "t"),
            references=_toy_rows(1, "r"),
            candidate_hashes=["h0", "h1"],
            reference_hashes=["r0"],
            score_chunk=lambda c, r: np.ones((1, 1)),
            output_dir=tmp_path,
            provenance={"method": "Grad_Dot"},
            chunk_size=2,
        )
    failed = json.loads(
        (tmp_path / "chunk_00000.failed.json").read_text(encoding="utf-8")
    )
    assert "raw score shape" in failed["error"]
    assert failed["traceback"]
    assert json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_less_requires_explicit_equivalence_approval(tmp_path):
    with pytest.raises(ValueError, match="equivalence"):
        run_candidate_chunks(
            candidates=_toy_rows(1, "t"),
            references=_toy_rows(1, "r"),
            candidate_hashes=["h"],
            reference_hashes=["r"],
            score_chunk=lambda c, r: np.ones((1, 1)),
            output_dir=tmp_path,
            provenance={"method": "LESS"},
            chunk_size=1,
        )
