"""Atomic, provenance-checked candidate chunk execution.

This module does not implement attribution. ``score_chunk`` must call the
upstream attributor unchanged and return its unaggregated candidate-by-reference
score matrix. Chunks are consecutive slices of the original candidate order.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class ChunkConflictError(RuntimeError):
    """Existing persisted work does not match the requested run."""


def _quarantine(path: Path) -> None:
    """Preserve an interrupted/incomplete artifact before safely rebuilding it."""
    if path.exists():
        orphan = path.with_name(f"{path.name}.orphan-{time.time_ns()}")
        os.replace(path, orphan)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        _quarantine(tmp)
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    os.replace(tmp, path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    if tmp.exists():
        _quarantine(tmp)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def run_candidate_chunks(
    *,
    candidates: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    candidate_hashes: Sequence[str],
    reference_hashes: Sequence[str],
    score_chunk: Callable[
        [Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]], Any
    ],
    output_dir: str | Path,
    provenance: Mapping[str, Any],
    chunk_size: int = 128,
    memory_snapshot: Callable[[], Mapping[str, Any]] | None = None,
    aggregate_scores: Callable[[Any], Any] | None = None,
    before_chunk: Callable[[], Any] | None = None,
    synchronize: Callable[[], Any] | None = None,
    execution_id: str | None = None,
    execution_context: Mapping[str, Any] | None = None,
    progress_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    approved_methods: Sequence[str] = ("Grad_Dot", "Grad_Sim"),
) -> dict[str, Any]:
    """Score and resume consecutive candidate chunks against the full references.

    ``score_chunk`` returns the raw upstream tensor/array of shape
    ``(n_candidates_in_chunk, n_references)``. It is responsible for creating
    or reusing the pinned upstream model/attributor. This function never changes
    the score formula; it only persists rows and computes the upstream
    ``mean(reference_axis)`` aggregation for the final candidate score vector.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    method = str(provenance.get("method", ""))
    if method not in approved_methods:
        raise ValueError(
            f"Chunk execution is not enabled for {method!r}; demonstrate method-specific equivalence first"
        )
    n, nr = len(candidates), len(references)
    if n == 0 or nr == 0 or len(candidate_hashes) != n or len(reference_hashes) != nr:
        raise ValueError(
            "Candidates, references, and their ordered hashes must be nonempty and aligned"
        )
    ids = [str(row.get("data_id", "")) for row in candidates]
    if any(not x for x in ids) or len(set(ids)) != n:
        raise ValueError("Candidate data_id values must be present and unique")
    reference_ids = [str(row.get("data_id", "")) for row in references]
    if any(not x for x in reference_ids) or len(set(reference_ids)) != nr:
        raise ValueError("Reference data_id values must be present and unique")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "schema_version": 1,
        "n_candidates": n,
        "n_references": nr,
        "chunk_size": chunk_size,
        "candidate_hashes_sha256": _canonical_sha256(list(candidate_hashes)),
        "reference_hashes_sha256": _canonical_sha256(list(reference_hashes)),
        "candidate_ids_sha256": _canonical_sha256(ids),
        "reference_ids_sha256": _canonical_sha256(reference_ids),
        "provenance": dict(provenance),
    }
    manifest_path = out / "chunk_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != identity:
            raise ChunkConflictError(
                "Existing chunk manifest differs; choose a new output directory"
            )
    else:
        if any(out.glob("chunk_*.json")) or any(out.glob("chunk_*.npz")):
            raise ChunkConflictError(
                "Chunk artifacts exist without a manifest; preserve and inspect them"
            )
        _write_json_atomic(manifest_path, identity)

    status_path = out / "run_status.json"
    identity_sha256 = _canonical_sha256(identity)
    if status_path.exists():
        run_status = json.loads(status_path.read_text(encoding="utf-8"))
        if run_status.get("identity_sha256") != identity_sha256:
            raise ChunkConflictError(
                "Existing run status differs from the requested chunk identity"
            )
        attempts = run_status.get("attempts", [])
        if attempts and attempts[-1].get("status") == "running":
            attempts[-1]["status"] = "interrupted"
            attempts[-1]["interruption_detected_at_utc"] = _utc_now()
    else:
        attempts = []
    invocation_started_utc = _utc_now()
    invocation_started = time.perf_counter()
    current_attempt = {
        "execution_id": execution_id,
        "started_at_utc": invocation_started_utc,
        "status": "running",
        "chunks_computed": 0,
        "chunks_reused": 0,
        "completed_candidates": 0,
        **dict(execution_context or {}),
    }
    attempts.append(current_attempt)
    run_status = {
        "identity_sha256": identity_sha256,
        "first_invocation_started_at_utc": (
            run_status.get("first_invocation_started_at_utc")
            if status_path.exists()
            else invocation_started_utc
        ),
        "updated_at_utc": invocation_started_utc,
        "status": "running",
        "attempts": attempts,
    }
    _write_json_atomic(status_path, run_status)

    if memory_snapshot is None:
        memory_snapshot = dict
    entries: list[dict[str, Any]] = []
    aggregate_parts: list[np.ndarray] = []
    raw_parts: list[np.ndarray] = []
    for chunk_no, start in enumerate(range(0, n, chunk_size)):
        stop = min(start + chunk_size, n)
        indexes = np.arange(start, stop, dtype=np.int64)
        chunk_json = out / f"chunk_{chunk_no:05d}.json"
        chunk_npz = out / f"chunk_{chunk_no:05d}.npz"
        failed_marker = out / f"chunk_{chunk_no:05d}.failed.json"
        if failed_marker.exists():
            _quarantine(failed_marker)
        for stale_tmp in (
            chunk_json.with_name(chunk_json.name + ".tmp"),
            chunk_npz.with_name(chunk_npz.stem + ".tmp.npz"),
        ):
            if stale_tmp.exists():
                _quarantine(stale_tmp)
        if chunk_json.exists() or chunk_npz.exists():
            if not (chunk_json.exists() and chunk_npz.exists()):
                # A disconnect between the two atomic writes leaves an
                # uncommitted chunk. Preserve it, then recompute only that chunk.
                _quarantine(chunk_json)
                _quarantine(chunk_npz)
            else:
                meta = json.loads(chunk_json.read_text(encoding="utf-8"))
                with np.load(chunk_npz, allow_pickle=False) as stored:
                    got_indexes = stored["candidate_indices"]
                    raw = stored["raw_scores"]
                    agg = stored["aggregated_scores"]
                    got_hashes = stored["candidate_hashes"].astype(str).tolist()
                    got_ids = stored["data_ids"].astype(str).tolist()
                    got_reference_ids = stored["reference_data_ids"].astype(str).tolist()
                arrays_hash = hashlib.sha256(
                    raw.tobytes(order="C") + agg.tobytes(order="C")
                ).hexdigest()
                valid = (
                    meta.get("identity_sha256") == _canonical_sha256(identity)
                    and meta.get("provenance") == dict(provenance)
                    and meta.get("candidate_indices") == indexes.tolist()
                    and np.array_equal(got_indexes, indexes)
                    and got_hashes == list(candidate_hashes[start:stop])
                    and got_ids == ids[start:stop]
                    and got_reference_ids == reference_ids
                    and raw.shape == (stop - start, nr)
                    and agg.shape == (stop - start,)
                    and meta.get("arrays_sha256") == arrays_hash
                    and meta.get("reference_hashes") == list(reference_hashes)
                    and np.isfinite(raw).all()
                    and np.isfinite(agg).all()
                    and np.allclose(agg, raw.mean(axis=1), rtol=1e-6, atol=1e-7)
                )
                if not valid:
                    raise ChunkConflictError(
                        f"Persisted chunk {chunk_no} failed identity, shape, or score validation"
                    )
                aggregate_parts.append(agg.copy())
                raw_parts.append(raw.copy())
                entries.append(meta)
                current_attempt["chunks_reused"] += 1
                current_attempt["completed_candidates"] += stop - start
                run_status["updated_at_utc"] = _utc_now()
                run_status["attempts"] = attempts
                _write_json_atomic(status_path, run_status)
                if progress_callback is not None:
                    progress_callback(
                        {
                            "chunk_index": chunk_no,
                            "candidate_count": stop - start,
                            "completed_candidates": current_attempt["completed_candidates"],
                            "total_candidates": n,
                            "status": "reused",
                        }
                    )
                continue

        if before_chunk is not None:
            before_chunk()
        before = dict(memory_snapshot())
        started = time.perf_counter()
        chunk_started_at_utc = _utc_now()
        try:
            raw_value = score_chunk(candidates[start:stop], references)
            if synchronize is not None:
                synchronize()
        except Exception as exc:
            finished_at_utc = _utc_now()
            _write_json_atomic(
                failed_marker,
                {
                    "chunk_index": chunk_no,
                    "started_at_utc": chunk_started_at_utc,
                    "finished_at_utc": finished_at_utc,
                    "candidate_indices": indexes.tolist(),
                    "candidate_data_ids": ids[start:stop],
                    "provenance": dict(provenance),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "memory_before": before,
                    "memory_after_failure": dict(memory_snapshot()),
                    "status": "failed_chunk_retryable",
                },
            )
            current_attempt.update(
                {
                    "status": "failed",
                    "failed_chunk_index": chunk_no,
                    "finished_at_utc": finished_at_utc,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            run_status.update({"updated_at_utc": finished_at_utc, "status": "failed"})
            _write_json_atomic(status_path, run_status)
            raise
        try:
            raw_tensor = raw_value
            if hasattr(raw_value, "detach"):
                raw_value = raw_value.detach().cpu().numpy()
            raw = np.asarray(raw_value)
            if raw.shape != (stop - start, nr):
                raise ValueError(
                    f"Upstream raw score shape {raw.shape}; expected {(stop - start, nr)}"
                )
            if not np.isfinite(raw).all():
                raise ValueError("Upstream raw score matrix contains nonfinite values")
            # DATE-LM aggregates each candidate across the complete reference axis.
            # Callers can retain the upstream torch reduction/device semantics.
            aggregate_value = (
                aggregate_scores(raw_tensor) if aggregate_scores else raw.mean(axis=1)
            )
            if hasattr(aggregate_value, "detach"):
                aggregate_value = aggregate_value.detach().cpu().numpy()
            agg = np.asarray(aggregate_value)
            if agg.shape != (stop - start,) or not np.isfinite(agg).all():
                raise ValueError(
                    "Aggregated upstream scores must be a finite vector aligned to this candidate chunk"
                )
            # Include CUDA execution, score transfer, and the pinned aggregation;
            # omit only the following disk serialization from scoring throughput.
            elapsed = time.perf_counter() - started
            chunk_finished_at_utc = _utc_now()
            # CPU copies are ready; release the upstream GPU matrix before disk I/O.
            del raw_tensor
            after = dict(memory_snapshot())
            arrays_hash = hashlib.sha256(
                raw.tobytes(order="C") + agg.tobytes(order="C")
            ).hexdigest()
            _write_npz_atomic(
                chunk_npz,
                candidate_indices=indexes,
                raw_scores=raw,
                aggregated_scores=agg,
                candidate_hashes=np.asarray(candidate_hashes[start:stop], dtype="U"),
                data_ids=np.asarray(ids[start:stop], dtype="U"),
                reference_data_ids=np.asarray(reference_ids, dtype="U"),
            )
            meta = {
                "chunk_index": chunk_no,
                "started_at_utc": chunk_started_at_utc,
                "finished_at_utc": chunk_finished_at_utc,
                "candidate_indices": indexes.tolist(),
                "candidate_data_ids": ids[start:stop],
                "candidate_hashes": list(candidate_hashes[start:stop]),
                "reference_indices": list(range(nr)),
                "reference_hashes": list(reference_hashes),
                "reference_data_ids": reference_ids,
                "n_candidates": stop - start,
                "n_references": nr,
                "raw_score_shape": list(raw.shape),
                "elapsed_seconds": elapsed,
                "candidates_per_second": (stop - start) / elapsed if elapsed > 0 else None,
                "memory_before": before,
                "memory_after": after,
                "provenance": dict(provenance),
                "peak_gpu_memory_bytes": after.get("max_allocated_bytes"),
                "peak_gpu_reserved_bytes": after.get("max_reserved_bytes"),
                "arrays_sha256": arrays_hash,
                "identity_sha256": _canonical_sha256(identity),
                "status": "complete",
            }
            _write_json_atomic(chunk_json, meta)
        except Exception as exc:
            finished_at_utc = _utc_now()
            _write_json_atomic(
                failed_marker,
                {
                    "chunk_index": chunk_no,
                    "started_at_utc": chunk_started_at_utc,
                    "finished_at_utc": finished_at_utc,
                    "candidate_indices": indexes.tolist(),
                    "candidate_data_ids": ids[start:stop],
                    "provenance": dict(provenance),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "memory_before": before,
                    "memory_after_failure": dict(memory_snapshot()),
                    "status": "failed_chunk_retryable",
                },
            )
            current_attempt.update(
                {
                    "status": "failed",
                    "failed_chunk_index": chunk_no,
                    "finished_at_utc": finished_at_utc,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            run_status.update({"updated_at_utc": finished_at_utc, "status": "failed"})
            _write_json_atomic(status_path, run_status)
            raise
        entries.append(meta)
        aggregate_parts.append(agg)
        raw_parts.append(raw.copy())
        current_attempt["chunks_computed"] += 1
        current_attempt["completed_candidates"] += stop - start
        run_status["updated_at_utc"] = chunk_finished_at_utc
        run_status["attempts"] = attempts
        _write_json_atomic(status_path, run_status)
        if progress_callback is not None:
            progress_callback(
                {
                    "chunk_index": chunk_no,
                    "candidate_count": stop - start,
                    "elapsed_seconds": elapsed,
                    "candidates_per_second": meta["candidates_per_second"],
                    "completed_candidates": current_attempt["completed_candidates"],
                    "total_candidates": n,
                    "status": "complete",
                }
            )

    final = np.concatenate(aggregate_parts)
    expected_indices = np.arange(n, dtype=np.int64)
    if (
        len(final) != n
        or [i for e in entries for i in e["candidate_indices"]]
        != expected_indices.tolist()
    ):
        raise RuntimeError(
            "Final chunk concatenation does not cover candidates exactly once in source order"
        )
    final_score = out / "scores.json"
    final_meta = out / "scores_metadata.json"
    final_raw = np.concatenate(raw_parts, axis=0)
    raw_matrix_sha256 = hashlib.sha256(final_raw.tobytes(order="C")).hexdigest()
    raw_matrix_path = out / "raw_candidate_reference_scores.npz"
    raw_arrays = {
        "raw_scores": final_raw,
        "candidate_indices": expected_indices,
        "candidate_data_ids": np.asarray(ids, dtype="U"),
        "candidate_hashes": np.asarray(candidate_hashes, dtype="U"),
        "reference_data_ids": np.asarray(reference_ids, dtype="U"),
        "reference_hashes": np.asarray(reference_hashes, dtype="U"),
    }
    aggregation = {
        "formula": provenance.get("reference_aggregation", "mean over reference axis"),
        "implementation": "pinned upstream torch.mean(raw_scores, dim=1) as configured by caller",
        "reference_axis": 1,
        "reference_count": nr,
        "input_dtype": str(final_raw.dtype),
        "dtype_override": None,
    }
    if raw_matrix_path.exists():
        with np.load(raw_matrix_path, allow_pickle=False) as saved_raw:
            raw_valid = all(
                key in saved_raw and np.array_equal(saved_raw[key], value)
                for key, value in raw_arrays.items()
            )
        if not raw_valid:
            raise ChunkConflictError(
                "Existing full raw score matrix differs; refusing overwrite"
            )
    else:
        _write_npz_atomic(raw_matrix_path, **raw_arrays)
    finalized = {
        "n_candidates": n,
        "n_references": nr,
        "candidate_data_ids": ids,
        "candidate_hashes": list(candidate_hashes),
        "candidate_indices": expected_indices.tolist(),
        "reference_data_ids": reference_ids,
        "reference_hashes": list(reference_hashes),
        "raw_score_matrix_shape": list(final_raw.shape),
        "raw_score_matrix_dtype": str(final_raw.dtype),
        "raw_score_matrix_sha256": raw_matrix_sha256,
        "raw_score_matrix_path": raw_matrix_path.name,
        "aggregation": aggregation,
        "scores_sha256": _canonical_sha256(final.tolist()),
        "chunk_size": chunk_size,
        "provenance": dict(provenance),
        "status": "complete",
    }
    if final_score.exists() or final_meta.exists():
        if not (final_score.exists() and final_meta.exists()):
            _quarantine(final_score)
            _quarantine(final_meta)
        else:
            old = json.loads(final_meta.read_text(encoding="utf-8"))
            if (
                old != finalized
                or json.loads(final_score.read_text(encoding="utf-8")) != final.tolist()
            ):
                raise ChunkConflictError(
                    "Existing final scores differ; refusing overwrite"
                )
    else:
        _write_json_atomic(final_score, final.tolist())
        _write_json_atomic(final_meta, finalized)
    completed_at_utc = _utc_now()
    invocation_elapsed = time.perf_counter() - invocation_started
    chunk_compute_seconds = float(sum(float(e.get("elapsed_seconds", 0.0)) for e in entries))
    allocated_peaks = [
        int(e["peak_gpu_memory_bytes"])
        for e in entries
        if e.get("peak_gpu_memory_bytes") is not None
    ]
    reserved_peaks = [
        int(e["peak_gpu_reserved_bytes"])
        for e in entries
        if e.get("peak_gpu_reserved_bytes") is not None
    ]
    cpu_highwater = [
        int(e["memory_after"]["cpu_memory"]["peak_rss_bytes"])
        for e in entries
        if e.get("memory_after", {}).get("cpu_memory", {}).get("peak_rss_bytes")
        is not None
    ]
    allocated_peaks.extend(
        int(a["model_load_peak_allocated_bytes"])
        for a in attempts
        if a.get("model_load_peak_allocated_bytes") is not None
    )
    reserved_peaks.extend(
        int(a["model_load_peak_reserved_bytes"])
        for a in attempts
        if a.get("model_load_peak_reserved_bytes") is not None
    )
    cpu_highwater.extend(
        int(a["model_load_peak_process_rss_bytes"])
        for a in attempts
        if a.get("model_load_peak_process_rss_bytes") is not None
    )
    run_summary = {
        "status": "complete",
        "execution_id": execution_id,
        "started_at_utc": invocation_started_utc,
        "finished_at_utc": completed_at_utc,
        "invocation_elapsed_seconds": invocation_elapsed,
        "cumulative_chunk_compute_seconds": chunk_compute_seconds,
        "n_candidates": n,
        "n_references": nr,
        "chunk_size": chunk_size,
        "n_chunks": len(entries),
        "chunks_computed_this_invocation": current_attempt["chunks_computed"],
        "chunks_reused_this_invocation": current_attempt["chunks_reused"],
        "model_load_peak_allocated_bytes": current_attempt.get(
            "model_load_peak_allocated_bytes"
        ),
        "model_load_peak_reserved_bytes": current_attempt.get(
            "model_load_peak_reserved_bytes"
        ),
        "candidates_per_second_compute_time": (
            n / chunk_compute_seconds if chunk_compute_seconds > 0 else None
        ),
        "peak_gpu_allocated_bytes": max(allocated_peaks) if allocated_peaks else None,
        "peak_gpu_reserved_bytes": max(reserved_peaks) if reserved_peaks else None,
        "peak_process_rss_bytes": max(cpu_highwater) if cpu_highwater else None,
        "attempt_history": attempts,
        "candidate_order_sha256": identity["candidate_hashes_sha256"],
        "score_sha256": finalized["scores_sha256"],
        "raw_score_matrix_sha256": raw_matrix_sha256,
        "score_path": str(final_score),
        "metadata_path": str(final_meta),
        "raw_score_matrix_path": str(raw_matrix_path),
        "provenance": dict(provenance),
    }
    _write_json_atomic(out / "run_summary.json", run_summary)
    current_attempt.update(
        {
            "status": "complete",
            "finished_at_utc": completed_at_utc,
            "invocation_elapsed_seconds": invocation_elapsed,
            "chunks_computed": current_attempt["chunks_computed"],
            "chunks_reused": current_attempt["chunks_reused"],
            "completed_candidates": n,
        }
    )
    run_status.update({"updated_at_utc": completed_at_utc, "status": "complete"})
    _write_json_atomic(status_path, run_status)
    return {
        "scores": final,
        "manifest": identity,
        "chunks": entries,
        "score_path": str(final_score),
        "metadata_path": str(final_meta),
        "raw_score_matrix_path": str(raw_matrix_path),
        "raw_score_matrix_sha256": raw_matrix_sha256,
        "run_summary": run_summary,
    }
