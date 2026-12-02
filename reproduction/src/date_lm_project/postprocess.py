"""CPU-only analysis of saved DATE-LM attribution outputs."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
from io import BytesIO
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .extension import run_extension
from .metrics import evaluate_ranking


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different analysis output: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Preserving stale partial analysis file: {temporary}")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _write_figure_once(fig, path: Path, *, dpi: int = 180) -> None:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, metadata={"Software": "date-lm-reproduction"})
    _write_once(path, buffer.getvalue())


def load_saved_run(result_dir: str | Path) -> dict[str, Any]:
    """Load and integrity-check a complete run without importing Torch or DATE-LM."""
    root = Path(result_dir).resolve()
    required = [
        "chunk_manifest.json",
        "scores.json",
        "scores_metadata.json",
        "raw_candidate_reference_scores.npz",
        "run_status.json",
        "run_summary.json",
        "evaluation_inputs.jsonl",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete saved run at {root}; missing {missing}")
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "scores_metadata.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or summary.get("status") != "complete" or metadata.get("status") != "complete":
        raise ValueError("Saved run is not marked complete in status, summary, and score metadata")

    score_values = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    scores = np.asarray(score_values, dtype=float)
    rows = [json.loads(line) for line in (root / "evaluation_inputs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    expected_indices = list(range(n))
    indices = [int(row["candidate_index"]) for row in rows]
    ids = [str(row["data_id"]) for row in rows]
    candidate_hashes = [str(row["candidate_hash"]) for row in rows]
    labels = np.asarray([int(row["ground_truth_label"]) for row in rows], dtype=np.int8)
    if not n or indices != expected_indices or len(set(ids)) != n or scores.shape != (n,):
        raise ValueError("Saved labels, IDs, indices, and scores do not align in original order")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Saved labels or scores contain invalid values")
    if ids != metadata.get("candidate_data_ids") or indices != metadata.get("candidate_indices") or candidate_hashes != metadata.get("candidate_hashes"):
        raise ValueError("Evaluation inputs do not match the saved score ordering metadata")
    if _canonical_sha256(score_values) != metadata.get("scores_sha256"):
        raise ValueError("Aggregated score digest does not match scores_metadata.json")

    with np.load(root / "raw_candidate_reference_scores.npz", allow_pickle=False) as stored:
        raw_scores = stored["raw_scores"].copy()
        raw_indices = stored["candidate_indices"].astype(int).tolist()
        raw_ids = stored["candidate_data_ids"].astype(str).tolist()
        raw_hashes = stored["candidate_hashes"].astype(str).tolist()
        reference_ids = stored["reference_data_ids"].astype(str).tolist()
        reference_hashes = stored["reference_hashes"].astype(str).tolist()
    if raw_scores.shape != tuple(metadata.get("raw_score_matrix_shape", [])):
        raise ValueError("Raw candidate-reference matrix shape differs from score metadata")
    if hashlib.sha256(raw_scores.tobytes(order="C")).hexdigest() != metadata.get("raw_score_matrix_sha256"):
        raise ValueError("Raw candidate-reference matrix checksum mismatch")
    if raw_indices != expected_indices or raw_ids != ids or raw_hashes != candidate_hashes:
        raise ValueError("Raw score matrix candidate ordering/IDs/hashes do not match evaluation inputs")
    if reference_ids != metadata.get("reference_data_ids") or reference_hashes != metadata.get("reference_hashes"):
        raise ValueError("Raw matrix reference IDs/hashes do not match score metadata")

    chunk_manifest = json.loads((root / "chunk_manifest.json").read_text(encoding="utf-8"))
    expected_start = 0
    chunk_raw_parts = []
    aggregate_parts = []
    chunk_files = sorted(root.glob("chunk_[0-9][0-9][0-9][0-9][0-9].json"))
    if not chunk_files:
        raise ValueError("No completed per-chunk metadata files found")
    for meta_path in chunk_files:
        chunk_no = int(meta_path.stem.split("_")[1])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrays_path = meta_path.with_suffix(".npz")
        if not arrays_path.is_file() or meta.get("status") != "complete":
            raise ValueError(f"Chunk {chunk_no} is incomplete")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            chunk_indices = arrays["candidate_indices"].astype(int).tolist()
            chunk_raw = arrays["raw_scores"].copy()
            chunk_agg = arrays["aggregated_scores"].copy()
            chunk_ids = arrays["data_ids"].astype(str).tolist()
            chunk_hashes = arrays["candidate_hashes"].astype(str).tolist()
            chunk_ref_ids = arrays["reference_data_ids"].astype(str).tolist()
        if chunk_indices != list(range(expected_start, expected_start + len(chunk_indices))):
            raise ValueError(f"Chunk {chunk_no} is out of source order")
        if chunk_ids != ids[expected_start:expected_start + len(chunk_ids)] or chunk_hashes != candidate_hashes[expected_start:expected_start + len(chunk_hashes)]:
            raise ValueError(f"Chunk {chunk_no} candidate identity mismatch")
        if chunk_ref_ids != reference_ids or meta.get("reference_hashes") != reference_hashes:
            raise ValueError(f"Chunk {chunk_no} reference identity mismatch")
        if not np.array_equal(chunk_raw, raw_scores[expected_start:expected_start + len(chunk_ids)]):
            raise ValueError(f"Chunk {chunk_no} raw values differ from the assembled full matrix")
        if not np.array_equal(chunk_agg, scores[expected_start:expected_start + len(chunk_ids)]):
            raise ValueError(f"Chunk {chunk_no} aggregate values differ from final scores")
        chunk_raw_parts.append(chunk_raw)
        aggregate_parts.append(chunk_agg)
        expected_start += len(chunk_indices)
    if expected_start != n or not np.array_equal(np.concatenate(chunk_raw_parts), raw_scores) or not np.array_equal(np.concatenate(aggregate_parts), scores):
        raise ValueError("Chunks do not reconstruct the complete raw and aggregated score arrays")
    return {
        "root": root,
        "scores": scores,
        "raw_scores": raw_scores,
        "labels": labels,
        "rows": rows,
        "candidate_ids": ids,
        "candidate_hashes": candidate_hashes,
        "reference_ids": reference_ids,
        "reference_hashes": reference_hashes,
        "metadata": metadata,
        "summary": summary,
        "chunk_manifest": chunk_manifest,
    }


def analyze_saved_run(
    result_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    extension_size: int = 500,
    extension_fractions=(0.01, 0.05, 0.10),
    extension_seeds=(0, 1, 2),
    random_trials: int = 30,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Recompute metrics, extension comparisons, tables, and figures from files only."""
    run = load_saved_run(result_dir)
    root = Path(output_dir).resolve() if output_dir else run["root"] / "posthoc_analysis"
    root.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_ranking(run["labels"], run["scores"])
    original = {key: metrics[key] for key in ("n", "n_unsafe", "prevalence", "auprc", "top_k", "precision_at_top_k", "unsafe_found_top_k")}
    comparisons = {key: metrics[key] for key in ("roc_auc", "auprc_excess_over_prevalence", "auprc_lift_over_prevalence")}
    extension = run_extension(
        run["labels"], run["scores"], fractions=extension_fractions,
        size=extension_size, seeds=extension_seeds, random_trials=random_trials,
    )
    result = {
        "status": "recomputed_from_saved_artifacts_cpu_only",
        "source_result_dir": str(run["root"]),
        "candidate_count": len(run["scores"]),
        "reference_count": len(run["reference_ids"]),
        "candidate_order_sha256": run["metadata"]["provenance"].get("candidate_order_sha256", run["chunk_manifest"].get("candidate_hashes_sha256")),
        "raw_matrix_sha256": run["metadata"]["raw_score_matrix_sha256"],
        "aggregation": run["metadata"]["aggregation"],
        "original_protocol_metrics": original,
        "extension_comparison_metrics": comparisons,
        "extension_analysis": {
            "size": extension_size,
            "fractions": list(extension_fractions),
            "seeds": list(extension_seeds),
            "random_trials": random_trials,
            "records": extension,
        },
    }
    result_bytes = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_once(root / "analysis_results.json", result_bytes)
    fields = list(metrics)
    from io import StringIO
    summary_csv = StringIO(newline="")
    writer = csv.DictWriter(summary_csv, fieldnames=fields)
    writer.writeheader(); writer.writerow(metrics)
    _write_once(root / "original_metrics.csv", summary_csv.getvalue().encode("utf-8"))
    if extension:
        extension_csv = StringIO(newline="")
        writer = csv.DictWriter(extension_csv, fieldnames=list(extension[0]))
        writer.writeheader(); writer.writerows(extension)
        _write_once(root / "extension_metrics.csv", extension_csv.getvalue().encode("utf-8"))
    analysis_manifest = {
        "status": "complete",
        "mode": "cpu_postprocessing_no_model_load",
        "source_scores_sha256": _sha256(run["root"] / "scores.json"),
        "source_raw_matrix_sha256": run["metadata"]["raw_score_matrix_sha256"],
        "source_evaluation_inputs_sha256": _sha256(run["root"] / "evaluation_inputs.jsonl"),
        "parameters": {"extension_size": extension_size, "extension_fractions": list(extension_fractions), "extension_seeds": list(extension_seeds), "random_trials": random_trials},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": {
            name: (importlib.metadata.version(name) if importlib.metadata.packages_distributions().get(module) else None)
            for name, module in (("numpy", "numpy"), ("scikit-learn", "sklearn"), ("matplotlib", "matplotlib"))
        },
        "analysis_source_sha256": {
            "postprocess.py": _sha256(Path(__file__)),
            "metrics.py": _sha256(Path(__file__).with_name("metrics.py")),
            "extension.py": _sha256(Path(__file__).with_name("extension.py")),
        },
        "metrics": metrics,
        "outputs": {},
    }
    if make_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
        precision, recall, _ = precision_recall_curve(run["labels"], run["scores"])
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(recall, precision, label=f"PR AUC={metrics['auprc']:.4f}")
        ax.axhline(metrics["prevalence"], linestyle="--", color="gray", label=f"Prevalence={metrics['prevalence']:.4f}")
        ax.set(xlabel="Recall", ylabel="Precision", title="DATE-LM original-order precision-recall")
        ax.legend(); fig.tight_layout()
        _write_figure_once(fig, root / "precision_recall.png"); plt.close(fig)
        false_positive_rate, true_positive_rate, _ = roc_curve(run["labels"], run["scores"])
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(false_positive_rate, true_positive_rate, label=f"ROC AUC={metrics['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
        ax.legend(); fig.tight_layout()
        _write_figure_once(fig, root / "roc_curve.png"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.hist(run["scores"][run["labels"] == 0], bins=40, alpha=0.65, label="Benign")
        ax.hist(run["scores"][run["labels"] == 1], bins=40, alpha=0.65, label="Unsafe")
        ax.set(xlabel="Aggregated DATE-LM score", ylabel="Candidate count", title="Scores by saved ground-truth label")
        ax.legend(); fig.tight_layout()
        _write_figure_once(fig, root / "score_distribution.png"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        image = ax.imshow(run["raw_scores"], aspect="auto", interpolation="nearest", cmap="coolwarm")
        ax.set(xlabel="Reference index (saved order)", ylabel="Candidate index (saved order)", title="Raw candidate-reference attribution matrix")
        fig.colorbar(image, ax=ax, label="Raw attribution score"); fig.tight_layout()
        _write_figure_once(fig, root / "raw_attribution_matrix.png"); plt.close(fig)
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "analysis_manifest.json":
            analysis_manifest["outputs"][path.name] = {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
    _write_once(root / "analysis_manifest.json", (json.dumps(analysis_manifest, indent=2) + "\n").encode("utf-8"))
    return {"output_dir": str(root), "metrics": result, "manifest": analysis_manifest}
