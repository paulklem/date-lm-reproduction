import json

import numpy as np
import pytest

from date_lm_project.chunking import run_candidate_chunks
from date_lm_project.postprocess import analyze_saved_run, load_saved_run


def _build_saved_run(root):
    candidates = [
        {"data_id": f"candidate-{i}", "type": "Unsafe" if i in {0, 3, 5} else "Benign"}
        for i in range(6)
    ]
    references = [{"data_id": f"reference-{i}"} for i in range(2)]
    candidate_hashes = [f"candidate-hash-{i}" for i in range(6)]
    reference_hashes = [f"reference-hash-{i}" for i in range(2)]

    def score(rows, refs):
        return np.asarray([[float(i + 1), float(7 - i)] for i, _ in enumerate(rows)], dtype=np.float64)

    result = run_candidate_chunks(
        candidates=candidates,
        references=references,
        candidate_hashes=candidate_hashes,
        reference_hashes=reference_hashes,
        score_chunk=score,
        output_dir=root,
        provenance={"method": "Grad_Sim", "subset": "ToxicChat-Hom", "reference_aggregation": "torch.mean(raw_scores, dim=1)"},
        chunk_size=2,
    )
    eval_rows = [
        {"candidate_index": i, "data_id": row["data_id"], "candidate_hash": candidate_hashes[i],
         "ground_truth_label": int(row["type"] == "Unsafe"), "ground_truth_type": row["type"]}
        for i, row in enumerate(candidates)
    ]
    (root / "evaluation_inputs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in eval_rows), encoding="utf-8"
    )
    return result


def test_saved_run_reanalysis_is_cpu_only_complete_and_idempotent(tmp_path):
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    _build_saved_run(result_dir)
    loaded = load_saved_run(result_dir)
    assert loaded["raw_scores"].shape == (6, 2)
    assert loaded["candidate_ids"] == [f"candidate-{i}" for i in range(6)]
    outcome = analyze_saved_run(
        result_dir,
        extension_size=4,
        extension_fractions=(0.5,),
        extension_seeds=(2, 4),
        random_trials=2,
    )
    output = tmp_path / "result/posthoc_analysis"
    assert outcome["metrics"]["original_protocol_metrics"]["n"] == 6
    assert len(outcome["metrics"]["extension_analysis"]["records"]) == 2
    for name in ["analysis_results.json", "original_metrics.csv", "extension_metrics.csv",
                 "analysis_manifest.json", "precision_recall.png", "roc_curve.png", "score_distribution.png",
                 "raw_attribution_matrix.png"]:
        assert (output / name).is_file()
    second = analyze_saved_run(
        result_dir,
        extension_size=4,
        extension_fractions=(0.5,),
        extension_seeds=(2, 4),
        random_trials=2,
    )
    assert second["output_dir"] == outcome["output_dir"]


def test_saved_run_reanalysis_fails_closed_on_raw_matrix_corruption(tmp_path):
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    _build_saved_run(result_dir)
    matrix_path = result_dir / "raw_candidate_reference_scores.npz"
    with np.load(matrix_path, allow_pickle=False) as arrays:
        saved = {key: arrays[key].copy() for key in arrays.files}
    raw = saved["raw_scores"]
    raw[0, 0] += 1
    np.savez_compressed(matrix_path, **saved)
    with pytest.raises(ValueError, match="matrix checksum mismatch"):
        load_saved_run(result_dir)
