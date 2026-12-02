import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from date_lm_project.cli import main as cli_main
from date_lm_project.extension import run_extension, sample_indices
from date_lm_project.metrics import evaluate_ranking
from date_lm_project.provenance import ordered_fingerprints, validate_score_alignment
from date_lm_project.upstream_imports import activate_upstream_dattri


def test_perfect_ranking():
    m = evaluate_ranking([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 0.5)
    assert m["auprc"] == pytest.approx(1.0)
    assert m["precision_at_top_k"] == pytest.approx(1.0)


def test_misalignment_rejected():
    with pytest.raises(ValueError):
        evaluate_ranking([0, 1], [0.2])


def test_score_length_alignment_rejected():
    with pytest.raises(ValueError, match="Score/data count mismatch"):
        validate_score_alignment([{"id": "a"}, {"id": "b"}], [0.1])


def test_row_order_checked_against_ordered_fingerprints():
    rows = [{"id": "first", "type": "Benign"}, {"id": "second", "type": "Unsafe"}]
    manifest = ordered_fingerprints(rows)
    validate_score_alignment(rows, [0.1, 0.9], manifest)
    with pytest.raises(ValueError, match="Row-order/content mismatch"):
        validate_score_alignment(rows[::-1], [0.9, 0.1], manifest)


def test_cli_rejects_reordered_rows_from_manifest(tmp_path):
    original = [{"id": "benign", "type": "Benign"}, {"id": "unsafe", "type": "Unsafe"}]
    manifest = {
        "datasets": {
            "ToxicChat-Hom": {"train_record_hashes": ordered_fingerprints(original)}
        }
    }
    train_path = tmp_path / "ToxicChat-Hom_train.jsonl"
    train_path.write_text(
        "".join(json.dumps(r) + "\n" for r in original[::-1]), encoding="utf-8"
    )
    score_path = tmp_path / "scores.json"
    score_path.write_text("[0.8, 0.9]", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Row-order/content mismatch"):
        cli_main(
            [
                "--train",
                str(train_path),
                "--scores",
                str(score_path),
                "--manifest",
                str(manifest_path),
                "--mode",
                "reproduction",
                "--output",
                str(tmp_path / "out.csv"),
            ]
        )


def test_pinned_upstream_dattri_wins_over_preloaded_module(tmp_path, monkeypatch):
    package = tmp_path / "DATE-LM" / "dattri"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("PINNED_SOURCE = True\n", encoding="utf-8")
    conflicting = ModuleType("dattri")
    conflicting.__file__ = str(tmp_path / "site-packages" / "dattri" / "__init__.py")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "dattri", conflicting)
    imported = activate_upstream_dattri(package.parent)
    assert imported.PINNED_SOURCE is True
    assert Path(imported.__file__).resolve().is_relative_to(package.resolve())


def test_higher_score_ranks_unsafe_as_positive():
    # DATE-LM's toxicity score convention: unsafe is positive and higher scores rank first.
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.95, 0.80, 0.20, 0.10])
    result = evaluate_ranking(labels, scores, inspection_fraction=0.25)
    assert result["unsafe_found_top_k"] == 1
    assert result["precision_at_top_k"] == 1.0


def test_auprc_matches_official_trapezoidal_definition():
    labels = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    precision, recall, _ = precision_recall_curve(labels, scores)
    expected = auc(recall, precision)
    assert evaluate_ranking(labels, scores)["auprc"] == pytest.approx(expected)


def test_roc_auc_and_prevalence_adjustments():
    labels = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    result = evaluate_ranking(labels, scores)
    assert result["roc_auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert result["auprc_excess_over_prevalence"] == pytest.approx(
        result["auprc"] - 0.5
    )
    assert result["auprc_lift_over_prevalence"] == pytest.approx(result["auprc"] / 0.5)


def test_sampling_fixed_size_and_prevalence():
    labels = np.array([1] * 97 + [0] * 10000)
    for fraction in (0.01, 0.05, 0.10):
        idx = sample_indices(labels, 500, fraction, seed=42)
        assert len(idx) == 500
        assert sum(labels[idx]) == round(500 * fraction)
        assert np.array_equal(idx, sample_indices(labels, 500, fraction, seed=42))


def test_extension_rows():
    labels = np.array([1] * 66 + [0] * 10000)
    scores = np.arange(len(labels), 0, -1)
    rows = run_extension(labels, scores, seeds=(1, 2, 3), random_trials=3)
    assert len(rows) == 9
    assert rows[0]["n"] == 500
    assert "roc_auc_minus_random" in rows[0]
    assert "normalized_auprc_gain_over_random" in rows[0]
    assert rows[0]["normalized_auprc_gain_over_random"] == pytest.approx(
        (rows[0]["auprc"] - rows[0]["random_auprc_mean"])
        / (1 - rows[0]["random_auprc_mean"])
    )


def test_insufficient_harmful_examples():
    with pytest.raises(ValueError):
        sample_indices([1] * 4 + [0] * 1000, 500, 0.10, 0)
