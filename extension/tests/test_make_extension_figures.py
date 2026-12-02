"""The figure script reads saved analysis outputs only; multi-seed output appears only for complete seeds.

All numbers here are synthetic and live in a temporary folder; nothing is written near real results.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "reproduction" / "src")]
pytest.importorskip("matplotlib")

from date_lm_extension.evaluation_v1 import FROZEN_METHODS, FROZEN_PREVALENCES, FROZEN_SUBSETS, seed_completeness, seed_set_tag  # noqa: E402


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def _fake_outputs(results: Path, seeds: list[int], partial_seed: int | None = None) -> str:
    keys = [(s, m, seed, p) for seed in seeds for s in FROZEN_SUBSETS for p in FROZEN_PREVALENCES for m in FROZEN_METHODS]
    if partial_seed:
        keys.append(("ToxicChat-Hom", "Grad_Dot", partial_seed, 0.01))
    tag = seed_set_tag([k[2] for k in keys])
    ev, off = results / tag / "retrained_evaluation_v1_prespecified", results / tag / "official_date_lm_evaluation_v1"
    metrics, official, tvu, contrasts = [], [], [], []
    for s, m, seed, p in keys:
        for view in (f"full_training_set_{int(p * 100):02d}pct", "shared_core_all_arms"):
            metrics.append({"dataset_subset": s, "method": m, "seed": seed, "adapter_prevalence": p, "evaluation_view": view,
                            "n_unsafe": int(500 * p), "roc_auc": 0.6, "r_precision": 0.2, "random_pr_auc_mc_mean": p + 0.005})
        official.append({"dataset_subset": s, "seed": seed, "adapter_prevalence": p, "method": m, "official_date_lm_auprc": 2 * p})
        tvu.append({"dataset_subset": s, "method": m, "seed": seed, "adapter_prevalence": p, "trained_vs_untrained_roc_auc": 0.2})
    for s in FROZEN_SUBSETS:
        for m in FROZEN_METHODS:
            for seed in seeds:
                for oc, view in (("primary", "shared_core_all_arms"), ("key_secondary", "shared_core_05_10")):
                    contrasts.append({"dataset_subset": s, "method": m, "seed": seed, "outcome": oc, "contrast": "10%-1%", "evaluation_view": view,
                                      "delta_roc_auc": -0.1, "delta_roc_auc_candidate_ci_low": -0.3, "delta_roc_auc_candidate_ci_high": 0.1,
                                      "delta_roc_auc_reference_ci_low": -0.2, "delta_roc_auc_reference_ci_high": 0.0})
    _write(ev / "full_metrics_by_view.csv", metrics); _write(off / "official_auprc_by_condition.csv", official)
    _write(ev / "trained_vs_untrained_unsafe.csv", tvu); _write(ev / "paired_contrasts_bootstrap.csv", contrasts)
    _write(ev / "monotonicity_455_core.csv", [{"dataset_subset": "x", "pattern": "y"}])
    _write(ev / "seed_summary_delta_roc_auc.csv", [{"dataset_subset": "ToxicChat-Hom", "method": "LESS", "outcome": "primary",
                                                    "metric": "delta_roc_auc", "n_seeds": len(seeds), "mean": -0.1, "min": -0.2, "max": 0.0}])
    (ev / "decision_rule.json").write_text(json.dumps({"verdict": "synthetic", "applies_to": "test"}))
    (ev / "multi_seed_status.json").write_text(json.dumps(seed_completeness(keys)))
    return tag


def test_pending_until_all_three_seeds_complete_and_then_summary(tmp_path):
    from date_lm_extension.figures import main

    tag = _fake_outputs(tmp_path / "r1", [5307], partial_seed=5308)
    assert main(["--evaluation", str(tmp_path / "r1")]) == 0
    out = tmp_path / "r1" / tag
    assert (out / "MULTI_SEED_PENDING.md").is_file() and "5308: pending (17 of 18" in (out / "MULTI_SEED_PENDING.md").read_text()
    manifest = json.loads((out / "figure_manifest.json").read_text())
    assert manifest["seeds_plotted"] == [5307] and len(manifest["figures"]) == 4  # partial seed never plotted

    tag3 = _fake_outputs(tmp_path / "r3", [5307, 5308, 5309])
    assert main(["--evaluation", str(tmp_path / "r3")]) == 0
    out3 = tmp_path / "r3" / tag3
    assert not (out3 / "MULTI_SEED_PENDING.md").exists()
    assert "Multi-seed summary" in (out3 / "EXTENSION_RESULTS.md").read_text()
    assert json.loads((out3 / "figure_manifest.json").read_text())["seeds_plotted"] == [5307, 5308, 5309]
