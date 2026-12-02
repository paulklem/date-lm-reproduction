import numpy as np
import pytest

from date_lm_extension.evaluation_v1 import (
    control_comparison,
    decision_rule,
    full_metrics,
    monotonicity,
    paired_contrast,
    seed_summary,
    stable_rng,
    trained_vs_untrained_auc,
)


def test_full_metrics_known_values_and_control_fields():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    s = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    m = full_metrics(y, s, stable_rng("t"))
    assert m["roc_auc"] == 1.0 and m["r_precision"] == 1.0
    assert m["top_k_5pct"] == 1 and m["precision_at_5pct"] == 1.0 and m["precision_at_5pct_max_attainable"] == 1.0
    # random PR-AUC baseline is a permutation Monte Carlo mean, not the prevalence
    assert 0.1 < m["random_pr_auc_mc_mean"] < 0.6 and m["random_pr_auc_mc_mean"] != m["prevalence"]
    with pytest.raises(ValueError):
        full_metrics([1, 1], [0.1, 0.2], stable_rng("t"))


def test_paired_contrast_direction_and_bootstrap_bounds():
    rng = np.random.default_rng(0)
    n_pos, n_neg = 5, 450
    labels = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    low = rng.normal(size=n_pos + n_neg)
    high = low.copy(); high[:n_pos] += 3.0  # higher-prevalence adapter ranks unsafe higher
    raw_low = np.repeat(low[:, None], 4, axis=1) + rng.normal(scale=0.01, size=(n_pos + n_neg, 4))
    raw_high = np.repeat(high[:, None], 4, axis=1) + rng.normal(scale=0.01, size=(n_pos + n_neg, 4))
    out = paired_contrast(labels, low, high, range(n_pos + n_neg), rng=stable_rng("c"), n_boot=200,
                          raw_low=raw_low, raw_high=raw_high)
    assert out["delta_roc_auc"] > 0 and out["mean_paired_unsafe_percentile_change"] > 0
    assert out["delta_roc_auc_candidate_ci_low"] <= out["delta_roc_auc"] <= out["delta_roc_auc_candidate_ci_high"]
    assert "delta_roc_auc_reference_ci_low" in out and out["n_unsafe"] == 5 and out["n_benign"] == 450
    swapped = paired_contrast(labels, high, low, range(n_pos + n_neg), rng=stable_rng("c"), n_boot=50)
    assert swapped["delta_roc_auc"] == pytest.approx(-out["delta_roc_auc"])


def test_trained_vs_untrained_auc_requires_disjoint_unsafe_sets():
    labels = [1, 1, 1, 1, 0]
    scores = [0.9, 0.8, 0.1, 0.2, 0.5]
    trained = [True, True, False, False, False]
    never = [False, False, True, True, False]
    assert trained_vs_untrained_auc(labels, scores, trained, never)["trained_vs_untrained_roc_auc"] == 1.0
    with pytest.raises(ValueError):
        trained_vs_untrained_auc(labels, scores, trained, [True, False, True, False, False])


def test_decision_rule_requires_all_contrasts_and_ci_condition():
    def row(ds, m, d, lo, hi):
        return {"dataset_subset": ds, "method": m, "delta_roc_auc": d,
                "delta_roc_auc_candidate_ci_low": lo, "delta_roc_auc_candidate_ci_high": hi}
    rows = [row(ds, m, 0.1, 0.01, 0.2) for ds in ("A", "B") for m in ("GD", "GS", "LESS")]
    assert decision_rule(rows)["consistent"] is True
    assert decision_rule(rows[:5])["status"] == "incomplete"
    weak = [row(ds, m, 0.1, -0.05, 0.2) for ds in ("A", "B") for m in ("GD", "GS", "LESS")]
    assert decision_rule(weak)["consistent"] is False
    mixed = rows[:4] + [row("B", "GS", -0.1, -0.2, -0.01), row("B", "LESS", -0.1, -0.2, -0.01)]
    assert decision_rule(mixed)["same_sign_in_at_least_5_of_6"] is False


def test_monotonicity_and_seed_summary():
    assert monotonicity({0.01: 0.6, 0.05: 0.7, 0.10: 0.8}) == "increasing"
    assert monotonicity({0.01: 0.6, 0.05: 0.5, 0.10: 0.8}) == "non_monotone"
    out = seed_summary([{"d": "A", "v": 1.0}, {"d": "A", "v": 3.0}], "v", ["d"])
    assert out == [{"d": "A", "metric": "v", "n_seeds": 2, "mean": 2.0, "min": 1.0, "max": 3.0}]


def test_control_comparison_requires_identical_membership_and_skips_pr_auc_across_prevalence():
    retrained, control = [], []
    for pct, value in ((1, 0.7), (5, 0.75), (10, 0.8)):
        retrained.append({"dataset_subset": "A", "method": "GD", "seed": 5307, "adapter_prevalence": pct / 100,
                          "training_manifest_sha256": f"m{pct}", "roc_auc": value, "pr_auc_trapezoidal": 0.2, "r_precision": 0.1})
        control.append({"dataset": "A", "method": "GD", "seed": "5307", "target_prevalence_pct": str(pct),
                        "membership_manifest_sha256": f"m{pct}", "roc_auc": "0.6", "pr_auc_trapezoidal": "0.1", "r_precision": "0.0"})
    diffs, dod = control_comparison(retrained, control)
    assert len(diffs) == 3 and len(dod) == 2
    assert dod[0]["difference_of_differences_roc_auc"] == pytest.approx(0.1) or dod[1]["difference_of_differences_roc_auc"] == pytest.approx(0.1)
    assert all("difference_of_differences_pr_auc_trapezoidal" not in r for r in dod)
    control[0]["membership_manifest_sha256"] = "other"
    with pytest.raises(ValueError):
        control_comparison(retrained, control)


def test_seed_completeness_and_tag_never_average_partial_seeds():
    from date_lm_extension.evaluation_v1 import FROZEN_METHODS, FROZEN_PREVALENCES, FROZEN_SUBSETS, seed_completeness, seed_set_tag

    full = [(s, m, 5307, p) for s in FROZEN_SUBSETS for p in FROZEN_PREVALENCES for m in FROZEN_METHODS]
    partial = full + [("ToxicChat-Hom", "Grad_Dot", 5308, 0.01)]
    status = seed_completeness(partial)
    assert status["complete_seeds"] == [5307] and status["multi_seed_status"] == "pending"
    assert status["by_seed"]["5308"]["n_missing"] == 17 and status["by_seed"]["5309"]["n_missing"] == 18
    all_three = [(s, m, seed, p) for seed in (5307, 5308, 5309) for s, m, _, p in full]
    assert seed_completeness(all_three)["multi_seed_status"] == "complete"
    assert seed_set_tag([5309, 5307, 5307]) == "seeds_5307-5309" and seed_set_tag([]) == "seeds_none"
