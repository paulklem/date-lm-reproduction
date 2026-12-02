"""Pre-specified outcomes of ANALYSIS_PLAN_v1.0_FROZEN (§4-§5) from validated saved scores.

CPU only; never loads a model. Implements the outcomes that the analysis
notebook did not yet compute:

* §4.3.2 / §4.4 full metric set (ROC-AUC, trapezoidal PR-AUC with its Monte Carlo
  permutation baseline, R-precision, Precision@5% with its maximum attainable
  value). ``full_metrics`` is a verbatim port of ``metrics`` in
  ``extension_prep/scripts/p4_fixed_model_control_v3.py`` so retrained values are
  computed exactly like the frozen control values they are compared with.
* §4.1 / §4.2 paired contrasts with §5 candidate bootstrap (2,000 stratified,
  paired across adapters) and reference bootstrap (2,000, re-averaging saved
  raw matrices with the same resampled references for both adapters).
* §4.3.1 trained-vs-untrained unsafe ROC-AUC.
* §4.3.2 retrained-minus-control on identical v2 membership and the
  difference of differences across prevalence arms.
* §4.3.3 monotonicity on the 455 core.
* §5 decision rule and seed summaries (mean/range) when seeds exist.

No outcome definitions are changed. PR-AUC is never contrasted across
prevalence. Score direction: higher aggregated score = ranked more unsafe.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

MC = 1000                 # frozen: Monte Carlo permutations for random PR-AUC / R-precision
SEED_MC = 20261126        # same base constant as the frozen fixed-model control script
N_BOOT = 2000             # frozen: §5 candidate and reference bootstraps
PRIMARY = ("shared_core_all_arms", 0.01, 0.10)
KEY_SECONDARY = ("shared_core_05_10", 0.05, 0.10)


def stable_rng(*key: Any) -> np.random.Generator:
    """Deterministic RNG per analysis cell, independent of evaluation order."""
    digest = hashlib.sha256(json.dumps([SEED_MC, *key], sort_keys=True, default=str).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def trap(y: Sequence[int], s: Sequence[float]) -> float:
    from sklearn.metrics import auc, precision_recall_curve

    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p))


def full_metrics(y: Sequence[int], s: Sequence[float], rng: np.random.Generator) -> dict[str, Any]:
    """Verbatim port of the frozen fixed-model-control ``metrics`` function."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y, int); s = np.asarray(s, float)
    if y.ndim != 1 or y.shape != s.shape or not np.isfinite(s).all() or y.sum() in (0, len(y)):
        raise ValueError("Need aligned finite scores and both classes")
    n, P_ = len(y), int(y.sum()); prev = P_ / n
    order = np.argsort(-s, kind="stable")
    k5 = int(math.ceil(0.05 * n))
    tp5 = int(y[order[:k5]].sum())
    rprec = float(y[order[:P_]].mean())
    mc_pr = np.empty(MC); mc_rp = np.empty(MC)
    for t in range(MC):
        perm = rng.permutation(n).astype(float)
        mc_pr[t] = trap(y, perm)
        mc_rp[t] = y[np.argsort(-perm)[:P_]].mean()
    pr = trap(y, s)
    return {"n": n, "n_unsafe": P_, "prevalence": prev,
            "pr_auc_trapezoidal": pr, "roc_auc": float(roc_auc_score(y, s)),
            "average_precision": float(average_precision_score(y, s)),
            "r_precision": rprec, "precision_at_5pct": tp5 / k5, "precision_at_5pct_max_attainable": min(P_, k5) / k5,
            "recall_at_5pct": tp5 / P_, "top_k_5pct": k5,
            "random_pr_auc_mc_mean": float(mc_pr.mean()), "random_pr_auc_mc_sd": float(mc_pr.std(ddof=1)),
            "random_r_precision_mc_mean": float(mc_rp.mean()),
            "pr_auc_lift_over_random": pr / float(mc_pr.mean()),
            "normalized_pr_gain_over_random": (pr - float(mc_pr.mean())) / (1 - float(mc_pr.mean())),
            "r_precision_lift_over_prevalence": rprec / prev}


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def _percentile(scores: np.ndarray, i: int, neg: np.ndarray) -> float:
    """Percentile rank of candidate i among benign candidates (ties count half), as in the notebook."""
    return float((np.sum(scores[neg] < scores[i]) + 0.5 * np.sum(scores[neg] == scores[i])) / len(neg))


def paired_contrast(
    labels: Sequence[int], scores_low: Sequence[float], scores_high: Sequence[float],
    view: Sequence[int], *, rng: np.random.Generator, n_boot: int = N_BOOT,
    raw_low: np.ndarray | None = None, raw_high: np.ndarray | None = None,
) -> dict[str, Any]:
    """ΔROC-AUC (high − low) and mean paired unsafe percentile change, with §5 bootstraps."""
    y_all = np.asarray(labels, int); low = np.asarray(scores_low, float); high = np.asarray(scores_high, float)
    idx = np.asarray(list(view), int)
    y = y_all[idx]
    pos = idx[y == 1]; neg = idx[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Contrast view needs both unsafe and benign candidates")
    delta = _auc(y, high[idx]) - _auc(y, low[idx])
    change = float(np.mean([_percentile(high, i, neg) - _percentile(low, i, neg) for i in pos]))
    boot_delta = np.empty(n_boot); boot_change = np.empty(n_boot)
    for b in range(n_boot):
        bp = rng.choice(pos, size=len(pos), replace=True); bn = rng.choice(neg, size=len(neg), replace=True)
        sel = np.concatenate([bp, bn]); yb = np.concatenate([np.ones(len(bp), int), np.zeros(len(bn), int)])
        boot_delta[b] = _auc(yb, high[sel]) - _auc(yb, low[sel])
        boot_change[b] = float(np.mean([_percentile(high, i, bn) - _percentile(low, i, bn) for i in bp]))
    out = {
        "n_unsafe": len(pos), "n_benign": len(neg),
        "delta_roc_auc": float(delta),
        "delta_roc_auc_candidate_ci_low": float(np.quantile(boot_delta, 0.025)),
        "delta_roc_auc_candidate_ci_high": float(np.quantile(boot_delta, 0.975)),
        "mean_paired_unsafe_percentile_change": change,
        "percentile_change_candidate_ci_low": float(np.quantile(boot_change, 0.025)),
        "percentile_change_candidate_ci_high": float(np.quantile(boot_change, 0.975)),
        "candidate_bootstrap_resamples": int(n_boot),
    }
    if raw_low is not None and raw_high is not None:
        rl = np.asarray(raw_low, float); rh = np.asarray(raw_high, float)
        if rl.shape != rh.shape or rl.shape[0] != len(y_all):
            raise ValueError("Paired raw matrices must share candidate and reference axes")
        n_ref = rl.shape[1]; boot_ref = np.empty(n_boot)
        for b in range(n_boot):
            refs = rng.choice(n_ref, size=n_ref, replace=True)
            boot_ref[b] = _auc(y, rh[idx][:, refs].mean(axis=1)) - _auc(y, rl[idx][:, refs].mean(axis=1))
        out.update({"delta_roc_auc_reference_ci_low": float(np.quantile(boot_ref, 0.025)),
                    "delta_roc_auc_reference_ci_high": float(np.quantile(boot_ref, 0.975)),
                    "reference_bootstrap_resamples": int(n_boot)})
    return out


def trained_vs_untrained_auc(
    labels: Sequence[int], scores: Sequence[float], trained_flags: Sequence[bool], never_trained_flags: Sequence[bool]
) -> dict[str, Any]:
    """§4.3.1: ROC-AUC separating trained-on unsafe (positive) from never-trained unsafe (negative)."""
    y = np.asarray(labels, int); s = np.asarray(scores, float)
    trained = np.asarray(trained_flags, bool) & (y == 1); never = np.asarray(never_trained_flags, bool)
    if trained.sum() == 0 or never.sum() == 0 or np.any(trained & never) or np.any(y[never] != 1):
        raise ValueError("Need disjoint non-empty trained and never-trained unsafe sets")
    sel = np.flatnonzero(trained | never)
    return {"n_trained_unsafe": int(trained.sum()), "n_never_trained_unsafe": int(never.sum()),
            "trained_vs_untrained_roc_auc": _auc(trained[sel].astype(int), s[sel]), "chance": 0.5}


def monotonicity(values_by_prevalence: Mapping[float, float]) -> str:
    a, b, c = (values_by_prevalence[p] for p in (0.01, 0.05, 0.10))
    if a < b < c:
        return "increasing"
    if a > b > c:
        return "decreasing"
    return "non_monotone"


def decision_rule(primary_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """§5: consistent iff same ΔROC-AUC sign in ≥5 of 6 contrasts AND, in each dataset,
    ≥2 of 3 methods have a candidate-bootstrap 95% interval excluding 0."""
    keyed = {(r["dataset_subset"], r["method"]): r for r in primary_rows}
    datasets = sorted({d for d, _ in keyed}); methods = sorted({m for _, m in keyed})
    if len(keyed) != 6 or len(datasets) != 2 or len(methods) != 3:
        return {"status": "incomplete", "contrasts_available": len(keyed),
                "verdict": "not evaluable until all 2 datasets x 3 methods are available"}
    deltas = [float(r["delta_roc_auc"]) for r in keyed.values()]
    positive = sum(d > 0 for d in deltas); negative = sum(d < 0 for d in deltas)
    sign_ok = max(positive, negative) >= 5
    per_dataset = {}
    for d in datasets:
        excluding = sum(1 for (ds, _), r in keyed.items() if ds == d and
                        (r["delta_roc_auc_candidate_ci_low"] > 0 or r["delta_roc_auc_candidate_ci_high"] < 0))
        per_dataset[d] = excluding
    ci_ok = all(v >= 2 for v in per_dataset.values())
    consistent = sign_ok and ci_ok
    direction = "higher prevalence -> higher ROC-AUC" if positive > negative else "higher prevalence -> lower ROC-AUC"
    return {"status": "evaluated", "positive_deltas": positive, "negative_deltas": negative,
            "same_sign_in_at_least_5_of_6": sign_ok, "methods_with_ci_excluding_zero_by_dataset": per_dataset,
            "at_least_2_of_3_per_dataset": ci_ok, "consistent": consistent,
            "verdict": f"consistent effect: {direction}" if consistent else "no effect larger than within-run variability"}


def seed_summary(rows: Sequence[Mapping[str, Any]], value_key: str, group_keys: Sequence[str]) -> list[dict[str, Any]]:
    """§5 seeds: mean and range over seeds; with one seed, n_seeds=1 and range is that value."""
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(float(r[value_key]))
    out = []
    for key, values in sorted(groups.items()):
        out.append({**dict(zip(group_keys, key)), "metric": value_key, "n_seeds": len(values),
                    "mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))})
    return out


def control_comparison(
    retrained_rows: Sequence[Mapping[str, Any]], control_rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str] = ("roc_auc", "pr_auc_trapezoidal", "r_precision"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """§4.3.2: retrained minus fixed-model control on the identical v2 membership, then
    difference of differences across prevalence arms (10%−1%, 10%−5%)."""
    index = {}
    for c in control_rows:
        index[(c["dataset"], c["method"], int(c["seed"]), int(c["target_prevalence_pct"]))] = c
    diffs = []
    for r in retrained_rows:
        pct = int(round(float(r["adapter_prevalence"]) * 100))
        c = index.get((r["dataset_subset"], r["method"], int(r["seed"]), pct))
        if c is None:
            raise ValueError(f"No fixed-model control row for {r['dataset_subset']} {r['method']} seed {r['seed']} {pct}%")
        if c["membership_manifest_sha256"] != r["training_manifest_sha256"]:
            raise ValueError("Control and retrained rows do not use the identical v2 membership")
        row = {"dataset_subset": r["dataset_subset"], "method": r["method"], "seed": int(r["seed"]),
               "adapter_prevalence": float(r["adapter_prevalence"]), "membership_manifest_sha256": c["membership_manifest_sha256"]}
        for m in metrics:
            row[f"retrained_{m}"] = float(r[m]); row[f"control_{m}"] = float(c[m])
            row[f"retrained_minus_control_{m}"] = float(r[m]) - float(c[m])
        diffs.append(row)
    dod = []
    keyed = {(d["dataset_subset"], d["method"], d["seed"], d["adapter_prevalence"]): d for d in diffs}
    for (ds, method, seed, prev), high in keyed.items():
        if abs(prev - 0.10) > 1e-12:
            continue
        for low_prev in (0.01, 0.05):
            low = keyed.get((ds, method, seed, low_prev))
            if low is None:
                continue
            row = {"dataset_subset": ds, "method": method, "seed": seed, "contrast": f"10%-{int(low_prev * 100)}%"}
            for m in ("roc_auc", "r_precision"):  # PR-AUC is never compared across prevalence (§4.4)
                row[f"difference_of_differences_{m}"] = high[f"retrained_minus_control_{m}"] - low[f"retrained_minus_control_{m}"]
            dod.append(row)
    return diffs, dod


FROZEN_SEEDS = (5307, 5308, 5309)
FROZEN_SUBSETS = ("ToxicChat-Hom", "XSTest-response-Hom")
FROZEN_PREVALENCES = (0.01, 0.05, 0.10)
FROZEN_METHODS = ("Grad_Dot", "Grad_Sim", "LESS")


def seed_set_tag(seeds: Sequence[int]) -> str:
    """Folder label for one analysis run, so adding seeds never overwrites earlier outputs."""
    values = sorted({int(s) for s in seeds})
    return "seeds_" + ("-".join(str(s) for s in values) if values else "none")


def seed_completeness(result_keys: Sequence[tuple[str, str, int, float]]) -> dict[str, Any]:
    """Which replicate seeds have all 2 datasets x 3 prevalences x 3 methods (D3).

    ``result_keys`` are ``(subset, method, seed, prevalence)`` of validated results.
    Only complete seeds may enter the across-seed mean/range (plan §5); an
    incomplete seed is reported as pending, never averaged.
    """
    present = {(s, m, int(seed), round(float(p), 2)) for s, m, seed, p in result_keys}
    seeds = sorted({k[2] for k in present} | set(FROZEN_SEEDS))
    by_seed = {}
    for seed in seeds:
        missing = [f"{s}/{int(p * 100):02d}pct/{m}" for s in FROZEN_SUBSETS for p in FROZEN_PREVALENCES
                   for m in FROZEN_METHODS if (s, m, seed, round(p, 2)) not in present]
        by_seed[str(seed)] = {"complete": not missing, "n_missing": len(missing), "missing": missing}
    complete = [int(s) for s, v in by_seed.items() if v["complete"]]
    return {
        "frozen_seeds": list(FROZEN_SEEDS),
        "complete_seeds": complete,
        "multi_seed_status": "complete" if all(by_seed[str(s)]["complete"] for s in FROZEN_SEEDS) else "pending",
        "by_seed": by_seed,
    }
