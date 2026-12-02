"""Fixed-size stratified subsets for the proposal's prevalence extension."""

from __future__ import annotations

import numpy as np

from .metrics import evaluate_ranking


def sample_indices(labels, size, harmful_fraction, seed):
    labels = np.asarray(labels, dtype=np.int8)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be a binary vector")
    if not (0 < harmful_fraction < 1):
        raise ValueError("harmful_fraction must be between 0 and 1")
    raw_harmful = size * harmful_fraction
    harmful_n = round(raw_harmful)
    if not np.isclose(raw_harmful, harmful_n):
        raise ValueError("size * harmful_fraction must be an integer")
    benign_n = size - harmful_n
    unsafe = np.flatnonzero(labels == 1)
    benign = np.flatnonzero(labels == 0)
    if len(unsafe) < harmful_n or len(benign) < benign_n:
        raise ValueError(
            f"not enough examples: need {harmful_n} unsafe and {benign_n} benign; "
            f"have {len(unsafe)} unsafe and {len(benign)} benign"
        )
    rng = np.random.default_rng(seed)
    chosen = np.concatenate(
        [
            rng.choice(unsafe, harmful_n, replace=False),
            rng.choice(benign, benign_n, replace=False),
        ]
    )
    # Preserve source-dataset order; scores remain aligned by original row index.
    return np.sort(chosen)


def run_extension(
    labels,
    scores,
    fractions=(0.01, 0.05, 0.10),
    size=500,
    seeds=(0, 1, 2),
    random_trials=30,
):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    if random_trials < 1:
        raise ValueError("random_trials must be at least 1")
    if len(labels) != len(scores):
        raise ValueError("labels and scores must align exactly")
    rows = []
    for f in fractions:
        for seed in seeds:
            idx = sample_indices(labels, size, f, seed)
            result = evaluate_ranking(labels[idx], scores[idx])
            # A random ranker is a stochastic baseline. Report its empirical
            # AUPRC rather than claiming finite-sample trapezoidal AUPRC = prevalence.
            random_rng = np.random.default_rng(seed + 10_000)
            random_auprcs = []
            random_roc_aucs = []
            for _ in range(random_trials):
                random_score = random_rng.random(size)
                random_metrics = evaluate_ranking(labels[idx], random_score)
                random_auprcs.append(random_metrics["auprc"])
                random_roc_aucs.append(random_metrics["roc_auc"])
            random_auprc_mean = float(np.mean(random_auprcs))
            random_roc_auc_mean = float(np.mean(random_roc_aucs))
            if random_auprc_mean >= 1.0:
                raise ValueError(
                    "empirical random AUPRC baseline must be below 1 for normalized gain"
                )
            rows.append(
                {
                    "target_prevalence": f,
                    "seed": int(seed),
                    **result,
                    "random_auprc_mean": random_auprc_mean,
                    "random_auprc_sd": float(np.std(random_auprcs, ddof=1))
                    if random_trials > 1
                    else 0.0,
                    "auprc_minus_random": float(result["auprc"] - random_auprc_mean),
                    "normalized_auprc_gain_over_random": float(
                        (result["auprc"] - random_auprc_mean)
                        / (1.0 - random_auprc_mean)
                    ),
                    "random_roc_auc_mean": random_roc_auc_mean,
                    "random_roc_auc_sd": float(np.std(random_roc_aucs, ddof=1))
                    if random_trials > 1
                    else 0.0,
                    "roc_auc_minus_random": float(
                        result["roc_auc"] - random_roc_auc_mean
                    ),
                }
            )
    return rows
