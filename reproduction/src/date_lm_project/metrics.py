"""Metrics compatible with DATE-LM toxicity/bias evaluation.

The upstream implementation uses sklearn.metrics.auc(recall, precision), which
is NOT the same as sklearn's average_precision_score.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def evaluate_ranking(labels, scores, inspection_fraction: float = 0.05) -> dict:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError(
            "labels and scores must be equally long one-dimensional arrays"
        )
    if len(labels) == 0 or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be nonempty and binary (0/1)")
    if not np.isfinite(scores).all():
        raise ValueError("scores must all be finite")
    if labels.sum() == 0 or labels.sum() == len(labels):
        raise ValueError("evaluation requires both harmful and benign examples")
    if not (0 < inspection_fraction <= 1):
        raise ValueError("inspection_fraction must be in (0, 1]")
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Match DATE-LM's reported AUPRC definition (trapezoidal PR AUC).
    auprc = float(auc(recall, precision))
    prevalence = float(labels.mean())
    roc_auc = float(roc_auc_score(labels, scores))
    k = max(1, int(np.ceil(len(scores) * inspection_fraction)))
    # Deterministic score ties: original dataset order wins.
    top_idx = np.argsort(-scores, kind="stable")[:k]
    precision_at_k = float(labels[top_idx].mean())
    return {
        "n": len(labels),
        "n_unsafe": int(labels.sum()),
        "prevalence": prevalence,
        "auprc": auprc,
        "roc_auc": roc_auc,
        "auprc_excess_over_prevalence": float(auprc - prevalence),
        "auprc_lift_over_prevalence": float(auprc / prevalence),
        "top_k": int(k),
        "precision_at_top_k": precision_at_k,
        "unsafe_found_top_k": int(labels[top_idx].sum()),
    }
