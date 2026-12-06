"""ToxicChat reproduction metrics with and without the reference-overlap candidates (CPU only).

Reads the verified candidate rankings (reproduction_analysis/tables/candidate_rankings_all_experiments.csv)
and the frozen overlap list (extension_data/audits/reference_overlap_v1/exclusion_list_final.json).
Writes: trapezoidal PR-AUC, ROC-AUC, and the number of overlap candidates in each method's top 10.

Usage: python -I overlap_sensitivity.py <candidate_rankings.csv> <exclusion_list_final.json> <out.csv>
"""
import csv
import json
import sys

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def trap(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p))


def main(rank_csv, excl_json, out):
    excl = set(json.load(open(excl_json, encoding="utf-8"))["datasets"]["ToxicChat-Hom"]["excluded_ids"])
    rows = [r for r in csv.DictReader(open(rank_csv, encoding="utf-8")) if r["dataset"] == "ToxicChat-Hom"]
    res = []
    for m in ("Grad_Dot", "Grad_Sim", "LESS"):
        g = [r for r in rows if r["method"] == m]
        y = np.array([int(r["label"]) for r in g]); s = np.array([float(r["score"]) for r in g])
        keep = np.array([r["data_id"] not in excl for r in g])
        top10 = sorted(g, key=lambda r: int(r["rank"]))[:10]
        res.append({"dataset": "ToxicChat-Hom", "method": m, "n_overlap_excluded": len(excl),
                    "pr_auc_all": trap(y, s), "pr_auc_without_overlap": trap(y[keep], s[keep]),
                    "roc_auc_all": float(roc_auc_score(y, s)), "roc_auc_without_overlap": float(roc_auc_score(y[keep], s[keep])),
                    "unsafe_in_top10": sum(int(r["label"]) for r in top10),
                    "overlap_candidates_in_top10": sum(r["data_id"] in excl for r in top10)})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    for r in res:
        print(r)


if __name__ == "__main__":
    main(*sys.argv[1:4])
