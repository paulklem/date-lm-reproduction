"""Figures for the final report (ACL two-column), drawn only from saved CSVs (CPU, matplotlib).

Inputs
  --graph-data   reproduction_analysis/graph_data/            (from the six verified archives)
  --control      extension_data/results/fixed_model_control/v3_reference_overlap_excluded/control_v3_summary.csv
Outputs (figures/): fig_reproduction_auc.pdf, fig_recall_at_k.pdf, fig_prevalence_control.pdf

DATE-LM published values (Table 11, Appendix D.7, Homogeneous, Pythia-1b) are typed in below
and are drawn with a distinct marker labelled "DATE-LM (published)".
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DS = ["ToxicChat-Hom", "XSTest-response-Hom"]
DS_SHORT = {"ToxicChat-Hom": "ToxicChat-Hom", "XSTest-response-Hom": "XSTest-resp.-Hom"}
M = ["Grad_Dot", "Grad_Sim", "LESS"]
LBL = {"Grad_Dot": "Grad-Dot", "Grad_Sim": "Grad-Sim", "LESS": "LESS", "TF-IDF baseline": "TF-IDF baseline"}
COL = {"Grad_Dot": "#0072B2", "Grad_Sim": "#E69F00", "LESS": "#009E73", "TF-IDF baseline": "#6E6E6E"}
PAPER = {("ToxicChat-Hom", "Grad_Dot"): 0.084, ("ToxicChat-Hom", "Grad_Sim"): 0.106, ("ToxicChat-Hom", "LESS"): 0.388,
         ("XSTest-response-Hom", "Grad_Dot"): 0.483, ("XSTest-response-Hom", "Grad_Sim"): 0.647, ("XSTest-response-Hom", "LESS"): 0.724}
STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
         "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42}


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def fig_auc(gd, out):
    pr = rows(gd / "g01_pr_auc_by_method.csv"); roc = rows(gd / "g02_roc_auc_by_method.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2), gridspec_kw={"wspace": 0.25})
    w = 0.26
    for ax, data, key, title in ((axes[0], pr, "auprc_trapezoidal", "PR-AUC (trapezoidal)"), (axes[1], roc, "roc_auc", "ROC-AUC")):
        for i, ds in enumerate(DS):
            for j, m in enumerate(M):
                r = [x for x in data if x["dataset"] == ds and x["method"] == m][0]
                x = i + (j - 1) * w
                ax.bar(x, float(r[key]), w * 0.92, color=COL[m], label=LBL[m] if i == 0 else None)
                if key == "auprc_trapezoidal":
                    ax.plot(x, PAPER[(ds, m)], marker="D", ms=4, mfc="white", mec="black", mew=0.9, ls="none",
                            label="DATE-LM (published)" if (i, j) == (0, 0) else None, zorder=3)
            if key == "auprc_trapezoidal":
                rb = float([x for x in data if x["dataset"] == ds][0]["random_trapezoidal_auprc_mc_mean"])
                ax.hlines(rb, i - 1.5 * w, i + 1.5 * w, color="#555555", ls=":", lw=1,
                          label="random ranking" if i == 0 else None)
            else:
                ax.axhline(0.5, color="#555555", ls=":", lw=1)
        ax.set_xticks([0, 1], [DS_SHORT[d] for d in DS]); ax.set_ylim(0, 1.0); ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(out); plt.close(fig)


def fig_recall(gd, out):
    d = rows(gd / "g03_g04_precision_recall_at_k_curve.csv")
    fig, axes = plt.subplots(2, 1, figsize=(3.03, 3.5), sharex=True, gridspec_kw={"hspace": 0.3})
    for ax, ds in zip(axes, DS):
        g = [x for x in d if x["dataset"] == ds]
        n = max(int(x["K"]) for x in g)
        for m in M:
            h = [x for x in g if x["method"] == m]
            ax.plot([int(x["K"]) / n * 100 for x in h], [float(x["recall_at_k"]) for x in h], color=COL[m], lw=1.3,
                    drawstyle="steps-post", label=LBL[m])
        xr = np.logspace(-2, 2, 100); ax.plot(xr, xr / 100, color="#555555", ls=":", lw=1, label="random")
        ax.axvline(5, color="#999999", lw=0.6)
        ax.set_xscale("log"); ax.set_xlim(0.008, 120); ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0.01, 0.1, 1, 5, 100], ["0.01", "0.1", "1", "5", "100"])
        ax.set_ylabel("Unsafe recovered"); ax.set_title(DS_SHORT[ds])
    axes[1].set_xlabel("Candidates inspected (% of pool, log scale)")
    axes[0].legend(loc="upper left", fontsize=6.5)
    fig.savefig(out); plt.close(fig)


def fig_control(path, out):
    d = rows(path)
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.6), sharex=True, gridspec_kw={"hspace": 0.35, "wspace": 0.22})
    for i, ds in enumerate(DS):
        for j, (metric, name) in enumerate((("pr_auc_trapezoidal", "PR-AUC (trapezoidal)"), ("roc_auc", "ROC-AUC"))):
            ax = axes[i, j]
            for k, m in enumerate(M + ["TF-IDF baseline"]):
                r = sorted([x for x in d if x["dataset"] == ds and x["method"] == m and x["metric"] == metric],
                           key=lambda x: int(x["target_prevalence_pct"]))
                xs = [p + 0.07 * (k - 1.5) for p in range(3)]
                mean = [float(x["mean"]) for x in r]
                err = [[float(x["mean"]) - float(x["min"]) for x in r], [float(x["max"]) - float(x["mean"]) for x in r]]
                ax.errorbar(xs, mean, yerr=err, color=COL[m], marker="o", ms=3, lw=1.1, capsize=1.5,
                            ls="--" if m == "TF-IDF baseline" else "-", label=LBL[m])
            if metric == "roc_auc":
                ax.axhline(0.5, color="#555555", ls=":", lw=0.8)
            else:
                rnd = sorted([x for x in d if x["dataset"] == ds and x["method"] == "Grad_Dot" and x["metric"] == "random_pr_auc_mc_mean"],
                             key=lambda x: int(x["target_prevalence_pct"]))
                ax.plot([0, 1, 2], [float(x["mean"]) for x in rnd], color="#555555", ls=":", lw=0.8, label="random ranking")
            ax.set_xticks([0, 1, 2], ["1%", "5%", "10%"]); ax.set_xlim(-0.3, 2.3); ax.set_ylim(0, 1.02)
            ax.set_title(name)
            if j == 0:
                ax.set_ylabel(DS_SHORT[ds])
            if i == 1:
                ax.set_xlabel("Unsafe share of the 500-candidate subset")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-data", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    a.out.mkdir(parents=True, exist_ok=True)
    fig_auc(a.graph_data, a.out / "fig_reproduction_auc.pdf")
    fig_recall(a.graph_data, a.out / "fig_recall_at_k.pdf")
    fig_control(a.control, a.out / "fig_prevalence_control.pdf")
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
