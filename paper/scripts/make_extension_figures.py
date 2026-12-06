"""Redraw the two Extension B figures of the final report from the saved three-seed analysis CSVs.

Usage (from paper/ in the repository, or from final_report/ beside it):  python scripts/make_extension_figures.py
Reads  extension/results/evaluation/seeds_5307-5308-5309/retrained_evaluation_v1_prespecified/ of the repository
Writes figures/fig_ext_roc_shared_core.pdf and figures/fig_ext_contrasts.pdf. Nothing is recomputed except seed means.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
_REL = "extension/results/evaluation/seeds_5307-5308-5309/retrained_evaluation_v1_prespecified"
# Inside the repository (paper/scripts/) the repository root is HERE.parent; beside it (final_report/) it is
# HERE.parent / "DATE-LM-Final-Project".
SRC = next((r / _REL for r in (HERE.parent, HERE.parent / "DATE-LM-Final-Project") if (r / _REL).is_dir()), HERE.parent / _REL)
OUT = HERE / "figures"
COL = {"Grad_Dot": "#0072B2", "Grad_Sim": "#E69F00", "LESS": "#009E73"}
LAB = {"Grad_Dot": "Grad-Dot", "Grad_Sim": "Grad-Sim", "LESS": "LESS"}
METHODS = ["Grad_Dot", "Grad_Sim", "LESS"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def roc_shared_core(mono: pd.DataFrame) -> None:
    xp = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, ds in zip(axes, ["ToxicChat-Hom", "XSTest-response-Hom"]):
        for i, m in enumerate(METHODS):
            vals = mono[(mono.dataset_subset == ds) & (mono.method == m)][["roc_auc_01pct", "roc_auc_05pct", "roc_auc_10pct"]].to_numpy()
            o = (i - 1) * 0.08
            for row in vals:
                ax.scatter(xp + o, row, s=9, color=COL[m], alpha=0.45, lw=0, zorder=2)
            ax.plot(xp + o, vals.mean(axis=0), "-o", color=COL[m], lw=1.6, ms=4, zorder=3, label=LAB[m])
        ax.axhline(0.5, ls="--", color="0.45", lw=0.9, zorder=1)
        ax.set_xticks(xp, ["1%", "5%", "10%"]); ax.set_title(ds); ax.set_ylim(0.15, 1.02); ax.set_xlim(-0.35, 2.35)
    axes[0].set_ylabel("ROC-AUC (455 shared)")
    axes[0].set_xlabel("Unsafe share in the adapter's training set", x=1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.02))
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_ext_roc_shared_core.pdf"); plt.close(fig)


def contrasts(pc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.6), sharex=True, sharey=True)
    for r, oc in enumerate(["primary", "key_secondary"]):
        for c, (ds, title) in enumerate([("ToxicChat-Hom", "ToxicChat"), ("XSTest-response-Hom", "XSTest-resp.")]):
            ax = axes[r, c]
            for i, m in enumerate(METHODS):
                d = pc[(pc.dataset_subset == ds) & (pc.method == m) & (pc.outcome == oc)].sort_values("seed")
                for j, (_, row) in enumerate(d.iterrows()):
                    y = i + (j - 1) * 0.24
                    ax.plot([row.delta_roc_auc_candidate_ci_low, row.delta_roc_auc_candidate_ci_high], [y, y], color=COL[m], lw=1.1)
                    ax.plot(row.delta_roc_auc, y, "o", color=COL[m], ms=3.5)
            ax.axvline(0, color="0.3", lw=0.8)
            if r == 0:
                ax.set_title(title)
            ax.set_xlim(-0.9, 0.55); ax.set_xticks([-0.8, -0.4, 0, 0.4])
    axes[0, 0].set_yticks(range(3), [LAB[m] for m in METHODS]); axes[0, 0].set_ylim(2.5, -0.5)
    axes[0, 0].set_ylabel("10% − 1%"); axes[1, 0].set_ylabel("10% − 5%")
    axes[1, 0].set_xlabel("ΔROC-AUC", x=1.05)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(OUT / "fig_ext_contrasts.pdf"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    roc_shared_core(pd.read_csv(SRC / "monotonicity_455_core.csv"))
    contrasts(pd.read_csv(SRC / "paired_contrasts_bootstrap.csv"))
    print("wrote", OUT / "fig_ext_roc_shared_core.pdf", "and", OUT / "fig_ext_contrasts.pdf")
