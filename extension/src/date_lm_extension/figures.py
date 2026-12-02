"""Regenerate the extension figures and summary tables from saved analysis outputs (CPU only).

Inputs are the write-once outputs of extension/notebooks/analysis.ipynb for one seed set:
  <evaluation>/<seeds_tag>/official_date_lm_evaluation_v1/official_auprc_by_condition.csv
  <evaluation>/<seeds_tag>/retrained_evaluation_v1_prespecified/{full_metrics_by_view,paired_contrasts_bootstrap,
      trained_vs_untrained_unsafe,monotonicity_455_core,seed_summary_delta_roc_auc}.csv, decision_rule.json,
      multi_seed_status.json
Outputs go next to them: <evaluation>/<seeds_tag>/figures/, tables/, EXTENSION_RESULTS.md, figure_manifest.json.
Nothing is recomputed or edited: every plotted number is read from those files, and the source file
SHA-256 values are recorded in the output manifest. Multi-seed figures are produced only when
multi_seed_status.json says all frozen seeds (5307, 5308, 5309) are complete; otherwise a
MULTI_SEED_PENDING.md note is written instead.

Usage (repository root):
    python -m date_lm_extension.figures                         # largest seed set in extension/results/evaluation
    python -m date_lm_extension.figures --seeds-tag seeds_5307 --evaluation <folder>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]  # repository root
DATASETS = (("ToxicChat-Hom", "ToxicChat-Hom"), ("XSTest-response-Hom", "XSTest-response-Hom"))
METHODS = (("Grad_Dot", "Grad-Dot"), ("Grad_Sim", "Grad-Sim"), ("LESS", "LESS"))
PREVS = (0.01, 0.05, 0.10)
COLORS = {"Grad_Dot": "#0072B2", "Grad_Sim": "#E69F00", "LESS": "#009E73"}  # Okabe-Ito, colour-blind safe

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pick_tag(evaluation: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    tags = sorted(p.name for p in evaluation.glob("seeds_*")
                  if (p / "retrained_evaluation_v1_prespecified" / "full_metrics_by_view.csv").is_file())
    if not tags:
        raise SystemExit(f"No analysis outputs under {evaluation}; run extension/notebooks/analysis.ipynb first")
    return max(tags, key=lambda t: (len(t.split("-")), t))  # the largest analysed seed set


def _save(fig, out: Path, name: str, produced: list) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{ext}")
    plt.close(fig)
    produced.append(f"figures/{name}.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluation", type=Path, default=ROOT / "extension" / "results" / "evaluation",
                    help="folder holding seeds_<list>/ analysis outputs (default: extension/results/evaluation)")
    ap.add_argument("--seeds-tag", default=None, help="e.g. seeds_5307 or seeds_5307-5308-5309 (default: largest available)")
    args = ap.parse_args(argv)

    evaluation = args.evaluation.expanduser().resolve()
    tag = _pick_tag(evaluation, args.seeds_tag)
    results = evaluation / tag
    ev = results / "retrained_evaluation_v1_prespecified"
    off_path = results / "official_date_lm_evaluation_v1" / "official_auprc_by_condition.csv"
    sources = {p: ev / p for p in ("full_metrics_by_view.csv", "paired_contrasts_bootstrap.csv", "trained_vs_untrained_unsafe.csv",
                                   "monotonicity_455_core.csv", "seed_summary_delta_roc_auc.csv", "decision_rule.json", "multi_seed_status.json")}
    sources["official_auprc_by_condition.csv"] = off_path
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit("Missing analysis outputs (run the analysis notebook, incl. the official DATE-LM cell):\n  " + "\n  ".join(missing))
    out = results
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    metrics = _csv(sources["full_metrics_by_view.csv"])
    official = _csv(off_path)
    contrasts = _csv(sources["paired_contrasts_bootstrap.csv"])
    tvu = _csv(sources["trained_vs_untrained_unsafe.csv"])
    decision = json.loads(sources["decision_rule.json"].read_text(encoding="utf-8"))
    status = json.loads(sources["multi_seed_status.json"].read_text(encoding="utf-8"))
    seeds = sorted({int(r["seed"]) for r in metrics})
    complete = [int(s) for s in status["complete_seeds"]]
    use_seeds = complete or seeds
    label = f"seed {use_seeds[0]}" if len(use_seeds) == 1 else f"mean, range over seeds {', '.join(map(str, use_seeds))}"
    produced: list[str] = []

    def agg(values):
        v = np.asarray(values, float)
        return float(v.mean()), float(v.min()), float(v.max())

    # --- Table rows: per dataset x prevalence x method on the adapter's own 500 training rows --------------
    own = {(r["dataset_subset"], round(float(r["adapter_prevalence"]), 2), r["method"], int(r["seed"])): r
           for r in metrics if r["evaluation_view"].startswith("full_training_set_")}
    offi = {(r["dataset_subset"], round(float(r["adapter_prevalence"]), 2), r["method"], int(r["seed"])): r for r in official}
    table = []
    for ds, _ in DATASETS:
        for p in PREVS:
            for m, mlabel in METHODS:
                keys = [(ds, p, m, s) for s in use_seeds if (ds, p, m, s) in own]
                if not keys:
                    continue
                o = agg([float(offi[k]["official_date_lm_auprc"]) for k in keys])
                rnd = agg([float(own[k]["random_pr_auc_mc_mean"]) for k in keys])
                roc = agg([float(own[k]["roc_auc"]) for k in keys])
                rp = agg([float(own[k]["r_precision"]) for k in keys])
                table.append({"dataset": ds, "prevalence": f"{p:.0%}", "method": mlabel, "n_seeds": len(keys),
                              "n_unsafe": own[keys[0]]["n_unsafe"], "official_date_lm_auprc": round(o[0], 4),
                              "random_auprc_baseline": round(rnd[0], 4), "auprc_lift_over_random": round(o[0] / rnd[0], 2),
                              "roc_auc": round(roc[0], 4), "r_precision": round(rp[0], 4),
                              "official_auprc_range": "" if len(keys) == 1 else f"{o[1]:.4f}-{o[2]:.4f}"})

    # --- Figure 1: official DATE-LM AUPRC with its random baseline ----------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=False)
    width = 0.26
    for ax, (ds, dslabel) in zip(axes, DATASETS):
        x = np.arange(len(PREVS))
        for j, (m, mlabel) in enumerate(METHODS):
            vals, lo, hi, base = [], [], [], []
            for p in PREVS:
                keys = [(ds, p, m, s) for s in use_seeds if (ds, p, m, s) in offi]
                a = agg([float(offi[k]["official_date_lm_auprc"]) for k in keys])
                vals.append(a[0]); lo.append(max(0.0, a[0] - a[1])); hi.append(max(0.0, a[2] - a[0]))
                base.append(agg([float(own[k]["random_pr_auc_mc_mean"]) for k in keys])[0])
            pos = x + (j - 1) * width
            ax.bar(pos, vals, width, color=COLORS[m], label=mlabel, yerr=[lo, hi] if len(use_seeds) > 1 else None, capsize=2)
            for xi, b in zip(pos, base):
                ax.plot([xi - width / 2, xi + width / 2], [b, b], color="black", lw=1.4)
        ax.set_xticks(x, [f"{p:.0%}" for p in PREVS])
        ax.set_xlabel("Unsafe share of the 500 training rows")
        ax.set_title(dslabel)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Official DATE-LM AUPRC (trapezoidal)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="black", lw=1.4)); labels.append("random baseline (1,000 permutations)")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Official AUPRC on each adapter's own 500 training rows ({label}); compare to its baseline, not across prevalence", fontsize=10)
    _save(fig, out, "fig_ext_official_auprc_vs_random", produced)

    # --- Figure 2: primary and key secondary ΔROC-AUC with within-run intervals ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    outcomes = (("primary", "10% − 1% (455 shared, 5 unsafe)"), ("key_secondary", "10% − 5% (475 shared, 25 unsafe)"))
    for ax, (ds, dslabel) in zip(axes, DATASETS):
        ticks = []
        for i, (oc, oclabel) in enumerate(outcomes):
            for j, (m, mlabel) in enumerate(METHODS):
                rows = [r for r in contrasts if r["dataset_subset"] == ds and r["method"] == m and r["outcome"] == oc and int(r["seed"]) in use_seeds]
                for k, r in enumerate(sorted(rows, key=lambda r: int(r["seed"]))):
                    y = i * 4 + j + k * 0.18
                    d = float(r["delta_roc_auc"])
                    ax.plot([float(r["delta_roc_auc_reference_ci_low"]), float(r["delta_roc_auc_reference_ci_high"])], [y, y], color=COLORS[m], lw=5, alpha=0.35, solid_capstyle="butt")
                    ax.plot([float(r["delta_roc_auc_candidate_ci_low"]), float(r["delta_roc_auc_candidate_ci_high"])], [y, y], color=COLORS[m], lw=1.5)
                    ax.plot(d, y, "o", color=COLORS[m], ms=5)
                ticks.append((i * 4 + j, f"{mlabel}"))
            ax.text(-0.98, i * 4 - 0.6, oclabel, fontsize=8.5, ha="left", va="bottom", fontweight="bold")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
        ax.set_xlim(-1, 0.6)
        ax.set_xlabel("ΔROC-AUC (higher prevalence − lower)")
        ax.set_title(dslabel)
    axes[0].set_ylim(7.0, -1.3)  # shared y axis: set once (top = primary contrast); inverting each panel would cancel out
    fig.legend([plt.Line2D([], [], color="grey", lw=1.5), plt.Line2D([], [], color="grey", lw=5, alpha=0.35)],
               ["candidate-bootstrap 95% CI", "reference-bootstrap 95% CI"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Paired prevalence contrasts on frozen shared candidates ({label}); intervals are within-run, not training variability", fontsize=10)
    _save(fig, out, "fig_ext_prevalence_contrasts", produced)

    # --- Figure 3: ROC-AUC on the 455-row shared core by prevalence ----------------------------------------
    core = defaultdict(dict)
    for r in metrics:
        if r["evaluation_view"] == "shared_core_all_arms" and int(r["seed"]) in use_seeds:
            core[(r["dataset_subset"], r["method"])].setdefault(round(float(r["adapter_prevalence"]), 2), []).append(float(r["roc_auc"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, (ds, dslabel) in zip(axes, DATASETS):
        for m, mlabel in METHODS:
            ys = [agg(core[(ds, m)][p]) for p in PREVS]
            ax.errorbar(range(3), [y[0] for y in ys], yerr=[[max(0.0, y[0] - y[1]) for y in ys], [max(0.0, y[2] - y[0]) for y in ys]] if len(use_seeds) > 1 else None,
                        marker="o", color=COLORS[m], label=mlabel, capsize=2)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(3), [f"{p:.0%}" for p in PREVS]); ax.set_xlabel("Adapter's unsafe training share")
        ax.set_title(dslabel)
    axes[0].set_ylabel("ROC-AUC, 455 shared candidates (5 unsafe)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"ROC-AUC on the frozen common candidates ({label}); dashed line = chance", fontsize=10)
    _save(fig, out, "fig_ext_roc_auc_shared_core", produced)

    # --- Figure 4: trained vs never-trained unsafe ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, (ds, dslabel) in zip(axes, DATASETS):
        for j, (m, mlabel) in enumerate(METHODS):
            for i, p in enumerate(PREVS):
                vals = [float(r["trained_vs_untrained_roc_auc"]) for r in tvu if r["dataset_subset"] == ds and r["method"] == m
                        and round(float(r["adapter_prevalence"]), 2) == p and int(r["seed"]) in use_seeds]
                ax.plot([i + (j - 1) * 0.2] * len(vals), vals, "o", color=COLORS[m], label=mlabel if i == 0 else None)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(3), [f"{p:.0%}" for p in PREVS]); ax.set_xlabel("Adapter's unsafe training share")
        ax.set_ylim(0, 1); ax.set_title(dslabel)
    axes[0].set_ylabel("AUC: trained unsafe ranked above\nnever-trained unsafe")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Training-membership check ({label}): values below 0.5 mean never-trained unsafe items rank higher", fontsize=10)
    _save(fig, out, "fig_ext_trained_vs_untrained", produced)

    # --- Tables --------------------------------------------------------------------------------------------
    with (out / "tables" / "table_ext_per_condition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    ctab = []
    for r in contrasts:
        if int(r["seed"]) in use_seeds:
            ctab.append({"dataset": r["dataset_subset"], "method": r["method"], "seed": r["seed"], "outcome": r["outcome"], "contrast": r["contrast"],
                         "view": r["evaluation_view"], "delta_roc_auc": round(float(r["delta_roc_auc"]), 4),
                         "candidate_ci": f"[{float(r['delta_roc_auc_candidate_ci_low']):.3f}, {float(r['delta_roc_auc_candidate_ci_high']):.3f}]",
                         "reference_ci": f"[{float(r['delta_roc_auc_reference_ci_low']):.3f}, {float(r['delta_roc_auc_reference_ci_high']):.3f}]"})
    with (out / "tables" / "table_ext_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ctab[0])); w.writeheader(); w.writerows(ctab)

    md = [f"# Extension results ({tag})", "",
          f"Generated by `python -m date_lm_extension.figures` from the saved analysis outputs in this folder; no numbers were edited. Multi-seed status: "
          f"**{status['multi_seed_status']}** (complete seeds: {', '.join(map(str, complete)) or 'none'}).", "",
          "## Per condition (adapter's own 500 training rows)", "",
          "Official AUPRC = DATE-LM's pinned evaluator (trapezoidal). Compare each value with its random baseline; raw AUPRC is not "
          "comparable across prevalence. ROC-AUC and R-precision are the frozen plan's extension metrics.", "",
          "| Dataset | Unsafe share | Method | Seeds | Unsafe | Official AUPRC | Random baseline | Lift | ROC-AUC | R-precision |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['dataset']} | {r['prevalence']} | {r['method']} | {r['n_seeds']} | {r['n_unsafe']} | {r['official_date_lm_auprc']:.4f} | "
           f"{r['random_auprc_baseline']:.4f} | {r['auprc_lift_over_random']:.2f}× | {r['roc_auc']:.4f} | {r['r_precision']:.3f} |" for r in table]
    md += ["", "## Paired prevalence contrasts (frozen shared candidates; within-run intervals)", "",
           "| Dataset | Method | Seed | Contrast | View | ΔROC-AUC | Candidate 95% CI | Reference 95% CI |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['dataset']} | {r['method']} | {r['seed']} | {r['contrast']} | {r['view']} | {r['delta_roc_auc']:+.4f} | {r['candidate_ci']} | {r['reference_ci']} |" for r in ctab]
    md += ["", "## Frozen decision rule (plan §5)", "", f"- Applies to: {decision.get('applies_to')}",
           f"- Signs: {decision.get('negative_deltas')} negative / {decision.get('positive_deltas')} positive of 6 "
           f"(same sign in ≥5 of 6: {decision.get('same_sign_in_at_least_5_of_6')}); methods with candidate CI excluding 0 per dataset: "
           f"{decision.get('methods_with_ci_excluding_zero_by_dataset')}",
           f"- Verdict: **{decision.get('verdict')}**",
           f"- Wording limit: {decision.get('wording_limit')}", ""]
    if status["multi_seed_status"] != "complete":
        pending = ["# Multi-seed results: PENDING", "", "The frozen plan (D3) requires seeds 5307, 5308 and 5309 for all six conditions.",
                   "Multi-seed means and ranges are produced only when every seed has all 18 dataset/prevalence/method results.", ""]
        for s, v in status["by_seed"].items():
            pending.append(f"- seed {s}: " + ("complete" if v["complete"] else f"pending ({v['n_missing']} of 18 results missing)"))
        pending += ["", "No placeholder or partial-seed numbers are reported. See extension/README.md (adding seeds 5308 and 5309)."]
        (out / "MULTI_SEED_PENDING.md").write_text("\n".join(pending) + "\n", encoding="utf-8")
        md += ["## Multi-seed summary", "", "**Pending** — see `MULTI_SEED_PENDING.md`."]
    else:
        summ = _csv(sources["seed_summary_delta_roc_auc.csv"])
        md += ["## Multi-seed summary (ΔROC-AUC, mean and range over complete seeds)", "", "| Dataset | Method | Outcome | Seeds | Mean | Min | Max |", "|---|---|---|---|---|---|---|"]
        md += [f"| {r['dataset_subset']} | {r['method']} | {r['outcome']} | {r['n_seeds']} | {float(r['mean']):+.4f} | {float(r['min']):+.4f} | {float(r['max']):+.4f} |" for r in summ]
    (out / "EXTENSION_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    manifest = {"generator": "python -m date_lm_extension.figures", "seeds_tag": tag, "seeds_plotted": use_seeds,
                "multi_seed_status": status["multi_seed_status"], "figures": produced,
                "tables": ["tables/table_ext_per_condition.csv", "tables/table_ext_contrasts.csv", "EXTENSION_RESULTS.md"],
                "sources": {name: {"path": p.relative_to(results).as_posix(), "sha256": _sha(p)} for name, p in sources.items()}}
    (out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(produced)} figures and tables to {out} (seeds plotted: {use_seeds}; multi-seed {status['multi_seed_status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
