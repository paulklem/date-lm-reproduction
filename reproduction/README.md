# Reproduction of DATE-LM (toxicity/bias filtering)

Reproduces the homogeneous toxicity/bias-filtering results of DATE-LM (Jiao et al., NeurIPS 2025,
Table 11) for Pythia-1B with the authors' released LoRA adapters, the pinned DATE-LM code in
`../DATE-LM/` and DATE-LM's own evaluator. Design: [`../docs/METHODOLOGY.md`](../docs/METHODOLOGY.md#2-part-1--reproduction);
results: [`../docs/RESULTS.md`](../docs/RESULTS.md#1-reproduction-official-date-lm-evaluator).

## Contents

```
reproduction/
├── notebooks/reproduction.ipynb   the GPU notebook used for all six runs (Kaggle, 1 × T4)
├── src/date_lm_project/           package used by the notebook
│   ├── chunking.py, upstream_chunk_scorer.py, two_gpu_less.py   resumable chunked scoring with DATE-LM's attributors
│   ├── compatibility.py, upstream_imports.py                   pinned DATE-LM worktree and imports
│   ├── metrics.py, extension.py, postprocess.py, cli.py         DATE-LM AUPRC and extra ranking metrics
│   ├── provenance.py, runtime_checks.py                        row identities, runtime checks
│   └── project_setup.py, source_zip.py                         source-tree hashing; the Kaggle project ZIP
├── configs/                       DATE-LM attribution configs for both datasets
├── scripts/analyze_saved_run.py   CPU analysis of one saved run (also packed into each result ZIP)
├── analysis-requirements.txt      packed into each result ZIP with that script
├── tests/
└── results/
    ├── figures/   fig01_pr_auc_by_method.png, fig02_roc_auc_by_method.png
    ├── tables/    main_results.csv, official_date_lm_vs_project_auprc.csv, dataset_statistics.csv,
    │              runtime_resources.csv, g01/g02 (plotted values)
    └── kaggle_archives/   the 20 Kaggle result ZIPs (not in Git; docs/ARTIFACTS.md)
```

`figures/` and `tables/` were produced by the CPU analysis of the six full-run archives
(`Final Project/reproduction_analysis/`, copied unchanged). `official_date_lm_vs_project_auprc.csv`
shows that DATE-LM's evaluator gives the same AUPRC as our pipeline for all six runs (≤ 3e-16).

## Running

Verify on CPU (no GPU): `python -m date_lm_extension.quickstart --skip-extension` from the repository
root (see [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)).

Re-run on Kaggle: build the project ZIP (`python -m date_lm_project.source_zip --output dist/<name>.zip`),
attach it, open `notebooks/reproduction.ipynb` and follow its first cell. Per dataset × method:
`RUN_CHUNK_EQUIVALENCE` (GPU smoke test) → `RUN_RESOURCE_PILOT` → `RUN_FULL_CHUNKED`, one per session.
Each successful stage writes a verified ZIP to `/kaggle/working`; attach it as `CHECKPOINT_INPUT` to
resume in a new session. About 16 GPU-hours for all six runs.

Analyse one downloaded run on CPU:

```bash
python reproduction/scripts/analyze_saved_run.py \
    --run-dir <extracted ZIP>/payload/results/reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_128 \
    --output-dir /tmp/ToxicChat-Hom_Grad_Sim
```

## Differences from the paper

XSTest-response Grad-Sim and LESS are close to the paper's Table 11 (0.683 vs 0.647; 0.731 vs 0.724).
XSTest-response Grad-Dot is much lower (0.175 vs 0.483); on ToxicChat our Grad-Dot (0.037 vs 0.084) and
LESS (0.282 vs 0.388) are lower and Grad-Sim higher (0.290 vs 0.106). Scores use the released adapters,
the pinned code and the official evaluator, which reproduces our numbers exactly, so the gap is not a
metric or ranking error; its cause was not identified (see `../presentation/REPRODUCTION_INVESTIGATION.md`).
