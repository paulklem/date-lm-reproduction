# Extension: unsafe-data prevalence

Does gradient-based attribution find unsafe training examples better or worse when they make up a
larger share of the fine-tuning data? Design: [`../docs/METHODOLOGY.md`](../docs/METHODOLOGY.md#3-part-2--the-unsafe-prevalence-extension).
Findings: [`../docs/RESULTS.md`](../docs/RESULTS.md). Frozen plan: [`../docs/protocol/`](../docs/protocol/).

## Workflow

One **condition** = dataset (ToxicChat-Hom, XSTest-response-Hom) × unsafe share (1 %, 5 %, 10 %) ×
training seed (5307, 5308, 5309); 18 conditions in all.

| Step | Notebook | Hardware | Output |
|---|---|---|---|
| 1. Train one adapter | `notebooks/training.ipynb` | 1 × T4, ≈ 12 min | training ZIP (adapter + Adam state) |
| 2. Score it with Grad-Dot, Grad-Sim, LESS | `notebooks/attribution.ipynb` | 1 × T4, ≈ 31–36 min | attribution ZIP (raw score matrices) |
| 3. File the downloaded ZIPs | `python -m date_lm_extension.file_results <zips>` | CPU | `results/training/…`, `results/attribution/…` |
| 4. Analyse all available conditions | `notebooks/analysis.ipynb` | CPU, ≈ 3 min | `results/evaluation/seeds_<list>/` |
| 5. Figures and tables | `python -m date_lm_extension.figures` | CPU | `…/seeds_<list>/figures/`, `tables/` |

Settings for steps 1–2 are in each notebook's first markdown cell and in
[`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md#3-full-experiments). All GPU modes are off by default.

## Folder contents

```
extension/
├── notebooks/            training.ipynb, attribution.ipynb, analysis.ipynb (the only copies)
├── src/date_lm_extension/
│   ├── paths.py              where inputs and outputs are (local checkout and Kaggle)
│   ├── pipeline.py           dataset constants, manifests, ranking metrics
│   ├── scoring.py            checks of the frozen manifests and saved score matrices
│   ├── zero_supervision.py   per-seed zero-supervision policy (plan amendment v1.1)
│   ├── training.py           LoRA training around DATE-LM's loader; training checks
│   ├── less_optimizer.py     exports the exact final Adam state for LESS
│   ├── lr_selection.py       verifies the frozen learning-rate evidence (2e-4)
│   ├── environment_setup.py  pinned GPU environment and DATE-LM worktree on Kaggle
│   ├── training_backup.py, attribution_backup.py, attribution_restore.py, kaggle_inputs.py, archive.py
│   │                         write-once ZIPs, verification and restore
│   ├── attribution_smoke.py  the 2-row GPU smoke test
│   ├── evaluation_v1.py      the frozen plan's outcomes (bootstrap, decision rule, seed completeness)
│   ├── official_date_lm_eval.py  runs DATE-LM's unmodified evaluator on saved scores
│   ├── quickstart.py, figures.py, file_results.py   command-line tools (python -m …)
│   └── training_config.json, attribution_config.json   frozen run settings
├── scripts/              CPU release gate for the training notebook (validate_extension_*.py);
│                         build_zero_supervision_policy.py (how the frozen policy was produced)
├── tests/
├── data/                 frozen inputs, not in Git (see data/README.md)
└── results/
    ├── training/<dataset>/seed_<seed>/unsafe_<NN>pct/*.zip       + learning_rate_selection/
    ├── attribution/<dataset>/seed_<seed>/unsafe_<NN>pct/*.zip    + kaggle_provenance/
    └── evaluation/seeds_5307-5308-5309/   final three-seed analysis: official_date_lm_evaluation_v1/,
                                 retrained_evaluation_v1_prespecified/, retrained_analysis_v2_…/,
                                 figures/, tables/, EXTENSION_RESULTS.md
                  seeds_5307/    the earlier seed-5307-only analysis (kept unchanged for history)
                  fixed_model_control/v3_reference_overlap_excluded/   (Extension A, read-only input)
```

Training and attribution ZIPs are ignored by Git (see `../docs/ARTIFACTS.md`); evaluation outputs are
tracked. Every output path contains the seed, and every write is write-once, so a result of one seed
can never replace another's. The three-seed analysis was written to a new `seeds_5307-5308-5309/`
folder next to `seeds_5307/`; the older folder's `MULTI_SEED_PENDING.md` describes that earlier run
only and is superseded.

## Status: all three seeds complete

Seeds 5307, 5308 and 5309 are complete: 18 adapters, each scored with Grad-Dot, Grad-Sim and LESS
(54 results). `results/evaluation/seeds_5307-5308-5309/retrained_evaluation_v1_prespecified/multi_seed_status.json`
reports `"multi_seed_status": "complete"` with no missing results, and the CPU quick check passes on all
18 attribution ZIPs (60 rows including the reproduction, 2026-12-06). The summary of the final numbers
is `results/evaluation/seeds_5307-5308-5309/EXTENSION_RESULTS.md`; the write-up is `../paper/main.pdf`.

To re-run from the ZIPs:

1. File downloaded ZIPs with `python -m date_lm_extension.file_results <ZIP paths>`; it copies them by
   their embedded identity and refuses to overwrite different artifacts.
2. Run `notebooks/analysis.ipynb` with `DATE_LM_EVALUATION_DIR` pointing at a new folder (outputs are
   write-once) and compare with `results/evaluation/seeds_5307-5308-5309/`.
3. `python -m date_lm_extension.figures --evaluation <that folder>` and
   `python -m date_lm_extension.quickstart`.

## Kaggle compatibility

Which inputs to attach: [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md#4-kaggle-setup) (project-code ZIP,
`extension_data`, and for attribution the training ZIPs).

**Fixed 2026-12-02 (smoke test only).** `RUN_ATTRIBUTION_SMOKE_TEST` passed raw dataset rows, which carry
no `candidate_hash`, to the smoke candidate selection, so every smoke run would have stopped at
"candidate selection". It now attaches the frozen hashes from the scoring manifest and passes the exact
dataset rows to the scorer. Full attribution (`RUN_EXTENSION_ATTRIBUTION`) never used this code path.

**What changed.** The notebooks moved from the repository root to `extension/notebooks/`, the Python
package `extension` became `date_lm_extension` under `extension/src/`, and the reproduction package
moved to `reproduction/src/`. Attribution mathematics, training logic, ZIP formats, manifests and
hashes are unchanged.

**What did not change.** The frozen-data Kaggle dataset (`extension_data`) works as it is: the
notebooks find it by `manifests/training_v2/INDEX.json` and read the learning-rate evidence and the
fixed-model control from its original `results/…` layout (`date_lm_extension.paths`). Training and
attribution ZIPs are found by their embedded identity, so ZIPs written before the reorganization
restore with the new code and vice versa (tested on the seed-5307 ZIPs and a seed-5308 ZIP made with
the old code).

**What must be rebuilt.** The project Kaggle dataset (`reprod-codebase`): the new notebooks look for
`extension/src/date_lm_extension/pipeline.py` and will report "Project not found" with the old one.
Rebuild it with `python -m date_lm_project.source_zip --output dist/<name>.zip` and upload it as a new
version. Notebook and project dataset must come from the same version.

**Existing Kaggle sessions for seeds 5308/5309.** Sessions already set up with the old notebooks and old
project dataset can finish attribution unchanged: Kaggle keeps that dataset version, and their ZIPs are fully
compatible. Switch to the new notebooks together with the rebuilt project dataset, not one without
the other.

## Seed-5307 history (why some files are labelled as they are)

The first six seed-5307 adapters were saved without their Adam optimizer state, which LESS needs. The
state cannot be reconstructed, so all six conditions were **retrained** with an exact optimizer export
(`*_FULL_AttributionReady_*.zip`). For ToxicChat 10 %, the learning-rate trials had established 2e-4 but
had not kept that adapter, so the adapter trained again at the frozen rate is labelled
`selected_lr_replacement`. Before full training, an 8-row pilot (`RUN_LESS_COMPATIBILITY_PILOT`) proved
that the exported state loads into DATE-LM's LESS. The superseded adapters and the pilot ZIP are kept
as historical artifacts outside the repository (`../docs/ARTIFACTS.md#historical-artifacts`).

Runs follow a fixed execution policy: one example per batch on one GPU (the notebooks hide Kaggle's
second T4 before importing Torch); any skipped optimizer update in a full run is fatal, with no retry
or compensation; a run that fails its training check is reported, not dropped.

## CPU release gate (optional)

`scripts/validate_extension_release.py` runs the unit tests, static notebook checks and, with network
access, DATE-LM's real tokenizer/formatter audit for both datasets (no model weights):

```bash
python extension/scripts/validate_extension_release.py --extension-data-dir extension/data --run-root /tmp/release-gate
```
