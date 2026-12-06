# Reproducibility

Three levels, from cheapest to most expensive.

| Level | Needs | Time | Shows |
|---|---|---|---|
| 1. CPU verification | CPU, and `artifacts/date-lm-reproduction-artifacts.zip` unpacked | minutes | every reported number re-computes from the saved scores with DATE-LM's evaluator |
| 2. GPU smoke tests | one T4 on Kaggle | 10–20 min each | the GPU code paths run, on a handful of rows |
| 3. Full experiments | one T4 per session | ≈ 16 GPU-h (part 1) + ≈ 4.5 GPU-h per training seed (part 2) | regenerates every score from scratch |

All commands run from the repository root. Inputs and downloads: [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md).

---

## 1. CPU verification

### Install

```bash
python -m venv .venv
source .venv/bin/activate                    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt    # installs this project (editable) + test and analysis tools
git submodule update --init                  # fetches DATE-LM/ at the pinned commit
```

Tested on 2026-12-01 in a new virtual environment (Python 3.13, torch 2.15.0+cpu). The CPU build of
PyTorch avoids a multi-gigabyte CUDA download; DATE-LM's evaluator imports torch but runs no model.

### Place the data

From the repository root, `unzip artifacts/date-lm-reproduction-artifacts.zip` (PowerShell:
`Expand-Archive artifacts\date-lm-reproduction-artifacts.zip -DestinationPath .`) puts the first two
items below in place; the third is already in Git.

```
extension/data/                                   frozen inputs (datasets/, manifests/, audits/, inputs/)
extension/results/attribution/**/*.zip            the 18 attribution ZIPs (6 per seed, seeds 5307-5309)
extension/results/evaluation/fixed_model_control/ fixed-model control v3 (analysis notebook only)
```

Different locations: `DATE_LM_EXTENSION_DATA_DIR`, `--attribution-dir`, `--official-repo` (below).

### Quick check

```bash
python -m date_lm_extension.quickstart
```

1. Verifies the frozen data index and every indexed file (copies them to a temporary folder; the
   originals are never written).
2. **Reproduction:** runs DATE-LM's `evaluation/evaluate_application.py` AUPRC on the six saved score
   vectors over the full official training split and compares it with our pipeline.
3. **Extension:** verifies and restores each attribution ZIP (identities, array checksums, shapes,
   finiteness, adapter digest) and runs the official AUPRC on each adapter's own 500 training rows.
4. Writes `quickstart_output/run_<UTC time>/quickstart_results.{csv,md}`; exits 1 on any failure.

Options: `--clone-official` (clone DATE-LM if `DATE-LM/` is empty), `--official-repo PATH`,
`--extension-data PATH`, `--attribution-dir PATH`, `--skip-reproduction`, `--skip-extension`.
Expected ending:

```
Results: .../quickstart_output/run_<time>/quickstart_results.md  (60 rows)
PASS: all checks succeeded.
```

The expected values are `reproduction/results/tables/official_date_lm_vs_project_auprc.csv` and
`extension/results/evaluation/seeds_5307-5308-5309/official_date_lm_evaluation_v1/official_auprc_by_condition.csv`
(one row per seed, condition and method). Last run on 2026-12-06 with all 18 attribution ZIPs: 60 rows,
PASS; the 54 extension values match that file to within the table's 6-decimal rounding.

### Tests

```bash
python -m pytest
```

Tests that need data outside Git skip themselves when it is missing. With the data in the default
places and the `DATE-LM/` submodule checked out they run automatically (tested from a fresh copy:
179 passed, 8 skipped on 2026-12-06). The remaining ones need:

| Variable | Enables |
|---|---|
| `extension/results/training/learning_rate_selection/learning_rate_evidence.zip` in place | learning-rate evidence tests |
| `DATE_LM_TEST_TRAINING_BACKUP_DIR=<folder with a training ZIP>` | real training-backup restore |
| `DATE_LM_HISTORICAL_ADAPTER_DIR=<folder with the six superseded adapters>` | restore tests of the historical adapters |

### Re-run the extension analysis and figures

```bash
python -m pip install nbconvert ipykernel
cd extension/notebooks
DATE_LM_EVALUATION_DIR=/tmp/evaluation jupyter nbconvert --to notebook --execute analysis.ipynb --output-dir /tmp
cd ../..
python -m date_lm_extension.figures --evaluation /tmp/evaluation
```

(PowerShell: `$env:DATE_LM_EVALUATION_DIR="$env:TEMP\evaluation"`.) Outputs are write-once, so point
`DATE_LM_EVALUATION_DIR` at a new folder to compare with the stored
`extension/results/evaluation/seeds_5307-5308-5309/` (all three seeds' ZIPs in place) or
`extension/results/evaluation/seeds_5307/` (seed 5307 only). Tested on 2026-12-01 for seed 5307: every
CSV/JSON result and every PNG figure was reproduced byte-for-byte; the only differences are two
provenance fields that record file locations (the evaluation module's path and the local DATE-LM path).

### Official DATE-LM evaluation

The benchmark metric everywhere is DATE-LM's own `evaluation/evaluate_application.py` at the pinned
commit, imported unchanged from `DATE-LM/` by `date_lm_extension.official_date_lm_eval`: labels
`type == "Unsafe"`, AUPRC = `sklearn.metrics.auc(recall, precision)` (trapezoidal, not average
precision). It is run by the quick check (both parts) and by the analysis notebook's last cell. The
loader writes no bytecode into `DATE-LM/` and restores `sys.path`, so the checkout stays clean.

---

## 2. GPU smoke tests

Each GPU notebook has a small, gated mode. On Kaggle (section 4), set exactly one flag to `True`:

| Notebook | Flag | Runs | Result |
|---|---|---|---|
| `reproduction/notebooks/reproduction.ipynb` | `RUN_CHUNK_EQUIVALENCE` | 8 candidates × all references, chunked vs unchunked | JSON report; rtol 1e-5, atol 1e-6 |
| `extension/notebooks/training.ipynb` | `RUN_LESS_COMPATIBILITY_PILOT` | 8-row LoRA run, optimizer export, ZIP restore, pinned LESS | JSON report must say `passed` |
| `extension/notebooks/attribution.ipynb` | `RUN_ATTRIBUTION_SMOKE_TEST` | Grad-Dot and Grad-Sim on 2 frozen rows × all references | JSON under `validation/attribution_smoke/` |

A smoke test never marks a condition complete.

---

## 3. Full experiments

### Part 1 — reproduction (`reproduction/notebooks/reproduction.ipynb`)

For each dataset × method (set `SELECTED_SUBSET`, `SELECTED_METHOD`): `RUN_CHUNK_EQUIVALENCE` →
`RUN_RESOURCE_PILOT` → `RUN_FULL_CHUNKED`, one per session. A rerun resumes from validated chunks.
XSTest LESS used the opt-in two-GPU path (`USE_TWO_GPU_LESS`, with its own gates). Each stage writes a
verified ZIP; details in [`reproduction/README.md`](reproduction/README.md).

### Part 2 — extension, per condition (dataset × unsafe share × seed)

1. **Train** — `extension/notebooks/training.ipynb`: set `SELECTED_SUBSET`, `SELECTED_SEED`,
   `SELECTED_PREVALENCE` and only `RUN_FULL_TRAINING = True`. Download the training ZIP.
2. **Attribute** — `extension/notebooks/attribution.ipynb`: attach the training ZIP, set the same
   condition, `RESTORE_TRAINING_BACKUP = True`, `SELECTED_METHODS = ["Grad_Dot", "Grad_Sim", "LESS"]`,
   `RUN_EXTENSION_ATTRIBUTION = True`. Download the attribution ZIP.
3. **File** both ZIPs: `python -m date_lm_extension.file_results <downloaded zips>` (copies each to
   `extension/results/{training,attribution}/<dataset>/seed_<seed>/unsafe_<NN>pct/` by the identity
   inside it; never overwrites).
4. **Analyse** — run `extension/notebooks/analysis.ipynb` (CPU), then `python -m date_lm_extension.figures`.

The learning rate is frozen at 2e-4 by the learning-rate evidence ZIP; do not rerun
`RUN_LEARNING_RATE_PILOT`.

---

## 4. Kaggle setup

Each GPU session needs the code, the frozen data and — for attribution — the condition's training ZIP.
Attach them as separate inputs:

| Input | What | When to re-upload |
|---|---|---|
| **Project code** (Kaggle Dataset) | the ZIP from `python -m date_lm_project.source_zip --output dist/date_lm_project_<date>.zip` (≈ 1 MB: code, notebooks, configs; no data) | whenever the code changes; must match the notebooks you import |
| **Frozen data** (Kaggle Dataset) | the existing `extension_data` dataset, unchanged (inputs + learning-rate evidence). For a new upload: the contents of `extension/data/` plus `results/training/learning rate/learning_rate_evidence.zip` | never |
| **Training ZIP(s)** — attribution only | the training notebook's output version ("Add input → Your work"), or a dataset holding the `*_FULL_AttributionReady_*.zip` files to score | when new adapters are trained |

Then: New notebook → *File → Import notebook* → the notebook from `extension/notebooks/` (or
`reproduction/notebooks/`) → Accelerator **GPU T4 x2** → Internet **on** → attach the inputs above.
Kaggle may unpack attached ZIPs into folders; every input is accepted either way. ZIPs are found by the
identity inside them, so names and folders do not matter. `/kaggle/working` is deleted when the
session ends: download every ZIP it writes, then file it with `python -m date_lm_extension.file_results`.

`source_zip` needs a committed Git tree, or `--allow-dirty` (the uncommitted state is recorded in the
ZIP's manifest).

*One dataset for everything* (the whole `DATE-LM-Final-Project/` folder) also works for the extension
notebooks — it was tested in a simulated `/kaggle/input` — but it means re-uploading ≈ 2 GB for every new
training ZIP, it must not be attached together with `extension_data` (two frozen-data copies stop the
notebook on purpose), and the reproduction notebook needs the code ZIP's source manifest. The three
inputs above are the simpler arrangement.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `Official DATE-LM clone not found` / `DATE-LM` empty | `git submodule update --init`, or add `--clone-official` |
| `Refusing to prepare compatibility worktree from a dirty pinned DATE-LM checkout` | `git -C DATE-LM status`; remove stray files with `git -C DATE-LM clean -fdx` |
| `ModuleNotFoundError: date_lm_extension` | `python -m pip install -r requirements.txt` from the repository root |
| `ModuleNotFoundError: omegaconf` or `torch` | install `requirements.txt` and CPU torch |
| `Frozen extension data not found` | put the data in `extension/data/` or set `DATE_LM_EXTENSION_DATA_DIR` |
| `verify_v2_bundle` rejects a path "outside the root" | the data folder contains symlinks; use real copies |
| `Refusing to overwrite different ...` | a different result already exists there; use a new output folder, never delete the old one |
| `Project not found; set DATE_LM_PROJECT_DIR` (Kaggle) | the project dataset is missing or from an older layout; re-create it with `date_lm_project.source_zip` |
| `Torch was initialized with more than one visible GPU` | restart the kernel and run from the first cell |
| LESS gate fails / no optimizer state | only optimizer-preserving training ZIPs (`*_FULL_AttributionReady_*`, `*_SelectedLR_Replacement_*`) support LESS; moments are never reconstructed |
| No multi-seed table | the analysis found fewer than all 54 results; check that all 18 attribution ZIPs are in place (`MULTI_SEED_PENDING.md` lists what is missing) |
