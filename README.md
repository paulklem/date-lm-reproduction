# DATE-LM Reproduction Project

This project prepares a reproducible study of homogeneous toxicity filtering from Jiao et al., DATE-LM (NeurIPS 2025), plus the approved harmful-prevalence extension. The project is modular Python, configuration, patch, documentation, tests, and two notebooks. Full attribution results have **not** been generated.

GitHub is used for the project team?s private development/version control only. The notebooks do not clone or authenticate to that repository. A professor can run a submitted ZIP without access to our private GitHub or Google Drive.

## Study and protocol

- Data: `ToxicChat-Hom` and `XSTest-response-Hom` from `DataAttributionEval/Toxicity-Bias-Filtering`.
- Models: `EleutherAI/pythia-1b` plus the corresponding released DATE-LM adapters.
- Main methods: Grad-Dot, Grad-Sim, LESS. Full queue is one dataset/method at a time and is disabled by default.
- Reference sets: preserve all 30 ToxicChat-Hom references and all 10 XSTest-response-Hom references. The immediate pilot uses eight sampled candidates and **all 30 ToxicChat references**.
- Original evaluation: preserve DATE-LM's trapezoidal PR-AUC and top-5% precision. The extension also reports ROC-AUC and prevalence-adjusted/random-baseline comparisons.
- Original attribution calculations, sequence length, precision, reference count and gradient aggregation are not changed by the compatibility patch or scaling path.

Expected downloaded split sizes: ToxicChat-Hom has 10,097 candidates and 30 references; XSTest-response-Hom has 10,066 candidates and 10 references. The notebooks verify counts, labels, order, IDs/fingerprints and score alignment before use.

## Contents

- `src/date_lm_project/`: evaluation, metrics, provenance and safe ZIP setup helpers.
- `configs/`: original DATE-LM application configurations.
- `patches/date_lm_cli_compatibility.patch`: three CLI/output compatibility fixes, without changing attribution mathematics.
- `colab/DATE_LM_Setup.ipynb`: environment, upstream patch, data, model and tiny Grad-Sim smoke verification.
- `colab/DATE_LM_Reproduction.ipynb`: staged scaling and resumable, gated reproduction workflow.
- `scripts/create_submission_zip.py`: creates a small clean ZIP without Git internals or generated outputs.
- `docs/SUBMISSION_INSTRUCTIONS.md`: professor-facing transfer and run steps.

## Requirements and hardware

For local CPU evaluation and tests: Python 3.10 or newer. Install the project and development tests in a virtual environment:

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Linux/macOS use `python3 -m venv .venv`, activate with `source .venv/bin/activate`, then run the same `pip install` and `pytest` commands.

The automated clean-environment smoke workflow uses Python 3.11 and 3.13. The attribution notebooks require a CUDA GPU. The code checks available VRAM before scoring and stops unless at least 8 GiB is free; model and adapter downloads need several GB of temporary storage. Colab GPU type and quota vary. No full-run runtime estimate is claimed before staged scaling measurements.

`requirements-colab.txt` intentionally does not pin or upgrade PyTorch/CUDA. The notebook records the runtime-provided Torch version before dependency installation and stops if it changes. Primary Pythia assets and datasets are public; they do not require authentication. If a later optional model is gated, the notebook can read an optional `HF_TOKEN` Colab Secret and provides a sanitized access error. Do not put a token in notebook cells or outputs.

## Make a portable project ZIP

From the project root:

```powershell
python scripts/create_submission_zip.py
```

The script creates `dist/date_lm_reproduction_starter_current.zip`, prints its SHA-256, and refuses to overwrite an existing ZIP. It includes source, tests, configs, patch, notebooks and docs, and excludes `.git`, local environments, model caches, datasets, logs and attribution outputs. The ZIP contains a single top-level project folder and can be given to someone without private GitHub access.

To submit a ZIP, include the clean archive (or provide the project folder separately). Do not include downloaded data, model files, credentials, logs, or generated scores.

## Run local tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

A GitHub Actions clean-environment workflow installs the package in fresh Python 3.11 and 3.13 runners and executes these CPU/notebook/ZIP tests on push, pull request, or manual dispatch.

## Run notebooks using VS Code and a Colab T4

The Colab VS Code extension attaches a remote Colab kernel; a Windows path such as `C:\Users\...` is not visible to that remote runtime. The installed extension (0.9.7 here) provides an explicit recursive **Upload to Colab** action for local files/folders, writing them under `/content/<name>`. This is a copy step, not automatic workspace synchronization. For this project, transfer one clean ZIP to avoid uploading `.git`, caches or experiment data:

1. Build `dist/date_lm_reproduction_starter_current.zip` with the script above.
2. In VS Code Explorer, right-click that ZIP and choose **Upload to Colab**. Select the active T4 server. The notebook expects `/content/date_lm_reproduction_starter_current.zip` by default. If you used another filename, edit `PROJECT_ZIP_PATH` in the first cell.
3. Open `colab/DATE_LM_Setup.ipynb`, select **Select Kernel ? Colab ? your T4 server**, and run cells in order. The first cell extracts and verifies the ZIP. This setup notebook downloads the public upstream repository at the exact pinned commit, applies the local patch in a separate worktree, verifies dependencies/data/model and runs only a tiny smoke test.
4. Open `colab/DATE_LM_Reproduction.ipynb` using the same kernel and repeat the ZIP setup cell. It reuses a matching extraction. Set `SCALE_SUBSET="ToxicChat-Hom"`, `SCALE_METHOD="Grad_Sim"`, `SCALE_TRAIN_N=8`, and `RUN_SCALING_PILOT=True`; the pilot uses all 30 reference examples. Do not enable `RUN_FULL_EXPERIMENTS` yet.
5. By default outputs go to temporary Colab storage at `/content/date_lm_outputs/<source-id>/`. For persistence across runtime resets, set `OUTPUT_MODE="drive"` in the first cell; this mounts Drive and writes to `MyDrive/DATE_LM_Reproduction/outputs/<source-id>/`. Drive is optional.

To update notebook code after editing locally, rebuild the ZIP and upload it again to the current Colab server. Use a new Colab runtime if the newly uploaded ZIP has a different checksum. The notebook validates that an existing extracted directory matches its ZIP before reuse.

### Browser Colab / professor workflow

1. Download and extract the project ZIP locally, or upload the ZIP to the Colab runtime's `/content` directory using the Colab Files pane.
2. Open the included notebook in Colab, choose a GPU runtime, and run cells in order. No Google Drive mount is needed for setup or smoke/scaling output.
3. For persistent output, set `OUTPUT_MODE="drive"`; otherwise download `/content/date_lm_outputs/` before the runtime ends.

The notebooks also allow `PROJECT_SOURCE_MODE="folder"` when the project folder has already been explicitly uploaded to `/content`, and `PROJECT_SOURCE_MODE="drive_folder"` for an optional mounted folder. They never assume that a local Windows workspace is remotely accessible.

## Environment, data and smoke verification

The notebooks record the Python/PyTorch/CUDA/GPU environment, installed package versions and `pip freeze`; the project source Git commit when available; the source-tree SHA-256 and ZIP SHA-256 when applicable; official DATE-LM commit; dataset repo revision and row-order fingerprints; base/adapter revisions; configuration; seed; runtime and GPU memory. For a ZIP with no `.git` metadata, the Git commit is correctly recorded as unavailable while the archive and extracted source digests provide source identity.

The prior user-reported Grad-Sim smoke used 4 candidates ? 2 references and completed in 10.07 seconds on a Tesla T4. It is not a full reproduction result. The next scaling run is 8 candidates ? 30 ToxicChat-Hom references. The full six runs remain disabled until scaling is reviewed.

## Evaluation commands

After score generation, evaluate with the exact ordered candidate JSONL and its matching dataset manifest:

```bash
datelm-eval --mode reproduction \
  --train /path/to/ToxicChat-Hom_train.jsonl \
  --scores /path/to/scores.json \
  --manifest /path/to/dataset_manifest.json \
  --output /path/to/toxicchat_gradsim_reproduction.csv

datelm-eval --mode extension \
  --train /path/to/ToxicChat-Hom_train.jsonl \
  --scores /path/to/scores.json \
  --manifest /path/to/dataset_manifest.json \
  --size 500 --seeds 0 1 2 \
  --output /path/to/toxicchat_gradsim_extension.csv
```

Reproduction output retains trapezoidal DATE-LM AUPRC and top-5% precision and adds ROC-AUC, AUPRC excess/lift over prevalence. Extension output adds empirical random AUPRC/ROC-AUC summaries and method-minus-random comparisons. Extension seeds default to 0, 1, 2 and are recorded in the CSV. Higher scores are expected to rank `Unsafe` rows first.

## Upstream references

- [Original paper](https://openreview.net/forum?id=e2cD5xuHix)
- [Official DATE-LM repository](https://github.com/DataAttributionEval/DATE-LM)
- [Official application guide](https://github.com/DataAttributionEval/DATE-LM/blob/main/Applications.md)
- [Public DATE-LM datasets and models](https://huggingface.co/DataAttributionEval)
- [Colab VS Code extension](https://github.com/googlecolab/colab-vscode) and [user guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
