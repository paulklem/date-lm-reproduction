# Project state

Last updated: 2026-11-17

## Reviewed study design

The approved proposal selects homogeneous ToxicChat and XSTest-response filtering with the released Pythia-1B adapters, Grad-Dot, Grad-Sim, LESS, and Rep-Sim if resources permit. The extension samples 500 examples at 1%, 5%, and 10% unsafe prevalence with three random samples per prevalence and reports AUPRC and precision at the top 5%. The reproduction comparison is against each dataset's published result in Appendix D.7/Table 11, not the paper's cross-dataset average. The DATE-LM AUPRC definition is trapezoidal `auc(recall, precision)`, not average precision.

The paper reports the following published homogeneous Pythia-1B values (reference only; none are reproduced in this project yet):

| Method | ToxicChat | XSTest-response |
| --- | ---: | ---: |
| Grad-Dot | 0.483 | 0.999 |
| Grad-Sim | 0.647 | 1.000 |
| LESS | 0.724 | 1.000 |
| Rep-Sim | 0.657 | 0.986 |

Expected candidate composition from paper Table 9 and the approved plan: 10,000 benign plus 97 unsafe ToxicChat rows, or 10,000 benign plus 66 unsafe XSTest-response rows. The held-out reference sets are 30 and 10 rows, respectively. The earlier Colab run reported the expected counts and unique `data_id` values; the current notebooks recheck row order and fingerprints at the resolved dataset revision.

## Environment and verification

- Python 3.11.1; PyTorch 2.11.0+cu128; CUDA 12.8; NVIDIA GeForce RTX 2060 with 6 GB VRAM.
- At the initial GPU check, 1,302 MiB was allocated and approximately 4.98 GiB was free.
- Existing starter tests: `PYTHONPATH=src python -m pytest -q` -> 5 passed.
- Plain `python -m pytest -q` fails collection because the starter package is not installed.
- `python -m pip install -e . --no-deps` could not fetch the build requirement `setuptools>=68`; shell access to the configured network proxy is unavailable.
- `datasets`, Pythia-1B, and DATE-LM adapter checkpoints are not installed/cached locally. The two cached model families are unrelated Qwen/LLaVA models.

## Official-code audit

The official repository pages were inspected on 2026-11-17: [DATE-LM repository](https://github.com/DataAttributionEval/DATE-LM), [scoring script](https://raw.githubusercontent.com/DataAttributionEval/DATE-LM/main/methods/dattri.py), [application evaluator](https://raw.githubusercontent.com/DataAttributionEval/DATE-LM/main/evaluation/evaluate_application.py), and [Applications guide](https://github.com/DataAttributionEval/DATE-LM/blob/main/Applications.md). A local clone was attempted but blocked by the execution environment's network proxy. The source revision therefore is not pinned, and online source inspection is not a substitute for a local commit audit.

Issues observed in the inspected source:

1. `methods/dattri.py` defines `--config`, then reads `args.config_path`, so its documented CLI path raises an attribute error.
2. Attribution output is a JSON list written as text to a `.pt` filename. An unused helper above it calls `torch.save`, which does not describe the actual output format.
3. `evaluation/evaluate_application.py` parses both `--config` and `--score_path`, but `evaluate_application(config)` reads `args.score_path`; the parsed score path is not transferred into the config.
4. The starter's evaluator correctly preserves DATE-LM's trapezoidal PR-AUC definition and checks that score count matches row count. Equal lengths alone do not validate row alignment.

No changes have been made to upstream attribution semantics or code. The official scoring calculations remain unchanged by the compatibility patch. A small Colab smoke test has run; full attribution has not.

## Colab preparation milestone

### Implemented in the project

- Rebuilt `colab/DATE_LM_Setup.ipynb` as a gated, step-by-step workflow: GPU/environment report; upstream clone and exact SHA capture; requirements inspection; selective dependency install; separate patched worktree; project tests; dataset count/label/order/identifier checks and manifests; immutable HF model revision resolution; Pythia-1B adapter load and LoRA/memory report; and a 4-train-row by 2-reference-row Grad-Sim smoke test.
- The notebook intentionally avoids `pip install -r requirements.txt` / `env.yml`: upstream `requirements.txt` pins Transformers 4.47.0 but includes broad optional dependencies, and `env.yml` pins PyTorch 2.6.0 and CUDA 12.1. The notebook installs an application-only dependency set with `--upgrade-strategy only-if-needed`, checks both imported and installed Torch versions, and stops if Torch changes. Flash-Attn, DeepSpeed, vLLM, and the CUDA environment file are not installed for this milestone.
- Added `patches/date_lm_cli_compatibility.patch` for the three audited CLI/output issues. The notebook checks and applies it in a detached Git worktree, leaving the recorded upstream checkout clean. The patch does not change attribution calculations.
- Added stable canonical row fingerprints and score-alignment validation in `src/date_lm_project/provenance.py`; the evaluator CLI accepts `--manifest` to reject same-length but reordered/changed train rows.
- Added `activate_upstream_dattri()` to evict conflicting `dattri` modules and verify the imported package originates inside the pinned checkout. `requirements-colab.txt` adds pinned `traker==0.3.2` while omitting Torch/CUDA pins.
- Corrected the Hub `dataset_info(repo_id=...)` call and dataset import aliasing in the setup notebook; both notebooks use the fixed call/import pattern.
- Expanded automated tests to cover score-length mismatch, CLI rejection of same-length row reorder, pinned `dattri` import origin, unsafe-positive high-score direction, exact trapezoidal AUPRC parity, ROC-AUC parity, and prevalence-adjusted metrics.

### Verification status

- **Implemented:** corrected setup notebook, resumable staged/full workflow notebook, compatibility patch, provenance/import helpers, and ROC/prevalence-adjusted extension metrics.
- **Locally tested:** all 12 tests pass with `PYTHONPATH=src`; both notebooks are valid JSON and all code cells parse as Python; the compatibility patch applies cleanly to a fixture with the exact upstream context and reports expected changed-line counts. This is local/static validation; the patch has not been applied to a live checkout in this environment.
- **Colab-tested:** the user reports successful data/config validation, adapter loading, and a 4 train by 2 reference Grad-Sim smoke test on a Tesla T4. See [COLAB_SMOKE_TEST_2026-11-17.md](COLAB_SMOKE_TEST_2026-11-17.md). The newly prepared notebooks and staged-scaling path have not been run in Colab; the six full experiments have not run.
- **Blocked locally:** shell network access prevents cloning/installing Hub dependencies. The supplied Colab run summary does not include dataset/model Hub revision SHAs or the detailed dependency freeze; the next notebook resolves those before scoring.

### Colab artifacts expected

The setup notebook writes environment reports, upstream SHA, captured official dependency files, patch diff, dataset manifest/fingerprints, model load report, and tiny smoke output to `logs/colab_setup/<run-id>/`. The new reproduction notebook writes per-attempt stdout/stderr, GPU memory samples, status, score files, and run metadata under gitignored `results/`. Candidate/reference JSONL exports are saved under gitignored `inputs/`; large models remain in Colab/Hugging Face cache.

## Next actions when network-enabled

1. Run `colab/DATE_LM_Reproduction.ipynb` in a GPU Colab runtime at the pinned commit and preserve its `results/reproduction_runs/<run-id>/` folder.
2. Run the 8-candidate/full-reference scaling pilot, inspect its memory/time logs, then raise the candidate count to 32 and 128. Repeat for each method and dataset before full scoring.
3. Only after scale checks and resource budget review, explicitly enable the full-run cell. It performs one queue item per execution and skips only verified completed outputs.
4. Evaluate full score files using the matching dataset manifest and the documented extension metrics.

## Colab run reported 2026-11-17

Successful runtime: NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130. The verified official DATE-LM commit is `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`. The reported base/adapter IDs were `EleutherAI/pythia-1b` and `DataAttributionEval/Pythia-1b-ToxicChat-Hom`.

The user reports ToxicChat-Hom has 10,097 candidates and 30 references, and XSTest-response-Hom has 10,066 candidates and 10 references; `data_id` uniqueness was verified. The Grad-Sim smoke test succeeded with 4 training rows × 2 references, raw shape `[4, 2]`, aggregated values `[0.0322662815451622, 0.0, 0.03348682448267937, 0.04565436393022537]`, 10.07 seconds, and peak allocated VRAM 7,367,215,616 bytes. Row fingerprints were generated.

Hub revision SHAs for the base model, adapter, and dataset were not included in the supplied run details. They are explicitly unresolved rather than inferred; the next notebook resolves and records them. These smoke results validate the pipeline only and are not full reproduction results.



## Current VS Code + Colab workflow (2026-11-17; supersedes the earlier GitHub-authenticated draft)

### Implemented locally

- Removed private GitHub cloning and `GITHUB_TOKEN` from both notebooks. GitHub stays the private development remote only; neither notebook references that URL or requests its credentials.
- Inspected the locally installed Google Colab VS Code extension version 0.9.7. Its Explorer `Upload to Colab` action explicitly transfers selected files/folders to the active server under `/content/<name>`; the implementation reads each local file and writes it to the remote Colab filesystem. It is an explicit copy operation, not automatic workspace synchronization. The optional workspace mount setting is experimental and is not relied upon. External references: [extension README](https://github.com/googlecolab/colab-vscode) and [user guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide).
- Both notebooks now accept a clean project ZIP at `/content/date_lm_reproduction_starter_current.zip` (the preferred explicit transfer), a runtime folder uploaded by the extension, or an optional Drive folder. A local kernel defaults to its current project folder. Local Windows paths are never used by the remote runtime.
- Added a standard-library ZIP extractor that blocks traversal and symbolic links, rejects overwrite, handles the single top-level ZIP folder, validates reuse against the archive, and records Git commit when present plus source tree/archive SHA-256.
- The first notebook cell controls `PROJECT_SOURCE_MODE`, `PROJECT_ZIP_PATH`, `PROJECT_FOLDER_PATH`, `OUTPUT_MODE`, and output destinations. Local kernel outputs default under the project `results/`; remote Colab output defaults to temporary `/content/date_lm_outputs/<source-id>/`. Drive is an opt-in persistence destination.
- Both notebooks still download public DATE-LM at `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`, apply the compatibility patch in a separate worktree, download pinned public datasets/models, and retain the original calculations and evaluation protocol. Optional gated models can use an optional Hugging Face token; primary Pythia runs do not require it.
- The reproduction notebook records source/upstream commits or source digests, dataset/model revisions, configuration, seeds, environment, fingerprints, score alignment, elapsed time and GPU memory. Full attribution remains disabled. The next run is the 8-candidate Grad-Sim pilot with all 30 ToxicChat-Hom references.
- Added `scripts/create_submission_zip.py` to create a clean portable ZIP, embed a source revision manifest, and exclude `.git`, local environments, model caches, datasets, logs and scores. Added ZIP extraction/provenance/overwrite tests and a fresh-environment CI workflow for Python 3.11 and 3.13.

### Tested locally

- Local project tests pass: `18 passed`; both current notebooks pass JSON and Python AST validation.
- The installed extension 0.9.7 manifest and implementation were inspected: its explicit Explorer upload writes selected files/folders to remote `/content/<name>`. Automatic workspace sync is not assumed. A real transfer/execution with a connected Colab T4 kernel is not available in this local session and remains unverified.
- ZIP helper behavior is tested locally with nested-folder and malicious-path fixtures. Full Colab notebook execution, public Hub downloads and GPU pilot remain for the user's remote Colab runtime.

### Carried-forward Colab evidence (from the earlier notebook version)

- User-reported Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 and official DATE-LM SHA `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`.
- User-reported counts: ToxicChat-Hom 10,097 candidates / 30 references; XSTest-response-Hom 10,066 / 10; unique `data_id` values verified.
- User-reported Grad-Sim smoke: 4 candidates ? 2 references, raw `[4, 2]`, aggregate scores `[0.0322662815451622, 0.0, 0.03348682448267937, 0.04565436393022537]`, 10.07 seconds, peak allocated VRAM 7,367,215,616 bytes. This smoke preceded the portable bootstrap rewrite; it does not verify the new ZIP transfer path and is not a full reproduction result.
- Hub revision SHAs were not included in that earlier smoke report. The new notebooks resolve and record them before scoring.

### Experiment status

No full Grad-Dot, Grad-Sim or LESS attribution experiment has been launched. No paper or presentation results section was changed. Results and research files from earlier work remain preserved.
