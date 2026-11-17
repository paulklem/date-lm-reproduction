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

Expected candidate composition from paper Table 9 and the approved plan: 10,000 benign plus 97 unsafe ToxicChat rows, or 10,000 benign plus 66 unsafe XSTest-response rows. The held-out reference sets are 30 and 10 rows, respectively. All counts and row ordering still need verification against the downloaded dataset revision.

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



## GitHub and fresh-session Colab workflow (2026-11-17)

### Implemented locally

- Both Colab notebooks now clone the private `paulklem/date-lm-reproduction` repository into the ephemeral `/content/date-lm-reproduction` checkout. They read `GITHUB_TOKEN` only from Colab Secrets and send it through a process-only Git HTTP extra header. The token is not embedded in cells, printed, written to Git config, or copied to Drive. The notebooks fail closed on an unexpected origin or modified checkout.
- Drive is mounted separately at `/content/drive/MyDrive/DATE_LM_Reproduction`. Logs and manifests are stored below `logs/`; dataset JSONL/manifest copies below revision-scoped `inputs/`; scores below `results/<project-commit>/`. This prevents outputs from mixing project commits. Model weights remain in Colab/Hugging Face cache.
- Run IDs have microsecond resolution; full/scaling outputs refuse mismatched or partial score/metadata pairs, verify provenance and score alignment before reuse, and do not overwrite existing pairs. Full experiments remain disabled and advance one method/dataset at a time. Scaling uses the full reference split and monitors elapsed time, GPU memory, logs, and row alignment.
- `.gitignore` excludes credentials, environment files, Hugging Face caches/checkpoints, datasets, score outputs, runtime logs, temp files and local environments while retaining source, tests, config, notebooks, documentation, paper and slide drafts.
- Added notebook syntax and private-secret/output-path policy tests.

### Colab evidence carried forward

- User-reported successful setup/smoke environment: Python 3.13.16; PyTorch 2.14.1+cu130; NVIDIA Tesla T4. Official DATE-LM commit: `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`.
- User-reported data checks: ToxicChat-Hom 10,097 candidates / 30 references; XSTest-response-Hom 10,066 / 10; unique `data_id` values verified. Dataset Hub revision SHA is not in the supplied report and will be written by a future notebook execution.
- User-reported Pythia-1B ToxicChat-Hom adapter loaded; model Hub revision SHAs were not supplied and are resolved and persisted by the notebook before scoring.
- User-reported Grad-Sim smoke: 4 candidates ? 2 references, raw score shape `[4, 2]`; aggregate scores `[0.0322662815451622, 0.0, 0.03348682448267937, 0.04565436393022537]`; 10.07 seconds; peak allocated memory 7,367,215,616 bytes; row fingerprints generated. This is a smoke test, not a reproduction result.

### Git status and remote limitation

- The workspace path inherits an unrelated parent Git directory at `C:/Users/paulk/OneDrive/School`, whose ownership triggers Git's dubious-ownership guard and whose worktree contains unrelated uncommitted files. The project must use a nested project-level repository; no parent-repository changes are staged.
- Local shell network access to GitHub is unavailable (`git ls-remote` cannot connect to the configured proxy), and the connected GitHub tool is unavailable in this session. Therefore the current private repository's branch/history cannot be inspected, and no remote commit can be verified or pushed from this runtime. Do not force-push or treat a local SHA as a GitHub SHA. A project-level `main` repository with the requested origin now contains a local root commit `ac89357d0e053f7c15a5f0f3af1f2d7ce5bbfc6e`. The private remote branch/history remains uninspected and this SHA is local only, not verified on GitHub. A push is deferred until a network-enabled session can inspect remote history and safely reconcile it; no force-push was attempted.
- No full Grad-Dot, Grad-Sim, or LESS experiment has been launched. No results section in the paper or slides was changed.
