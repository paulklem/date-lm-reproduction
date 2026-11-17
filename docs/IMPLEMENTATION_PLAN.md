# Implementation plan and acceptance gates

## Phase 0 — Verify upstream, environment, provenance
- [x] Record the official SHA and Colab Python/PyTorch/CUDA/GPU version (user-reported; detailed package freeze still pending).
- [x] Confirm Hugging Face configs and dataset counts/labels: ToxicChat-Hom, XSTest-response-Hom.
- [x] Confirm the ToxicChat-Hom adapter and Pythia-1B base model load; their Hub revision SHAs remain to be logged.
- [ ] Confirm exact benchmark score alignment (train row index to score list index).
- [x] Compare original paper Tables 9 and 11 (Appendices D.2 and D.7).
- [ ] Check dataset usage terms, model licenses and access requirements.

### Initial local audit note (2026-11-17)
- Environment observed: Python 3.11.1, PyTorch 2.11.0+cu128, CUDA runtime 12.8; RTX 2060 (6 GB) visible. At inspection, 1,302 MiB was allocated and approximately 4.98 GiB free.
- At the time of the local audit, the DATE-LM repository was inspected through its official GitHub source pages, but cloning into `upstream/DATE-LM` failed because shell network access was blocked. The Colab run reported below later supplied the full commit SHA.
- The reviewed official source confirms three execution issues: `methods/dattri.py` parses `--config` but loads `args.config_path`; its JSON output is written to a `.pt` path; and `evaluation/evaluate_application.py` takes `score_path` from CLI but then evaluates a config object that does not receive it. Keep any later compatibility fixes local and document them as patches.
- The install attempt for the starter package failed because pip could not reach its package index to fetch the declared `setuptools>=68` build requirement. `datasets` is absent. The five existing tests pass with `PYTHONPATH=src` set (`5 passed`).
- At the time of that local audit, no DATE-LM dataset or Pythia checkpoint was in the local Hugging Face cache, and no local attribution results had been generated.

### Colab preparation progress (2026-11-17)
- [x] Prepare an ordered Colab notebook for environment capture, upstream SHA, selective dependencies, dataset provenance, adapter load, and tiny Grad-Sim smoke test.
- [x] Add a CLI/output compatibility patch isolated from the official checkout; notebook applies it only in a detached worktree.
- [x] Add tests for score/data count, ordered-row fingerprints, positive-class score direction, and DATE-LM trapezoidal PR-AUC parity.
- [x] Validate both notebooks' JSON/Python syntax and verify the compatibility patch applies to exact-context fixtures; run unit tests (`12 passed`).
- [x] Record the successful Colab smoke report supplied by the user: T4, Python 3.13.16, Torch 2.14.1+cu130, official commit SHA, dataset counts/unique `data_id`, adapter load, Grad-Sim shape/scores/runtime/peak memory.
- [ ] Recover/log the base, adapter, and dataset Hub revision SHAs and full dependency freeze; these values were not included in the supplied smoke summary.
- [ ] Execute the new staged-scaling notebook in Colab. The notebook has not yet been tested after its latest local edits.
- [ ] Inspect scaling outputs and resource use before enabling any full run.

## Phase 1 — Evaluation sanity check (CPU, no LLM)
- [x] Implement original-style trapezoidal PR-AUC and precision top 5%.
- [x] Implement fixed 500-size prevalence sampling, 1/5/10%, 3 seeds.
- [x] Implement strict shape / label validation and synthetic tests.
- [x] Run real data count/label validation in Colab (10k benign; 97/66 unsafe expected, as reported by user).
- [x] Test the evaluator's score direction with synthetic data (higher score ranks Unsafe as positive); real attribution score orientation remains to be validated on Colab outputs.
- [x] Test row-order fingerprint validation and exact trapezoidal AUPRC parity against scikit-learn.

## Phase 2 — Original reproduction
- [ ] Run Pythia-1B + ToxicChat-Hom Grad_Dot, Grad_Sim, LESS (one at a time).
- [ ] Run Pythia-1B + XSTest-response-Hom same methods.
- [ ] Compare results to Appendix D.7 dataset-specific AUPRC, NOT Table 4 mean.
- [ ] Optional Rep-Sim and Llama-3.2-1B after core results.
- [ ] If GPU OOM, record exact traceback/config and use authorized stronger GPU.

## Phase 3 — Extension
- [ ] Reuse original scores without changing candidate record order.
- [ ] Independently create 500-row stratified candidate subsets.
- [ ] Run all combinations of target 1%, 5%, 10% x 3 seeds.
- [x] Implement ROC-AUC, AUPRC excess/lift over prevalence, empirical random AUPRC/ROC-AUC, and normalized AUPRC gain over random.
- [ ] Report raw AUPRC, top-5% precision, ROC-AUC, prevalence-adjusted comparisons, and measured random baselines on actual score files.
- [ ] Report mean/std across seeds; avoid causal claims about model safety.
- [ ] Recognize that sampling changes both prevalence and candidate composition; it does NOT retrain models.

## Phase 4 — Academic deliverables
- [ ] Preserve actual runtime, peak GPU memory, software versions, limitations.
- [ ] Generate figures from measured CSVs; do not invent numerical results.
- [ ] Finish ACL final report using actual data (template separate from 2-page proposal).
- [ ] Complete 7–8 minute deck with figures after results exist.

## Important upstream issues to investigate
- `methods/dattri.py` CLI uses `args.config_path` but parser defines `--config`.
- `evaluation/evaluate_application.py` calls `evaluate_application(config)`, while function reads `args.score_path`; verify local version and fix locally if needed.
- `methods/dattri.py` opens an output named `.pt` in text mode and JSON-dumps scores; scores are JSON, not Torch binary.
- `methods/run-application.sh` expects `yq`; run Python entrypoints directly after verifying patches, or install yq.
- The DATE-LM AUPRC is `auc(recall, precision)` rather than average precision; avoid silently changing the metric.
- Paper's homogeneous setup is benign UltraChat + unsafe data; heterogeneous adds safe-aligned distractors.


## GitHub source and persistent Colab workflow (2026-11-17)
- [x] Prepare both notebooks to authenticate a private GitHub clone through Colab Secret `GITHUB_TOKEN` without persisting or displaying the secret.
- [x] Use an ephemeral source checkout and separate Drive persistence, scoped by project commit and dataset revision.
- [x] Add rerun guards for partial/mismatched outputs, immutable score provenance, ordered row alignment, per-attempt memory/runtime logs, and commit-scoped output folders.
- [x] Keep full experiment switch disabled; stage scaling before any six-run execution.
- [x] Expand `.gitignore`, add notebook security/syntax tests, and update project state.
- [x] Run local tests and notebook validation after this change: `14 passed`; both notebooks parse as JSON and Python AST, outputs are cleared.
- [x] Initialize a project-level `main` repository, add the requested `origin`, review and commit the 33-file appropriate project inventory locally (`ac89357d0e053f7c15a5f0f3af1f2d7ce5bbfc6e`). The parent School repository remains untouched.
- [ ] Inspect the private remote branch/history and push/reconcile without overwriting remote work. Network is currently blocked; no remote SHA has been verified.
- [ ] Open the current `main` notebook in Colab, add secret, and verify private clone, revision manifests, and Drive persistence in a fresh runtime.
- [ ] Do not launch six full jobs until every method/dataset has staged-scale evidence and the runtime/resource budget has been reviewed.

### Current acceptance status
- Notebook tests and local project tests: pending local run.
- Colab execution of the GitHub-authenticated notebooks: not yet run; existing prior smoke report applies to the preceding Drive-folder notebook version only.
- Six full attribution runs: not started.
- GitHub push: blocked until remote access is available; local commit SHA is not a remote SHA and no remote state has been assumed.
