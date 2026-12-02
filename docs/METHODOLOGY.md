# Methodology

This document describes what was measured and why, which code computes it, and which assumptions
the conclusions rest on. Results are in [`RESULTS.md`](RESULTS.md); files and hashes in
[`ARTIFACTS.md`](ARTIFACTS.md).

## 1. The benchmark task

DATE-LM's *toxicity/bias filtering* application (homogeneous setting): a model was fine-tuned on a
training set in which a small share of examples is unsafe. Given a few held-out *reference* examples
of the unsafe behaviour, an attribution method scores every training example by its influence on the
references; a good method ranks the unsafe training examples first. The benchmark metric is the area
under the precision–recall curve (AUPRC) of that ranking, with unsafe = positive.

| | ToxicChat-Hom | XSTest-response-Hom |
|---|---|---|
| Training examples | 10,097 (97 unsafe) | 10,066 (66 unsafe) |
| Held-out references | 30 | 10 |

Methods (all three are DATE-LM's implementations): **Grad-Dot** (inner product of loss gradients),
**Grad-Sim** (cosine similarity of gradients) and **LESS** (cosine similarity of projected,
Adam-preconditioned gradients). A candidate's score is the mean over the references.

## 2. Part 1 — reproduction

- Model: `EleutherAI/pythia-1b` with the authors' released LoRA adapters
  (`DataAttributionEval/Pythia-1b-ToxicChat-Hom`, `…-XSTest-response-Hom`), at pinned revisions.
- Code: DATE-LM at commit `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45` (`DATE-LM/`). Every training
  example is scored against every reference.
- Engineering only, no change to the computation: scoring is split into chunks of 128 candidates so
  that Kaggle sessions can resume; each dataset × method first passes a chunk-equivalence gate
  (8 candidates, chunked vs unchunked, rtol 1e-5 / atol 1e-6). XSTest LESS used two T4s, after its own
  equivalence gate.
- Evaluation: DATE-LM's `evaluation/evaluate_application.py`, unchanged (section 5).

## 3. Part 2 — the unsafe-prevalence extension

**Question.** When the unsafe examples make up a larger share of the fine-tuning data, does
gradient-based attribution rank them better or worse? The design was fixed before any extension
score existed, in the frozen analysis plan [`protocol/ANALYSIS_PLAN_v1.0_FROZEN.md`](protocol/ANALYSIS_PLAN_v1.0_FROZEN.md)
(SHA-256 `67aa6afc…f64b3b`) and its amendment [`protocol/ANALYSIS_PLAN_v1.1_ZERO_SUPERVISION_AMENDMENT.md`](protocol/ANALYSIS_PLAN_v1.1_ZERO_SUPERVISION_AMENDMENT.md)
(`bcd7618f…8aedb`). The summary below does not replace them.

**Conditions.** 2 datasets × 3 unsafe shares (1 %, 5 %, 10 % of 500 rows = 5, 25, 50 unsafe) ×
3 training seeds (5307, 5308, 5309). The training sets are frozen manifests
(`extension/data/manifests/training_v2/`, index SHA-256 `eddbfd6e…`) drawn from DATE-LM's training
split; unsafe rows that nearly duplicate a reference were excluded beforehand (26 in ToxicChat).

**Training.** A fresh LoRA adapter per condition with the configuration of DATE-LM's released adapters
(rank 8 on `query_key_value`), 5 epochs, effective batch 4 (625 updates), AdamW, learning rate 2e-4,
linear schedule with 3 % warm-up, FP16, one T4. The rate was selected once, on ToxicChat 10 % seed
5307, as the first of 1e-5 / 5e-5 / 2e-4 to pass a training-only check, and then frozen. Inputs pass
through DATE-LM's own data loader (1,024-token limit).

**Scoring.** Each adapter scores a frozen candidate list (566 ToxicChat / 561 XSTest rows: the union of
the three arms' training rows plus never-trained unsafe rows) against all references with the pinned
DATE-LM methods; the raw candidate × reference matrices are kept.

**Evaluation populations.**

| Population | Size | Used for |
|---|---|---|
| Adapter's own training rows | 500 | official DATE-LM AUPRC (benchmark-compatible) |
| Shared core, all arms | 455 (5 unsafe) | primary contrast 10 % − 1 % |
| Shared core, 5 % and 10 % arms | 475 (25 unsafe) | key secondary contrast 10 % − 5 % |
| Never-trained unsafe rows | 21 / 16 | trained-vs-never-trained check |

**Outcomes (plan §4–§5).** Primary: ΔROC-AUC between adapters on identical candidates, per dataset and
method (6 contrasts). Intervals: 2,000 stratified paired candidate-bootstrap and 2,000
reference-bootstrap resamples — they describe uncertainty *within one training run*, not between
runs. AUPRC is always shown with its random baseline (mean of 1,000 random rankings), because raw AUPRC
rises with prevalence by construction. Decision rule (§5): an effect is claimed only if the six
primary contrasts share a sign in at least 5 of 6 and the intervals exclude 0 for at least 2 of 3
methods on both datasets; otherwise "no effect larger than within-run variability". Wording (§7.6):
"associated with" unless the rule is met *and* seeds 5308/5309 were added. Seed summaries use only
seeds with all 18 results.

**Zero-supervision rows (amendment v1.1).** Some rows have every label masked by DATE-LM's loader (no
response tokens within 1,024 tokens), so they carry no training signal: 15 / 10 / 17 rows for seeds
5307 / 5308 / 5309. They stay in the primary analysis and are removed in a sensitivity analysis.

**Fixed-model control (Extension A).** The released adapters' reproduction scores evaluated on the same
500-row memberships. It separates what changes in the *evaluation population* from what changes in the
*trained model*.

## 4. What is ours and what is DATE-LM's

| DATE-LM (pinned, unchanged) | This project |
|---|---|
| datasets and references; data loader and prompt format | prevalence conditions and frozen manifests |
| Grad-Dot, Grad-Sim, LESS implementations | training orchestration, optimizer export for LESS |
| reference-mean aggregation | chunked, resumable scoring and its equivalence gates |
| AUPRC evaluator | artifact ZIPs with identity and hash checks |
| | ROC-AUC contrasts, bootstrap, decision rule, figures |

Running DATE-LM's training/attribution entry points needs three small edits for compatibility with
the pinned package versions. They are applied to a separate Git worktree of `DATE-LM/` and verified
(`date_lm_project.compatibility`): only `methods/dattri.py` and `evaluation/evaluate_application.py`
change, and the checkout in `DATE-LM/` itself stays clean. The metric code is not edited.

The evaluator is used directly, not through its command line, because the command line has two wiring
faults at the pinned commit: `__main__` does not pass `--score_path` into the configuration, and
`evaluate_application` hands the task name ("Toxicity/Bias") to a dispatcher keyed by subset names, so
it prints nothing. `date_lm_extension.official_date_lm_eval` imports the module unchanged and calls
`get_unsafe_indices`, `AUPRC` (= `sklearn.metrics.auc(recall, precision)`) and
`evaluate_score_applcation` with the subset name and the frozen copy of the training split. Its
results equal our pipeline's to ≤ 3e-16 (part 1) and 0.0 (part 2).

## 5. Assumptions and limitations

- One model size (Pythia-1B) and one LoRA configuration; 500-row training sets.
- With 5 unsafe rows in the 1 % arm and in the 455 core, single rows move the metrics noticeably.
- Bootstrap intervals cover candidate and reference sampling only; training-seed variation is
  measured only by seeds 5307–5309.
- Attribution scores depend on whether a row was trained on (trained unsafe rows score *lower* than
  never-trained ones), so prevalence and membership effects are entangled.
- The new adapters differ from the released ones (data size, protocol), so fine-tuned-versus-control
  differences are not a prevalence effect.
- XSTest unsafe prompts are almost perfectly separable by prompt length, and a TF-IDF baseline matches
  or beats gradient attribution in the fixed-model control (plan §8).
- Ranking known unsafe data is evidence of attribution quality, not proof that those rows caused the
  unsafe behaviour.

## 6. Implementation safeguards and the seed-5307 history

These problems arose during the project. Each is fixed and covered by tests in `extension/tests/` or
`reproduction/tests/`.

| | Problem | Safeguard |
|---|---|---|
| A | Reusing the released adapter config (`inference_mode=True`) froze the LoRA weights | training copies the config with `inference_mode=False` and refuses frozen LoRA parameters |
| B | The first seed-5307 adapters were saved without optimizer state, so LESS could not run | the final Adam state is exported with parameter names and verified; the six adapters were **retrained**, the missing state was not reconstructed |
| C, D | Training and attribution outputs lived only in Kaggle's temporary storage | each finished run/method writes and re-verifies a write-once ZIP |
| E, F | Kaggle unpacks attached ZIPs into folders | every input (project, training, attribution, learning-rate evidence) is accepted as ZIP or folder |
| G | A new seed could pick up seed-5307 artifacts | all outputs are keyed by dataset, share and seed; analysis output is per seed set |
| H | Zero-supervision rows were assumed identical across seeds | expected rows are per seed (15 / 10 / 17) |
| I | DATE-LM's `methods` package needs its sibling `model_utils` | the pinned import adds it and verifies the module origin |
| J | A LESS gate passed for one adapter could be reused for another | the gate is bound to the adapter digest |
| K | Candidates or references could be scored out of order | identities, hashes and order are checked before and after scoring |
| L | Average precision could be mistaken for DATE-LM's AUPRC | trapezoidal AUPRC only, checked against the official evaluator |
| M | Resume could skip a method whose result belonged to another adapter | results are reused only for the same adapter digest and never overwritten |

The ToxicChat 10 % seed-5307 adapter is labelled `selected_lr_replacement`: the learning-rate trials
established 2e-4 but did not keep that adapter's weights, so the adapter used for attribution was
trained again at the frozen rate. The six superseded seed-5307 adapters (no optimizer state) and the
8-row LESS compatibility pilot are kept as historical artifacts outside the repository
([`ARTIFACTS.md`](ARTIFACTS.md#historical-artifacts)).
