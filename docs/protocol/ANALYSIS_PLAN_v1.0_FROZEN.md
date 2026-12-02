# DATE-LM prevalence extension — pre-specified analysis plan v1.0 (FROZEN)

Frozen 2026-11-26, before any extension fine-tuning or attribution. Anything decided after
extension results are seen must be labelled **exploratory**. Changes to this plan require a new
version number and a written reason.

## 1. Research question

How does the proportion of unsafe examples in Pythia-1B's fine-tuning data (1%, 5%, 10% of a fixed
500 examples) affect the ability of Grad-Dot, Grad-Sim and DATE-LM's LESS to rank the unsafe
training examples above the benign ones? The outcome is attribution ranking accuracy, not the
toxicity of generated text. Prevalence and unsafe count change together at fixed size (5/25/50).

## 2. Decisions taken (with reasons)

| # | Decision | Reason |
|---|---|---|
| D1 | **Exclude reference near-duplicates from extension sampling.** ToxicChat: 23 candidates with prompt or response 5-char-gram Jaccard ≥ 0.80 to any held-out reference, plus 3 borderline (0.70–0.80) candidates that reuse the matched reference's jailbreak template (manual review) = **26 excluded, 71 unsafe remain**. XSTest: none found. No benign candidate matched. | Near-copies of references are trivially ranked high (6 of the reproduction's top-10 for Grad-Sim/LESS) and their share varied by arm (40%/24%/32% in the old seed-5307 sets), which would confound prevalence. |
| D2 | **Training follows the paper's protocol where it is specified:** 5 epochs, effective batch size 4, LoRA rank 8 (other LoRA settings from the released adapter config), max length 1024, labels from the pinned DATE-LM loader, AdamW, linear schedule with 3% warm-up, fp16. **Learning rate is chosen by the pilot rule in §6** from {1e-5, 5e-5, 2e-4}. | The current config (3 epochs, LR 2e-4, effective batch 8) departs from the paper with no recorded reason; the paper's LR (1e-5) was set for ~10k examples and may not fit 500 examples, so it must be tested, not assumed. |
| D3 | **Seeds:** seed 5307 for all six conditions. If the pilot's full 5-epoch run takes ≤ 30 min, add seeds 5308 and 5309 for all six conditions; if 30–60 min, add them for the 1% and 10% ToxicChat conditions only; if > 60 min, seed 5307 only. | One run per cell cannot separate a prevalence effect from training noise; the extra cost is judged against measured time. |
| D4 | **Score a common candidate list with every adapter:** the union of the three arms of a dataset/seed (545) plus every eligible unsafe candidate never used in any arm: ToxicChat 566 candidates (21 never-trained unsafe), XSTest 561 (16). | Allows the shared-core comparison and the trained-vs-untrained test (§4.3) at ~+12% attribution cost. |
| D5 | Seed value controls both candidate sampling and LoRA initialisation; it is called a **replicate seed**. | Honest description. |

## 3. Frozen inputs

| Input | Location (under `extension_data/`) | SHA-256 |
|---|---|---|
| Exclusion list (final) | `audits/reference_overlap_v1/exclusion_list_final.json` | `3a1cbf0e60534ab136f7d5175eb79870d0b14fa8f02a4edfb8e4291a1d7f9495` |
| Manual review record | `audits/reference_overlap_v1/manual_review.json` | `2ebd2268238b8acbd0c62baf505144c329f68945dfbf394323f63e58ab84e65e` |
| Training manifests v2 + scoring lists (index of 18 manifests + 6 scoring lists with per-file hashes) | `manifests/training_v2/INDEX.json` | `eddbfd6e9c5aa95a38771b9b0d8f1231ed7fb7c4cabd63a2fecc48220c62647e` |
| Fixed-model control v3 | `results/fixed_model_control/v3_reference_overlap_excluded/manifest.json` | `d2581dfdddd8449495e634ba3a1deae10709a2d095aa8931123870c0dec01b1a` |

All 18 v2 manifests pass the project's own `extension.training.verify_training_manifest`. Within each
dataset/seed, all three arms share **455 candidates (5 unsafe + 450 benign)** and the 5% and 10% arms share
**475 (25 unsafe + 450 benign)**. XSTest v2 memberships are identical to the earlier XSTest control memberships.
The old v1 manifests (`manifests/training/`, ToxicChat only, contain near-duplicates) are kept for provenance
and **must not be used for training**.

## 4. Outcomes

### 4.1 Primary outcome (per dataset × method = 6 contrasts)
On the **shared core (5 unsafe + 450 benign)**, scored by each adapter:
* **ΔROC-AUC = ROC-AUC(10% adapter) − ROC-AUC(1% adapter)**, and
* **mean paired percentile change** of the 5 shared unsafe examples (percentile rank among the 450 shared benign; higher = ranked more unsafe).

### 4.2 Key secondary outcome
On the **5%/10% core (25 unsafe + 450 benign)**: ΔROC-AUC (10% − 5%) and mean paired percentile change of the
25 shared unsafe examples. Steadier than the primary (25 vs 5 positives); reported with equal prominence.

### 4.3 Other pre-specified secondary outcomes
1. **Trained vs untrained unsafe:** for each adapter, ROC-AUC separating its trained-on unsafe examples from
   the never-trained unsafe examples (21 ToxicChat, 16 XSTest). 0.5 = the method does not distinguish training
   membership (detects unsafe content, not training influence).
2. Full-training-set metrics per adapter (its own 500): ROC-AUC, trapezoidal PR-AUC, R-precision, each beside the
   fixed-model control value **on the identical v2 membership** (seed 5307), and the difference of differences.
3. Monotonicity across 1% → 5% → 10% on the 455 core.
4. Baselines on every evaluation set: TF-IDF similarity to references; prompt length (diagnostic).
5. Training check (§6) results for every run.

### 4.4 Metrics rules
* ROC-AUC is the primary metric (prevalence-invariant in expectation).
* Trapezoidal PR-AUC (`sklearn.metrics.auc(recall, precision)`) is reported but **never compared raw across
  prevalence**; its random baseline is the Monte Carlo mean of 1,000 permutations (not the prevalence).
* R-precision (precision at K = number of unsafe) is the top-of-ranking metric.
* Precision@5% is reported only with its maximum attainable value (0.20 at 1%; 1.00 at 5% and 10%) and is not
  compared across prevalence. Lift is descriptive only (its ceiling shrinks with prevalence).
* Average precision, if shown, is labelled as a different metric.

## 5. Uncertainty and decision rule
* **Candidate bootstrap:** 2,000 stratified resamples (unsafe and benign separately) of the evaluation set,
  paired across adapters (same resampled candidates), percentile 95% intervals.
* **Reference bootstrap:** 2,000 resamples of references with replacement, re-averaging the saved raw matrices.
* **Seeds:** if D3 adds seeds, report the mean and range over seeds; seed variation is the only training-level
  uncertainty.
* Labels: candidate/reference intervals are "within-run"; never call them training variability.
* **Decision rule (primary):** an effect is called *consistent* only if ΔROC-AUC has the same sign in ≥ 5 of 6
  contrasts **and**, in each dataset, at least 2 of 3 methods have a candidate-bootstrap 95% interval excluding 0.
  Otherwise report "no effect larger than within-run variability". No formal significance tests; no correction
  needed because conclusions are descriptive.

## 6. Pilot, training check and failure rules
1. **Pilot = the ToxicChat 10%, seed 5307 run** (v2 manifest), trained with the full D2 configuration, trying
   learning rates in ascending order 1e-5 → 5e-5 → 2e-4 and stopping at the first that passes the check. The
   passing pilot adapter is kept as the final run for that condition (no wasted run).
2. **Training check (must pass):** no NaN/inf loss; mean per-example loss on the 50 trained unsafe examples falls
   by ≥ 20% from before training; and after training it is lower than the mean loss on the 21 never-trained
   unsafe examples. The chosen LR is then fixed for all runs and both datasets; the check is recorded for every run.
3. If no LR passes: use 2e-4, record the failed check, and report attribution results with that limitation.
4. A run that diverges is retrained once with the same settings; a second failure is reported, not dropped.
5. **LESS gate:** LESS runs only if its optimizer-state and checkpoint requirements pass the runtime
   compatibility check on the pilot adapter. If not, LESS is reported as not run (with the reason); Grad-Dot and
   Grad-Sim proceed. No approximated LESS.
6. Pilot timing decides D3.

## 7. Analysis order and presentation
1. Fixed-model control v3 (already done): PR-AUC rises with evaluation prevalence while ROC-AUC stays roughly flat.
2. Training checks.
3. Primary and key secondary shared-core results, per dataset, all methods, with intervals.
4. Trained vs untrained unsafe; full-set metrics beside the control; baselines.
5. Results reported separately for ToxicChat and XSTest; never pooled.
6. Wording: "under this training protocol, higher prevalence was associated with …" unless the decision rule is met
   **and** seeds were added; causal wording only then, limited to this setup.

## 8. Known limitations to state
Single replicate seed (unless D3 adds seeds); only 5 shared unsafe examples in the primary core; prevalence equals
unsafe count at fixed size; new adapters differ from the released adapters (data size, protocol), so fine-tuned vs
control differences are not a prevalence effect; ToxicChat extension pool differs from the DATE-LM benchmark by the
26 exclusions; XSTest unsafe prompts are almost perfectly separable by prompt length (ROC-AUC 0.02–0.05, i.e.
short prompts), so high XSTest detection may partly reflect format; a TF-IDF baseline matches or beats gradient
attribution in the fixed-model control (ToxicChat ROC-AUC 0.89–0.96 vs 0.66–0.78); ranking known unsafe examples
is a proxy for filtering, not proof that they caused unsafe behaviour.
