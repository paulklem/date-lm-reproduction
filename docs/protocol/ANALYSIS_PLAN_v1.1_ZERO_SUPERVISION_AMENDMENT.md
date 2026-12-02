# Analysis plan amendment v1.1: pinned zero-supervision rows

**Recorded:** 2026-11-28, before extension fine-tuning or retrained attribution results.
**Scope:** Training-loss handling and a pre-specified shared-core sensitivity analysis only.

## Decision

Retain every one of the 500 examples in each frozen seed-5307 training condition. Use the exact DATE-LM commit `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`, tokenizer, 1,024-token right truncation, prompt masking, and `-100` labels. Do not drop, replace, retokenize, or relabel rows. The frozen manifests, candidate order, shared cores, scoring model, reference sets, and reproduction results remain unchanged.

An example whose entire label sequence is `-100` has no defined per-example mean loss. In training, its objective is represented as a graph-connected zero, so it contributes zero loss and zero gradient. A wholly empty gradient-accumulation window is a hard error before the optimizer can take a momentum-only step. Loss reporting records these rows as undefined with an explicit status and excludes only those undefined records from means. Any non-finite loss on a supervised row, non-finite logits, non-finite Trainer loss/gradient norm, or skipped fp16 optimizer step remains fatal.

## Verified counts and prevalence

Claude's token-level audit and the versioned identity policy were checked against the frozen training manifests, scoring lists, references, source order, IDs, and row hashes. The primary seed-5307 counts are identical for ToxicChat-Hom and XSTest-response-Hom:

| Target unsafe prevalence | Frozen rows | Unsafe rows | Benign rows | Benign rows with no supervised tokens | Rows with supervised tokens | Effective unsafe row prevalence among supervised rows |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 500 | 5 | 495 | 15 | 485 | 1.0309% |
| 5% | 500 | 25 | 475 | 13 | 487 | 5.1335% |
| 10% | 500 | 50 | 450 | 12 | 488 | 10.2459% |

Every listed row is benign; no unsafe training row, held-out reference, or technical-pilot row among the selected first eight has zero supervised tokens. The underlying reason is the unchanged pinned format: for long prompts, right truncation at 1,024 tokens can retain only the prompt, which is then masked. This is not a change to dataset membership. The effective proportions above describe supervised rows and must accompany the nominal frozen 1/5/10% condition labels.

The 12 zero-supervision benign candidates are nested in both seed-5307 shared cores. The primary shared-core analyses retain all rows (455 candidates for the all-arm core; 475 for the 5%-10% core). The pre-specified sensitivity view excludes only those 12 identity-verified rows, yielding 443 and 463 candidates, respectively. It uses the same saved attribution scores and labels for all remaining candidates; it does not recompute attribution or change the primary result. These exclusions may change ranking metrics because they remove a tied benign block and alter evaluation prevalence, so sensitivity values are reported separately and are not substitutes for the primary values.

## Training schedule and optimizer handling

The five-epoch schedule, 500 rows, batch size 1, gradient accumulation 4, optimizer, learning rate, scheduler, and checkpoint plan remain as frozen. With 500 rows, that is 125 optimizer steps per epoch. The implementation must use the actual Transformers `Trainer` accumulation-window count of non-ignored labels to reject a wholly empty window. A CPU replay of the primary seed under the local Torch sampler found no wholly empty four-row window in any of the five epochs; this is diagnostic evidence, not a substitute for testing the pinned Trainer and Kaggle runtime. The per-window guard remains enabled.

The pinned Transformers 4.52.4 causal loss implementation sums ignored-index cross-entropy and divides by `num_items_in_batch` without a zero-denominator special case. A wholly empty accumulation window therefore creates an internal `0/0` NaN loss. The review's reported logged `0.0` is not proof that the loss was finite: Trainer's `logging_nan_inf_filter` can replace a NaN for log aggregation after backpropagation, while a zero gradient may leave the model parameters finite. The original review's probe also did not test fp16. Empty-target handling bypasses only the undefined loss call, and the accumulation-window guard stops before an optimizer step (which could otherwise apply residual Adam momentum even with a zero current gradient). Supervised minibatches continue through the original Trainer/model loss unchanged. FP16 GradScaler behavior and actual Pythia-1B optimization are still unverified until the eight-example GPU technical pilot runs.

## Provenance and limitations

The generated `extension_data/audits/zero_supervision_v1/expected_zero_supervision.json` is an additive, checksum-pinned allowlist derived by checking review evidence against frozen manifests; it does not edit them. The review tokenizer was the Pythia tokenizer bundled with the pinned DATE-LM source. Its bytes were not compared with the Hugging Face tokenizer at the configured base-model revision. Kaggle's CPU formatter audit must therefore confirm the expected row identities against its actual tokenizer before either pilot or full training. A policy mismatch is a hard stop.

The pinned DATE-LM repository does not establish how the released adapters were originally fine-tuned, so the amendment does not claim that their training handled these rows in this way. It preserves the benchmark formatter and frozen extension sample, and records the undefined per-example loss honestly.
