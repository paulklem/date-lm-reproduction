# Presentation validation (2026-12-03, revision 3)

This report covers `DATE_LM_Presentation.pptx` (12 slides), built by `npm run build`, which runs
`build/build_deck_final.js`. Every number on a slide was checked against the source file listed below. No
experimental result, manifest, training artifact or attribution file was changed.

## Completeness

- `multi_seed_status.json` reports `complete`: seeds 5307, 5308 and 5309, with 0 missing results each.
- All 18 attribution ZIPs (54 method results) passed strict verification and restore on 2026-12-03.
- The four slide figures (`figures/slide_*.png`) were re-plotted at slide size from the saved CSVs below, with
  larger text. Only means over seeds were computed; each value is plotted as saved. The original generated
  figures are still in `extension/results/evaluation/seeds_5307-5308-5309/figures/`.

Revision 3 removed the training-examples-versus-candidates slide and rewrote every slide for easier reading
(about 920 words on screen, down from about 1,450). ROC-AUC is now also given in plain words ("9 times in 10").
Those phrases round the means in `monotonicity_455_core.csv`:
- XSTest 1 %: 0.87–0.95 → "about 9 in 10"; 10 %: 0.32–0.42 → "3–4 in 10".
- ToxicChat 1 %: 0.60–0.69 → "6–7 in 10"; 10 %: 0.46–0.62 → "5–6 in 10".

Slide numbers in the table below are revision 2's: slide 8's facts now appear only in the speaker notes of
slide 7, and slides 9–13 became slides 8–12.

## Sources

| Slide | Finding | Source |
|---|---|---|
| 2 | Paper, authors, venue, 3 tasks, leaderboard, "no single method dominates" | arXiv 2507.09424v2; NeurIPS 2025 D&B proceedings page |
| 3 | Authors fine-tuned with LoRA rank 8, 5 epochs, LR 1e-5 (batch 4 for 1B models) | paper Appendix D.4 |
| 3 | Released checkpoint is the final one: epoch 5.0, step 12,625 of 12,625; includes `optimizer.bin` | HF `DataAttributionEval/Pythia-1b-ToxicChat-Hom` `trainer_state.json`, file list |
| 3 | Reproduction loaded the released checkpoints at revisions `0123a11c` / `5cc4144d` and did no training | run archives `model_revisions.json`, `run_configuration.json` |
| 3 | 10,000 benign + 97 / 66 unsafe; 30 / 10 references | `reproduction/results/tables/dataset_statistics.csv` |
| 4 | LESS projection dimension 8,192; score = mean over references | paper Appendix B; `DATE-LM/configs/toxicity-bias.yaml`; `methods/dattri.py` |
| 5 | Mine 0.037 / 0.290 / 0.282, 0.175 / 0.683 / 0.731; paper 0.084 / 0.106 / 0.388, 0.483 / 0.647 / 0.724 | `main_results.csv`; CPU rerun of the official evaluator (PASS); paper Table 11, Pythia-1b rows |
| 5 | Checks behind "Checked" and "Unresolved" | `REPRODUCTION_INVESTIGATION.md` |
| 7 | 495/5, 475/25, 450/50; 5 epochs; LR 2e-4; 18 adapters; 54 results | frozen plan v1.0 / v1.1; training manifests; attribution audit |
| 8 | 566 = 495 benign + 50 unsafe + 21 never trained; 561 = 495 + 50 + 16; nested arms; 455 / 475 shared cores, identical in all 3 seeds | `extension/data/manifests/attribution_scoring_v1/*/seed_*/scoring_candidates.json` checked against `training_v2/*/seed_*/unsafe_*.json` |
| 9 | Shared-core ROC-AUC means: XSTest 0.874 / 0.945 / 0.947 (1 %) → 0.321 / 0.372 / 0.417 (10 %); ToxicChat 0.645 / 0.600 / 0.686 → 0.462 / 0.540 / 0.620 | `monotonicity_455_core.csv` |
| 10 | XSTest 10 % − 1 % means −0.553 / −0.573 / −0.531 ("about 0.55"); 9 of 9 negative, 9 of 9 intervals below 0; ToxicChat 7 of 9 negative (2 positive), 0 of 9 intervals exclude 0 | `seed_summary_delta_roc_auc.csv`, `paired_contrasts_bootstrap.csv` |
| 10 | Decision rule verdict "no effect larger than within-run variability" (pre-registered on seed 5307) | `decision_rule.json` |
| 11 | Random AUPRC baseline 0.016 (1 %) → 0.105 (10 %); official AUPRC means | `full_metrics_by_view.csv` (`random_pr_auc_mc_mean`), `official_auprc_by_condition.csv` |
| 11 | Membership AUC 0.046–0.476, below 0.5 in 54 of 54 | `trained_vs_untrained_unsafe.csv` |
| 12 | T4 GPUs, ≈ 16 GPU-hours, ≈ 12 min training + 31–36 min scoring, package versions | `runtime_resources.csv`, `extension/README.md`, `requirements-gpu.txt` |
| 13 | TF-IDF ROC-AUC 0.971 / 0.961 | `final_report/data/full_pool_baselines.csv` |

## Separation and wording checks

- Slides 1–5 cover only the original DATE-LM paper and the reproduction. Extension-specific LoRA settings, the
  500-example sets, seeds and adapters first appear on slide 7.
- The authors' fine-tuning (slide 3) and my extension fine-tuning (slide 7) are labelled separately.
- The conclusion uses "associated with" or "went with", as plan §7.6 requires; no slide claims a causal or
  general effect.
- Bootstrap intervals are labelled as within-run. Variation between runs is described only through the 3 seeds.
- AUPRC is never compared raw across prevalence; it is shown against its random baseline.

## Build and render

- `npm run build` (from `build/`) wrote 13 slides, and the pptx skill's `validate.py` passed.
- The deck was rendered to PDF and checked slide by slide. No overflow, clipped text or overlaps remain after
  the revision 3 rewrite. Body text is 18–23 pt and captions are 15–17 pt; figure text is 16–22 pt at slide
  size.
- `render_check` reported nothing for any of the four slide figures.
- Timing: the notes plan 6 min 55 s; the on-screen text reads aloud in about 6 minutes, leaving time to expand
  (7–8 minutes in total).

## Not verified

- Why four reproduction values differ from the paper (see `REPRODUCTION_INVESTIGATION.md`).
- The one-line descriptions of the two datasets on slide 3 come from inspecting the rows.
