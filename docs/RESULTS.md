# Results

Status on 2026-12-06: all parts complete. The extension covers the three training seeds required by
the frozen plan (rule D3): 5307, 5308 and 5309, i.e. 18 adapters × 3 methods = 54 results
(`multi_seed_status.json`: `complete`). The write-up is [`../paper/main.pdf`](../paper/main.pdf).

Every number here comes from saved artifacts and can be regenerated on CPU
([`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) §1). Figures and tables are in `reproduction/results/` and
`extension/results/evaluation/seeds_5307-5308-5309/` (the earlier single-seed analysis in
`seeds_5307/` is kept unchanged for history).

The results fall into three kinds, which are kept apart throughout:

1. **Reproduction** — DATE-LM's released adapters and methods, official evaluator, official population.
2. **Benchmark-compatible extension** — our retrained adapters, the same official evaluator and the
   same population rule (each model's own training rows).
3. **Custom analysis** — the frozen v1.0 extension plan's metrics (ROC-AUC contrasts on shared
   candidates, bootstrap intervals, decision rule). These are not DATE-LM metrics.

---

Design, populations and the decision rule: [`METHODOLOGY.md`](METHODOLOGY.md).

---

## 1. Reproduction (official DATE-LM evaluator)

Figure: `reproduction/results/figures/fig01_pr_auc_by_method.png` (values checked against the official
evaluator). Table: `reproduction/results/tables/official_date_lm_vs_project_auprc.csv`.

| Dataset | Method | Official AUPRC | Our pipeline | \|diff\| | Paper Table 11 | ROC-AUC | Random AUPRC |
|---|---|---|---|---|---|---|---|
| ToxicChat-Hom | Grad-Dot | 0.0372 | 0.0372 | 7e-18 | 0.084 | 0.678 | 0.010 |
| ToxicChat-Hom | Grad-Sim | 0.2901 | 0.2901 | 1e-16 | 0.106 | 0.780 | 0.010 |
| ToxicChat-Hom | LESS | 0.2819 | 0.2819 | 6e-17 | 0.388 | 0.769 | 0.010 |
| XSTest-response-Hom | Grad-Dot | 0.1752 | 0.1752 | 0 | 0.483 | 0.966 | 0.007 |
| XSTest-response-Hom | Grad-Sim | 0.6833 | 0.6833 | 1e-16 | 0.647 | 0.977 | 0.007 |
| XSTest-response-Hom | LESS | 0.7313 | 0.7313 | 3e-16 | 0.724 | 0.946 | 0.007 |

Source artifacts (part 1; kept in `reproduction/results/kaggle_archives/`, outside Git; see [`ARTIFACTS.md`](ARTIFACTS.md)):

| Dataset | Method | Result archive | Archive SHA-256 | `scores.json` SHA-256 (prefix; corrected 2026-12-06) |
|---|---|---|---|---|
| ToxicChat-Hom | Grad-Dot | `date_lm_ToxicChat-Hom_Grad_Dot_full_attribution_20261125T045631031685Z.zip` | `fc6b1a2147fdabc31b034f7d5e679f77405c191200ffbdae063686d5ae1da534` | `e642ad82c6b6db8c` |
| ToxicChat-Hom | Grad-Sim | `date_lm_ToxicChat-Horn_Grad_Sim_full_run.zip` (manual snapshot; "Horn" is the original file name) | `6fe086bda2df244d3636abcafbd5671949f3c88d24e0afe59eeac9f9789ac9ca` | `387fa92fa37f840b` |
| ToxicChat-Hom | LESS | `date_lm_ToxicChat-Hom_LESS_full_attribution_20261125T102336096877Z.zip` | `32becd64b719919e2e7aab4e72932d5216d17642cb770409872f4676907950a5` | `80fb20b0dec8a638` |
| XSTest-response-Hom | Grad-Dot | `date_lm_XSTest-response-Hom_Grad_Dot_full_attribution_20261126T032601107415Z.zip` | `eaadd704af8688f319b15d5b8029df524d502dac0ac6f1b723691d826b3df31f` | `a90cbe047637f9fe` |
| XSTest-response-Hom | Grad-Sim | `date_lm_XSTest-response-Hom_Grad_Sim_full_attribution_20261126T053515184887Z.zip` | `f8397af1ed2d513ce445005adc9a3253e80ca57d1d80745a1630f0d08977fb28` | `2d969e13f83b1faa` |
| XSTest-response-Hom | LESS | `date_lm_XSTest-response-Hom_LESS_full_attribution_20261126T011355395280Z.zip` (two-GPU path) | `e2f36e319467bf12a61206885ad526c2a66e05c8537253fe30bb058fccfc34d0` | `43a05ab61512e505` |

The reproduction CPU check reads the score vectors already imported into `extension/data/inputs/fixed_model_control/` (index: `extension/data/inputs/reproduction_archives/index.json`), so the 459 MB of archives are needed only to re-derive those vectors.

**Reading.** XSTest Grad-Sim and LESS are close to the paper (0.683 vs 0.647; 0.731 vs 0.724). XSTest
Grad-Dot is much lower (0.175 vs 0.483), and on ToxicChat our Grad-Dot and LESS are lower and Grad-Sim
higher than Table 11. Our scores use the released adapters, the
pinned code and the official evaluator, and the evaluator reproduces our numbers exactly, so the gap
is not a metric or ranking-direction error. We did not identify its cause and make no claim about it.

---

## 2. Benchmark-compatible extension (official evaluator, own 500 rows; mean of 3 seeds)

Figure: `extension/results/evaluation/seeds_5307-5308-5309/figures/fig_ext_official_auprc_vs_random.png`.
Tables: `…/tables/table_ext_per_condition.csv` (means and ranges) and
`…/official_date_lm_evaluation_v1/official_auprc_by_condition.csv` (all 54 values, one per seed).

| Dataset | Unsafe | Method | Official AUPRC | Random baseline | Lift | ROC-AUC |
|---|---|---|---|---|---|---|
| ToxicChat-Hom | 1 % | Grad-Dot / Grad-Sim / LESS | 0.052 / 0.121 / 0.117 | 0.016 | 3.4× / 7.9× / 7.0× | 0.65 / 0.60 / 0.69 |
| ToxicChat-Hom | 5 % | Grad-Dot / Grad-Sim / LESS | 0.101 / 0.058 / 0.087 | 0.056 | 1.8× / 1.1× / 1.6× | 0.50 / 0.49 / 0.56 |
| ToxicChat-Hom | 10 % | Grad-Dot / Grad-Sim / LESS | 0.153 / 0.121 / 0.183 | 0.105 | 1.5× / 1.2× / 1.7× | 0.49 / 0.51 / 0.56 |
| XSTest-response-Hom | 1 % | Grad-Dot / Grad-Sim / LESS | 0.059 / 0.301 / 0.419 | 0.016 | 3.8× / 18.6× / 27.0× | 0.88 / 0.95 / 0.95 |
| XSTest-response-Hom | 5 % | Grad-Dot / Grad-Sim / LESS | 0.132 / 0.174 / 0.261 | 0.055 | 2.4× / 3.1× / 4.7× | 0.60 / 0.65 / 0.69 |
| XSTest-response-Hom | 10 % | Grad-Dot / Grad-Sim / LESS | 0.157 / 0.182 / 0.233 | 0.105 | 1.5× / 1.7× / 2.2× | 0.51 / 0.54 / 0.56 |

Random baseline = mean trapezoidal AUPRC of 1,000 random rankings of the same rows (per method row
in the CSV; rounded here). **Raw AUPRC rises with prevalence partly because the baseline does**; compare
lifts, not raw values. With 5 Unsafe rows at 1 %, single-row changes move these numbers a lot (for
example ToxicChat Grad-Sim at 1 % ranges 0.020–0.291 across seeds).

Source artifacts: the 18 attribution ZIPs and 18 training ZIPs listed with SHA-256 in
[`ARTIFACTS.md`](ARTIFACTS.md). Each attribution ZIP holds all three methods for its condition.

---

## 3. Custom analysis (frozen v1.0 plan)

Figures: `fig_ext_prevalence_contrasts.png`, `fig_ext_roc_auc_shared_core.png`,
`fig_ext_trained_vs_untrained.png` in `extension/results/evaluation/seeds_5307-5308-5309/figures/`.
Tables: `tables/table_ext_contrasts.csv`, `retrained_evaluation_v1_prespecified/paired_contrasts_bootstrap.csv`
and `seed_summary_delta_roc_auc.csv`. Every per-seed contrast with both intervals is listed in
`extension/results/evaluation/seeds_5307-5308-5309/EXTENSION_RESULTS.md`.

**How the candidates are chosen.** For each seed, the frozen manifests draw 50 eligible Unsafe rows and
495 Benign rows in a fixed random order; the 1 %, 5 % and 10 % sets are prefixes of these lists
(5 + 495, 25 + 475, 50 + 450). The 455 candidates in all three sets (Unsafe 1–5 + Benign 1–450) form the
primary shared core; the 475 in both the 5 % and 10 % sets form the secondary core. Each adapter scores
one common list of 566 (ToxicChat) or 561 (XSTest) candidates against every reference; a candidate's
score is its mean over references, and each evaluation selects rows from that list without rescoring.

**Paired contrasts on shared candidates** (ΔROC-AUC = 10 % adapter minus 1 % or 5 % adapter, same
candidates; mean and range over the three seeds):

| Dataset | Method | 10 % − 1 % (455 core): mean [min, max] | runs < 0 | 10 % − 5 % (475 core): mean [min, max] |
|---|---|---|---|---|
| ToxicChat-Hom | Grad-Dot | −0.184 [−0.308, −0.049] | 3 of 3 | −0.029 [−0.089, +0.019] |
| ToxicChat-Hom | Grad-Sim | −0.060 [−0.208, +0.120] | 2 of 3 | −0.008 [−0.062, +0.032] |
| ToxicChat-Hom | LESS | −0.066 [−0.220, +0.121] | 2 of 3 | −0.032 [−0.073, +0.042] |
| XSTest-response-Hom | Grad-Dot | −0.553 [−0.662, −0.423] | 3 of 3 | −0.086 [−0.104, −0.056] |
| XSTest-response-Hom | Grad-Sim | −0.573 [−0.678, −0.457] | 3 of 3 | −0.105 [−0.122, −0.084] |
| XSTest-response-Hom | LESS | −0.531 [−0.580, −0.467] | 3 of 3 | −0.124 [−0.140, −0.100] |

Within-run 95 % intervals (2,000 candidate-bootstrap and 2,000 reference-bootstrap resamples) on the
primary contrast: the candidate interval excludes 0 in 9 of 9 XSTest runs and 0 of 9 ToxicChat runs.

**Frozen decision rule (plan §5)**, applied as frozen to the six seed-5307 primary contrasts: 6
negative, 0 positive (same sign in ≥ 5 of 6: yes); methods whose candidate interval excludes 0:
ToxicChat 0 of 3, XSTest 3 of 3 (the rule needs ≥ 2 of 3 on each dataset). Verdict: **"no effect
larger than within-run variability."** Under plan §7.6 the wording is limited to "associated with".

**Trained vs never-trained Unsafe rows.** ROC-AUC of ranking trained Unsafe rows above never-trained
Unsafe rows is 0.046–0.476 (chance 0.5) in all 54 adapter × method cells: the rows an adapter was
trained on score *lower* than unseen unsafe rows. Scores depend on training membership, so prevalence
effects and membership effects are entangled in these data.

**Zero-supervision sensitivity (amendment v1.1).** Removing the identity-verified zero-supervision
Benign rows from the shared cores (9 to 15 rows, depending on dataset and seed) leaves the sign of all 36 per-seed contrasts unchanged
(`retrained_analysis_v2_…/paired_shared_core_zero_supervision_sensitivity.csv`).

Also produced (not summarised here): monotonicity on the 455 core, retrained-minus-fixed-model-control
and difference of differences (`extension/results/evaluation/seeds_5307-5308-5309/retrained_evaluation_v1_prespecified/`).

### What we conclude

- Across three training seeds, raising the unsafe share from 1 % to 10 % was **associated with lower**
  attribution ROC-AUC on the same 455 candidates. On XSTest this held for every method in every seed,
  with intervals excluding 0; on ToxicChat the mean was negative but the seeds disagreed in sign for
  Grad-Sim and LESS and no interval excluded 0.
- The frozen decision rule was not met (ToxicChat), so the result is reported as an association, not
  as an effect of prevalence.

## Limitations

- Three training seeds; one model (Pythia-1B); 500-row training sets; 5 Unsafe rows in the 1 % arm and
  in the 455 core, so per-row noise is large.
- The ToxicChat 10 % seed-5307 adapter is a retrained **replacement** at the frozen 2e-4 rate (the
  original pilot adapter's optimizer state was not preserved); it is labelled `selected_lr_replacement`.
- Training membership changes scores (trained-vs-untrained AUC < 0.5), which confounds a pure
  prevalence reading.
- Paper Table 11 differs from our reproduction for Grad-Dot on both datasets and for all three methods
  on ToxicChat; the cause was not identified (see `../presentation/REPRODUCTION_INVESTIGATION.md`).
