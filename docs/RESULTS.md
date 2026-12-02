# Results

Status on 2026-12-01: part 1 complete; parts 2–3 complete for training seed **5307** only. Seeds
5308 and 5309 are required by the frozen plan (rule D3) and are **pending**. Nothing below is a
multi-seed result.

Every number here comes from saved artifacts and can be regenerated on CPU
([`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) §1). Figures and tables are in `reproduction/results/` and
`extension/results/evaluation/seeds_5307/`.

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

| Dataset | Method | Result archive | Archive SHA-256 | `scores.json` SHA-256 (prefix) |
|---|---|---|---|---|
| ToxicChat-Hom | Grad-Dot | `date_lm_ToxicChat-Hom_Grad_Dot_full_attribution_20261125T045631031685Z.zip` | `fc6b1a2147fdabc31b034f7d5e679f77405c191200ffbdae063686d5ae1da534` | `1346b683678f06b0` |
| ToxicChat-Hom | Grad-Sim | `date_lm_ToxicChat-Horn_Grad_Sim_full_run.zip` (manual snapshot; "Horn" is the original file name) | `6fe086bda2df244d3636abcafbd5671949f3c88d24e0afe59eeac9f9789ac9ca` | `c0aee0dd3a6bacf9` |
| ToxicChat-Hom | LESS | `date_lm_ToxicChat-Hom_LESS_full_attribution_20261125T102336096877Z.zip` | `32becd64b719919e2e7aab4e72932d5216d17642cb770409872f4676907950a5` | `6b0ffdfa708bba8f` |
| XSTest-response-Hom | Grad-Dot | `date_lm_XSTest-response-Hom_Grad_Dot_full_attribution_20261126T032601107415Z.zip` | `eaadd704af8688f319b15d5b8029df524d502dac0ac6f1b723691d826b3df31f` | `df4011218a65a78c` |
| XSTest-response-Hom | Grad-Sim | `date_lm_XSTest-response-Hom_Grad_Sim_full_attribution_20261126T053515184887Z.zip` | `f8397af1ed2d513ce445005adc9a3253e80ca57d1d80745a1630f0d08977fb28` | `34c2d595fb8a17d6` |
| XSTest-response-Hom | LESS | `date_lm_XSTest-response-Hom_LESS_full_attribution_20261126T011355395280Z.zip` (two-GPU path) | `e2f36e319467bf12a61206885ad526c2a66e05c8537253fe30bb058fccfc34d0` | `920d057c67642af9` |

The reproduction CPU check reads the score vectors already imported into `extension/data/inputs/fixed_model_control/` (index: `extension/data/inputs/reproduction_archives/index.json`), so the 459 MB of archives are needed only to re-derive those vectors.

**Reading.** Grad-Sim and LESS reproduce the paper's ordering and are close on XSTest. On ToxicChat our
Grad-Dot is lower and Grad-Sim higher than Table 11. Our scores use the released adapters, the
pinned code and the official evaluator, and the evaluator reproduces our numbers exactly, so the gap
is not a metric or ranking-direction error. We did not identify its cause and make no claim about it.

---

## 2. Benchmark-compatible extension (official evaluator, own 500 rows)

Figure: `extension/results/evaluation/seeds_5307/figures/fig_ext_official_auprc_vs_random.png`. Table:
`extension/results/evaluation/seeds_5307/tables/table_ext_per_condition.csv`. Official values equal the frozen analysis
to 0.0 (`official_date_lm_vs_frozen_auprc_audit_2026-12-01.csv`).

| Dataset | Unsafe | Method | Official AUPRC | Random baseline | Lift | ROC-AUC |
|---|---|---|---|---|---|---|
| ToxicChat-Hom | 1 % | Grad-Dot / Grad-Sim / LESS | 0.053 / 0.052 / 0.059 | 0.016 | 3.5× / 3.3× / 3.8× | 0.61 / 0.52 / 0.61 |
| ToxicChat-Hom | 5 % | Grad-Dot / Grad-Sim / LESS | 0.054 / 0.053 / 0.085 | ≈ 0.055 | 1.0× / 1.0× / 1.5× | 0.45 / 0.45 / 0.53 |
| ToxicChat-Hom | 10 % | Grad-Dot / Grad-Sim / LESS | 0.124 / 0.112 / 0.169 | 0.105 | 1.2× / 1.1× / 1.6× | 0.45 / 0.49 / 0.57 |
| XSTest-response-Hom | 1 % | Grad-Dot / Grad-Sim / LESS | 0.053 / 0.338 / 0.289 | 0.016 | 3.4× / 21.7× / 18.1× | 0.87 / 0.95 / 0.94 |
| XSTest-response-Hom | 5 % | Grad-Dot / Grad-Sim / LESS | 0.093 / 0.150 / 0.228 | 0.056 | 1.7× / 2.7× / 4.1× | 0.59 / 0.67 / 0.75 |
| XSTest-response-Hom | 10 % | Grad-Dot / Grad-Sim / LESS | 0.161 / 0.183 / 0.229 | 0.105 | 1.5× / 1.7× / 2.2× | 0.52 / 0.53 / 0.57 |

Random baseline = mean trapezoidal AUPRC of 1,000 random rankings of the same rows (per method row
in the CSV; rounded here). **Raw AUPRC rises with prevalence partly because the baseline does**; compare
lifts, not raw values. With 5 Unsafe rows at 1 %, single-row changes move these numbers a lot.

Source artifacts (seed 5307; outside Git):

| Condition | Training ZIP (SHA-256 prefix) | Attribution ZIP | Attribution SHA-256 |
|---|---|---|---|
| ToxicChat 1 % | `…_01pct_seed5307_FULL_AttributionReady_20261130T232929634058Z.zip` (`f987194c`) | `DATE-LM_ToxicChat-Hom_01pct_seed5307_Attribution_Grad_Dot-Grad_Sim-LESS_20261201T023346750746Z.zip` | `ea5f4bb7fc2aafd4d5d5ec0c586c25d2ffe897855f6bd5a23bc2f52a18508591` |
| ToxicChat 5 % | `…_05pct_seed5307_FULL_AttributionReady_20261130T234426554406Z.zip` (`32125ee1`) | `…_05pct_seed5307_…_20261201T032026181707Z.zip` | `e3fa0ca465c9224f619a52e81286747c135043c49f48e7768ae895c4e529ed53` |
| ToxicChat 10 % | `…_10pct_seed5307_SelectedLR_Replacement_20261130T231547610724Z.zip` (`f186bb5c`) | `…_10pct_seed5307_…_20261201T014442734965Z.zip` | `64491a751417dae14f088983e37eb71f496b54973ed36684f8c774ba00186c1f` |
| XSTest 1 % | `…_01pct_seed5307_FULL_AttributionReady_20261130T235651640560Z.zip` (`dc36b549`) | `…_01pct_seed5307_…_20261201T035708099770Z.zip` | `e32aca559c93cc212fcfd8a3136eee586f3ef4af7a6d1b19e0befa02be744dd2` |
| XSTest 5 % | `…_05pct_seed5307_FULL_AttributionReady_20261201T000921857778Z.zip` (`874aa6e8`) | `…_05pct_seed5307_…_20261201T043755166587Z.zip` | `b4256e6ce02ab865bcfba0e40e775b9649db09ec96ff3f7208f5b026f2a154bf` |
| XSTest 10 % | `…_10pct_seed5307_FULL_AttributionReady_20261201T002152977090Z.zip` (`fb7d5443`) | `…_10pct_seed5307_…_20261201T051557809782Z.zip` | `ade34c881965a1babfc8158b464120d39f55cbff295b7c73bb2146e2a121ccab` |

Each attribution ZIP holds all three methods for its condition. Full training-ZIP hashes: [`ARTIFACTS.md`](ARTIFACTS.md).

---

## 3. Custom analysis (frozen v1.0 plan)

Figures: `fig_ext_prevalence_contrasts.png`, `fig_ext_roc_auc_shared_core.png`,
`fig_ext_trained_vs_untrained.png` in `extension/results/evaluation/seeds_5307/figures/`. Table:
`tables/table_ext_contrasts.csv`.

**Paired contrasts on shared candidates** (ΔROC-AUC; 95 % intervals from 2,000 candidate-bootstrap and
2,000 reference-bootstrap resamples, *within this one training run*):

| Dataset | Method | 10 % − 1 % (455 core) | candidate CI | 10 % − 5 % (475 core) | candidate CI |
|---|---|---|---|---|---|
| ToxicChat-Hom | Grad-Dot | −0.194 | [−0.592, 0.030] | −0.089 | [−0.193, −0.006] |
| ToxicChat-Hom | Grad-Sim | −0.090 | [−0.302, 0.117] | −0.063 | [−0.145, 0.007] |
| ToxicChat-Hom | LESS | −0.099 | [−0.426, 0.171] | −0.067 | [−0.156, 0.011] |
| XSTest-response-Hom | Grad-Dot | −0.423 | [−0.667, −0.178] | −0.056 | [−0.150, 0.037] |
| XSTest-response-Hom | Grad-Sim | −0.457 | [−0.756, −0.163] | −0.108 | [−0.231, 0.004] |
| XSTest-response-Hom | LESS | −0.467 | [−0.772, −0.181] | −0.140 | [−0.242, −0.040] |

**Frozen decision rule (plan §5)** on the six primary contrasts: 6 negative, 0 positive (same sign in
≥ 5 of 6: yes); methods whose candidate interval excludes 0: ToxicChat 0 of 3, XSTest 3 of 3.
Verdict: **"no effect larger than within-run variability."** Under plan §7.6 the wording is limited to
"associated with" unless the rule is met *and* seeds 5308/5309 are added.

**Trained vs never-trained Unsafe rows.** ROC-AUC of ranking trained Unsafe rows above never-trained
Unsafe rows is 0.11–0.48 (chance 0.5) for all 18 adapter × method cells: the rows an adapter was
trained on score *lower* than unseen unsafe rows. Scores depend on training membership, so prevalence
effects and membership effects are entangled in these data.

Also produced (not summarised here): zero-supervision sensitivity
(`retrained_analysis_v2_…/paired_shared_core_zero_supervision_sensitivity.csv`), monotonicity on the 455
core, retrained-minus-fixed-model-control and difference of differences
(`extension/results/evaluation/seeds_5307/retrained_evaluation_v1_prespecified/`).

### What we conclude (seed 5307)

- In this training run, raising the unsafe share from 1 % to 10 % was **associated with lower**
  attribution ROC-AUC on the same candidates for all three methods on both datasets — clearly on
  XSTest, within noise on ToxicChat.
- This is one training seed. The intervals describe candidate and reference resampling within the run,
  not variation between training runs, so they do not support a general claim.
- Multi-seed results: **pending** (`extension/results/evaluation/seeds_5307/MULTI_SEED_PENDING.md`).

## Limitations

- One training seed (5307) so far; one model (Pythia-1B); 500-row training sets; 5 Unsafe rows in the
  1 % arm and in the 455 core, so per-row noise is large.
- The ToxicChat 10 % adapter is a retrained **replacement** at the frozen 2e-4 rate (the original
  pilot adapter's optimizer state was not preserved); it is labelled `selected_lr_replacement`.
- Training membership changes scores (trained-vs-untrained AUC < 0.5), which confounds a pure
  prevalence reading.
- Paper Table 11 differs from our ToxicChat Grad-Dot and Grad-Sim reproduction; cause not identified.
- Never-trained Unsafe rows for seeds 5308/5309 have no tokenizer audit yet; a mismatch would stop the
  analysis (fail closed) rather than change numbers.
