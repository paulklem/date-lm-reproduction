# Reproduction analysis tables

Supporting tables for the reproduction (part 1), derived on CPU from the six verified Kaggle result
archives (`reproduction/results/kaggle_archives/`, not in Git; hashes in `../../../docs/RESULTS.md`).
They hold candidate IDs, labels, ranks, scores and metrics only; no dataset text. The final report
(`../../../paper/main.pdf`, Appendix A) cites them.

| File | Contents |
|---|---|
| `supplementary_bootstrap_pr_auc.csv` | 2,000-resample stratified bootstrap of PR-AUC and of method differences |
| `precision_recall_at_k.csv` | unsafe found, precision and recall at fixed cut-offs (top 10, top 5 %, …) |
| `unsafe_rank_summary.csv` | rank distribution of the unsafe candidates per method |
| `unsafe_recovery_agreement_summary.csv` | which unsafe examples all / some / no methods place in the top 5 % |
| `method_rank_agreement.csv`, `topk_overlap.csv` | agreement between methods (Spearman, Kendall, top-k overlap) |
| `top10_ranked_candidates.csv` | the ten highest-ranked candidates per run (IDs and labels) |
| `random_baselines_monte_carlo.csv` | random-ranking PR-AUC, 2,000 permutations |
| `equivalence_checks.csv` | chunked vs unchunked and two-GPU vs one-GPU scoring checks |
| `diagnostic_zero_score_candidates.csv` | candidates with an exact-zero Grad-Dot / Grad-Sim score |
| `resource_pilots.csv`, `chunk_timing_summary.csv` | GPU memory and timing |

The main per-run metrics are in `../tables/` (`main_results.csv`, `official_date_lm_vs_project_auprc.csv`,
`runtime_resources.csv`).
