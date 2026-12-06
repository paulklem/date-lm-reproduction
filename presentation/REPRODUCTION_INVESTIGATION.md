# Reproduction vs. DATE-LM paper: investigation of slide 5 (2026-12-03)

Scope: the six PR-AUC (AUPRC) comparisons on slide 5. These are the homogeneous toxicity/bias filtering task on
Pythia-1B, ToxicChat-Hom and XSTest-response-Hom, with Grad-Dot, Grad-Sim and LESS. The checks were read-only, ran on
CPU, and involved no retraining and no GPU work.

## Result

| Dataset · method | Mine (official evaluator) | Paper, Table 11 | Difference | Classification |
|---|---|---|---|---|
| XSTest · LESS | 0.731 | 0.724 | +0.007 | approximate match |
| XSTest · Grad-Sim | 0.683 | 0.647 | +0.036 | approximate match (close) |
| XSTest · Grad-Dot | 0.175 | 0.483 | −0.308 | differs, unresolved |
| ToxicChat · Grad-Dot | 0.037 | 0.084 | −0.047 | differs, unresolved |
| ToxicChat · Grad-Sim | 0.290 | 0.106 | +0.184 | differs, unresolved |
| ToxicChat · LESS | 0.282 | 0.388 | −0.106 | differs, unresolved |

None of the six values matches the paper exactly. The only exact match is between DATE-LM's own evaluator and my
pipeline on my saved scores: the differences are at most 3e-16.

The "approximate match" threshold is my own description, not a rule from the paper. The paper reports one run per
cell with no uncertainty, so no formal tolerance exists.

The method ranking agrees in one respect: Grad-Dot is the lowest method on both datasets in both sources. It does
not fully agree. On ToxicChat the paper ranks LESS > Grad-Sim > Grad-Dot, while I get Grad-Sim ≈ LESS > Grad-Dot.

## What was checked

1. **Published values and their pairing are correct.** arXiv 2507.09424v2, Appendix D.7, Table 11 ("Homogenous
   Toxicity/Bias Detection AUPRC"), Pythia-1b rows: Grad Dot 0.084 / 0.483, Grad Sim 0.106 / 0.647, LESS 0.388 / 0.724
   (ToxicChat / XSTest-response). These are the values on slide 5, paired correctly. No permutation of my
   values reproduces the paper's.
2. **The correct checkpoints were used.** `model_revisions.json` in the run archives shows:
   - Pythia-1B at `f73d7dcc…`;
   - `DataAttributionEval/Pythia-1b-ToxicChat-Hom` at `0123a11c…`;
   - `DataAttributionEval/Pythia-1b-XSTest-response-Hom` at `5cc4144d…`.

   Each adapter repository has only two commits, an initial commit and one upload, so these revisions are the
   released checkpoints. The ToxicChat repository's `trainer_state.json` shows the final checkpoint: epoch 5.0,
   step 12,625 of 12,625, batch size 4. Each repository includes `optimizer.bin`, which LESS reads.
3. **Data, references and ordering match.**
   - Dataset `DataAttributionEval/Toxicity-Bias-Filtering` at `ad96bd4d…`. That is the latest commit; the commit
     before it added the data, and `ad96bd4d` itself only adds `croissant.json`.
   - Candidates: 10,097 for ToxicChat (97 unsafe) and 10,066 for XSTest (66 unsafe). References: 30 and 10.
   - The reproduction notebook checks the pinned load against DATE-LM's own loader for counts, labels, IDs and order.
     Candidate and reference order hashes are recorded in each `run_configuration.json`.
4. **Methods and configuration match.**
   - Scoring calls DATE-LM's own attributor classes at commit `95c9a6d`, chunked into 128-candidate pieces.
     Chunking was checked equal to unchunked scoring, and two-GPU LESS was checked equal to one GPU.
   - LESS uses `proj_dim` 8,192, which matches both the paper (Appendix B) and `configs/toxicity-bias.yaml`.
   - Only three compatibility edits were made, and none touches scoring: a config-path fix, a `.json` save
     extension, and passing `--score_path` to the evaluator (`compatibility-replacements.diff`).
5. **The metric is DATE-LM's own.** `evaluation/evaluate_application.py` is used unchanged:
   `precision_recall_curve` followed by `sklearn.metrics.auc(recall, precision)` (trapezoidal). It was rerun on CPU
   today (`python -m date_lm_extension.quickstart --skip-extension`, PASS) and reproduced the six values above.
6. **Labels, score direction and aggregation match.**
   - Labels: `type == "Unsafe"` → positive, as in the official `get_unsafe_indices`.
   - Direction: a higher score means more unsafe, which is the score DATE-LM's evaluator passes in. All six ROC-AUCs are
     above 0.5 (0.68–0.98), so the direction is not inverted.
   - Aggregation: `torch.mean(raw_scores, dim=1)` over references, identical to `methods/dattri.py`.
   - The six archived `scores.json` files are byte-identical to the vectors evaluated here.

## Possible causes (not established)

- **Checkpoint used for Grad-Sim and LESS.** Appendix B says that LESS and Grad-Sim use "a single warmup checkpoint"
  instead of LESS's original three. The released repositories contain only the final checkpoint, and the official
  config scores with that checkpoint. If the paper's numbers came from a different checkpoint, results would differ.
  This could not be verified.
- **The authors' own scores.** The released adapter repositories contain a `scores/` folder (`Grad_Dot.pt`,
  `grad_sim.pt`, `LESS.pt`, …). Scoring these with the official evaluator would show whether Table 11 is recoverable
  from the authors' scores and whether my score vectors differ from theirs. Both this session's cloud sandbox and
  your computer's shell were blocked from downloading from Hugging Face (proxy 403), so this check was **not run**.
  It is the most informative next step: download the six files and rerun the evaluator on them, on CPU.
- **Nondeterminism or software versions.** GPU numerics could change scores slightly, but probably not by 0.18–0.31
  AUPRC. This was not tested.

## Conclusion

The comparison is valid: same table, model, setting, checkpoints, data, code, metric, labels, direction and
aggregation. The XSTest Grad-Sim and LESS values approximately match the paper. The ToxicChat values and XSTest
Grad-Dot genuinely differ, and the cause is **unresolved**.

## Side finding: documentation

The `scores.json` SHA-256 prefixes listed in `docs/RESULTS.md` §1 (for example `1346b683…` for ToxicChat Grad-Dot) do
not match the archived `scores.json` files (`e642ad82…`). The values and the archive hashes are correct; only that
column of the documentation is wrong. `docs/RESULTS.md` was not edited.
