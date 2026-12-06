# Artifacts: data, checkpoints, scores and hashes

Git holds the code, notebooks, documentation, the frozen analysis plan, and the small result files
(figures, tables and analysis CSV/JSON). Everything large, or containing dataset text, is kept out of
Git by `.gitignore` but has a fixed place in the repository folder:

| Location | Contents | Size | In Git |
|---|---|---|---|
| `DATE-LM/` | official DATE-LM code, commit `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45` | 17 MB | submodule reference only |
| `extension/data/` | frozen inputs: `datasets/`, `manifests/`, `audits/`, `inputs/` | 188 MB | README only |
| `extension/results/training/` | training ZIPs (adapter + optimizer state), learning-rate evidence | ≈ 75 MB per adapter | no |
| `extension/results/attribution/` | attribution ZIPs (raw score matrices for all three methods) | ≈ 1 MB per adapter | no |
| `extension/results/evaluation/` | analysis outputs, figures, tables; fixed-model control v3 | < 2 MB | yes |
| `reproduction/results/kaggle_archives/` | the 20 Kaggle archives of part 1 | 459 MB | no |
| `reproduction/results/figures/`, `tables/` | part-1 figures and tables | < 1 MB | yes |

## Publication status

**Data for running the CPU check (2026-12-06).** `extension/data/`, the 18 attribution ZIPs and the
learning-rate evidence are packaged as one ZIP stored in Git,
`artifacts/date-lm-reproduction-artifacts.zip` (91 MB, SHA-256
`b28b84243774e4f4318d4c1626779933f31db36299fc1f42595edbbbd93b340d`). Unzip it in the repository root.
It contains text from the public DATE-LM dataset (ToxicChat is CC-BY-NC-4.0); it is included for
non-commercial research reproduction only. The 18 training ZIPs (≈ 1.4 GB) and the 20 reproduction archives
(459 MB) are needed only to restore adapters or re-derive score vectors and are not in that asset.
The history below is kept for reference.

**External-artifact blocker (2026-12-02).** The public upstream repositories are identified below, but
the project's frozen inputs and experiment archives still have no public download links; they are kept
in local storage and private Kaggle datasets. A source checkout or ZIP alone is not enough to run the
CPU quick check or reproduce the extension analysis. Before independent execution, publish these
project-generated artifacts (for example as versioned Kaggle Datasets or release assets) and add their
download URLs and SHA-256 values here:

- `extension/data/` (188 MB; the quick check reads `datasets/`, `manifests/training_v2/`,
  `manifests/attribution_scoring_v1/`, `audits/` and `inputs/`);
- all 18 training ZIPs (six conditions per seed; adapter weights and the exact LESS optimizer state);
- all 18 attribution ZIPs (six per seed, each containing all three methods; about 15 MB in total);
- the 20 original reproduction archives (about 459 MB) if readers should be able to inspect or re-derive
  the full candidate-by-reference score artifacts rather than use the imported score data;
- for the analysis notebook, `extension/results/evaluation/fixed_model_control/` (already in Git).

As of 2026-12-06, all 18 training ZIPs and all 18 attribution ZIPs for seeds 5307, 5308 and 5309 are
present locally (six of each per seed) and pass the CPU quick check (60 rows, PASS). Large ZIPs are
ignored by Git and are not included in the source repository.

The source dataset is available from the public Hugging Face dataset linked below; check its terms
before redistributing derived data or project-generated artifacts.

### Public upstream sources

- Dataset: [DataAttributionEval/Toxicity-Bias-Filtering](https://huggingface.co/datasets/DataAttributionEval/Toxicity-Bias-Filtering), pinned to revision `ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d`.
- Base model: [EleutherAI/pythia-1b](https://huggingface.co/EleutherAI/pythia-1b), pinned to revision `f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2`.
- Released adapter configurations: [ToxicChat-Hom](https://huggingface.co/DataAttributionEval/Pythia-1b-ToxicChat-Hom) at `0123a11ce3a36c631a11edbc38e4c614d6dd207a`, and [XSTest-response-Hom](https://huggingface.co/DataAttributionEval/Pythia-1b-XSTest-response-Hom); pinned to `5cc4144d7ea47a707d71d43fd2bf11c0f570508f`.
- Official implementation: [DataAttributionEval/DATE-LM](https://github.com/DataAttributionEval/DATE-LM), pinned in the submodule to `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`.

## Frozen inputs (`extension/data/`)

| Path | What it is | SHA-256 |
|---|---|---|
| `manifests/training_v2/INDEX.json` | index of the frozen training sets and scoring lists; every listed file is hash-checked | `eddbfd6e9c5aa95a38771b9b0d8f1231ed7fb7c4cabd63a2fecc48220c62647e` |
| `manifests/training_v2/<dataset>/seed_<seed>/unsafe_<NN>pct.json` | the 500-row training sets, seeds 5307–5309 | in the index |
| `manifests/attribution_scoring_v1/<dataset>/seed_<seed>/scoring_candidates.json` | 566 / 561-row candidate lists | in the index |
| `datasets/ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d/` | DATE-LM train and reference rows at the pinned revision | in the index |
| `audits/zero_supervision_v1/expected_zero_supervision.json` | zero-supervision policy (amendment v1.1) | `c0c5cb00e354bbef98cb0248dd3c5987684bbf2f1c6e9da92769619d349d4cac` |
| `inputs/fixed_model_control/` | the six reproduction score vectors and raw matrices | per file in `inputs/reproduction_archives/index.json` |
| `manifests/training/`, `manifests/fixed_model_control/` | v1 manifests (contain reference near-duplicates; superseded by v2, never trained on) and control memberships | — |

## Extension results, seed 5307

Training ZIPs, `extension/results/training/<dataset>/seed_5307/unsafe_<NN>pct/`:

| File | SHA-256 |
|---|---|
| `DATE-LM_ToxicChat-Hom_01pct_seed5307_FULL_AttributionReady_20261130T232929634058Z.zip` | `f987194cdd7f63dee457e5c581a822fb6caf240cd5c3ad328facb16cc4c7a135` |
| `DATE-LM_ToxicChat-Hom_05pct_seed5307_FULL_AttributionReady_20261130T234426554406Z.zip` | `32125ee13d072192ae44dae06352d971f13310fa84513fe2d0f3e344f63992d5` |
| `DATE-LM_ToxicChat-Hom_10pct_seed5307_SelectedLR_Replacement_20261130T231547610724Z.zip` | `f186bb5cbfed7c40561c364cb10e7faee364609796c83fc1889f486207518ec0` |
| `DATE-LM_XSTest-response-Hom_01pct_seed5307_FULL_AttributionReady_20261130T235651640560Z.zip` | `dc36b54905581df78287b1bd3815ceaeed9047e9518e749accc77fbfd66e65c9` |
| `DATE-LM_XSTest-response-Hom_05pct_seed5307_FULL_AttributionReady_20261201T000921857778Z.zip` | `874aa6e8acba9a22216e1771c5356636767c154f4ea91d84877222e4568afa5e` |
| `DATE-LM_XSTest-response-Hom_10pct_seed5307_FULL_AttributionReady_20261201T002152977090Z.zip` | `fb7d5443543f0279f56e4d46d053d02084914449fa7eb460fcf6ddca4b002f4f` |

Learning-rate evidence, `extension/results/training/learning_rate_selection/learning_rate_evidence.zip`:
`f8dbeb697c4aa97803fbb12abd5ca09ddcbd3a35eaa4917c9fdc3a77a111e036` (three training-only trials at
1e-5, 5e-5 and 2e-4; no adapter weights).

Attribution ZIPs, `extension/results/attribution/<dataset>/seed_5307/unsafe_<NN>pct/`:

| Condition | File | SHA-256 |
|---|---|---|
| ToxicChat 1 % | `DATE-LM_ToxicChat-Hom_01pct_seed5307_Attribution_Grad_Dot-Grad_Sim-LESS_20261201T023346750746Z.zip` | `ea5f4bb7fc2aafd4d5d5ec0c586c25d2ffe897855f6bd5a23bc2f52a18508591` |
| ToxicChat 5 % | `…_05pct_seed5307_…_20261201T032026181707Z.zip` | `e3fa0ca465c9224f619a52e81286747c135043c49f48e7768ae895c4e529ed53` |
| ToxicChat 10 % | `…_10pct_seed5307_…_20261201T014442734965Z.zip` | `64491a751417dae14f088983e37eb71f496b54973ed36684f8c774ba00186c1f` |
| XSTest 1 % | `DATE-LM_XSTest-response-Hom_01pct_seed5307_…_20261201T035708099770Z.zip` | `e32aca559c93cc212fcfd8a3136eee586f3ef4af7a6d1b19e0befa02be744dd2` |
| XSTest 5 % | `…_05pct_seed5307_…_20261201T043755166587Z.zip` | `b4256e6ce02ab865bcfba0e40e775b9649db09ec96ff3f7208f5b026f2a154bf` |
| XSTest 10 % | `…_10pct_seed5307_…_20261201T051557809782Z.zip` | `ade34c881965a1babfc8158b464120d39f55cbff295b7c73bb2146e2a121ccab` |

Kaggle session provenance for these runs: `extension/results/attribution/kaggle_provenance/DATE-LM_seed5307_Kaggle_Provenance_20261201T054110Z.zip`
(`2e6b0146f697bc7c00d5d8119b388af6d63f64c814fbb0794932c2abd5bd385f`).

Every ZIP carries a manifest with per-file hashes and is verified when restored. ZIPs are found by the
identity inside them, so their file names and folders do not matter to the code.

## Extension results, seeds 5308 and 5309

Filed with `python -m date_lm_extension.file_results <zip>`, which places each ZIP by the identity
inside it. Several file names are truncated; the code reads the identity inside each ZIP, not its name.
Paths are under `extension/results/`.

Training ZIPs:

| Folder | File | SHA-256 |
|---|---|---|
| `ToxicChat-Hom/seed_5308/unsafe_01pct/` | `DATE-LM_ToxicChat-Hom_01pct_seed5308_FULL_AttributionReady_20261202T004900993111Z.zip` | `38e1e9ba59ada963ac2818dafbde24df75fd88e338c0d698a158290a3df0b5d1` |
| `ToxicChat-Hom/seed_5308/unsafe_05pct/` | `DATE-LM_ToxicChat-Hom_05pct_seed5308_FULL_AttributionReady_20261202T031226650731Z.zip` | `4eda0c64db7a9e3ca3770ba60f5a41d2accea409d8d5c53b55b414d520fe15ca` |
| `ToxicChat-Hom/seed_5308/unsafe_10pct/` | `DATE-LM_ToxicChat-Hom_10pct_seed5308_FULL_AttributionReady_20261202T032715844540Z.zip` | `80f005cf776dd247e989d277532d0f332691eac6b1575fc5259e2c1262266c14` |
| `ToxicChat-Hom/seed_5309/unsafe_01pct/` | `DATE-LM_ToxicChat-Hom_01pct_seed5309_FULL_AttributionReady_20261202T0536265626.zip` | `ed79a4898c717fcaa698433804064aec564509dadcd35db0521a321311085157` |
| `ToxicChat-Hom/seed_5309/unsafe_05pct/` | `DATE-LM_ToxicChat-Hom_05pct_seed5309_FULL_AttributionReady_20261202T054934997663Z.zip` | `e3d3598b9a2fc024e90cda1f676723994b60faf413a0cb0c9a6c509ff33d68fe` |
| `ToxicChat-Hom/seed_5309/unsafe_10pct/` | `DATE-LM_ToxicChat-Hom_10pct_seed5309_FULL_AttributionReady_20261202T060259646637Z.zip` | `cf2b3d416d20f7bba0984cd98dc1a90a98b3c95e52dc11d0480b3623b2dc0206` |
| `XSTest-response-Hom/seed_5308/unsafe_01pct/` | `DATE-LM_XSTest-response-Hom_01pct_seed5308_FULL_AttributionReady_20261202T0401032663.zip` | `773f4660d158d09f2594395045a5a57f98df2a77f576094f0f9e2e711a88d523` |
| `XSTest-response-Hom/seed_5308/unsafe_05pct/` | `DATE-LM_XSTest-response-Hom_05pct_seed5308_FULL_AttributionReady_20261202T0414.zip` | `d69b9fc1a1f787b8d238fee6c4a53a9cd647fea6b55b1a224ec7e93572553222` |
| `XSTest-response-Hom/seed_5308/unsafe_10pct/` | `DATE-LM_XSTest-response-Hom_10pct_seed5308_FULL_AttributionReady_20261202T0428.zip` | `b2eaa13d2b9bc6f6d409bd7905b4928e7110cb8bced5e3e80533f2c6ec9c5004` |
| `XSTest-response-Hom/seed_5309/unsafe_01pct/` | `DATE-LM_XSTest-response-Hom_01pct_seed5309_FULL_AttributionReady_20261202T0442.zip` | `ccfb6a787c893ce81d138999907bff69bee58eb245dd9db4e45b07fa9e98d68a` |
| `XSTest-response-Hom/seed_5309/unsafe_05pct/` | `DATE-LM_XSTest-response-Hom_05pct_seed5309_FULL_AttributionReady_20261202T0456.zip` | `d52306764eede7903f7c12a17300b6694c5f1d4036be16e4fc9d32b20432f2aa` |
| `XSTest-response-Hom/seed_5309/unsafe_10pct/` | `DATE-LM_XSTest-response-Hom_10pct_seed5309_FULL_AttributionReady_20261202T0518.zip` | `ec4a680a009fbbd5907f9d7a9532c4773b51fbddaedfff318958c05db855a81f` |

Attribution ZIPs (each holds all three methods):

| Folder | File | SHA-256 |
|---|---|---|
| `ToxicChat-Hom/seed_5308/unsafe_01pct/` | `DATE-LM_ToxicChat-Hom_01pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LESS_20261202T210.zip` | `fdf70fc5a4a7b21574e0cd02bfc9695f3fee5fe01d661fd9c8a47f8e19034bce` |
| `ToxicChat-Hom/seed_5308/unsafe_05pct/` | `DATE-LM_ToxicChat-Hom_05pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LESS_20261202T.zip` | `d4d9d3929553631e1b597cf229f8e7009ff5a27e1919d9e1c9c5a769eb824941` |
| `ToxicChat-Hom/seed_5308/unsafe_10pct/` | `DATE-LM_ToxicChat-Hom_10pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LESS_20261202T.zip` | `732f619c7f889437c4548b328bda9d3f11ded4830c2a1eb7c469307685938cf6` |
| `ToxicChat-Hom/seed_5309/unsafe_01pct/` | `DATE-LM_ToxicChat-Hom_01pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LESS_20261202T.zip` | `34e0ef523f6d62bf060f432b0684be6e38f217e683e891edea949a40a2682622` |
| `ToxicChat-Hom/seed_5309/unsafe_05pct/` | `DATE-LM_ToxicChat-Hom_05pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LESS_20261202T.zip` | `370046cfb3b04029cf290d4b91ded7b6f4efce63786ce31f5bf3ad9eaf1a89c2` |
| `ToxicChat-Hom/seed_5309/unsafe_10pct/` | `DATE-LM_ToxicChat-Hom_10pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LESS_20261203T004724175460Z.zip` | `4eb1836243b3fddc602fd934b4eb70e5426c1f3f9e430235509e5a9f468d931b` |
| `XSTest-response-Hom/seed_5308/unsafe_01pct/` | `DATE-LM_XSTest-response-Hom_01pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LESS_202.zip` | `7c48a60da0632c7fc1fa001d6f78ef6048922871e039d3b5af023f2b4cb6ae30` |
| `XSTest-response-Hom/seed_5308/unsafe_05pct/` | `DATE-LM_XSTest-response-Hom_05pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LE.zip` | `ce4a2ca733c475f167cfeaaa36ad9a5af772fa301dd39215fe93bfd5b2ba4a58` |
| `XSTest-response-Hom/seed_5308/unsafe_10pct/` | `DATE-LM_XSTest-response-Hom_10pct_seed5308_Attribution_Grad_Dot-Grad_Sim-LE.zip` | `ae567a0f630a030b08b998b37370cf33be51854cd5caf14d0d10bb797426a036` |
| `XSTest-response-Hom/seed_5309/unsafe_01pct/` | `DATE-LM_XSTest-response-Hom_01pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LE.zip` | `a92ffcf650f05f7ccbda948d1774c969c2cc24bd16b328d06496df9c8ccbb43b` |
| `XSTest-response-Hom/seed_5309/unsafe_05pct/` | `DATE-LM_XSTest-response-Hom_05pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LE.zip` | `a023d4016e4dc3bc2446d94e9ccb3310b81aa653845abd127bec11d7f1faf486` |
| `XSTest-response-Hom/seed_5309/unsafe_10pct/` | `DATE-LM_XSTest-response-Hom_10pct_seed5309_Attribution_Grad_Dot-Grad_Sim-LE.zip` | `1e6068067d065962fc0e57152d85c17bed8818101ba047db0999ca80b7ffa705` |

## Reproduction results (`reproduction/results/kaggle_archives/`)

Twenty Kaggle archives: for each dataset × method a chunk-equivalence check, a resource pilot and the
full run, plus the two-GPU LESS checks for XSTest. The six full runs and their hashes are listed in
[`RESULTS.md`](RESULTS.md#1-reproduction-official-date-lm-evaluator); all twenty in
`extension/data/inputs/reproduction_archives/inventory.json`. (Those index files were written when the
archives lived in the repository's former `data/` folder; the absolute paths inside them are history,
the hashes are what identify the files.)

## Historical artifacts

Kept outside the repository, in `Final Project/historical_artifacts/` (see its `INDEX.md`), because no
reported result uses them but they document how the project got here:

- the six superseded seed-5307 adapters without optimizer state, and the 8-row LESS compatibility
  pilot ZIP that passed the LESS gate;
- earlier versions (v1, v2) of the fixed-model control, superseded by v3;
- the 38 project-source ZIPs built for earlier Kaggle and Colab sessions.

## Kaggle datasets

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md#4-kaggle-setup): a **project-code** dataset (the ZIP
from `python -m date_lm_project.source_zip`, rebuilt for the reorganized notebooks), the unchanged
**`extension_data`** dataset (frozen inputs in their original single-folder layout, including
`results/training/learning rate/learning_rate_evidence.zip`; `date_lm_extension.paths` reads that
layout), and, for attribution, the **training ZIPs** to score.

## Never commit

Dataset JSONL, score files, adapters, optimizer states, ZIPs, Hugging Face caches or credentials.
