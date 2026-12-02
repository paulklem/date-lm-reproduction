# Frozen extension inputs

This folder holds the frozen inputs of the extension. They are not in Git (they contain dataset
text and take 188 MB); download them as described in [`../../docs/ARTIFACTS.md`](../../docs/ARTIFACTS.md)
and unpack them here so that this folder contains:

```
datasets/ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d/   DATE-LM train/reference rows at the pinned revision
manifests/training_v2/INDEX.json                    index of the frozen training sets and scoring lists
manifests/training_v2/<dataset>/seed_<seed>/       500-row training sets (1 %, 5 %, 10 % unsafe)
manifests/attribution_scoring_v1/<dataset>/seed_<seed>/scoring_candidates.json
manifests/training/, manifests/fixed_model_control/  superseded v1 manifests and control memberships
audits/                                             reference-overlap and zero-supervision audits
inputs/fixed_model_control/                         the six reproduction score vectors
inputs/reproduction_archives/                       hashes of the reproduction archives
```

Never edit these files: `manifests/training_v2/INDEX.json` (SHA-256 `eddbfd6e…62647e`) lists the hash of
every frozen file, and every notebook and the quick check verify them before use. A copy elsewhere
can be used with `DATE_LM_EXTENSION_DATA_DIR`. On Kaggle the same folder is the `extension_data`
dataset.
