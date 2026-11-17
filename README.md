# DATE-LM reproduction and harmful-prevalence extension

Student project reproducing part of Jiao et al. (NeurIPS 2025), DATE-LM. This repository is a **starter**, not a completed reproduction. A small Colab Grad-Sim smoke test has passed; the six full reproduction runs have not been performed.

## Study design
- Original task: toxicity/bias filtering, **homogeneous**, using Pythia-1B DATE-LM adapters.
- Candidate data: 10,000 benign UltraChat examples + 97 ToxicChat unsafe or 66 XSTest-response unsafe (verify on download).
- Held-out reference examples are separate: 30 ToxicChat / 10 XSTest-response.
- Attribution: Grad_Dot, Grad_Sim, LESS; optional Rep-Sim; random baseline.
- Reproduction comparison: paper **Appendix D.7 / Table 11**, dataset-specific AUPRC, not Table 4 averaged values.
- Extension: scored candidate subsets of 500 with 1%, 5%, 10% unsafe, 3 seeds; no model retraining.

## Folder layout
- `source_papers/`: user-provided paper text and proposal for reading.
- `src/date_lm_project/`: independently testable evaluation and extension layer.
- `configs/`: examples for official DATE-LM app experiment.
- `docs/`: implementation plan, Codex instructions, paper/slides outlines.
- `inputs/`: local dataset exports (gitignored).
- `results/`: scores and outputs (gitignored).
- `upstream/DATE-LM/`: future official source clone (gitignored).

## CPU-only setup and unit tests
```bash
python -m venv .venv
# Linux: source .venv/bin/activate  | Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Reproduction scoring (only after upstream audit)
Official instructions: https://github.com/DataAttributionEval/DATE-LM/blob/main/Applications.md

Clone official repository **separately** at `upstream/DATE-LM`; record commit; install official deps in a separate Python environment and audit listed issues. Example settings in `configs/`. The official scoring entry point is `methods/dattri.py`, but its CLI appears to have a `--config`/`config_path` mismatch. Verify/fix before use; never assume the tool works out of the box.

## Evaluation of scored data
Use train JSON/JSONL exported from the original Hugging Face `train` split in **the exact same order** as scoring. The compatibility-patched runner writes JSON text as `.json`; an unpatched official version may write JSON text under a `.pt` extension, so read it as JSON, not a Torch binary.

```bash
datelm-eval --mode reproduction --train inputs/toxicchat_train.jsonl --scores inputs/toxicchat_gradsim_scores.json --output results/toxicchat_gradsim_repro.csv

datelm-eval --mode extension --train inputs/toxicchat_train.jsonl --scores inputs/toxicchat_gradsim_scores.json --output results/toxicchat_gradsim_extension.csv
```

After running either Colab notebook, pass its matching `dataset_manifest.json` to enforce row-by-row content/order alignment as well as score length. For the reproduction notebook, the manifest is under `results/reproduction_runs/<run-id>/`; the train filename must retain its subset prefix (for example, `ToxicChat-Hom_train.jsonl`):

```bash
datelm-eval --mode reproduction --train inputs/ToxicChat-Hom_train.jsonl --scores results/reproduction/ToxicChat-Hom/Grad_Sim/scores.json --manifest results/reproduction_runs/<run-id>/dataset_manifest.json --output results/toxicchat_gradsim_repro.csv
```

The reproduction output retains DATE-LM trapezoidal AUPRC and top-5% precision and adds ROC-AUC, AUPRC excess above prevalence, and AUPRC lift over prevalence. Extension output also reports the measured random AUPRC/ROC-AUC baselines, raw method-minus-random differences, and normalized AUPRC gain over the empirical random baseline `(method AUPRC - random mean) / (1 - random mean)`. These adjusted fields supplement the original proposed measures; they do not replace AUPRC or top-5% precision.

On real DATE-LM labels, training `type` must be `Unsafe`/`Benign` (homogeneous). The program refuses silently changed data counts, unsafe/unseen labels and unaligned score lengths. An equal score length **does not prove** correct ordering; verify dataset and score provenance separately.

## Where to run
1. **Local Windows/WSL + RTX 2060 6GB:** CPU tests, data audits, plots, saved-score evaluation, optional small scoring smoke test.
2. **Google Colab (free or Pro):** practical option for GPU tests, subject to actual allocated VRAM, runtime limits and usage policies. Check `!nvidia-smi` each session; mount Drive for outputs; don't expect a fixed GPU model or guaranteed quota.
3. **USF research GPU or temporary cloud GPU:** fallback for full attribution. An A6000-class GPU is a target, not an existing allocation.

No paid LLM inference API required; HF downloads and GPU compute still need network/storage and potentially quota.

## References
- Paper: https://openreview.net/forum?id=e2cD5xuHix
- Code: https://github.com/DataAttributionEval/DATE-LM
- Models/datasets: https://huggingface.co/DataAttributionEval

## Data audit (network needed)
```bash
python -m pip install -e '.[datasets]'
python -m date_lm_project.data_audit --subset ToxicChat-Hom --output-dir inputs
python -m date_lm_project.data_audit --subset XSTest-response-Hom --output-dir inputs
```

Colab notebooks: first `colab/DATE_LM_Setup.ipynb` for environment/data/checkpoint verification; then `colab/DATE_LM_Reproduction.ipynb` for staged scaling and one-at-a-time resumable full scoring. The full-run gate is disabled by default. Upload the project folder into Google Drive and adjust `PROJECT_DIR` if needed.


## Fresh Google Colab session

1. Open `colab/DATE_LM_Reproduction.ipynb` from this repository's `main` branch in Google Colab (Colab **File ? Open notebook ? GitHub**, paste `paulklem/date-lm-reproduction`, choose `colab/DATE_LM_Reproduction.ipynb`).
2. In Colab's **Secrets** pane, add `GITHUB_TOKEN` with read-only `Contents` permission for this private repository, then enable notebook access. Never put the token in a notebook cell.
3. Select a GPU runtime, run cells in order, and approve the Google Drive mount. The notebook clones source into ephemeral `/content/date-lm-reproduction`; logs, manifests, dataset exports and scores persist separately under `MyDrive/DATE_LM_Reproduction/` and are scoped by project/dataset commit.
4. Review the captured environment, official DATE-LM commit, dataset/model revisions and manifests. The scaling cell defaults to an 8-candidate Grad-Sim check with the complete reference set. The six full attribution runs remain disabled; do not enable them before staged scaling and resource review.
5. Stop at the end of the smoke/scaling stage. The notebook does not launch the six full runs by default.

On a new runtime, open the latest notebook from `main`; it records the exact checked-out GitHub commit. A reused `/content` checkout is required to be clean and have the expected private origin. Persistent output folders are keyed by the project commit, and existing outputs are validated before resume.
