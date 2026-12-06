# DATE-LM: reproduction and an unsafe-prevalence extension

CAI5307 Natural Language Processing, University of South Florida — final project.

**DATE-LM** (Jiao et al., NeurIPS 2025) is a benchmark for *data attribution*: given a language model
that behaves unsafely, find the training examples responsible. This project

1. **reproduces** DATE-LM's toxicity/bias-filtering results with the authors' released Pythia-1B
   adapters, the pinned DATE-LM code and DATE-LM's own evaluator; and
2. **extends** it: we fine-tune our own adapters on training sets that contain 1 %, 5 % or 10 % unsafe
   examples and ask whether gradient-based attribution (Grad-Dot, Grad-Sim, LESS) finds the unsafe
   examples better or worse as their share grows.

| Part | Status |
|---|---|
| Reproduction, 2 datasets × 3 methods | Complete |
| Extension, seeds 5307, 5308, 5309 (18 adapters, each scored with 3 methods = 54 results) | Complete |
| Multi-seed analysis (`multi_seed_status.json`: `complete`) | Complete |
| Final paper ([`paper/`](paper/)) and presentation ([`presentation/`](presentation/)) | Complete |

**Main findings.** The released adapters reproduce the paper's XSTest Grad-Sim and LESS AUPRC
approximately (0.683 vs 0.647; 0.731 vs 0.724); Grad-Dot on both datasets and all three methods on
ToxicChat differ, and the cause was not identified. In the extension, raising the unsafe share from
1 % to 10 % was associated with lower attribution ROC-AUC on the same 455 shared candidates: clearly on
XSTest (mean Δ −0.55 / −0.57 / −0.53 for Grad-Dot / Grad-Sim / LESS, 9 of 9 runs negative), not
distinguishable from noise on ToxicChat (−0.18 / −0.06 / −0.07, 7 of 9 negative). Full numbers:
[`docs/RESULTS.md`](docs/RESULTS.md); write-up: [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```
DATE-LM-Final-Project/
├── README.md               this page
├── REPRODUCIBILITY.md      how to verify and how to re-run everything
├── requirements.txt        CPU environment (quick check, tests, analysis)
├── requirements-gpu.txt    pinned GPU stack, installed by the Kaggle notebooks
├── docs/
│   ├── METHODOLOGY.md      research design, assumptions, use of the DATE-LM code
│   ├── RESULTS.md          reproduction and extension findings
│   └── ARTIFACTS.md        data, adapters, score files, downloads and hashes
├── reproduction/           part 1 — reproducing the paper
│   ├── notebooks/reproduction.ipynb
│   ├── src/date_lm_project/   scoring, chunking, metrics, provenance
│   ├── configs/  scripts/  tests/
│   └── results/            figures and tables of the six reproduction runs
├── extension/              part 2 — the unsafe-prevalence experiments
│   ├── notebooks/training.ipynb → attribution.ipynb → analysis.ipynb
│   ├── src/date_lm_extension/ training orchestration, artifact checks, analysis, figures
│   ├── scripts/  tests/
│   ├── data/               frozen inputs (unpacked from artifacts/, see docs/ARTIFACTS.md)
│   └── results/
│       ├── training/       training ZIPs   <dataset>/seed_<seed>/unsafe_<NN>pct/
│       ├── attribution/    attribution ZIPs <dataset>/seed_<seed>/unsafe_<NN>pct/
│       └── evaluation/     analysis outputs per seed set: seeds_5307-5308-5309/ (final),
│                           seeds_5307/ (the earlier single-seed run, kept for history)
├── DATE-LM/                the official DATE-LM code, pinned Git submodule (commit 95c9a6db)
├── artifacts/              date-lm-reproduction-artifacts.zip: frozen inputs + saved results for the quick check
├── paper/                  final report: main.tex, main.pdf, figures/, data/, scripts/
└── presentation/           DATE_LM_Presentation.pptx, figures/, build/ script, speaker guide
```

The benchmark itself — data, Grad-Dot, Grad-Sim, LESS and the AUPRC evaluator — is DATE-LM's code in
`DATE-LM/`, used unchanged. Our code prepares inputs, runs training, checks and stores artifacts, and
adds the extension's statistics.

## How to run the experiments

### 1. Quick check on CPU (the check itself takes under a minute)

Re-scores every saved result with DATE-LM's unmodified evaluator. Needs no GPU and downloads no model.

```bash
git clone --recurse-submodules https://github.com/paulklem/date-lm-reproduction.git DATE-LM-Final-Project
cd DATE-LM-Final-Project
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# unpack the frozen inputs and saved attribution results shipped in artifacts/ (91 MB zip)
unzip artifacts/date-lm-reproduction-artifacts.zip   # in the repository root; fills extension/data/ and extension/results/
# (Windows PowerShell: Expand-Archive artifacts\date-lm-reproduction-artifacts.zip -DestinationPath .)

python -m date_lm_extension.quickstart          # expected ending: "(60 rows)" and "PASS: all checks succeeded."
python -m pytest                                # expected: 183 passed, 4 skipped
```

`artifacts/date-lm-reproduction-artifacts.zip` (SHA-256 `b28b84243774e4f4318d4c1626779933f31db36299fc1f42595edbbbd93b340d`)
holds `extension/data/` (the frozen training sets, scoring lists, audits and the reproduction score vectors),
the 18 attribution ZIPs in `extension/results/attribution/` and the learning-rate evidence. The quick
check verifies every file against the frozen index before using it.

The quick check verifies the frozen data, re-evaluates the 6 reproduction runs and the 54 extension
results (3 seeds × 6 adapters × 3 methods) with the official evaluator, prints a 60-row table
(`quickstart_output/run_<time>/quickstart_results.md`) and exits non-zero on any mismatch. Tested on
2026-12-06 from a fresh copy with only the repository and this ZIP: PASS (the check took 10 s). If `DATE-LM/` is empty (cloned
without submodules), run `git submodule update --init` or add `--clone-official`.

To recompute the extension's statistics and figures from the saved scores, see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#re-run-the-extension-analysis-and-figures).

### 2. Recreate everything from scratch on a GPU (Kaggle)

The GPU steps recompute every score and retrain every extension adapter from the public dataset, base
model and released checkpoints on Hugging Face. They run as Kaggle notebooks on one T4 GPU. Each GPU
step is switched off by default; you turn on one flag per session in the notebook's control cell. Run
these notebooks on Kaggle (or another disposable GPU environment): they install pinned packages into the
running Python environment.

**One-time Kaggle setup** (details: [`REPRODUCIBILITY.md` §4](REPRODUCIBILITY.md#4-kaggle-setup)):

1. Build the code package: `python -m date_lm_project.source_zip --output dist/date_lm_project.zip`.
2. Create two Kaggle Datasets: one with that code ZIP, and one named `extension_data` with the contents
   of `extension/data/` (from the artifacts ZIP above) plus
   `extension/results/training/learning_rate_selection/learning_rate_evidence.zip`.
3. For each run: *File → Import notebook* (from `reproduction/notebooks/` or `extension/notebooks/`),
   Accelerator **GPU T4 x2**, Internet **on**, attach the datasets. Download every ZIP the notebook
   writes to `/kaggle/working` before the session ends.

**Part 1: reproduction** (`reproduction/notebooks/reproduction.ipynb`, ≈ 16 GPU-hours in total). For each
dataset (`SELECTED_SUBSET`: `ToxicChat-Hom`, `XSTest-response-Hom`) and method (`SELECTED_METHOD`:
`Grad_Dot`, `Grad_Sim`, `LESS`), set `RUN_FULL_CHUNKED = True` and run all cells (optional checks first:
`RUN_CHUNK_EQUIVALENCE`, then `RUN_RESOURCE_PILOT`). An interrupted run resumes when its last ZIP is
attached as `CHECKPOINT_INPUT`. Analyse a finished run on CPU with
`python reproduction/scripts/analyze_saved_run.py --run-dir <extracted run folder>`
([`reproduction/README.md`](reproduction/README.md)).

**Part 2: extension** (18 conditions = 2 datasets × unsafe share 1 %, 5 %, 10 % × seeds 5307, 5308, 5309;
≈ 4.4 GPU-hours per seed). For each condition:

1. **Train** with `extension/notebooks/training.ipynb`: set `SELECTED_SUBSET`, `SELECTED_PREVALENCE`,
   `SELECTED_SEED` and `RUN_FULL_TRAINING = True` (≈ 12 min). Download the training ZIP.
2. **Score** with `extension/notebooks/attribution.ipynb`: attach that training ZIP, set the same
   condition, `RESTORE_TRAINING_BACKUP = True`, `SELECTED_METHODS = ["Grad_Dot", "Grad_Sim", "LESS"]` and
   `RUN_EXTENSION_ATTRIBUTION = True` (≈ 30–36 min for all three methods). Download the attribution ZIP.
3. **File** both ZIPs locally: `python -m date_lm_extension.file_results <downloaded ZIPs>` (places each by
   the identity inside it; never overwrites).

The training sets, scoring lists and learning rate (2e-4) are frozen in `extension/data/` and the
learning-rate evidence ZIP; the notebooks verify them and do not resample anything.

**Part 3: analysis, tables and figures** (CPU, ≈ 10 min):

```bash
python -m pip install nbconvert ipykernel
cd extension/notebooks
DATE_LM_EVALUATION_DIR=/tmp/evaluation jupyter nbconvert --to notebook --execute analysis.ipynb --output-dir /tmp
cd ../..
python -m date_lm_extension.figures --evaluation /tmp/evaluation
python -m date_lm_extension.quickstart            # re-checks every filed ZIP with the official evaluator
```

Outputs are write-once, so the analysis writes to a new folder; compare it with
`extension/results/evaluation/seeds_5307-5308-5309/`. Tested on 2026-12-06 from the saved ZIPs: every
CSV and JSON result was reproduced byte-for-byte (only a provenance field recording a local path differs),
and the figures are pixel-identical.

**Part 4: report and slides.** `cd paper && latexmk -pdf main.tex` builds the report
([`paper/README.md`](paper/README.md)); `cd presentation/build && npm install && npm run build` rebuilds
the slides ([`presentation/README.md`](presentation/README.md)).

Short GPU smoke tests for each notebook, troubleshooting and every option are in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Requirements

- Python 3.10 or later (tested with 3.13). CPU work needs about 1 GB of disk for the environment and
  188 MB of frozen data.
- GPU work: Kaggle notebook with "GPU T4 x2" and internet access; the notebooks use one T4.
- Pinned versions: DATE-LM commit `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`; dataset
  `DataAttributionEval/Toxicity-Bias-Filtering` revision `ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d`;
  `EleutherAI/pythia-1b` revision `f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2`.

## Citation and licence

Please cite the original work:

> Jiao, C., Pan, Y., Xiao, E., Sheng, D., Jain, N., Zhao, H., Dasgupta, I., Ma, J. W., Xiong, C.
> *DATE-LM: Benchmarking Data Attribution Evaluation for Large Language Models.* NeurIPS 2025.
> <https://github.com/DataAttributionEval/DATE-LM>

DATE-LM is included as a submodule (a reference to the upstream repository), not copied. No licence
has been chosen for this project's own code yet.
