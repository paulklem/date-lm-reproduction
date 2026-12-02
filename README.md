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
| Extension, training seed 5307 (6 adapters × 3 methods) | Complete |
| Extension, training seeds 5308 and 5309 | **Pending** (being run on Kaggle) |
| Multi-seed analysis and final slide | **Pending** until both seeds finish |

Findings: [`docs/RESULTS.md`](docs/RESULTS.md).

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
│   ├── data/               frozen inputs (downloaded separately, see docs/ARTIFACTS.md)
│   └── results/
│       ├── training/       training ZIPs   <dataset>/seed_<seed>/unsafe_<NN>pct/
│       ├── attribution/    attribution ZIPs <dataset>/seed_<seed>/unsafe_<NN>pct/
│       └── evaluation/     analysis outputs, figures and tables per seed set (seeds_5307/)
├── DATE-LM/                the official DATE-LM code, pinned Git submodule (commit 95c9a6db)
└── presentation/           DATE_LM_Presentation.pptx, its figures/ and build/ script
```

The benchmark itself — data, Grad-Dot, Grad-Sim, LESS and the AUPRC evaluator — is DATE-LM's code in
`DATE-LM/`, used unchanged. Our code prepares inputs, runs training, checks and stores artifacts, and
adds the extension's statistics.

## Quick start (CPU)

Re-scores every saved result with DATE-LM's unmodified evaluator. No GPU and no model download.

```bash
git clone --recurse-submodules <this repository> DATE-LM-Final-Project
cd DATE-LM-Final-Project
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
# put the frozen data and the result ZIPs in place (docs/ARTIFACTS.md), then:
python -m date_lm_extension.quickstart
python -m pytest
```

The quick check verifies the frozen data, re-evaluates the 6 reproduction runs and the 18 seed-5307
extension results with the official evaluator, prints a table and exits non-zero on any mismatch.
If `DATE-LM/` is empty (cloned without submodules), add `--clone-official` or run
`git submodule update --init`.

> **Before submission:** the frozen data and result ZIPs are not yet publicly downloadable. Until
> they are, the quick check cannot be run outside the authors' machines. See
> [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md#publication-status).

## Running the experiments

| Step | Notebook | Hardware |
|---|---|---|
| Reproduction | `reproduction/notebooks/reproduction.ipynb` | 1 × T4 (Kaggle), ≈ 16 GPU-h for all six runs |
| Extension training | `extension/notebooks/training.ipynb` | 1 × T4, ≈ 12 min per adapter |
| Extension attribution | `extension/notebooks/attribution.ipynb` | 1 × T4, ≈ 31–36 min per adapter |
| Extension analysis | `extension/notebooks/analysis.ipynb` | CPU, ≈ 3 min |

Every GPU step is switched off by default. Step-by-step instructions, the GPU smoke tests and Kaggle
setup are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md); part-specific notes are in
[`reproduction/README.md`](reproduction/README.md) and [`extension/README.md`](extension/README.md).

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
