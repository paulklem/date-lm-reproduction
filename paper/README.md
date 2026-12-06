# Final report

`main.pdf` is the final report (ACL format). `main.tex` is its source; every number in it comes from a
file in this repository, and Appendix A of the report maps each result to its file.

## Build

```bash
cd paper
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Needs a standard TeX Live installation. `acl.sty` and `acl_natbib.bst` are the ACL style files.

## Contents

| Path | What it is |
|---|---|
| `main.tex`, `references.bib` | report source and bibliography |
| `figures/` | the five figures used in the report (PDF) |
| `data/full_pool_baselines.csv` | TF-IDF and prompt-length baselines on the full reproduction pools |
| `data/overlap_sensitivity.csv` | ToxicChat reproduction metrics with and without the 26 reference near-duplicates |
| `scripts/make_extension_figures.py` | redraws Figures 4 and 5 from `extension/results/evaluation/seeds_5307-5308-5309/` |
| `scripts/make_figures.py` | redraws Figures 1–3 (see its docstring for inputs) |
| `scripts/full_pool_baselines.py`, `scripts/overlap_sensitivity.py` | produce the two CSVs in `data/` |

`make_extension_figures.py` runs from this folder with only the repository. The other three scripts read
inputs that are not stored in Git: the frozen data bundle (`extension/data/`, see `../docs/ARTIFACTS.md`)
and, for `make_figures.py` and `overlap_sensitivity.py`, full per-candidate rankings and curve data
(about 15 MB) derived from the reproduction archives. Their outputs are committed here, so the report
builds without them.
