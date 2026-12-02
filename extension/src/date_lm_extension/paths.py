"""Where the extension reads its inputs and writes its outputs.

One place for the locations used by the three extension notebooks, the CPU quick check and
the tests. Every location can be overridden with an environment variable. On Kaggle the
attached datasets are searched under ``/kaggle/input``.

Repository layout::

    extension/data/                    frozen inputs (datasets, manifests, audits, imported scores)
    extension/results/training/        training ZIPs, <subset>/seed_<seed>/unsafe_<NN>pct/
    extension/results/attribution/     attribution ZIPs, same layout
    extension/results/evaluation/      analysis outputs, seeds_<seed list>/

Compatibility: the ``extension_data`` Kaggle dataset used for seed 5307 keeps the older
single-folder layout, in which the learning-rate evidence and the fixed-model control sit
under ``results/`` inside the data folder. Both lookups below accept that layout as well, so
the Kaggle inputs do not have to be re-uploaded.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_MARKER = Path("extension/src/date_lm_extension/pipeline.py")
DATA_INDEX = Path("manifests/training_v2/INDEX.json")
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def find_project_root(start: str | Path | None = None) -> Path:
    """The repository root: ``DATE_LM_PROJECT_DIR``, an ancestor of ``start``, or a Kaggle input."""
    explicit = _env_path("DATE_LM_PROJECT_DIR")
    if explicit is not None:
        if not (explicit / PROJECT_MARKER).is_file():
            raise FileNotFoundError(f"DATE_LM_PROJECT_DIR has no {PROJECT_MARKER}: {explicit}")
        return explicit
    here = Path(start or Path.cwd()).expanduser().resolve()
    for candidate in (here, *here.parents):
        if (candidate / PROJECT_MARKER).is_file():
            return candidate
    found = sorted({
        marker.parents[len(PROJECT_MARKER.parts) - 1].resolve()
        for root in (KAGGLE_INPUT, KAGGLE_WORKING) if root.exists()
        for marker in root.rglob(PROJECT_MARKER.as_posix())
    })
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one project root, found {found}. Attach exactly one project dataset built with "
                                "`python -m date_lm_project.source_zip`, or set DATE_LM_PROJECT_DIR.")
    return found[0]


def default_extension_data_dir(project: str | Path) -> Path:
    """``DATE_LM_EXTENSION_DATA_DIR`` or ``<project>/extension/data`` (no search, no checks)."""
    return _env_path("DATE_LM_EXTENSION_DATA_DIR") or Path(project).resolve() / "extension" / "data"


def find_extension_data_dir(project: str | Path) -> Path:
    """The frozen input folder (contains ``manifests/training_v2/INDEX.json``)."""
    explicit = _env_path("DATE_LM_EXTENSION_DATA_DIR")
    if explicit is not None:
        candidates = [explicit]
    else:
        candidates = []
        local = Path(project).resolve() / "extension" / "data"
        if (local / DATA_INDEX).is_file():
            candidates.append(local)
        if KAGGLE_INPUT.exists():
            candidates += [p.parents[2].resolve() for p in KAGGLE_INPUT.rglob(DATA_INDEX.as_posix())]
        candidates = sorted(set(candidates))
        if len(candidates) > 1:
            raise RuntimeError(f"Several frozen data folders found; set DATE_LM_EXTENSION_DATA_DIR: {candidates}")
    if not candidates or not (candidates[0] / DATA_INDEX).is_file():
        raise FileNotFoundError(
            "Frozen extension data not found: put it in extension/data/, attach it on Kaggle, "
            "or set DATE_LM_EXTENSION_DATA_DIR (see docs/ARTIFACTS.md)")
    return candidates[0]


def results_dir(project: str | Path) -> Path:
    return Path(project).resolve() / "extension" / "results"


def working_root(project: str | Path) -> Path:
    """Scratch space for one session: ``DATE_LM_WORKING_ROOT``, Kaggle's working folder, or a sibling folder."""
    default = KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path(project).resolve().parent / ".date_lm_working"
    return _env_path("DATE_LM_WORKING_ROOT") or default


def output_dir(project: str | Path) -> Path:
    """Write-once staging folder for adapters, scores and validation reports."""
    return _env_path("DATE_LM_OUTPUT_DIR") or working_root(project) / "extension_data"


def evaluation_dir(project: str | Path) -> Path:
    """Where the analysis notebook writes ``seeds_<list>/`` folders."""
    default = KAGGLE_WORKING / "evaluation" if KAGGLE_WORKING.is_dir() else results_dir(project) / "evaluation"
    return _env_path("DATE_LM_EVALUATION_DIR") or default


def input_search_roots(project: str | Path) -> list[Path]:
    """Folders searched for training and attribution ZIPs (found by their embedded identity)."""
    value = os.environ.get("DATE_LM_INPUT_SEARCH_ROOTS")
    if value:
        return [Path(p).expanduser().resolve() for p in value.split(os.pathsep) if p]
    if KAGGLE_INPUT.exists():
        return [KAGGLE_INPUT]
    root = results_dir(project)
    return [root / "training", root / "attribution"]


def learning_rate_evidence_path(data_dir: str | Path, project: str | Path) -> Path:
    """The frozen learning-rate evidence ZIP (or its Kaggle-extracted folder)."""
    from .lr_selection import locate_learning_rate_evidence

    candidates = (
        results_dir(project) / "training" / "learning_rate_selection" / "learning_rate_evidence.zip",
        Path(data_dir) / "results" / "training" / "learning rate" / "learning_rate_evidence.zip",
    )
    for candidate in candidates:
        try:
            return locate_learning_rate_evidence(candidate)
        except FileNotFoundError:
            continue
    return candidates[0]  # verification reports the missing file by name


def fixed_model_control_v3_dir(data_dir: str | Path, project: str | Path) -> Path:
    """The frozen fixed-model control (v3) used by the analysis notebook."""
    name = Path("fixed_model_control") / "v3_reference_overlap_excluded"
    candidates = (results_dir(project) / "evaluation" / name, Path(data_dir) / "results" / name)
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"Fixed-model control v3 not found in: {[str(c) for c in candidates]}")
