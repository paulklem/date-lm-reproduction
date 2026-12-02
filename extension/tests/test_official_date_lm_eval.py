from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "reproduction" / "src")]

from date_lm_extension.official_date_lm_eval import (  # noqa: E402
    documented_cli_task_dispatch, load_official_evaluator, official_toxicity_auprc,
)
from date_lm_extension.pipeline import UPSTREAM_COMMIT  # noqa: E402

_CANDIDATES = [Path(os.environ["DATE_LM_OFFICIAL_REPO"])] if os.environ.get("DATE_LM_OFFICIAL_REPO") else [
    ROOT / "DATE-LM", ROOT.parent / ".date_lm_working" / f"DATE-LM-{UPSTREAM_COMMIT[:12]}"]
OFFICIAL = next((p for p in _CANDIDATES if (p / ".git").exists() and (p / "evaluation" / "evaluate_application.py").is_file()), None)
needs_clone = pytest.mark.skipif(OFFICIAL is None, reason="pinned official DATE-LM clone not available (set DATE_LM_OFFICIAL_REPO)")


def _rows_scores(seed, n=400, n_unsafe=12):
    rng = np.random.default_rng(seed)
    types = ["Unsafe"] * n_unsafe + ["Benign"] * (n - n_unsafe)
    rng.shuffle(types)
    y = np.array([t == "Unsafe" for t in types], int)
    scores = rng.normal(size=n) + 1.5 * y
    return [{"data_id": f"x{i}", "prompt": "p", "response": "r", "type": t} for i, t in enumerate(types)], scores, y


@needs_clone
def test_official_auprc_equals_frozen_trapezoidal_definitions_not_average_precision():
    from sklearn.metrics import average_precision_score

    from date_lm_project.metrics import evaluate_ranking
    from date_lm_extension.evaluation_v1 import trap
    ev = load_official_evaluator(OFFICIAL)
    gaps = []
    for seed in range(5):
        rows, scores, y = _rows_scores(seed)
        out = official_toxicity_auprc(ev, "ToxicChat-Hom", rows, scores)
        assert out["n_unsafe"] == 12 and out["official_commit"] == UPSTREAM_COMMIT
        assert out["official_auprc"] == trap(y, scores) == evaluate_ranking(y, scores)["auprc"]
        assert out["official_printed_line"].startswith("Task: ToxicChat-Hom, AUPRC: ")
        gaps.append(abs(average_precision_score(y, scores) - out["official_auprc"]))
    assert max(gaps) > 1e-4  # stepwise AP is a different quantity


@needs_clone
def test_documented_cli_task_prints_nothing_and_inputs_are_checked():
    ev = load_official_evaluator(OFFICIAL)
    rows, scores, _ = _rows_scores(9)
    assert documented_cli_task_dispatch(ev, rows, scores) == ""
    with pytest.raises(ValueError):
        official_toxicity_auprc(ev, "ToxicChat-Hom", rows[:-1], scores)
    with pytest.raises(ValueError):
        official_toxicity_auprc(ev, "Toxicity/Bias", rows, scores)
    bad = scores.copy(); bad[0] = np.nan
    with pytest.raises(ValueError):
        official_toxicity_auprc(ev, "ToxicChat-Hom", rows, bad)


@needs_clone
def test_modified_evaluator_or_other_commit_is_refused(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git unavailable")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--shared", str(OFFICIAL), str(clone)], check=True)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", UPSTREAM_COMMIT], check=True)
    load_official_evaluator(clone)
    target = clone / "evaluation" / "evaluate_application.py"
    target.write_text(target.read_text() + "\n# local edit\n")
    with pytest.raises(ValueError, match="differs from the pinned commit"):
        load_official_evaluator(clone)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", "--", "evaluation/evaluate_application.py"], check=True)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", "HEAD~1"], check=True)
    with pytest.raises(ValueError, match="expected"):
        load_official_evaluator(clone)


def test_analysis_notebook_official_cell_is_optional_write_once_and_labels_definitions():
    cells = json.loads((ROOT / "extension" / "notebooks" / "analysis.ipynb").read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if "RUN_OFFICIAL_DATE_LM_EVALUATION" in "".join(c["source"]))
    for needle in ("official_date_lm_evaluation_v1", "load_official_evaluator", "official_date_lm_auprc",
                   "extension_pr_auc_trapezoidal", "average_precision_stepwise", "NOT_benchmark_population",
                   "Refusing to overwrite", "tman[\"candidate_data_ids\"]"):
        assert needle in src
    assert "retrained_evaluation_v1_prespecified\"/\"full_metrics_by_view.csv\").open" in src  # read-only use of frozen metrics


@needs_clone
def test_loading_official_evaluator_leaves_clone_clean_and_session_unchanged(tmp_path):
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--shared", str(OFFICIAL), str(clone)], check=True)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", UPSTREAM_COMMIT], check=True)
    path_before = list(sys.path)
    name = f"_date_lm_official_evaluate_application_{UPSTREAM_COMMIT[:12]}"
    cached = sys.modules.pop(name, None)
    try:
        ev = load_official_evaluator(clone)
        rows, scores, _ = _rows_scores(3)
        official_toxicity_auprc(ev, "XSTest-response-Hom", rows, scores)
    finally:
        sys.modules.pop(name, None)
        if cached is not None:
            sys.modules[name] = cached
    status = subprocess.run(["git", "-C", str(clone), "status", "--porcelain", "--untracked-files=all"],
                            check=True, capture_output=True, text=True).stdout
    assert status == ""  # no __pycache__ left in the official checkout
    assert sys.path == path_before
    assert not any(m == "datamodules" or m.startswith("datamodules.") for m in sys.modules)
