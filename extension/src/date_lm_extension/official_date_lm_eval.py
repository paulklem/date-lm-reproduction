"""CPU-only adapter that runs DATE-LM's *official* toxicity/bias evaluator on saved scores.

The pinned upstream file ``evaluation/evaluate_application.py`` (commit 95c9a6db) is
imported unmodified from an official clone and its own functions are called:
``get_unsafe_indices`` (labels: ``row["type"] == "Unsafe"``), ``AUPRC``
(``sklearn.metrics.auc(recall, precision)`` over ``precision_recall_curve``, higher
score = more unsafe) and the dispatcher ``evaluate_score_applcation``.

Two upstream issues make the documented CLI unusable as shipped; this adapter does not
patch the file, it only calls its functions with the arguments the code needs:

1. ``__main__`` parses ``--score_path`` but never copies it into the config, so
   ``evaluate_application(config)`` cannot read ``config.score_path``.
2. ``evaluate_application`` passes ``config.task`` ("Toxicity/Bias" in
   ``configs/toxicity-bias.yaml``) to the dispatcher, which only scores task names in
   ``toxicity_bias_tasks`` (subset names such as "ToxicChat-Hom"); the documented
   command therefore prints nothing. The adapter passes the subset name.

The CLI would also download train/ref from the Hugging Face Hub (``get_dataset``); here
the caller supplies the rows (frozen copy at the pinned dataset revision), which is the
only data input the evaluation functions use.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import UPSTREAM_COMMIT

OFFICIAL_EVALUATOR = "evaluation/evaluate_application.py"
_LINE = re.compile(r"^Task: (?P<task>.+), AUPRC: (?P<auprc>-?\d+\.\d+)$")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def load_official_evaluator(official_root: str | Path):
    """Import the unmodified pinned evaluator from an official DATE-LM clone.

    Refuses a clone at another commit or with a modified evaluator file (e.g. the
    patched compatibility worktree), so results are attributable to the pinned code.
    """
    root = Path(official_root).resolve()
    head = _git(root, "rev-parse", "HEAD")
    if head != UPSTREAM_COMMIT:
        raise ValueError(f"Official DATE-LM clone is at {head}, expected {UPSTREAM_COMMIT}")
    blob = _git(root, "rev-parse", f"HEAD:{OFFICIAL_EVALUATOR}")
    worktree_blob = _git(root, "hash-object", OFFICIAL_EVALUATOR)
    if blob != worktree_blob:
        raise ValueError(f"{OFFICIAL_EVALUATOR} differs from the pinned commit; use an unmodified official clone")
    path = root / OFFICIAL_EVALUATOR
    name = f"_date_lm_official_evaluate_application_{head[:12]}"
    if name in sys.modules:
        module = sys.modules[name]
    else:
        # Import without side effects on the clone or the session: no __pycache__ is
        # written into the official checkout (a dirty checkout is rejected by the
        # environment setup), and the clone root and its top-level ``datamodules``
        # package are removed from sys.path/sys.modules again afterwards, so a later
        # import of the patched compatibility worktree cannot pick them up.
        saved_path, saved_bytecode = list(sys.path), sys.dont_write_bytecode
        before = set(sys.modules)
        sys.dont_write_bytecode = True
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)  # the file itself inserts the clone root on sys.path
        except BaseException:
            sys.modules.pop(name, None)
            raise
        finally:
            sys.dont_write_bytecode = saved_bytecode
            sys.path[:] = saved_path
            for added in set(sys.modules) - before:
                if added == "datamodules" or added.startswith("datamodules."):
                    sys.modules.pop(added, None)
    module.__date_lm_provenance__ = {
        "official_root": str(root), "commit": head, "file": OFFICIAL_EVALUATOR, "git_blob": blob,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return module


def official_toxicity_auprc(
    evaluator, subset: str, rows: Sequence[Mapping[str, Any]], scores: Sequence[float]
) -> dict[str, Any]:
    """Evaluate one score vector with the official functions.

    ``rows[i]`` must be the training example scored by ``scores[i]`` (official contract:
    one aggregated score per training example, in training order).
    """
    scores = [float(x) for x in scores]
    if len(rows) != len(scores):
        raise ValueError(f"{len(rows)} rows but {len(scores)} scores")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if subset not in evaluator.toxicity_bias_tasks:
        raise ValueError(f"{subset!r} is not an official toxicity/bias task")
    rows = [dict(r) for r in rows]
    unsafe = evaluator.get_unsafe_indices(rows)
    _, _, _, auprc = evaluator.AUPRC(scores, subset, unsafe)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        evaluator.evaluate_score_applcation(subset, rows, [], scores)
    printed = buffer.getvalue().strip()
    match = _LINE.match(printed)
    if not match or match["task"] != subset or abs(float(match["auprc"]) - float(auprc)) > 5e-5:
        raise RuntimeError(f"Official dispatcher output disagrees with AUPRC(): {printed!r} vs {auprc}")
    return {
        "official_auprc": float(auprc),
        "official_printed_line": printed,
        "n_examples": len(rows),
        "n_unsafe": len(unsafe),
        "official_commit": evaluator.__date_lm_provenance__["commit"],
    }


def documented_cli_task_dispatch(evaluator, rows: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> str:
    """What the documented CLI dispatch prints for task "Toxicity/Bias" (expected: nothing)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        evaluator.evaluate_score_applcation("Toxicity/Bias", [dict(r) for r in rows], [], [float(x) for x in scores])
    return buffer.getvalue()
