#!/usr/bin/env python3
"""Fail-closed CPU release gate for the DATE-LM extension training notebook.

READY requires passing unit/data tests, static notebook checks, and a repeated
real pinned-upstream CPU formatter audit for both datasets. No model weights,
training, attribution scoring, or CUDA are used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

PROJECT_DIR = Path(__file__).resolve().parents[2]  # repository root (this file is in extension/scripts/)
NOTEBOOK = PROJECT_DIR / "extension" / "notebooks" / "training.ipynb"
PINNED_COMMIT = "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"


def static_notebook_check() -> dict[str, object]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    sources = ["".join(cell.get("source", [])) for cell in cells]
    for index, source in enumerate(sources):
        compile(source, f"{NOTEBOOK.name}:cell{index}", "exec")
    code = "\n".join(sources)
    undefined = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "F821", "--stdin-filename", NOTEBOOK.name + ".py", "-"],
        input=code, capture_output=True, text=True, cwd=PROJECT_DIR,
    )
    if undefined.returncode:
        raise RuntimeError("Notebook has undefined names across its ordered cells:\n" + undefined.stdout + undefined.stderr)
    required = (
        "RUN_TECHNICAL_PILOT = False",
        "RUN_LEARNING_RATE_PILOT = False",
        "RUN_FULL_TRAINING = False",
        "RUN_CPU_FORMATTER_AUDIT = False",
        "inspect_pinned_loader_contract",
        "materialize_with_pinned_date_lm",
        "audit_technical_pilot_inputs(",
        "audit_single_example_batches",
        'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
        "pilot_max_steps=2",
        PINNED_COMMIT,
    )
    missing = [item for item in required if item not in code]
    if missing:
        raise RuntimeError(f"Training notebook is missing required safe CPU path/gates: {missing}")
    training_source = (PROJECT_DIR / "extension" / "src" / "date_lm_extension" / "training.py").read_text(encoding="utf-8")
    if "validate_technical_pilot_outcome(" not in training_source or "optimizer_skip_allowed(" not in training_source:
        raise RuntimeError("Training code is missing its executable pilot outcome/skip-policy validation")
    if "Pinned loader returned variable sequence lengths; extension collator is not allowed to repad them" not in code:
        raise RuntimeError("Notebook lost its stale-source diagnostic for the reported Kaggle failure")
    return {
        "status": "PASS", "notebook": str(NOTEBOOK),
        "code_cells_syntax_checked": len(sources),
        "execution_gates_default_off": True,
        "stale_kaggle_source_diagnostic_present": True,
    }


def _run_stage(name: str, command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> dict[str, object]:
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    return {
        "status": "PASS" if result.returncode == 0 else "FAIL",
        "return_code": result.returncode,
        "command": command,
        "log": str(log_path),
    }


def _ready_status(stages: dict[str, dict[str, object]], integration_skipped: bool) -> str:
    mandatory = ("static_notebook", "unit_tests", "pinned_cpu_integration", "pilot_preflight")
    if integration_skipped or any(stages.get(name, {}).get("status") != "PASS" for name in mandatory):
        return "BLOCKED"
    return "READY"


def run_gate(run_root: Path, *, extension_data_dir: Path | None, skip_pinned_integration: bool) -> dict[str, object]:
    run_root = run_root.expanduser().resolve()
    if run_root.exists() and any(run_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite validation evidence: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_DIR / "reproduction" / "src"), str(PROJECT_DIR / "extension" / "src"), env.get("PYTHONPATH", "")])
    if extension_data_dir is not None:
        env["DATE_LM_EXTENSION_DATA_DIR"] = str(extension_data_dir.expanduser().resolve())
    stages: dict[str, dict[str, object]] = {}
    try:
        stages["static_notebook"] = static_notebook_check()
    except Exception as exc:
        stages["static_notebook"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    stages["unit_tests"] = _run_stage(
        "unit_tests", [sys.executable, "-m", "pytest", "reproduction/tests", "extension/tests", "-q"],
        cwd=PROJECT_DIR, env=env, log_path=run_root / "unit_tests.log",
    )

    if skip_pinned_integration:
        stages["pinned_cpu_integration"] = {
            "status": "NOT_RUN", "reason": "Explicitly skipped; this prevents READY.",
            "required_command": [
                sys.executable, str(PROJECT_DIR / "extension" / "scripts" / "validate_extension_cpu.py"),
                "--subset", "all", "--stage", "audit", "--repeat", "--run-root", str(run_root / "pinned_cpu"),
            ],
        }
        stages["pilot_preflight"] = {
            "status": "NOT_RUN", "reason": "Mandatory actual notebook pilot branch preflight was skipped; this prevents READY.",
            "required_command": [
                sys.executable, str(PROJECT_DIR / "extension" / "scripts" / "validate_extension_cpu.py"),
                "--subset", "all", "--stage", "pilot_preflight", "--repeat",
                "--run-root", str(run_root / "pilot_preflight"),
            ],
        }
    else:
        integration_command = [
            sys.executable, str(PROJECT_DIR / "extension" / "scripts" / "validate_extension_cpu.py"),
            "--subset", "all", "--stage", "audit", "--repeat", "--run-root", str(run_root / "pinned_cpu"),
        ]
        if extension_data_dir is not None:
            integration_command += ["--extension-data-dir", str(extension_data_dir.expanduser().resolve())]
        stages["pinned_cpu_integration"] = _run_stage(
            "pinned_cpu_integration", integration_command, cwd=PROJECT_DIR, env=env,
            log_path=run_root / "pinned_cpu_integration.log",
        )

        pilot_command = [
            sys.executable, str(PROJECT_DIR / "extension" / "scripts" / "validate_extension_cpu.py"),
            "--subset", "all", "--stage", "pilot_preflight", "--repeat",
            "--run-root", str(run_root / "pilot_preflight"),
        ]
        if extension_data_dir is not None:
            pilot_command += ["--extension-data-dir", str(extension_data_dir.expanduser().resolve())]
        stages["pilot_preflight"] = _run_stage(
            "pilot_preflight", pilot_command, cwd=PROJECT_DIR, env=env,
            log_path=run_root / "pilot_preflight.log",
        )

    status = _ready_status(stages, skip_pinned_integration)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "project_dir": str(PROJECT_DIR),
        "upstream_commit_required": PINNED_COMMIT,
        "gpu_used": False,
        "model_weights_downloaded": False,
        "stages": stages,
        "readiness_rule": "READY requires static notebook PASS, unit tests PASS, real repeated pinned DATE-LM CPU formatter audits PASS for both datasets, and actual notebook technical-pilot preflight branches PASS for both datasets before the intercepted GPU boundary.",
    }
    summary_path = run_root / "release_gate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="New/empty evidence directory; existing data is never overwritten")
    parser.add_argument("--extension-data-dir", type=Path, help="Frozen extension_data root; otherwise auto-discovered by the CPU runner")
    parser.add_argument("--skip-pinned-integration", action="store_true", help="Run local checks only and report BLOCKED, never READY")
    args = parser.parse_args()
    try:
        summary = run_gate(args.run_root, extension_data_dir=args.extension_data_dir,
                           skip_pinned_integration=args.skip_pinned_integration)
    except Exception as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    print(f"Release-gate evidence: {args.run_root.resolve()}")
    return 0 if summary["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
