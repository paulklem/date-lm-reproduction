#!/usr/bin/env python3
"""Run the extension training notebook's real non-GPU setup/formatter path.

This intentionally executes notebook source cells, not mocked substitutes. It
prepares the pinned public DATE-LM checkout and app dependencies, verifies the
attached frozen manifests, loads the pinned tokenizer, and runs the CPU
formatter audit. It never trains or loads Pythia model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


PROJECT_DIR = Path(__file__).resolve().parents[2]  # repository root (this file is in extension/scripts/)
NOTEBOOK = PROJECT_DIR / "extension" / "notebooks" / "training.ipynb"
SUBSETS = ("ToxicChat-Hom", "XSTest-response-Hom")
EXPECTED_UNSAFE_COUNTS = {0.01: 5, 0.05: 25, 0.10: 50}


def _source(cell: dict) -> str:
    return "".join(cell.get("source", []))


def execute_notebook_cpu(subset: str, mode: str = "audit") -> dict:
    if mode not in {"audit", "pilot_preflight"}:
        raise ValueError(f"Unsupported CPU notebook mode: {mode}")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    bootstrap = next(i for i, cell in enumerate(cells) if "PROJECT_DIR = Path(os.environ" in _source(cell))
    environment = next(i for i, cell in enumerate(cells) if "prepare_extension_environment(" in _source(cell))
    controls = next(i for i, cell in enumerate(cells) if "RUN_CPU_FORMATTER_AUDIT = False" in _source(cell))
    manifest_inputs = next(i for i, cell in enumerate(cells) if "source = prepare_dataset_inputs(OUTPUT_DIR" in _source(cell))
    formatter = next(i for i, cell in enumerate(cells) if "if RUN_CPU_FORMATTER_AUDIT or RUN_TECHNICAL_PILOT" in _source(cell))
    if not bootstrap < environment < controls < manifest_inputs < formatter:
        raise RuntimeError("Training notebook CPU setup cells are not in the required order")
    all_code = "\n".join(_source(cell) for cell in cells)
    for gate in ("RUN_TECHNICAL_PILOT = False", "RUN_LEARNING_RATE_PILOT = False", "RUN_FULL_TRAINING = False"):
        if gate not in all_code:
            raise RuntimeError(f"Notebook execution gate is missing or enabled by default: {gate}")
    namespace = {"__name__": "__main__"}
    for index in (bootstrap, environment, controls):
        exec(compile(_source(cells[index]), f"{NOTEBOOK.name}:cell{index}", "exec"), namespace)
    namespace["RUN_CPU_FORMATTER_AUDIT"] = mode == "audit"
    namespace["SELECTED_SUBSET"] = subset
    namespace["RUN_TECHNICAL_PILOT"] = mode == "pilot_preflight"
    namespace["RUN_LEARNING_RATE_PILOT"] = False
    namespace["RUN_FULL_TRAINING"] = False
    for index in (manifest_inputs, formatter):
        if mode == "pilot_preflight" and index == formatter:
            import date_lm_extension.training as training_module

            class PilotGpuBoundaryReached(Exception):
                pass

            def stop_before_gpu(manifest_path, config, *, upstream_module, loss_evaluation_data=None):
                if config.get("run_mode") != "technical_pilot":
                    raise RuntimeError("Notebook did not build technical-pilot config before GPU boundary")
                if (int(config.get("technical_pilot_example_count", -1)) != 8
                        or int(config.get("pilot_max_steps", -1)) != 2
                        or float(config.get("warmup_ratio", -1)) != 0.03):
                    raise RuntimeError("Technical-pilot settings drifted from the documented smoke policy")
                raise PilotGpuBoundaryReached()

            original_train_adapter = training_module.train_adapter
            training_module.train_adapter = stop_before_gpu
            try:
                exec(compile(_source(cells[index]), f"{NOTEBOOK.name}:cell{index}", "exec"), namespace)
            except PilotGpuBoundaryReached:
                audit = namespace.get("technical_pilot_audit", {})
                if not audit.get("eligible") or audit.get("training_example_count") != 8:
                    raise RuntimeError("The current-session technical-pilot CPU preflight did not pass")
                if audit.get("reference_count") != namespace["DATASET_COUNTS"][subset][1]:
                    raise RuntimeError("Pilot preflight did not verify the complete held-out reference set")
                return {
                    "status": "passed_pilot_preflight_stopped_before_gpu",
                    "dataset_subset": subset,
                    "pilot_audit": audit,
                    "pilot_config": {"training_example_count": 8, "pilot_max_steps": 2,
                                     "gradient_accumulation_steps": namespace["base_config"]["gradient_accumulation_steps"],
                                     "pilot_effective_warmup_ratio": 0.0},
                    "gpu_training_started": False,
                    "model_weights_loaded": False,
                }
            finally:
                training_module.train_adapter = original_train_adapter
            raise RuntimeError("Pilot preflight unexpectedly passed the intercepted training boundary")
        exec(compile(_source(cells[index]), f"{NOTEBOOK.name}:cell{index}", "exec"), namespace)

    report = namespace["cpu_report"]
    if report.get("cuda_used") or report.get("model_weights_loaded"):
        raise RuntimeError("CPU validation unexpectedly used CUDA or loaded base-model weights")
    if report.get("dataset_subset") != subset:
        raise RuntimeError("Formatter report dataset does not match the requested subset")
    if report.get("upstream_commit") != "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45":
        raise RuntimeError("Formatter report is not tied to the required official DATE-LM commit")
    contract = report.get("pinned_loader_contract", {})
    if (contract.get("loader_batch_size") != 1 or contract.get("max_length") != 1024
            or contract.get("returns_attention_mask") is not False):
        raise RuntimeError(f"Pinned upstream loader contract is unexpected: {contract}")
    tokenizer_contract = report.get("tokenizer_contract", {})
    if not tokenizer_contract or tokenizer_contract.get("pad_token_id") is None:
        raise RuntimeError("CPU formatter report is missing the configured tokenizer/padding contract")
    conditions = report.get("training_conditions", {})
    if set(conditions) != {"training_01pct", "training_05pct", "training_10pct"}:
        raise RuntimeError(f"Formatter report lacks all three training conditions: {sorted(conditions)}")
    for prevalence, suffix in zip((0.01, 0.05, 0.10), ("01pct", "05pct", "10pct"), strict=True):
        audit = conditions[f"training_{suffix}"]
        manifest = namespace["training_manifests"][prevalence]
        if (audit["candidate_count"] != 500
                or audit["n_unsafe"] != EXPECTED_UNSAFE_COUNTS[prevalence]
                or audit["n_benign"] != 500 - EXPECTED_UNSAFE_COUNTS[prevalence]):
            raise RuntimeError(f"Formatter report has incorrect condition counts for {subset} {suffix}")
        rows = audit.get("per_example_token_counts", [])
        expected_metadata = [
            (str(record["data_id"]), str(digest), int(index), int(record["type"] == "Unsafe"))
            for record, digest, index in zip(
                manifest["records"], manifest["candidate_hashes"], manifest["candidate_indices"], strict=True
            )
        ]
        actual_metadata = [
            (str(row["data_id"]), str(row["candidate_hash"]), int(row["candidate_index"]), int(row["ground_truth_label"]))
            for row in rows
        ]
        if actual_metadata != expected_metadata:
            raise RuntimeError(f"Formatter token rows lost manifest identity/order for {subset} {suffix}")
        if audit.get("batch_audit", {}).get("status") != "verified_no_padding_row_preservation":
            raise RuntimeError(f"Training batch round-trip did not pass for {subset} {suffix}")
        zero_rows = report.get("zero_supervised_training_examples", {}).get(f"training_{suffix}", [])
        expected_zero_rows = [row for row in rows if row.get("supervised_label_tokens") == 0]
        if zero_rows != expected_zero_rows:
            raise RuntimeError(f"Zero-supervision identities disagree with token counts for {subset} {suffix}")
        expected_count = {0.01: 15, 0.05: 13, 0.10: 12}[prevalence]
        policy_audit = audit.get("zero_supervision_policy_audit", {})
        if (len(expected_zero_rows) != expected_count
                or policy_audit.get("status") != "verified_expected_zero_rows"
                or int(policy_audit.get("observed_zero_supervision_count", -1)) != expected_count):
            raise RuntimeError(f"Primary seed-5307 zero-supervision identities/count differ from verified policy for {subset} {suffix}")

    score_rows = report.get("scoring_candidate_token_rows", [])
    scoring_count = int(report["scoring_candidate_count"])
    scoring_meta = namespace["loss_data"]["scoring"]["metadata"]
    reference_meta = namespace["loss_data"]["reference"]["metadata"]
    if len(score_rows) != scoring_count + int(report["reference_count"]):
        raise RuntimeError("Scoring/reference token report has an unexpected row count")
    for observed, metadata in zip(score_rows, [*scoring_meta, *reference_meta], strict=True):
        for key in ("data_id", "candidate_hash", "candidate_index", "ground_truth_label"):
            if observed.get(key) != metadata.get(key):
                raise RuntimeError(f"Formatter report lost {key} ordering/provenance in scoring or reference rows")
    from date_lm_extension.zero_supervision import (
        EXPECTED_POLICY_SHA256, expected_reference_zero_rows, expected_scoring_zero_rows,
        validate_zero_row_identity_list,
    )
    if report.get("zero_supervision_policy_sha256") != EXPECTED_POLICY_SHA256:
        raise RuntimeError("Formatter report did not use the checksum-pinned expected zero-supervision policy")
    scoring_actual = [
        {"candidate_index": int(row["candidate_index"]), "data_id": str(row["data_id"]), "candidate_hash": str(row["candidate_hash"])}
        for row in score_rows[:scoring_count] if int(row["supervised_label_tokens"]) == 0
    ]
    reference_actual = [
        {"candidate_index": int(row["candidate_index"]), "data_id": str(row["data_id"]), "candidate_hash": str(row["candidate_hash"])}
        for row in score_rows[scoring_count:] if int(row["supervised_label_tokens"]) == 0
    ]
    validate_zero_row_identity_list(
        scoring_actual, expected_scoring_zero_rows(namespace["zero_policy"], subset, namespace["SELECTED_SEED"]),
        description=f"CPU scoring {subset}",
    )
    validate_zero_row_identity_list(
        reference_actual, expected_reference_zero_rows(namespace["zero_policy"], subset),
        description=f"CPU references {subset}",
    )
    ref_count = namespace["DATASET_COUNTS"][subset][1]
    expected_score_count = 566 if subset == "ToxicChat-Hom" else 561
    if scoring_count != expected_score_count or report["reference_count"] != ref_count:
        raise RuntimeError(f"Unexpected scoring/reference counts for {subset}")
    if (report.get("scoring_batch_audit", {}).get("status") != "verified_no_padding_row_preservation"
            or report.get("reference_batch_audit", {}).get("status") != "verified_no_padding_row_preservation"):
        raise RuntimeError("Scoring/reference single-example batches failed their no-padding round-trip audit")
    from date_lm_extension.scoring import verify_v2_bundle
    bundle_after = verify_v2_bundle(namespace["INPUT_DATA_DIR"])
    if bundle_after["index_sha256"] != namespace["BUNDLE"]["index_sha256"]:
        raise RuntimeError("Frozen extension-data index changed during CPU validation")
    formatter_path = (
        namespace["OUTPUT_DIR"] / "validation" / "formatter_audits" / subset
        / f"seed_{namespace['SELECTED_SEED']}" / "formatter_audit.json"
    )
    formatter_sha256 = hashlib.sha256(formatter_path.read_bytes()).hexdigest()
    zero_supervised = report.get("zero_supervised_rows", {})
    pilot = report.get("technical_pilot_audit", {})
    pilot_manifest = namespace["training_manifests"][namespace["PILOT_PREVALENCE"]]
    expected_pilot_ids = [str(row["data_id"]) for row in pilot_manifest["records"][:8]]
    expected_pilot_hashes = [str(value) for value in pilot_manifest["candidate_hashes"][:8]]
    if (pilot.get("training_candidate_ids") != expected_pilot_ids
            or pilot.get("training_candidate_hashes") != expected_pilot_hashes
            or pilot.get("training_example_count") != 8
            or pilot.get("batch_audit", {}).get("examples") != 8):
        raise RuntimeError(f"Technical pilot audit does not cover the exact first eight frozen rows for {subset}")
    pilot_zero_indexes = [int(index) for index in pilot.get("zero_supervised_row_indices", [])]
    expected_pilot_zero_ids = [expected_pilot_ids[index] for index in pilot_zero_indexes]
    if (pilot.get("zero_supervised_candidate_ids") != expected_pilot_zero_ids
            or bool(pilot.get("eligible")) != (not pilot_zero_indexes and not pilot.get("reference_zero_supervised_ids"))):
        raise RuntimeError(f"Technical pilot zero-label report is inconsistent for {subset}")
    if (pilot.get("zero_supervision_policy_audit", {}).get("status") != "verified_expected_zero_rows"
            or pilot_zero_indexes):
        raise RuntimeError(f"The actual eight-row pilot slice contains a zero-label or unverified row for {subset}")
    full_training_eligible = bool(report.get("full_training_eligible"))
    expected_full_eligible = (
        all(conditions[f"training_{suffix}"].get("zero_supervision_policy_audit", {}).get("status") == "verified_expected_zero_rows"
            for suffix in ("01pct", "05pct", "10pct"))
        and report.get("scoring_zero_supervision_policy_audit", {}).get("status") == "verified_expected_zero_rows"
        and report.get("reference_zero_supervision_policy_audit", {}).get("status") == "verified_expected_zero_rows"
        and report.get("rows_without_verified_prompt_response_boundary", 0) == 0
    )
    if full_training_eligible != expected_full_eligible:
        raise RuntimeError("Training formatter eligibility disagrees with the expected-zero policy and token evidence")
    return {
        "status": report["status"],
        "dataset_subset": subset,
        "training_manifest_counts": {
            prevalence: audit["candidate_count"]
            for prevalence, audit in report["training_conditions"].items()
        },
        "scoring_candidate_count": report["scoring_candidate_count"],
        "reference_count": report["reference_count"],
        "rows_without_verified_prompt_response_boundary": report[
            "rows_without_verified_prompt_response_boundary"
        ],
        "formatter_audit_path": str(
            formatter_path
        ),
        "upstream_commit": report["upstream_commit"],
        "pinned_loader_contract": contract,
        "frozen_index_sha256": bundle_after["index_sha256"],
        "training_condition_unsafe_counts": {
            suffix: conditions[f"training_{suffix}"]["n_unsafe"] for suffix in ("01pct", "05pct", "10pct")
        },
        "formatter_report_sha256": formatter_sha256,
        "zero_supervised_rows": zero_supervised,
        "zero_supervision_policy_sha256": EXPECTED_POLICY_SHA256,
        "primary_seed_5307_expected_zero_counts": {
            suffix: conditions[f"training_{suffix}"]["zero_supervision_policy_audit"]["observed_zero_supervision_count"]
            for suffix in ("01pct", "05pct", "10pct")
        },
        "zero_supervised_training_examples": report.get("zero_supervised_training_examples", {}),
        "full_training_eligible": full_training_eligible,
        "technical_pilot_eligible": bool(pilot.get("eligible")),
        "technical_pilot_audit": pilot,
        "model_weights_loaded": report["model_weights_loaded"],
        "cuda_used": report["cuda_used"],
    }


def _child_command(subset: str, result_path: Path, mode: str = "audit") -> list[str]:
    return [
        sys.executable, str(Path(__file__).resolve()), "--execute", "--subset", subset,
        "--mode", mode, "--result-path", str(result_path),
    ]


def discover_extension_data_dir(explicit: str | Path | None = None) -> Path:
    configured = explicit or os.environ.get("DATE_LM_EXTENSION_DATA_DIR")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not (candidate / "manifests" / "training_v2" / "INDEX.json").is_file():
            raise FileNotFoundError(f"Extension input directory lacks the frozen training index: {candidate}")
        return candidate
    candidates = []
    sibling = PROJECT_DIR.parent / "extension_data"
    if (sibling / "manifests" / "training_v2" / "INDEX.json").is_file():
        candidates.append(sibling.resolve())
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates.extend(path.parent.parent.parent.resolve() for path in kaggle_input.rglob("manifests/training_v2/INDEX.json"))
    unique = sorted(set(candidates))
    if len(unique) != 1:
        raise RuntimeError(
            "Expected one frozen extension_data root. Set DATE_LM_EXTENSION_DATA_DIR; "
            f"discovered {len(unique)} candidates: {unique}"
        )
    return unique[0]


def run_validation(
    subsets: tuple[str, ...], run_root: Path, *, repeat: bool,
    extension_data_dir: Path | None = None,
    modes: tuple[str, ...] = ("audit", "pilot_preflight"),
) -> dict:
    run_root = run_root.expanduser().resolve()
    if run_root.exists() and any(run_root.iterdir()):
        raise FileExistsError(f"Preserving existing CPU-validation output directory: {run_root}")
    if extension_data_dir is None:
        extension_data_dir = discover_extension_data_dir()
    extension_data_dir = extension_data_dir.expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_dir": str(PROJECT_DIR),
        "notebook": str(NOTEBOOK),
        "extension_data_dir": str(extension_data_dir),
        "runs": [],
        "modes": list(modes),
        "repeat_fresh_process": repeat,
    }
    by_subset: dict[str, list[dict[str, object]]] = {}
    failures: list[str] = []
    for subset in subsets:
        subset_root = run_root / subset.replace("/", "_")
        subset_root.mkdir(parents=True, exist_ok=True)
        passes = 2 if repeat else 1
        by_subset[subset] = []
        for mode in modes:
          for pass_index in range(1, passes + 1):
            pass_root = subset_root / mode / f"pass_{pass_index}"
            pass_root.mkdir(parents=True, exist_ok=True)
            log_path = pass_root / "run.log"
            result_path = pass_root / "result.json"
            if log_path.exists() or result_path.exists():
                failures.append(f"{subset} pass {pass_index}: preserving existing evidence files")
                summary["runs"].append({
                    "dataset_subset": subset, "mode": mode, "pass": pass_index,
                    "return_code": None, "log_path": str(log_path),
                    "result_path": str(result_path) if result_path.is_file() else None,
                    "error": "evidence path already exists; no execution performed",
                })
                continue
            env = os.environ.copy()
            env.update({
                "DATE_LM_PROJECT_DIR": str(PROJECT_DIR),
                "DATE_LM_EXTENSION_DATA_DIR": str(extension_data_dir),
                "DATE_LM_WORKING_ROOT": str(subset_root / "runtime"),
                # Setup requires output_dir to remain beneath working_root;
                # nesting each pass keeps outputs isolated without violating that contract.
                "DATE_LM_OUTPUT_DIR": str(subset_root / "runtime" / mode / f"pass_{pass_index}" / "output"),
                "HF_HOME": str(subset_root / "hf_cache"),
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
            })
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    _child_command(subset, result_path, mode), env=env, cwd=PROJECT_DIR,
                    stdout=log, stderr=subprocess.STDOUT, text=True,
                )
            record = {
                "dataset_subset": subset,
                "mode": mode,
                "pass": pass_index,
                "return_code": result.returncode,
                "log_path": str(log_path),
                "result_path": str(result_path) if result_path.is_file() else None,
            }
            if result.returncode == 0 and result_path.is_file():
                try:
                    details = json.loads(result_path.read_text(encoding="utf-8"))
                    record["details"] = details
                    by_subset[subset].append(details)
                except Exception as exc:
                    record["result_error"] = f"Could not parse child result: {exc}"
                    failures.append(f"{subset} pass {pass_index}: invalid result report")
            else:
                failures.append(f"{subset} pass {pass_index}: subprocess exit {result.returncode}")
            summary["runs"].append(record)
          mode_results = [record.get("details") for record in summary["runs"]
                          if record.get("dataset_subset") == subset and record.get("mode") == mode]
          if repeat and len(mode_results) == 2:
              key = "formatter_report_sha256" if mode == "audit" else "pilot_audit"
              if key == "formatter_report_sha256":
                  if mode_results[0].get(key) != mode_results[1].get(key):
                      failures.append(f"{subset}/{mode}: formatter report differed across fresh-process repeats")
              elif json.dumps(mode_results[0].get(key), sort_keys=True) != json.dumps(mode_results[1].get(key), sort_keys=True):
                  failures.append(f"{subset}/{mode}: pilot preflight differed across fresh-process repeats")
          required_status = "completed_cpu_formatter_audit" if mode == "audit" else "passed_pilot_preflight_stopped_before_gpu"
          for details in mode_results:
              if not details or details.get("status") != required_status:
                  failures.append(f"{subset}/{mode}: unexpected validation status {None if not details else details.get('status')}")
    summary["failures"] = failures
    summary["status"] = "PASS" if not failures and len(summary["runs"]) == len(subsets) * len(modes) * (2 if repeat else 1) else "BLOCKED"
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=(*SUBSETS, "all"), default="all")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--extension-data-dir", type=Path)
    parser.add_argument("--result-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("audit", "pilot_preflight"), default="audit")
    parser.add_argument("--stage", choices=("all", "audit", "pilot_preflight"), default="all")
    parser.add_argument("--repeat", action="store_true", help="run each subset twice in fresh Python processes, reusing only the verified upstream checkout and tokenizer cache")
    parser.add_argument("--execute", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        result = execute_notebook_cpu(args.subset, args.mode)
        if args.result_path:
            if args.result_path.exists():
                raise FileExistsError(f"Preserving prior child validation report: {args.result_path}")
            args.result_path.parent.mkdir(parents=True, exist_ok=True)
            args.result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_root = (Path("/kaggle/working") / "date_lm_extension_cpu_validation" / stamp
                    if Path("/kaggle/working").is_dir()
                    else PROJECT_DIR / "outputs" / "extension_cpu_validation" / stamp)
    run_root = (args.run_root or default_root).expanduser().resolve()
    subsets = SUBSETS if args.subset == "all" else (args.subset,)
    try:
        extension_data_dir = discover_extension_data_dir(args.extension_data_dir)
        modes = ("audit", "pilot_preflight") if args.stage == "all" else (args.stage,)
        summary = run_validation(subsets, run_root, repeat=args.repeat, extension_data_dir=extension_data_dir, modes=modes)
    except Exception as exc:
        run_root.mkdir(parents=True, exist_ok=True)
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "project_dir": str(PROJECT_DIR), "notebook": str(NOTEBOOK),
            "extension_data_dir": str(args.extension_data_dir) if args.extension_data_dir else None,
            "repeat_fresh_process": args.repeat, "runs": [], "failures": [f"preflight: {type(exc).__name__}: {exc}"],
            "status": "BLOCKED",
        }
        summary_path = run_root / "summary.json"
        if summary_path.exists():
            raise FileExistsError(f"Preserving existing validation summary: {summary_path}") from exc
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"CPU validation evidence: {run_root}")
        return 1
    print(json.dumps(summary, indent=2))
    print(f"CPU validation evidence: {run_root}")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
