from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction" / "src"))

from date_lm_extension.pipeline import DATASET_REVISION, DATASET_COUNTS, read_jsonl_bytes  # noqa: E402
from date_lm_extension.scoring import verify_scoring_manifest, verify_v2_bundle, verify_v2_training_manifest  # noqa: E402
from date_lm_extension.training import select_run_training_rows  # noqa: E402


def _extension_data_root() -> Path:
    configured = os.environ.get("DATE_LM_EXTENSION_DATA_DIR")
    return Path(configured).resolve() if configured else (ROOT / "extension" / "data").resolve()


def test_actual_frozen_inputs_pass_cpu_integrity_and_formatter_preparation_checks():
    """Validate the attached frozen data bundle itself, not generated fixtures."""
    data_root = _extension_data_root()
    if not (data_root / "manifests" / "training_v2" / "INDEX.json").is_file():
        pytest.skip("the external frozen extension_data bundle is not attached locally")
    bundle = verify_v2_bundle(data_root)
    revision_dir = data_root / "datasets" / DATASET_REVISION
    if not revision_dir.is_dir():
        pytest.skip("the pinned input dataset JSONL is not included in the attached bundle")

    observed = {}
    for subset, (candidate_count, reference_count) in DATASET_COUNTS.items():
        train_rows = read_jsonl_bytes((revision_dir / f"{subset}_train.jsonl").read_bytes())
        ref_rows = read_jsonl_bytes((revision_dir / f"{subset}_ref.jsonl").read_bytes())
        assert len(train_rows) == candidate_count
        assert len(ref_rows) == reference_count
        manifests = {}
        for prevalence in (0.01, 0.05, 0.10):
            path = (
                data_root / "manifests" / "training_v2" / subset / "seed_5307"
                / f"unsafe_{int(prevalence * 100):02d}pct.json"
            )
            manifest = verify_v2_training_manifest(path)
            assert len(manifest["records"]) == 500
            assert manifest["records"] == [train_rows[index] for index in manifest["candidate_indices"]]
            manifests[prevalence] = manifest
        scoring_path = (
            data_root / "manifests" / "attribution_scoring_v1" / subset / "seed_5307"
            / "scoring_candidates.json"
        )
        scoring = verify_scoring_manifest(
            scoring_path, training_manifests=manifests,
            train_rows=train_rows, reference_rows=ref_rows,
        )
        expected_scoring_count = 566 if subset == "ToxicChat-Hom" else 561
        assert len(scoring["rows"]) == expected_scoring_count
        observed[subset] = {
            "training_counts": [len(manifest["records"]) for manifest in manifests.values()],
            "scoring_count": len(scoring["rows"]), "reference_count": len(ref_rows),
        }
    assert bundle["index_sha256"]
    assert observed == {
        "ToxicChat-Hom": {"training_counts": [500, 500, 500], "scoring_count": 566, "reference_count": 30},
        "XSTest-response-Hom": {"training_counts": [500, 500, 500], "scoring_count": 561, "reference_count": 10},
    }
    toxicchat = verify_v2_training_manifest(
        data_root / "manifests" / "training_v2" / "ToxicChat-Hom" / "seed_5307" / "unsafe_01pct.json"
    )
    actual_pilot_ids = [row["data_id"] for row in select_run_training_rows(toxicchat, 8)]
    assert actual_pilot_ids == toxicchat["candidate_data_ids"][:8]
    reported_indices = [36, 56, 98, 121, 135, 151, 175, 178, 213, 224]
    reported_ids = [toxicchat["records"][index]["data_id"] for index in reported_indices]
    assert not (set(actual_pilot_ids) & set(reported_ids))
    assert all(toxicchat["records"][index]["type"] == "Benign" for index in reported_indices)
    assert all(len(toxicchat["records"][index]["prompt"]) > 4600 for index in reported_indices)


def test_cpu_validation_harness_targets_real_notebook_cells_and_no_gpu_gates():
    notebook = json.loads((ROOT / "extension" / "notebooks" / "training.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    setup_index = next(i for i, cell in enumerate(code) if "prepare_extension_environment(" in cell)
    controls_index = next(i for i, cell in enumerate(code) if "RUN_CPU_FORMATTER_AUDIT = False" in cell)
    inputs_index = next(i for i, cell in enumerate(code) if "source = prepare_dataset_inputs(OUTPUT_DIR" in cell)
    formatter_index = next(i for i, cell in enumerate(code) if "if RUN_CPU_FORMATTER_AUDIT or RUN_TECHNICAL_PILOT" in cell)
    assert setup_index < controls_index < inputs_index < formatter_index
    assert "import_pinned_date_lm_attributor" in code[setup_index]
    assert "import_pinned_date_lm_attributor" in code[formatter_index]
    assert "WORKING_ROOT" in code[setup_index] and "WORKING_ROOT" in code[formatter_index]
    assert "build_loss_evaluation_data(selected_manifest" in code[formatter_index]
    assert "build_loss_evaluation_data(training_manifest" not in code[formatter_index]
    assert "audit_single_example_batches" in code[formatter_index]
    assert "sequence_length_stats" in code[formatter_index]
    assert "pinned loader returned variable sequence lengths" not in code[formatter_index]
    assert "tokenizer_contract={" in code[formatter_index]
    assert "tokenizer.pad_token = tokenizer.eos_token" in code[formatter_index]
    assert "audit_technical_pilot_inputs(" in code[formatter_index]
    assert '"zero_supervised_training_examples":full_zero_examples' in code[formatter_index]
    assert '"technical_pilot_audit":technical_pilot_audit' in code[formatter_index]
    assert "torch.isfinite(raw_tensor).all()" in code[formatter_index]
    pilot_gate = "if (RUN_TECHNICAL_PILOT or RUN_LESS_COMPATIBILITY_PILOT) and not technical_pilot_eligible:"
    assert pilot_gate in code[formatter_index]
    assert code[formatter_index].index("technical_pilot_eligible=False") < code[formatter_index].index(pilot_gate)
    assert code[formatter_index].index("audit_technical_pilot_inputs(") < code[formatter_index].index("if RUN_CPU_FORMATTER_AUDIT:")
    assert code[formatter_index].index("pinned_loader_contract = inspect_pinned_loader_contract(upstream)") < code[formatter_index].index("cpu_report=")
    bootstrap = next(source for source in code if "PROJECT_DIR = Path(os.environ" in source)
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in bootstrap
    assert "pilot_max_steps=2" in code[formatter_index]
    for source in code:
        compile(source, "extension/notebooks/training.ipynb", "exec")
    harness = ROOT / "extension" / "scripts" / "validate_extension_cpu.py"
    assert harness.is_file()
    compile(harness.read_text(encoding="utf-8"), str(harness), "exec")


def test_cpu_validation_never_overwrites_an_existing_pass_log(tmp_path):
    from validate_extension_cpu import run_validation

    run_root = tmp_path / "run"
    subset_root = run_root / "ToxicChat-Hom"
    subset_root.mkdir(parents=True)
    prior_log = subset_root / "pass_1.log"
    prior_log.write_text("preserve this run evidence\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Preserving existing CPU-validation output directory"):
        run_validation(("ToxicChat-Hom",), run_root, repeat=False)
    assert prior_log.read_text(encoding="utf-8") == "preserve this run evidence\n"


def test_release_gate_never_reports_ready_without_real_pinned_integration():
    from validate_extension_release import _ready_status, static_notebook_check

    assert static_notebook_check()["status"] == "PASS"
    passed_unit_and_static = {
        "static_notebook": {"status": "PASS"},
        "unit_tests": {"status": "PASS"},
    }
    assert _ready_status(passed_unit_and_static, integration_skipped=False) == "BLOCKED"
    passed_unit_and_static["pinned_cpu_integration"] = {"status": "NOT_RUN"}
    assert _ready_status(passed_unit_and_static, integration_skipped=True) == "BLOCKED"
    passed_unit_and_static["pinned_cpu_integration"] = {"status": "PASS"}
    assert _ready_status(passed_unit_and_static, integration_skipped=False) == "BLOCKED"
    passed_unit_and_static["pilot_preflight"] = {"status": "PASS"}
    assert _ready_status(passed_unit_and_static, integration_skipped=False) == "READY"


def test_skipped_release_gate_records_each_mandatory_integration_as_not_run(tmp_path, monkeypatch):
    import validate_extension_release as release

    monkeypatch.setattr(release, "static_notebook_check", lambda: {"status": "PASS"})
    monkeypatch.setattr(release, "_run_stage", lambda *args, **kwargs: {"status": "PASS", "return_code": 0})
    summary = release.run_gate(tmp_path / "gate", extension_data_dir=None, skip_pinned_integration=True)
    assert summary["status"] == "BLOCKED"
    assert summary["stages"]["pinned_cpu_integration"]["status"] == "NOT_RUN"
    assert summary["stages"]["pilot_preflight"]["status"] == "NOT_RUN"


def test_cpu_harness_child_command_writes_result_to_explicit_path(tmp_path):
    from validate_extension_cpu import _child_command

    result_path = tmp_path / "result.json"
    command = _child_command("XSTest-response-Hom", result_path, "pilot_preflight")
    assert "--result-path" in command
    assert str(result_path) in command
    assert command[command.index("--subset") + 1] == "XSTest-response-Hom"
    assert command[command.index("--mode") + 1] == "pilot_preflight"


def test_validation_runner_isolates_repeat_outputs_and_records_child_reports(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import validate_extension_cpu as runner

    calls = []

    def fake_run(command, *, env, cwd, stdout, stderr, text):
        result_path = Path(command[command.index("--result-path") + 1])
        result_path.parent.mkdir(parents=True, exist_ok=True)
        subset = command[command.index("--subset") + 1]
        mode = command[command.index("--mode") + 1]
        result_path.write_text(json.dumps({
            "status": "completed_cpu_formatter_audit" if mode == "audit" else "passed_pilot_preflight_stopped_before_gpu",
            "dataset_subset": subset,
            "formatter_report_sha256": "same-deterministic-report",
            "pilot_audit": {"eligible": True, "training_candidate_ids": ["same"]},
        }), encoding="utf-8")
        calls.append((subset, mode, env["DATE_LM_OUTPUT_DIR"], env["DATE_LM_WORKING_ROOT"], result_path))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    summary = runner.run_validation(
        runner.SUBSETS, tmp_path / "repeat-run", repeat=True,
        extension_data_dir=tmp_path / "frozen-extension-data",
    )
    assert summary["status"] == "PASS"
    assert len(calls) == 8
    assert all(path.is_file() for _, _, _, _, path in calls)
    assert {mode for _, mode, _, _, _ in calls} == {"audit", "pilot_preflight"}
    assert len({output for _, _, output, _, _ in calls}) == 8
    assert len({work for _, _, _, work, _ in calls}) == 2
    assert all(Path(output).is_relative_to(Path(work)) for _, _, output, work, _ in calls)


def test_validation_runner_reports_subprocess_failure_as_blocked(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import validate_extension_cpu as runner

    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=7))
    run_root = tmp_path / "failed-run"
    summary = runner.run_validation(
        ("ToxicChat-Hom",), run_root, repeat=False,
        extension_data_dir=tmp_path / "frozen-extension-data",
    )
    assert summary["status"] == "BLOCKED"
    assert "exit 7" in summary["failures"][0]
    assert (run_root / "summary.json").is_file()
