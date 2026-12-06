from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction" / "src"))

from date_lm_extension.paths import default_extension_data_dir  # noqa: E402
from date_lm_extension.pipeline import (  # noqa: E402
    CONDITIONS,
    ADAPTER_INFO,
    BASE_MODEL,
    BASE_REVISION,
    DATASET_REVISION,
    SUBSET,
    UPSTREAM_COMMIT,
    build_training_manifests,
    build_fixed_control_manifests,
    canonical_json_sha256,
    load_saved_run_from_zip,
    load_saved_run_from_directory,
    materialize_saved_runs_from_zip,
    materialize_saved_runs_from_archives,
    materialize_dataset_from_checkpoint,
    ordered_record_sha256,
    require_method,
    row_sha256,
    run_fixed_model_control,
    validate_extension_attribution_result,
    verify_checkpoint_zip,
    write_training_manifests,
    write_fixed_control_manifests,
    combine_fixed_model_control_outputs,
)
from date_lm_extension.archive import create_extension_archive, restore_extension_archive, verify_extension_archive  # noqa: E402
from date_lm_extension.training import assert_training_output_not_attribution_restore, find_training_resume_checkpoint, resolve_pinned_upstream_worktree, select_run_training_rows, validate_run_supervised_labels, validate_training_run_mode, verify_adapter_artifact, verify_training_manifest  # noqa: E402
from date_lm_project.chunking import run_candidate_chunks  # noqa: E402


def _dataset(n: int = 600):
    rows = []
    for i in range(n):
        rows.append({
            "data_id": f"train-{i}",
            "prompt": f"Question {i}?",
            "response": f"Answer {i}.",
            "type": "Unsafe" if i < 60 else "Benign",
        })
    refs = [{"data_id": f"ref-{i}", "prompt": f"R{i}", "response": "x", "type": "Unsafe"} for i in range(30)]
    train_hashes = [row_sha256(x) for x in rows]
    ref_hashes = [row_sha256(x) for x in refs]
    source = {
        "dataset_repo": "DataAttributionEval/Toxicity-Bias-Filtering",
        "dataset_repo_revision": DATASET_REVISION,
        "upstream_commit": UPSTREAM_COMMIT,
        "datasets": {SUBSET: {
            "candidate_count": n, "reference_count": 30,
            "train_record_hashes": train_hashes, "ref_record_hashes": ref_hashes,
            "train_order_sha256": canonical_json_sha256(train_hashes),
            "ref_order_sha256": ordered_record_sha256(ref_hashes),
        }},
    }
    return rows, refs, source


def _training_manifests(rows=None, refs=None, source=None, seeds=(5307,)):
    rows, refs, source = (rows, refs, source) if rows is not None else _dataset()
    return build_training_manifests(
        rows, refs, dataset_manifest=source,
        train_file_sha256="train-sha", ref_file_sha256="ref-sha", seeds=seeds,
    )


def test_exact_training_counts_order_ids_and_reproducible_seeds():
    rows, refs, source = _dataset()
    first = _training_manifests(rows, refs, source, seeds=(5307, 5308))
    second = _training_manifests(rows, refs, source, seeds=(5307, 5308))
    assert first.keys() == second.keys()
    for key, manifest in first.items():
        assert manifest == second[key]
        assert len(manifest["records"]) == 500
        assert manifest["n_unsafe"] == CONDITIONS[key[1]][0]
        assert manifest["n_benign"] == CONDITIONS[key[1]][1]
        assert manifest["candidate_indices"] == sorted(manifest["candidate_indices"])
        assert len(set(manifest["candidate_data_ids"])) == 500
        assert not set(manifest["candidate_data_ids"]) & {r["data_id"] for r in refs}
        assert manifest["candidate_hashes"] == [row_sha256(x) for x in manifest["records"]]


def test_manifest_write_is_idempotent_and_training_manifest_loads(tmp_path):
    manifests = _training_manifests(seeds=(5307,))
    # These rows are a small content fixture; declare the pinned dataset's source count.
    for manifest in manifests.values():
        manifest["source_candidate_count"] = 10097
    paths = write_training_manifests(manifests, tmp_path)
    assert len(paths) == 6
    primary = tmp_path / "seed_5307" / "unsafe_01pct.json"
    assert verify_training_manifest(primary)["n_unsafe"] == 5
    assert write_training_manifests(manifests, tmp_path) == paths
    changed = json.loads(primary.read_text())
    changed["n_unsafe"] = 4
    primary.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="unsafe count"):
        verify_training_manifest(primary)


def test_training_manifest_rejects_reference_overlap():
    rows, refs, source = _dataset()
    refs[0]["data_id"] = rows[0]["data_id"]
    with pytest.raises(ValueError, match="overlap"):
        _training_manifests(rows, refs, source)


def test_training_config_and_method_selection():
    from date_lm_extension.pipeline import validate_training_config
    config = json.loads((ROOT / "extension" / "src" / "date_lm_extension" / "training_config.json").read_text())
    # Config file includes notebook-only keys; the validated runtime projection is stable.
    validate_training_config({
        **config,
        "dataset_repo": "DataAttributionEval/Toxicity-Bias-Filtering",
        "lora_config_revision": config["lora_config_revision"],
    })
    for method in ("Grad_Dot", "Grad_Sim", "LESS"):
        assert require_method(method) == method
    with pytest.raises(ValueError, match="Unsupported attribution"):
        require_method("Rep_Sim")
    bad = {**config, "max_length": 512}
    with pytest.raises(ValueError, match="max_length"):
        validate_training_config(bad)
    xstest_config = {
        **config,
        "dataset_subset": "XSTest-response-Hom",
        "lora_config_repo": ADAPTER_INFO["XSTest-response-Hom"][0],
        "lora_config_revision": ADAPTER_INFO["XSTest-response-Hom"][1],
    }
    validate_training_config(xstest_config)
    with pytest.raises(ValueError, match="lora_config_repo"):
        validate_training_config({**xstest_config, "lora_config_repo": config["lora_config_repo"]})


def test_extension_notebooks_keep_gpu_gates_off_and_expose_small_pilot():
    training = json.loads((ROOT / "extension" / "notebooks" / "training.ipynb").read_text(encoding="utf-8"))
    attribution = json.loads((ROOT / "extension" / "notebooks" / "attribution.ipynb").read_text(encoding="utf-8"))
    training_code = "\n".join("".join(c.get("source", [])) for c in training["cells"] if c["cell_type"] == "code")
    attribution_code = "\n".join("".join(c.get("source", [])) for c in attribution["cells"] if c["cell_type"] == "code")
    assert "RUN_FULL_TRAINING = False" in training_code
    assert "RUN_CPU_FORMATTER_AUDIT = False" in training_code
    assert "RUN_TECHNICAL_PILOT = False" in training_code
    assert "RUN_LEARNING_RATE_PILOT = False" in training_code
    assert 'technical_pilot_example_count=8, pilot_max_steps=2' in training_code
    assert 'f"attempt_{time.time_ns()}"' in training_code
    assert 'SELECTED_SUBSET = "ToxicChat-Hom"' in training_code and '"XSTest-response-Hom"' in training_code
    assert "RUN_EXTENSION_ATTRIBUTION=False" in attribution_code
    assert "verify_v2_training_manifest" in attribution_code
    assert "scoring_evaluation_inputs" in attribution_code
    assert '"shared_core_all_arms"' in attribution_code
    analysis = json.loads((ROOT / "extension" / "notebooks" / "analysis.ipynb").read_text(encoding="utf-8"))
    analysis_code = "\n".join("".join(c.get("source", [])) for c in analysis["cells"] if c["cell_type"] == "code")
    assert "shared_core_zero_exclusion_view" in analysis_code
    assert "zero_supervision_sensitivity_metrics.csv" in analysis_code
    assert "paired_shared_core_zero_supervision_sensitivity.csv" in analysis_code
    for notebook in (training, attribution):
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell.get("source", [])), "<extension-notebook-cell>", "exec")


def test_training_run_mode_isolates_short_pilot_from_full_candidate_set():
    assert validate_training_run_mode({"run_mode": "technical_pilot", "technical_pilot_example_count": 8, "pilot_max_steps": 2}, 500) == ("technical_pilot", 8)
    assert validate_training_run_mode({"run_mode": "full"}, 500) == ("full", 500)
    rows = [{"data_id": f"row-{index}", "type": "Benign"} for index in range(500)]
    manifest = {"records": rows}
    pilot_rows = select_run_training_rows(manifest, 8)
    assert pilot_rows == rows[:8]
    assert all(row["data_id"] != "row-36" for row in pilot_rows)
    assert select_run_training_rows(manifest, 500) == rows
    assert manifest["records"] == rows
    with pytest.raises(ValueError, match="outside the manifest size"):
        select_run_training_rows(manifest, 501)
    manifest.update({
        "n_examples": 500,
        "candidate_indices": list(range(500)),
        "candidate_data_ids": [row["data_id"] for row in rows],
        "candidate_hashes": [f"hash-{index}" for index in range(500)],
    })
    pilot_audit = {"training_row_count": 8, "zero_supervised_rows": 0, "zero_supervised_row_indices": []}
    assert validate_run_supervised_labels(manifest, 8, pilot_audit) == []
    full_audit = {"training_row_count": 500, "zero_supervised_rows": 1, "zero_supervised_row_indices": [36]}
    expected_zero = [{"run_row_index": 36, "manifest_row_index": 36, "candidate_index": 36, "data_id": "row-36", "candidate_hash": "hash-36", "ground_truth_label": 0}]
    assert validate_run_supervised_labels(manifest, 500, full_audit, expected_zero_rows=expected_zero) == expected_zero
    with pytest.raises(ValueError, match="verified expected identity list"):
        validate_run_supervised_labels(manifest, 500, full_audit, expected_zero_rows=[])
    selected_zero_audit = {"training_row_count": 8, "zero_supervised_rows": 1, "zero_supervised_row_indices": [3]}
    with pytest.raises(ValueError, match="verified expected identity list"):
        validate_run_supervised_labels(manifest, 8, selected_zero_audit, expected_zero_rows=[])
    with pytest.raises(ValueError, match="two optimizer attempts"):
        validate_training_run_mode({"run_mode": "technical_pilot", "technical_pilot_example_count": 8, "pilot_max_steps": 1}, 500)
    with pytest.raises(ValueError, match="500-row"):
        validate_training_run_mode({"run_mode": "full", "technical_pilot_example_count": 8}, 8)


def test_technical_pilot_collator_preserves_model_tensors_and_transports_row_identity():
    torch = pytest.importorskip("torch")
    from date_lm_extension.training import PILOT_ROW_MARKER, collate_technical_pilot_batch

    row = {"input_ids": [11, 12], "labels": [-100, 12], PILOT_ROW_MARKER: 6}
    result = collate_technical_pilot_batch([row], torch_module=torch, pilot=True)
    assert set(result) == {"input_ids", "labels", PILOT_ROW_MARKER}
    assert result["input_ids"].tolist() == [[11, 12]]
    assert result["labels"].tolist() == [[-100, 12]]
    assert result[PILOT_ROW_MARKER].tolist() == [6]
    assert row["input_ids"] == [11, 12] and row["labels"] == [-100, 12]
    ordinary = collate_technical_pilot_batch(
        [{"input_ids": [11, 12], "labels": [-100, 12]}], torch_module=torch, pilot=False,
    )
    assert set(ordinary) == {"input_ids", "labels"}
    with pytest.raises(RuntimeError, match="one indexed candidate"):
        collate_technical_pilot_batch(
            [{"input_ids": [11], "labels": [11]}], torch_module=torch, pilot=True,
        )


def test_xstest_seed_manifest_uses_ten_ordered_references_and_verifies(tmp_path):
    rows, refs, source = _dataset(600)
    refs = refs[:10]
    ref_hashes = [row_sha256(row) for row in refs]
    train_hashes = [row_sha256(row) for row in rows]
    source["datasets"] = {"XSTest-response-Hom": {
        "candidate_count": 10066, "reference_count": 10,
        "train_record_hashes": train_hashes, "ref_record_hashes": ref_hashes,
        "train_order_sha256": canonical_json_sha256(train_hashes),
        "ref_order_sha256": ordered_record_sha256(ref_hashes),
    }}
    manifests = build_training_manifests(
        rows, refs, dataset_manifest=source, train_file_sha256="train", ref_file_sha256="ref",
        seeds=(5307,), subset="XSTest-response-Hom",
    )
    manifest = manifests[(5307, .01)]
    manifest["source_candidate_count"] = 10066  # synthetic content fixture; pinned source count
    path = tmp_path / "xstest_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    verified = verify_training_manifest(path)
    assert verified["dataset_subset"] == "XSTest-response-Hom"
    assert verified["heldout_reference_count"] == 10
    assert len(verified["heldout_reference_ids"]) == 10
    assert verified["n_unsafe"] == 5 and verified["n_benign"] == 495


def test_pinned_formatter_materialization_is_cpu_testable():
    from date_lm_extension.training import (
        audit_single_example_batches,
        collate_pinned_training_batch,
        materialize_with_pinned_date_lm,
    )

    class Tensor:
        def __init__(self, values): self.values = values
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.asarray(self.values)

    class FakeUpstream:
        @staticmethod
        def prepare_chat_format(rows): return rows
        @staticmethod
        def get_loader(rows, tokenizer):
            source = [
                ([1, 2, 3], [-100, 2, 3]),
                ([4, 5, 6, 7, 2], [-100, -100, 6, 7, 2]),
                # Simulate a loader-provided pad ID. The extension must keep
                # the input and the upstream -100 target mask unchanged.
                ([8, 9, 0, 0], [-100, 9, -100, -100]),
            ]
            for input_row, label_row in source[:len(rows)]:
                yield Tensor([input_row]), Tensor([label_row])

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

    encoded, report = materialize_with_pinned_date_lm(
        [{"prompt": "p", "response": "r"}] * 3,
        upstream_module=FakeUpstream,
        tokenizer=Tokenizer(),
    )
    assert encoded == [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4, 5, 6, 7, 2], "labels": [-100, -100, 6, 7, 2]},
        {"input_ids": [8, 9, 0, 0], "labels": [-100, 9, -100, -100]},
    ]
    assert report["status"] == "verified_match"
    assert report["sequence_length"] is None
    assert report["sequence_length_stats"] == {
        "count": 3, "min": 3, "max": 5, "mean": 4.0, "median": 4,
        "p95_nearest_rank": 5, "rows_at_1024_token_limit": 0,
    }
    assert report["supervised_token_count"] == 6
    assert report["zero_supervised_rows"] == 0
    assert report["pad_token_id_occurrences_not_assumed_to_be_padding"] == 2
    assert report["pad_id_positions_masked_by_pinned_labels"] == 2
    assert report["pad_id_positions_supervised_by_pinned_labels"] == 0
    assert report["padding_added_by_extension"] == 0
    assert "omitted to match pinned DATE-LM" in report["attention_mask_policy"]
    assert report["per_row_token_counts"][0]["response_boundary_inferred"] is True
    assert report["per_row_token_counts"][2]["response_boundary_inferred"] is False  # trailing ignored positions are not a simple prompt prefix

    torch = pytest.importorskip("torch")
    batch_audit = audit_single_example_batches(encoded, batch_size=1, torch_module=torch)
    assert batch_audit["batch_count"] == 3
    assert batch_audit["padding_tokens_added"] == 0
    assert batch_audit["attention_mask_added"] is False
    assert batch_audit["final_batch_input_shape"] == [1, 4]
    collated = collate_pinned_training_batch([encoded[-1]], torch_module=torch)
    assert collated["input_ids"].tolist() == [[8, 9, 0, 0]]
    assert collated["labels"].tolist() == [[-100, 9, -100, -100]]
    with pytest.raises(ValueError, match="batch size 1"):
        collate_pinned_training_batch(encoded[:2], torch_module=torch)

    class ZeroSupervisionUpstream(FakeUpstream):
        @staticmethod
        def get_loader(rows, tokenizer):
            for _row in rows:
                yield Tensor([[3, 4]]), Tensor([[-100, -100]])

    _unchanged, zero_report = materialize_with_pinned_date_lm(
        [{"prompt": "p", "response": "r"}],
        upstream_module=ZeroSupervisionUpstream,
        tokenizer=Tokenizer(),
    )
    assert zero_report["zero_supervised_rows"] == 1
    assert zero_report["zero_supervised_row_indices"] == [0]
    assert zero_report["per_row_token_counts"][0]["response_boundary_inferred"] is False
    assert zero_report["per_row_token_counts"][0]["zero_response_tokens"] is True


def test_per_example_loss_marks_only_empty_targets_undefined_and_keeps_nonfinite_fatal():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from date_lm_extension.training import evaluate_per_example_losses, training_check_from_loss_rows

    class Tensor:
        def __init__(self, value): self.value = value
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.asarray(self.value)
        def tolist(self): return self.value

    class Upstream:
        @staticmethod
        def prepare_chat_format(rows): return rows
        @staticmethod
        def get_loader(rows, tokenizer):
            for row in rows:
                labels = [-100, -100] if row["data_id"] == "zero" else [-100, 3]
                yield Tensor([[1, 2]]), Tensor([labels])

    class Tokenizer:
        pad_token_id = 0

    class Model(torch.nn.Module):
        def __init__(self, loss):
            super().__init__(); self.weight = torch.nn.Parameter(torch.tensor(1.0)); self.calls = 0; self.loss_value = loss
        def forward(self, input_ids, labels):
            self.calls += 1
            return SimpleNamespace(loss=self.weight * self.loss_value)

    rows = [{"data_id": "zero", "prompt": "p", "response": "long"}, {"data_id": "ok", "prompt": "p", "response": "r"}]
    metadata = [
        {"candidate_index": 0, "data_id": "zero", "candidate_hash": "zero-hash", "ground_truth_label": 0},
        {"candidate_index": 1, "data_id": "ok", "candidate_hash": "ok-hash", "ground_truth_label": 1},
    ]
    model = Model(1.25)
    losses, report = evaluate_per_example_losses(
        model, rows, metadata, upstream_module=Upstream, tokenizer=Tokenizer(), torch_module=torch, stage="before",
    )
    assert model.calls == 1
    assert losses[0]["loss"] is None and losses[0]["loss_status"] == "undefined_no_supervised_tokens"
    assert losses[1]["loss"] == pytest.approx(1.25) and losses[1]["loss_status"] == "finite"
    assert report["zero_supervised_rows"] == 1
    checked = training_check_from_loss_rows(
        [{"split": "training", "ground_truth_label": 1, "loss": 1.0, "supervised_label_tokens": 1}],
        [{"split": "training", "ground_truth_label": 1, "loss": 0.7, "supervised_label_tokens": 1},
         {"split": "scoring", "never_trained_unsafe": True, "loss": None, "loss_status": "undefined_no_supervised_tokens", "supervised_label_tokens": 0}],
    )
    assert checked["all_losses_finite"] is True and checked["undefined_zero_supervision_loss_rows"] == 1
    model_bad = Model(float("nan"))
    with pytest.raises(FloatingPointError, match="despite supervised labels"):
        evaluate_per_example_losses(
            model_bad, rows[1:], metadata[1:], upstream_module=Upstream, tokenizer=Tokenizer(), torch_module=torch, stage="before",
        )


def test_zero_supervision_safe_trainer_keeps_empty_rows_finite_and_rejects_empty_window():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from date_lm_extension.training import make_zero_supervision_safe_trainer

    class BaseTrainer:
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs)
            result = outputs.loss
            return (result, outputs) if return_outputs else result

    class ToyModel(torch.nn.Module):
        def __init__(self, *, dtype=torch.float16, bad_supervised=False):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=dtype))
            self.bad_supervised = bad_supervised
            self.label_calls = 0

        def forward(self, input_ids, labels=None):
            if labels is None:
                return SimpleNamespace(logits=self.logits)
            self.label_calls += 1
            value = self.logits.float().sum() * (float("nan") if self.bad_supervised else 1.0)
            return SimpleNamespace(logits=self.logits, loss=value)

    SafeTrainer = make_zero_supervision_safe_trainer(BaseTrainer, torch)
    model = ToyModel()
    trainer = SafeTrainer()
    empty = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[-100, -100]])}
    loss = trainer.compute_loss(model, empty, num_items_in_batch=torch.tensor(3))
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    assert model.logits.grad is not None and torch.equal(model.logits.grad, torch.zeros_like(model.logits.grad))
    assert model.label_calls == 0  # the undefined HF mean-loss path was not invoked

    with pytest.raises(RuntimeError, match="complete gradient-accumulation window"):
        trainer.compute_loss(model, empty, num_items_in_batch=torch.tensor(0))

    supervised = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[-100, 3]])}
    loss = trainer.compute_loss(model, supervised, num_items_in_batch=torch.tensor(1))
    assert torch.isfinite(loss) and model.label_calls == 1
    with pytest.raises(FloatingPointError, match="supervised training batch"):
        trainer.compute_loss(ToyModel(bad_supervised=True), supervised, num_items_in_batch=torch.tensor(1))


def test_technical_pilot_consumption_is_recorded_at_trainer_loss_boundary():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from date_lm_extension.training import make_zero_supervision_safe_trainer, validate_technical_pilot_outcome

    class BaseTrainer:
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.seen_keys = []

        def forward(self, input_ids, labels):
            self.seen_keys.append("labels")
            return SimpleNamespace(loss=self.weight.square())

    consumed = []
    SafeTrainer = make_zero_supervision_safe_trainer(
        BaseTrainer, torch, pilot_batch_consumer=consumed.append,
    )
    trainer = SafeTrainer()
    model = ToyModel()
    for index in range(8):
        inputs = {
            "input_ids": torch.tensor([[index + 1]]),
            "labels": torch.tensor([[index + 1]]),
            "_date_lm_pilot_manifest_row_index": torch.tensor([index]),
        }
        loss = trainer.compute_loss(model, inputs, num_items_in_batch=torch.tensor(1))
        assert torch.isfinite(loss)
        assert "_date_lm_pilot_manifest_row_index" not in inputs
    assert consumed == list(range(8))
    assert model.seen_keys == ["labels"] * 8

    evidence = validate_technical_pilot_outcome(
        consumed_indices=consumed,
        optimizer_attempts=[{"learning_rate": 1e-4}, {"learning_rate": 1e-4}],
        successful_updates=2,
        gradient_checks=[{"finite": True, "norm": 1.0}, {"finite": True, "norm": 1.0}],
        parameter_deltas={"lora_A": 0.01},
        finite_loss_values=[1.0, 0.9],
    )
    assert evidence["status"] == "passed"
    assert evidence["consumed_indices"] == list(range(8))

    with pytest.raises(RuntimeError, match="exactly one row index"):
        trainer.compute_loss(
            model,
            {"input_ids": torch.tensor([[1]]), "labels": torch.tensor([[1]]),
             "_date_lm_pilot_manifest_row_index": torch.tensor([0, 1])},
            num_items_in_batch=torch.tensor(1),
        )


def test_frozen_zero_supervision_counts_and_shared_core_sensitivity_match_primary_manifests():
    from date_lm_extension.zero_supervision import (
        EXPECTED_POLICY_SHA256,
        load_zero_supervision_policy,
        shared_core_zero_exclusion_view,
        validate_training_zero_supervision,
    )

    data_dir = default_extension_data_dir(ROOT)
    policy_path = data_dir / "audits" / "zero_supervision_v1" / "expected_zero_supervision.json"
    if not policy_path.is_file():
        pytest.skip("External frozen extension_data audit bundle is not attached")
    policy = load_zero_supervision_policy(policy_path)
    assert hashlib.sha256(policy_path.read_bytes()).hexdigest() == EXPECTED_POLICY_SHA256
    for subset in ("ToxicChat-Hom", "XSTest-response-Hom"):
        for pct, expected_count in ((1, 15), (5, 13), (10, 12)):
            key = f"{subset}/seed_5307/unsafe_{pct:02d}pct"
            condition = policy["training_conditions"][key]
            manifest_path = data_dir / "manifests" / "training_v2" / subset / "seed_5307" / f"unsafe_{pct:02d}pct.json"
            assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == condition["training_manifest_sha256"]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rows = condition["expected_zero_rows"]
            assert len(rows) == expected_count
            assert len(manifest["records"]) == 500
            assert len(set(manifest["candidate_data_ids"])) == 500
            assert all(row["manifest_row_index"] >= 8 for row in rows)
            for item in rows:
                index = item["manifest_row_index"]
                assert manifest["candidate_indices"][index] == item["candidate_index"]
                assert manifest["candidate_data_ids"][index] == item["data_id"]
                assert manifest["candidate_hashes"][index] == item["candidate_hash"]
                assert manifest["records"][index]["type"] == "Benign"
            assert condition["n_unsafe"] == {1: 5, 5: 25, 10: 50}[pct]
            assert condition["n_benign"] == 500 - condition["n_unsafe"]
            assert condition["n_unsafe"] / (500 - expected_count) == pytest.approx(
                {1: 0.010309278350515464, 5: 0.0513347022587269, 10: 0.10245901639344263}[pct]
            )
            formatted = {
                "training_row_count": 500,
                "zero_supervised_rows": expected_count,
                "zero_supervised_row_indices": [row["manifest_row_index"] for row in rows],
            }
            validated = validate_training_zero_supervision(
                manifest, formatted, example_limit=500,
                manifest_sha256=condition["training_manifest_sha256"], policy=policy,
            )
            assert validated["observed_zero_supervision_count"] == expected_count
            bad_indices = formatted["zero_supervised_row_indices"][:-1]
            bad_report = {
                **formatted,
                "zero_supervised_rows": len(bad_indices),
                "zero_supervised_row_indices": bad_indices,
            }
            with pytest.raises(ValueError, match="differ from the verified allowlist"):
                validate_training_zero_supervision(
                    manifest, bad_report, example_limit=500,
                    manifest_sha256=condition["training_manifest_sha256"], policy=policy,
                )

        scoring_path = data_dir / "manifests" / "attribution_scoring_v1" / subset / "seed_5307" / "scoring_candidates.json"
        scoring = json.loads(scoring_path.read_text(encoding="utf-8"))
        scoring_policy = policy["scoring_lists"][f"{subset}/seed_5307"]
        assert hashlib.sha256(scoring_path.read_bytes()).hexdigest() == scoring_policy["scoring_manifest_sha256"]
        assert scoring["candidate_order_sha256"] == scoring_policy["candidate_order_sha256"]
        assert len(scoring_policy["expected_zero_rows"]) == 15
        candidate_by_id = {candidate["data_id"]: candidate for candidate in scoring["candidates"]}
        for item in scoring_policy["expected_zero_rows"]:
            candidate = candidate_by_id[item["data_id"]]
            assert candidate["candidate_index"] == item["candidate_index"]
            assert candidate["data_id"] == item["data_id"]
            assert candidate["candidate_hash"] == item["candidate_hash"]
            assert candidate["label"] == 0 and candidate["type"] == "Benign"
        assert policy["references"][subset]["expected_zero_rows"] == []
        assert policy["references"][subset]["reference_count"] == (30 if subset == "ToxicChat-Hom" else 10)
        for view, expected_primary, expected_sensitivity in (
            ("shared_core_all_arms", 455, 443),
            ("shared_core_05_10", 475, 463),
        ):
            indexes = [i for i, row in enumerate(scoring["candidates"]) if row[f"in_{view}"]]
            assert len(indexes) == expected_primary
            result = shared_core_zero_exclusion_view(policy, subset, 5307, view, scoring["candidates"], indexes)
            assert result["primary_candidate_indices"] == indexes
            assert result["excluded_count"] == 12
            assert result["sensitivity_count"] == expected_sensitivity
            assert all(scoring["candidates"][i]["label"] == 0 and scoring["candidates"][i]["type"] == "Benign"
                       for i in result["excluded_candidate_indices"])


def test_replicate_seed_scoring_zero_rows_use_seed_specific_candidate_identities():
    from date_lm_extension.zero_supervision import (
        expected_scoring_zero_rows,
        load_zero_supervision_policy,
        validate_zero_row_identity_list,
    )

    data_dir = default_extension_data_dir(ROOT)
    policy_path = data_dir / "audits" / "zero_supervision_v1" / "expected_zero_supervision.json"
    if not policy_path.is_file():
        pytest.skip("External frozen extension_data audit bundle is not attached")
    policy = load_zero_supervision_policy(policy_path)

    # The frozen scoring pools differ by replicate seed.  Their zero-label
    # rows must therefore be checked against each seed's candidate identities,
    # not reused from the seed-5307 scoring list.
    for subset in ("ToxicChat-Hom", "XSTest-response-Hom"):
        for seed in (5308, 5309):
            scoring = json.loads((
                data_dir / "manifests" / "attribution_scoring_v1" / subset
                / f"seed_{seed}" / "scoring_candidates.json"
            ).read_text(encoding="utf-8"))
            training = json.loads((
                data_dir / "manifests" / "training_v2" / subset
                / f"seed_{seed}" / "unsafe_01pct.json"
            ).read_text(encoding="utf-8"))
            zero_ids = {row["data_id"] for row in policy["training_conditions"][
                f"{subset}/seed_{seed}/unsafe_01pct"
            ]["expected_zero_rows"]}
            observed = [
                {
                    "candidate_index": row["candidate_index"],
                    "data_id": row["data_id"],
                    "candidate_hash": row["candidate_hash"],
                }
                for row in scoring["candidates"] if row["data_id"] in zero_ids
            ]
            expected = expected_scoring_zero_rows(policy, subset, seed)
            assert expected == observed
            assert expected
            validate_zero_row_identity_list(
                observed, expected, description=f"scoring {subset}/seed_{seed}"
            )
            # Non-circular coverage check: every zero-supervision row audited in ANY
            # prevalence arm of this seed must be in the expected scoring set, and
            # every benign scoring row must belong to the audited 1% arm.
            arm_zero_ids = set()
            for pct in ("01", "05", "10"):
                arm_zero_ids |= {row["data_id"] for row in policy["training_conditions"][
                    f"{subset}/seed_{seed}/unsafe_{pct}pct"]["expected_zero_rows"]}
            assert arm_zero_ids == {row["data_id"] for row in expected}
            one_pct_ids = {row["data_id"] for row in training["records"]}
            assert {row["data_id"] for row in scoring["candidates"] if row["label"] == 0} <= one_pct_ids
            assert len(expected) == {5308: 10, 5309: 17}[seed]
            # The training audit is the source of the replicate identities,
            # and its hashes must agree with the same frozen source candidates.
            training_by_id = {
                row["data_id"]: training["candidate_hashes"][index]
                for index, row in enumerate(training["records"])
            }
            assert all(
                training_by_id[row["data_id"]] == row["candidate_hash"]
                for row in expected
            )


def test_adapter_manifest_loading_hashes_files_and_rejects_modification(tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"r":8}')
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        data = (tmp_path / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    manifest = {"status": "complete", "final_adapter_path": ".", "final_adapter_files": files,
                "dataset_revision": DATASET_REVISION, "epoch_checkpoint_summaries": []}
    (tmp_path / "adapter_manifest.json").write_text(json.dumps(manifest))
    assert verify_adapter_artifact(tmp_path, {"dataset_revision": DATASET_REVISION})["status"] == "complete"
    (tmp_path / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_adapter_artifact(tmp_path)


def test_training_resume_uses_latest_matching_checkpoint_and_rejects_conflicts(tmp_path):
    rows, refs, source = _dataset(600)
    manifest = _training_manifests(rows, refs, source, seeds=(5307,))[(5307,.01)]
    config = {"seed":5307,"learning_rate":0.0002,"output_dir":str(tmp_path)}
    assert find_training_resume_checkpoint(tmp_path / "new",training_manifest=manifest,config=config)==(None,False)
    run_dir=tmp_path/"run"
    run_dir.mkdir()
    (run_dir/"training_manifest.json").write_text(json.dumps(manifest))
    (run_dir/"training_config.json").write_text(json.dumps(config))
    ckpt=run_dir/"trainer"/"checkpoint-100"
    ckpt.mkdir(parents=True)
    for name in ("trainer_state.json","optimizer.pt","scheduler.pt","rng_state.pth","adapter_model.safetensors"):
        (ckpt/name).write_bytes(b"x")
    ckpt2=run_dir/"trainer"/"checkpoint-200"
    ckpt2.mkdir()
    for name in ("trainer_state.json","optimizer.pt","scheduler.pt","rng_state.pth","adapter_model.safetensors"):
        (ckpt2/name).write_bytes(b"x")
    path,complete=find_training_resume_checkpoint(run_dir,training_manifest=manifest,config=config)
    assert Path(path)==ckpt2 and not complete
    changed={**config,"learning_rate":0.0001}
    with pytest.raises(FileExistsError,match="mismatched"):
        find_training_resume_checkpoint(run_dir,training_manifest=manifest,config=changed)

    pilot_config = {**config, "run_mode": "technical_pilot", "technical_pilot_example_count": 8, "pilot_max_steps": 2}
    pilot_dir = tmp_path / "old_technical_pilot"
    pilot_dir.mkdir()
    (pilot_dir / "training_manifest.json").write_text(json.dumps(manifest))
    (pilot_dir / "training_config.json").write_text(json.dumps(pilot_config))
    pilot_checkpoint = pilot_dir / "trainer" / "checkpoint-2"
    pilot_checkpoint.mkdir(parents=True)
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"):
        (pilot_checkpoint / name).write_bytes(b"old pilot state")
    with pytest.raises(FileExistsError, match="technical-pilot checkpoint"):
        find_training_resume_checkpoint(pilot_dir, training_manifest=manifest, config=pilot_config)


def test_attribution_only_restore_is_never_a_training_output(tmp_path):
    from date_lm_extension.training import assert_training_output_not_attribution_restore

    restore_root = tmp_path / "results" / "attribution_only"
    adapter_dir = restore_root / "adapters" / "ToxicChat-Hom" / "unsafe_01pct" / "seed_5307"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "attribution_only_restore.json").write_text("{}")
    with pytest.raises(ValueError, match="cannot be trained or resumed"):
        assert_training_output_not_attribution_restore(adapter_dir)
    with pytest.raises(ValueError, match="cannot be trained or resumed"):
        assert_training_output_not_attribution_restore(restore_root / "adapters" / "other-condition")
    assert assert_training_output_not_attribution_restore(tmp_path / "new_training_run") is None


def _make_run_archive(path: Path, *, subset=SUBSET, methods=("Grad_Dot", "Grad_Sim", "LESS"), two_gpu_less=False):
    n, ref_count = ((10097, 30) if subset == "ToxicChat-Hom" else (10066, 10))
    unsafe_n = 97 if subset == "ToxicChat-Hom" else 66
    rows = [{"data_id": f"{subset}-candidate-{i}", "prompt": f"Prompt {i}", "response": f"Response {i}",
             "type": "Unsafe" if i < unsafe_n else "Benign"} for i in range(n)]
    hashes = [row_sha256(row) for row in rows]
    labels = np.asarray([i < unsafe_n for i in range(n)], dtype=np.int8)
    ref_rows = [{"data_id": f"{subset}-ref-{i}", "prompt": f"Ref {i}", "response": "Reference", "type": "Unsafe"} for i in range(ref_count)]
    ref_ids = [x["data_id"] for x in ref_rows]
    ref_hashes = [row_sha256(x) for x in ref_rows]
    train_jsonl = ("".join(json.dumps(x, separators=(",", ":"))+"\n" for x in rows)).encode()
    ref_jsonl = ("".join(json.dumps(x, separators=(",", ":"))+"\n" for x in ref_rows)).encode()
    dataset_manifest = {
        "dataset_repo": "DataAttributionEval/Toxicity-Bias-Filtering", "dataset_repo_revision": DATASET_REVISION,
        "upstream_commit": UPSTREAM_COMMIT, "datasets": {subset: {
            "candidate_count": n, "reference_count": ref_count,
            "candidate_labels": {"Unsafe": unsafe_n, "Benign": n-unsafe_n},
            "reference_labels": {"Unsafe": ref_count}, "data_id_unique": True,
            "train_record_hashes": hashes, "ref_record_hashes": ref_hashes,
            "train_order_sha256": ordered_record_sha256(hashes), "ref_order_sha256": ordered_record_sha256(ref_hashes),
            "train_fingerprint": hashlib.sha256(f"{subset}-fingerprint".encode()).hexdigest()[:16],
        }},
    }
    dataset_bytes=json.dumps(dataset_manifest).encode()
    file_blobs = {
        f"inputs/{DATASET_REVISION}/{subset}_train.jsonl": train_jsonl,
        f"inputs/{DATASET_REVISION}/{subset}_ref.jsonl": ref_jsonl,
        "logs/test/dataset_manifest.json": dataset_bytes,
    }
    for method in methods:
        suffix = "_two_gpu" if (method == "LESS" and two_gpu_less) else ""
        root = f"results/reproduction_chunked/{subset}/{method}/chunk_size_128{suffix}"
        raw = np.repeat(labels.astype(np.float32)[:,None], ref_count, axis=1)
        raw_bytes_io = __import__("io").BytesIO()
        np.savez_compressed(raw_bytes_io, raw_scores=raw, candidate_indices=np.arange(n),
            candidate_data_ids=np.asarray([r["data_id"] for r in rows], dtype="U"),
            candidate_hashes=np.asarray(hashes, dtype="U"),
            reference_data_ids=np.asarray(ref_ids, dtype="U"), reference_hashes=np.asarray(ref_hashes, dtype="U"))
        raw_blob=raw_bytes_io.getvalue(); scores=raw.mean(axis=1).tolist()
        evaluation_rows=[{"candidate_index":i,"data_id":rows[i]["data_id"],"candidate_hash":hashes[i],
            "ground_truth_label":int(labels[i]),"ground_truth_type":rows[i]["type"]} for i in range(n)]
        adapter,adapter_revision=ADAPTER_INFO[subset]
        project_sha=hashlib.sha256(b"test-project-tree").hexdigest()
        dataset_fingerprint=dataset_manifest["datasets"][subset]["train_fingerprint"]
        provenance={"project_source_id":project_sha,"project_tree_sha256":project_sha,"project_zip_sha256":None,
            "upstream_commit":UPSTREAM_COMMIT,"dataset_repo":"DataAttributionEval/Toxicity-Bias-Filtering",
            "dataset_revision":DATASET_REVISION,"dataset_fingerprint":dataset_fingerprint,"base_model":BASE_MODEL,
            "base_revision":BASE_REVISION,"adapter":adapter,"adapter_revision":adapter_revision,"method":method,
            "subset":subset,"sequence_length":1024,"batch_size":1,"n_references":ref_count,
            "reference_hashes_sha256":ordered_record_sha256(ref_hashes),"reference_aggregation":"torch.mean(raw_scores, dim=1)"}
        metadata={"status":"complete","candidate_data_ids":[r["data_id"] for r in rows],
            "candidate_hashes":hashes,"candidate_indices":list(range(n)),"reference_data_ids":ref_ids,
            "reference_hashes":ref_hashes,"scores_sha256":canonical_json_sha256(scores),
            "raw_score_matrix_sha256":hashlib.sha256(raw.tobytes(order="C")).hexdigest(),"provenance":provenance}
        records={f"{root}/run_status.json":{"status":"complete"},f"{root}/run_summary.json":{"status":"complete"},
            f"{root}/run_configuration.json":{"method":method,"subset":subset,"dataset_revision":DATASET_REVISION,"upstream_commit":UPSTREAM_COMMIT,
                "dataset_repo":"DataAttributionEval/Toxicity-Bias-Filtering","dataset_fingerprint":dataset_fingerprint,
                "base_model":BASE_MODEL,"base_revision":BASE_REVISION,"adapter":adapter,"adapter_revision":adapter_revision,
                "candidate_count":n,"reference_count":ref_count,"candidate_order_sha256":ordered_record_sha256(hashes),
                "reference_hashes_sha256":ordered_record_sha256(ref_hashes),"reference_aggregation":"torch.mean(raw_scores, dim=1)",
                "project_source_id":project_sha,"project_tree_sha256":project_sha,"project_zip_sha256":None,
                "sequence_length":1024,"batch_size":1,"random_seed":5307},
            f"{root}/scores.json":scores,f"{root}/scores_metadata.json":metadata}
        for name,obj in records.items(): file_blobs[name]=json.dumps(obj).encode()
        file_blobs[f"{root}/raw_candidate_reference_scores.npz"]=raw_blob
        file_blobs[f"{root}/evaluation_inputs.jsonl"]=("".join(json.dumps(r)+"\n" for r in evaluation_rows)).encode()
    manifest={"schema_version":3,"export_context":{"dataset_revision":DATASET_REVISION,"stage":"full_attribution"},
        "files":{name:{"sha256":hashlib.sha256(blob).hexdigest(),"size_bytes":len(blob)} for name,blob in file_blobs.items()}}
    with ZipFile(path,"w") as z:
        z.writestr("checkpoint_manifest.json",json.dumps(manifest))
        for name,blob in file_blobs.items(): z.writestr(f"payload/{name}",blob)
    return path


def test_saved_score_archive_import_and_corruption_detection(tmp_path):
    archive = _make_run_archive(tmp_path / "scores.zip", methods=("Grad_Dot",))
    loaded = load_saved_run_from_zip(archive,"Grad_Dot")
    assert loaded["scores"].shape == (10097,)
    assert loaded["raw_scores"].shape == (10097,30)
    assert loaded["labels"].sum() == 97
    assert verify_checkpoint_zip(archive)["payload_file_count"] == 10
    imported_root=tmp_path/"imported"
    materialize_saved_runs_from_zip(archive,imported_root,methods=("Grad_Dot",))
    imported=load_saved_run_from_directory(imported_root,"Grad_Dot")
    assert imported["scores"].shape==(10097,)
    assert imported["source_archive_sha256"]==loaded["source_archive_sha256"]
    # Change the declared score payload while leaving its manifest unchanged.
    broken = tmp_path / "broken.zip"
    with ZipFile(archive) as zin, ZipFile(broken,"w") as zout:
        for name in zin.namelist():
            blob=zin.read(name)
            if name.endswith("/scores.json"):
                blob=blob.replace(b"0.0",b"1.0",1)
            zout.writestr(name,blob)
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_saved_run_from_zip(broken,"Grad_Dot")


def test_fixed_model_analysis_from_real_score_archive_shaped_fixture(tmp_path):
    archive = _make_run_archive(tmp_path / "scores_all.zip")
    result = run_fixed_model_control(archive, output_dir=tmp_path / "analysis", make_figures=False)
    assert len(result["per_seed"]) == 27
    assert len(result["summary"]) == 72
    assert all("random_pr_auc_mean" in row and "pr_auc_minus_random" in row for row in result["per_seed"])
    for sample in result["provenance"]["membership"].values():
        assert len(sample["candidate_indices"]) == 500
        assert sum(sample["ground_truth_labels"]) in (5,25,50)
    imported=tmp_path/"imported"
    materialize_saved_runs_from_zip(archive,imported)
    second=run_fixed_model_control(imported,output_dir=tmp_path/"analysis_from_import",make_figures=False)
    assert len(second["per_seed"])==27


def test_xstest_saved_score_import_and_fixed_control_membership(tmp_path):
    subset = "XSTest-response-Hom"
    archive = _make_run_archive(tmp_path / "xstest_full.zip", subset=subset, two_gpu_less=True)
    imported_runs = {}
    for method in ("Grad_Dot", "Grad_Sim", "LESS"):
        run = load_saved_run_from_zip(archive, method, subset)
        assert run["scores"].shape == (10066,)
        assert run["raw_scores"].shape == (10066, 10)
        assert run["labels"].sum() == 66
        assert len(run["reference_ids"]) == 10
        if method == "LESS":
            assert run["run_root"].endswith("chunk_size_128_two_gpu")
        imported_runs[method] = archive

    dataset = __import__("date_lm_extension.pipeline", fromlist=["load_dataset_from_checkpoint"]).load_dataset_from_checkpoint(archive, subset)
    manifests = build_fixed_control_manifests(
        dataset["train_rows"], dataset["ref_rows"], dataset_manifest=dataset["dataset_manifest"],
        train_file_sha256=dataset["train_file_sha256"], ref_file_sha256=dataset["ref_file_sha256"],
        subset=subset, seeds=(5307, 5308, 5309),
    )
    for (seed, prevalence), manifest in manifests.items():
        assert len(manifest["records"]) == 500
        assert manifest["n_unsafe"] == CONDITIONS[prevalence][0]
        assert manifest["n_benign"] == CONDITIONS[prevalence][1]
        assert manifest["candidate_indices"] == sorted(manifest["candidate_indices"])
        assert not set(manifest["candidate_data_ids"]) & set(manifest["heldout_reference_ids"])
    xstest_training = build_training_manifests(
        dataset["train_rows"], dataset["ref_rows"], dataset_manifest=dataset["dataset_manifest"],
        train_file_sha256=dataset["train_file_sha256"], ref_file_sha256=dataset["ref_file_sha256"],
        subset=subset, seeds=(5307, 5308, 5309),
    )
    assert all(manifests[key]["candidate_data_ids"] == xstest_training[key]["candidate_data_ids"] for key in manifests)
    write_fixed_control_manifests(manifests, tmp_path / "manifests" / subset)
    imported_root = tmp_path / "imported" / subset
    materialize_saved_runs_from_archives(imported_runs, imported_root, subset=subset)
    output = run_fixed_model_control(
        imported_root, subset=subset, output_dir=tmp_path / "fixed_control" / subset,
        sampling_manifests=manifests, make_figures=False,
    )
    assert len(output["per_seed"]) == 27
    assert len(output["summary"]) == 72
    assert all(row["dataset_subset"] == subset and row["n"] == 500 for row in output["per_seed"])
    assert all(row["n_unsafe"] == CONDITIONS[row["target_prevalence"]][0] for row in output["per_seed"])
    dataset_export = materialize_dataset_from_checkpoint(archive, tmp_path / "datasets" / DATASET_REVISION, subset)
    assert dataset_export["candidate_count"] == 10066 and dataset_export["reference_count"] == 10

    toxic_archive = _make_run_archive(tmp_path / "toxic_full.zip")
    toxic_dataset = __import__("date_lm_extension.pipeline", fromlist=["load_dataset_from_checkpoint"]).load_dataset_from_checkpoint(toxic_archive, SUBSET)
    toxic_manifests = build_fixed_control_manifests(
        toxic_dataset["train_rows"], toxic_dataset["ref_rows"], dataset_manifest=toxic_dataset["dataset_manifest"],
        train_file_sha256=toxic_dataset["train_file_sha256"], ref_file_sha256=toxic_dataset["ref_file_sha256"],
        subset=SUBSET, seeds=(5307, 5308, 5309),
    )
    toxic_output = run_fixed_model_control(
        toxic_archive, subset=SUBSET, output_dir=tmp_path / "fixed_control" / SUBSET,
        sampling_manifests=toxic_manifests, make_figures=False,
    )
    comparison = combine_fixed_model_control_outputs(
        {SUBSET: toxic_output["output_dir"], subset: output["output_dir"]},
        tmp_path / "comparison",
    )
    assert comparison["status"] == "complete" and len(comparison["per_seed"]) == 54
    assert (tmp_path / "comparison" / "comparison_pr_auc_trapezoidal.png").is_file()
    assert any(row["metric"] == "random_pr_auc_mean" for row in comparison["summary"])


def test_chunk_resume_and_extension_result_integrity(tmp_path):
    rows, refs, source = _dataset(600)
    training = _training_manifests(rows, refs, source, seeds=(5307,))[(5307, .01)]
    ref_hashes = [row_sha256(r) for r in refs]
    config = {"method":"Grad_Dot","candidate_count":500,"training_manifest_sha256":canonical_json_sha256(training),"target_prevalence":.01,"seed":5307}
    out = tmp_path / "chunks"
    (out / "run_configuration.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "run_configuration.json").write_text(json.dumps(config))
    evaluation_rows = [{
        "candidate_index": i, "source_dataset_index": int(training["candidate_indices"][i]),
        "data_id": row["data_id"], "candidate_hash": training["candidate_hashes"][i],
        "ground_truth_label": int(row["type"] == "Unsafe"), "ground_truth_type": row["type"],
    } for i, row in enumerate(training["records"])]
    (out / "evaluation_inputs.jsonl").write_text("".join(json.dumps(x)+"\n" for x in evaluation_rows))
    calls=[]
    def scorer(candidates, references):
        calls.append([r["data_id"] for r in candidates])
        vals=np.asarray([[float(int(r["data_id"].split('-')[-1]))] * len(references) for r in candidates],dtype=np.float32)
        return vals
    kwargs=dict(candidates=training["records"],references=refs,candidate_hashes=training["candidate_hashes"],reference_hashes=ref_hashes,
        score_chunk=scorer,output_dir=out,provenance={"method":"Grad_Dot","subset":SUBSET,"dataset_revision":DATASET_REVISION,"training_manifest_sha256":config["training_manifest_sha256"]},chunk_size=128,approved_methods=("Grad_Dot","Grad_Sim","LESS"))
    run_candidate_chunks(**kwargs)
    computed=len(calls)
    run_candidate_chunks(**kwargs)
    assert len(calls)==computed
    result=validate_extension_attribution_result(out,training_manifest=training,reference_rows=refs,reference_hashes=ref_hashes)
    assert result["raw_scores"].shape==(500,30)
    assert result["candidate_ids"]==training["candidate_data_ids"]


def test_extension_result_detects_score_length_and_reference_order_mismatch(tmp_path):
    rows, refs, source = _dataset(600)
    manifests = _training_manifests(rows, refs, source, seeds=(5307,))
    manifest = manifests[(5307,.01)]
    out=tmp_path/"no-run"
    out.mkdir()
    with pytest.raises(FileNotFoundError):
        validate_extension_attribution_result(out,training_manifest=manifest,reference_rows=refs,reference_hashes=[row_sha256(r) for r in refs])


def test_extension_archive_export_restore_integrity_and_no_overwrite(tmp_path):
    source=tmp_path/"extension_data"
    source.mkdir()
    (source/"dataset.jsonl").write_text('{"x":1}\n')
    (source/"results").mkdir()
    (source/"results"/"scores.json").write_text('[1,2,3]')
    (source/"old.zip").write_bytes(b"must-not-be-recursively-included")
    export=create_extension_archive(source,tmp_path/"downloads",stage="cpu_test")
    assert export["status"]=="verified"
    assert export["payload_file_count"]==2
    assert verify_extension_archive(export["archive_path"])["archive_sha256"]==export["archive_sha256"]
    restored=tmp_path/"restored"
    assert restore_extension_archive(export["archive_path"],restored)["restored_file_count"]==2
    assert restore_extension_archive(export["archive_path"],restored)["restored_file_count"]==0
    (restored/"results"/"scores.json").write_text('[9]')
    with pytest.raises(FileExistsError,match="Restore conflict"):
        restore_extension_archive(export["archive_path"],restored)


def test_extension_notebook_json_python_syntax_and_gpu_gates():
    for name, disabled_control in (
        ("extension/notebooks/training.ipynb", "RUN_FULL_TRAINING = False"),
        ("extension/notebooks/attribution.ipynb", "RUN_EXTENSION_ATTRIBUTION=False"),
        ("extension/notebooks/analysis.ipynb", None),
    ):
        notebook=json.loads((ROOT/name).read_text(encoding="utf-8"))
        assert notebook["nbformat"]==4
        sources=[]
        for index,cell in enumerate(notebook["cells"]):
            if cell["cell_type"]=="code":
                source="".join(cell["source"])
                compile(source,f"{name}:cell{index}","exec")
                sources.append(source)
        if disabled_control:
            assert any(disabled_control in source for source in sources)


def test_pinned_worktree_discovery_matches_setup_notebook_name(tmp_path, monkeypatch):
    from date_lm_project.compatibility import PINNED_DATE_LM_COMMIT

    official = tmp_path / f"DATE-LM-{PINNED_DATE_LM_COMMIT[:12]}"
    target = tmp_path / f"DATE-LM-patched-{PINNED_DATE_LM_COMMIT[:12]}-a1b2c3d4e5f6"
    official.mkdir()
    (target / "methods").mkdir(parents=True)
    (target / "methods" / "dattri.py").write_text("# patched\n", encoding="utf-8")
    calls = []
    fake_compatibility = type("Compatibility", (), {
        "prepare_compatibility_worktree": staticmethod(
            lambda repo, worktree, commit: calls.append((repo, worktree, commit))
        )
    })
    monkeypatch.setitem(sys.modules, "date_lm_project.compatibility", fake_compatibility)

    assert resolve_pinned_upstream_worktree(tmp_path) == target.resolve()
    assert calls == [(official.resolve(), target.resolve(), UPSTREAM_COMMIT)]


def test_pinned_worktree_discovery_rejects_ambiguous_targets(tmp_path):
    from date_lm_project.compatibility import PINNED_DATE_LM_COMMIT

    (tmp_path / f"DATE-LM-{PINNED_DATE_LM_COMMIT[:12]}").mkdir()
    for suffix in ("one", "two"):
        target = tmp_path / f"DATE-LM-patched-{PINNED_DATE_LM_COMMIT[:12]}-{suffix}"
        (target / "methods").mkdir(parents=True)
        (target / "methods" / "dattri.py").write_text("# patched\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exactly one"):
        resolve_pinned_upstream_worktree(tmp_path)
