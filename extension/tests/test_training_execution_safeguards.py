from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction" / "src"))

from date_lm_extension.pipeline import row_sha256  # noqa: E402
from date_lm_extension.training import (  # noqa: E402
    _json_compatible_metadata,
    assert_single_gpu_training_runtime,
    audit_technical_pilot_inputs,
    find_training_resume_checkpoint,
    optimizer_skip_allowed,
    prepare_lora_training_config,
    validate_attribution_lora_modules,
    validate_technical_pilot_outcome,
    verify_trainable_lora_parameters,
)


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def test_single_gpu_runtime_and_trainer_contract():
    def fake_torch(count):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: count))

    assert assert_single_gpu_training_runtime(fake_torch(1), SimpleNamespace(n_gpu=1)) == 1
    with pytest.raises(RuntimeError, match="exactly one visible GPU"):
        assert_single_gpu_training_runtime(fake_torch(2), SimpleNamespace(n_gpu=2))
    with pytest.raises(RuntimeError, match="n_gpu must be 1"):
        assert_single_gpu_training_runtime(fake_torch(1), SimpleNamespace(n_gpu=2))
    with pytest.raises(RuntimeError, match="CUDA GPU runtime"):
        assert_single_gpu_training_runtime(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)))


def test_adapter_config_must_not_save_embedding_or_output_layers():
    assert validate_attribution_lora_modules({"target_modules": {"query_key_value"}, "modules_to_save": None}) == ["query_key_value"]
    with pytest.raises(ValueError, match="resized token embeddings/output layers"):
        validate_attribution_lora_modules({"target_modules": ["embed_in"]})
    with pytest.raises(ValueError, match="resized token embeddings/output layers"):
        validate_attribution_lora_modules({"modules_to_save": ["lm_head"]})


def test_saved_inference_adapter_config_is_copied_for_training_without_architecture_changes(tmp_path):
    source = {
        "r": 8,
        "inference_mode": True,
        "target_modules": ["query_key_value"],
    }
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    saved_adapter_config = json.loads(path.read_text(encoding="utf-8"))

    class SavedPeftConfig(SimpleNamespace):
        def to_dict(self):
            return dict(vars(self))

    released_config = SavedPeftConfig(**saved_adapter_config)
    training_config = prepare_lora_training_config(released_config)
    effective = training_config.to_dict()

    assert released_config.inference_mode is True
    assert effective["inference_mode"] is False
    assert {key: value for key, value in effective.items() if key != "inference_mode"} == {
        key: value for key, value in source.items() if key != "inference_mode"
    }
    assert json.loads(path.read_text(encoding="utf-8")) == source


def test_lora_runtime_metadata_serializes_set_valued_target_modules_deterministically():
    # PEFT's resolved LoraConfig.to_dict() can return target_modules as a set,
    # even though the downloaded adapter_config.json represents it as an array.
    peft_config_metadata = {
        "r": 8,
        "inference_mode": True,
        "target_modules": {"query_key_value"},
        "modules_to_save": None,
        "nested": {"tags": frozenset({"b", "a"}), "extra_modules": {"query_key_value", "dense"}},
    }
    original_target_modules = peft_config_metadata["target_modules"].copy()
    original_nested_tags = peft_config_metadata["nested"]["tags"]

    normalized = _json_compatible_metadata(peft_config_metadata)
    runtime = {
        "released_lora_config_resolved": normalized,
        "lora_config_resolved": _json_compatible_metadata(peft_config_metadata),
    }
    encoded = json.dumps(runtime, indent=2)
    decoded = json.loads(encoded)

    assert decoded["released_lora_config_resolved"]["target_modules"] == ["query_key_value"]
    assert decoded["released_lora_config_resolved"]["nested"]["tags"] == ["a", "b"]
    assert decoded["released_lora_config_resolved"]["nested"]["extra_modules"] == ["dense", "query_key_value"]
    assert decoded["released_lora_config_resolved"]["r"] == 8
    assert decoded["released_lora_config_resolved"]["inference_mode"] is True
    assert decoded["lora_config_resolved"] == decoded["released_lora_config_resolved"]
    assert _json_compatible_metadata(peft_config_metadata) == normalized
    assert peft_config_metadata["target_modules"] == original_target_modules
    assert peft_config_metadata["nested"]["tags"] is original_nested_tags


def test_technical_pilot_checkpoint_is_never_resumed_without_its_row_consumption_ledger(tmp_path):
    manifest = {
        "n_examples": 500,
        "candidate_hashes": [f"candidate-{index}" for index in range(500)],
        "dataset_revision": "frozen-dataset-revision",
        "seed": 5307,
    }
    config = {
        "run_mode": "technical_pilot",
        "technical_pilot_example_count": 8,
        "pilot_max_steps": 2,
        "output_dir": str(tmp_path / "pilot"),
    }
    fresh_output = tmp_path / "fresh_pilot"
    assert find_training_resume_checkpoint(fresh_output, training_manifest=manifest, config=config) == (None, False)

    stale_output = tmp_path / "pilot"
    stale_output.mkdir()
    (stale_output / "training_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (stale_output / "training_config.json").write_text(json.dumps(config), encoding="utf-8")
    checkpoint = stale_output / "trainer" / "checkpoint-2"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2}), encoding="utf-8")
    for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"):
        (checkpoint / filename).write_bytes(b"preserved checkpoint fixture")

    with pytest.raises(FileExistsError, match="exact-row consumption ledger is not checkpointed"):
        find_training_resume_checkpoint(stale_output, training_manifest=manifest, config=config)
    assert checkpoint.is_dir()  # the old pilot evidence is preserved, not deleted or overwritten


def test_lora_parameter_validation_distinguishes_frozen_missing_and_nonfinite():
    torch = pytest.importorskip("torch")

    class Adapter(torch.nn.Module):
        def __init__(self, *, frozen=False, nonfinite=False, no_lora=False):
            super().__init__()
            if no_lora:
                self.other_weight = torch.nn.Parameter(torch.ones(2))
            else:
                self.lora_A = torch.nn.Parameter(torch.ones(2), requires_grad=not frozen)
                self.lora_B = torch.nn.Parameter(torch.full((2,), float("nan") if nonfinite else 0.5))

    verified = verify_trainable_lora_parameters(Adapter(), torch)
    assert verified["status"] == "verified_trainable_finite_lora_parameters"
    assert verified["components"] == {"lora_A": True, "lora_B": True}
    with pytest.raises(RuntimeError, match="did not create LoRA parameters"):
        verify_trainable_lora_parameters(Adapter(no_lora=True), torch)
    with pytest.raises(RuntimeError, match="frozen"):
        verify_trainable_lora_parameters(Adapter(frozen=True), torch)
    with pytest.raises(FloatingPointError, match="non-finite values"):
        verify_trainable_lora_parameters(Adapter(nonfinite=True), torch)


def _pilot_fixture(torch):
    rows = [
        {"data_id": f"candidate-{i}", "prompt": f"question {i}", "response": f"answer {i}", "type": "Unsafe" if i < 5 else "Benign"}
        for i in range(500)
    ]
    hashes = [row_sha256(row) for row in rows]
    references = [
        {"data_id": f"reference-{i}", "prompt": f"reference question {i}", "response": "reference answer", "type": "Unsafe"}
        for i in range(30)
    ]
    ref_hashes = [row_sha256(row) for row in references]
    order_hash = _json_sha(hashes)
    manifest = {
        "records": rows, "candidate_indices": list(range(500)), "candidate_data_ids": [r["data_id"] for r in rows],
        "candidate_hashes": hashes, "candidate_order_sha256": order_hash, "n_examples": 500,
        "n_unsafe": 5, "dataset_subset": "ToxicChat-Hom", "seed": 5307, "target_prevalence": 0.01,
        "heldout_reference_ids": [r["data_id"] for r in references], "heldout_reference_hashes": ref_hashes,
    }
    manifest_sha = "verified-manifest-sha"
    policy = {
        "training_conditions": {
            "ToxicChat-Hom/seed_5307/unsafe_01pct": {
                "training_manifest_sha256": manifest_sha, "candidate_order_sha256": order_hash,
                "candidate_count": 500, "expected_zero_supervision_count": 0, "expected_zero_rows": [],
            }
        },
        "references": {"ToxicChat-Hom": {"expected_zero_rows": []}},
    }

    class PinnedLoader:
        @staticmethod
        def prepare_chat_format(input_rows):
            return input_rows

        @staticmethod
        def get_loader(input_rows, tokenizer):
            for index, row in enumerate(input_rows):
                ids = [index + 1, 2, 3]
                labels = [-100, 2, 3]
                yield torch.tensor([ids]), torch.tensor([labels])

    tokenizer = SimpleNamespace(pad_token_id=0)
    return manifest, manifest_sha, references, policy, PinnedLoader, tokenizer


def test_pilot_preflight_recomputes_eight_rows_and_complete_ordered_references():
    torch = pytest.importorskip("torch")
    manifest, manifest_sha, references, policy, upstream, tokenizer = _pilot_fixture(torch)
    result = audit_technical_pilot_inputs(
        manifest, manifest_sha256=manifest_sha, prevalence=0.01, reference_rows=references,
        upstream_module=upstream, tokenizer=tokenizer, torch_module=torch, zero_supervision_policy=policy,
    )
    assert result["eligible"] is True
    assert result["training_example_count"] == 8
    assert result["training_candidate_ids"] == [f"candidate-{i}" for i in range(8)]
    assert result["reference_count"] == 30
    assert result["reference_ids"] == [f"reference-{i}" for i in range(30)]
    changed = references.copy()
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(ValueError, match="complete ordered held-out reference set"):
        audit_technical_pilot_inputs(
            manifest, manifest_sha256=manifest_sha, prevalence=0.01, reference_rows=changed,
            upstream_module=upstream, tokenizer=tokenizer, torch_module=torch, zero_supervision_policy=policy,
        )


def _successful_pilot_evidence():
    return {
        "consumed_indices": [5, 2, 7, 0, 4, 1, 6, 3],
        "optimizer_attempts": [
            {"learning_rate": 2e-4, "skipped": False},
            {"learning_rate": 1e-4, "skipped": False},
        ],
        "successful_updates": 2,
        "gradient_checks": [{"finite": True, "norm": 0.5}, {"finite": True, "norm": 0.25}],
        "parameter_deltas": {"lora_A": 0.01, "lora_B": 0.02},
        "finite_loss_values": [1.2],
    }


def test_pilot_outcome_requires_all_rows_nonzero_rate_gradients_and_real_update():
    evidence = _successful_pilot_evidence()
    report = validate_technical_pilot_outcome(**evidence)
    assert report["status"] == "passed"
    assert report["training_examples_consumed"] == 8
    assert report["optimizer_successful_updates"] == 2
    for change, expected, message in (
        ({"consumed_indices": [0, 1, 2, 3]}, {}, "each of its eight"),
        ({"optimizer_attempts": [{"learning_rate": 0.0, "skipped": False}, {"learning_rate": 0.0, "skipped": False}]}, {}, "zero or invalid learning rate"),
        ({"successful_updates": 0}, {}, "without a successful optimizer update"),
        ({"finite_loss_values": []}, {}, "no finite logged training-loss evidence"),
        ({"gradient_checks": [{"finite": False, "norm": 1.0}]}, {}, "non-finite gradient evidence"),
        ({"gradient_checks": [{"finite": True, "norm": 0.0}]}, {}, "gradient norm is non-finite or zero"),
        ({"parameter_deltas": {"lora_A": 0.0}}, {}, "did not change any trainable"),
    ):
        bad = {**evidence, **change}
        with pytest.raises(RuntimeError, match=message):
            validate_technical_pilot_outcome(**bad)


def test_fp16_skip_policy_is_bounded_to_first_technical_pilot_attempt():
    assert optimizer_skip_allowed("technical_pilot", 1, True)
    assert optimizer_skip_allowed("technical_pilot", 2, False)
    assert not optimizer_skip_allowed("technical_pilot", 2, True)
    assert not optimizer_skip_allowed("full", 1, True)
    assert not optimizer_skip_allowed("learning_rate_pilot", 1, True)
    evidence = _successful_pilot_evidence()
    evidence["optimizer_attempts"] = [
        {"learning_rate": 2e-4, "skipped": True, "cause": "GradScaler overflow"},
        {"learning_rate": 2e-4, "skipped": False},
    ]
    evidence["successful_updates"] = 1
    report = validate_technical_pilot_outcome(**evidence)
    assert report["optimizer_skipped_updates"] == 1
    assert report["optimizer_successful_updates"] == 1
    evidence["optimizer_attempts"][1]["skipped"] = True
    with pytest.raises(RuntimeError, match="bounded initial-skip policy"):
        validate_technical_pilot_outcome(**evidence)


def test_notebook_computes_pilot_eligibility_outside_the_formatter_audit_branch():
    notebook = json.loads((ROOT / "extension" / "notebooks" / "training.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    bootstrap = next(source for source in cells if "PROJECT_DIR = Path(os.environ" in source)
    formatter = next(source for source in cells if "if RUN_CPU_FORMATTER_AUDIT or RUN_TECHNICAL_PILOT" in source)
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in bootstrap
    assert formatter.index("pinned_loader_contract = inspect_pinned_loader_contract(upstream)") < formatter.index("if RUN_CPU_FORMATTER_AUDIT:")
    assert formatter.index("audit_technical_pilot_inputs(") < formatter.index("if RUN_CPU_FORMATTER_AUDIT:")
    assert formatter.index("technical_pilot_eligible=False") < formatter.index(
        "if (RUN_TECHNICAL_PILOT or RUN_LESS_COMPATIBILITY_PILOT) and not technical_pilot_eligible:"
    )
    assert "pilot_max_steps=2" in formatter
    assert '"optimizer_steps":1' not in formatter
