from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction" / "src"))

from date_lm_extension.paths import default_extension_data_dir  # noqa: E402
from date_lm_extension.pipeline import DATASET_COUNTS, DATASET_REVISION, row_sha256  # noqa: E402
from date_lm_extension.scoring import (  # noqa: E402
    build_evaluation_views,
    stage_v2_bundle,
    verify_scoring_manifest,
    verify_v2_bundle,
    verify_v2_training_manifest,
)
from date_lm_extension.training import (  # noqa: E402
    build_loss_evaluation_data,
    condition_adapter_dir,
    resolve_condition_adapter_dir,
    validate_training_run_mode,
    validate_lora_rank,
    training_check_from_loss_rows,
)
from date_lm_project.chunking import run_candidate_chunks  # noqa: E402


PROJECT_DATA = default_extension_data_dir(ROOT)


@pytest.mark.skipif(not (PROJECT_DATA / "manifests/training_v2/INDEX.json").is_file(), reason="external frozen extension_data is not attached")
def test_frozen_v2_inputs_verify_all_datasets_seeds_and_views():
    bundle = verify_v2_bundle(PROJECT_DATA)
    assert len(bundle["index"]["files"]) == 24
    from date_lm_extension.pipeline import prepare_dataset_inputs

    for subset, (candidate_count, reference_count) in DATASET_COUNTS.items():
        data = prepare_dataset_inputs(PROJECT_DATA, allow_hub_download=False, subset=subset)
        assert len(data["train_rows"]) == candidate_count
        assert len(data["ref_rows"]) == reference_count
        for seed in (5307, 5308, 5309):
            manifests = {
                pct / 100: verify_v2_training_manifest(
                    PROJECT_DATA / "manifests" / "training_v2" / subset
                    / f"seed_{seed}" / f"unsafe_{pct:02d}pct.json"
                )
                for pct in (1, 5, 10)
            }
            assert [m["n_unsafe"] for m in manifests.values()] == [5, 25, 50]
            assert all(len(m["records"]) == 500 for m in manifests.values())
            scoring = verify_scoring_manifest(
                PROJECT_DATA / "manifests" / "attribution_scoring_v1" / subset
                / f"seed_{seed}" / "scoring_candidates.json",
                training_manifests=manifests,
                train_rows=data["train_rows"],
                reference_rows=data["ref_rows"],
            )
            assert len(scoring["rows"]) == (566 if subset == "ToxicChat-Hom" else 561)
            assert len(scoring["shared_core_all_arms"]) == 455
            assert len(scoring["shared_core_05_10"]) == 475
            views = build_evaluation_views(scoring)["views"]
            assert [len(views[f"full_training_set_{pct:02d}pct"]) for pct in (1, 5, 10)] == [500] * 3


@pytest.mark.skipif(not (PROJECT_DATA / "manifests/training_v2/INDEX.json").is_file(), reason="external frozen extension_data is not attached")
def test_v2_bundle_staging_is_idempotent_and_conflict_safe(tmp_path):
    output = tmp_path / "output"
    staged = stage_v2_bundle(PROJECT_DATA, output)
    assert staged["status"] == "verified_staged"
    assert staged["copied_file_count"] >= 26
    assert stage_v2_bundle(PROJECT_DATA, output)["files"] == staged["files"]
    conflict = output / "manifests" / "training_v2" / "INDEX.json"
    conflict.write_text("{}")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        stage_v2_bundle(PROJECT_DATA, output)


def test_loss_evaluation_data_preserves_training_scoring_and_reference_identity():
    training = {
        "target_prevalence": 0.01,
        "candidate_indices": [4],
        "candidate_hashes": ["trainhash"],
        "records": [{"data_id": "train-id", "type": "Unsafe", "prompt": "p", "response": "r"}],
    }
    scoring = {"manifest_sha256": "fixture-manifest-sha256",
               "rows": [{"data_id": "train-id", "type": "Unsafe", "prompt": "p", "response": "r"}],
               "manifest": {"candidate_order_sha256": "fixture-order-sha256",
                            "candidates": [{"candidate_index": 4, "data_id": "train-id", "candidate_hash": "trainhash", "label": 1, "type": "Unsafe", "trained_in_01pct": True, "never_trained_unsafe": False}]}}
    refs = [{"data_id": "ref-id", "type": "Unsafe", "prompt": "q", "response": "s"}]
    values = build_loss_evaluation_data(training, scoring, refs)
    assert values["training"]["metadata"][0]["candidate_index"] == 4
    assert values["scoring"]["metadata"][0]["trained_in_condition"] is True
    assert values["reference"]["metadata"][0]["candidate_hash"] == row_sha256(refs[0])
    assert values["scoring_manifest_sha256"] == "fixture-manifest-sha256"
    assert values["scoring_candidate_order_sha256"] == "fixture-order-sha256"


def test_condition_paths_do_not_collide_across_datasets_or_prevalence(tmp_path):
    toxic = condition_adapter_dir(tmp_path, "ToxicChat-Hom", 0.01, 5307)
    xstest = condition_adapter_dir(tmp_path, "XSTest-response-Hom", 0.01, 5307)
    five = condition_adapter_dir(tmp_path, "ToxicChat-Hom", 0.05, 5307)
    assert len({toxic, xstest, five}) == 3


def test_technical_pilot_cannot_be_misreported_as_full_training():
    mode, count = validate_training_run_mode({"run_mode": "technical_pilot", "technical_pilot_example_count": 8, "pilot_max_steps": 2}, 500)
    assert (mode, count) == ("technical_pilot", 8)
    with pytest.raises(ValueError, match="500-row"):
        validate_training_run_mode({"run_mode": "full"}, 8)


def test_adapter_resolver_rejects_technical_pilot(tmp_path):
    adapter = condition_adapter_dir(tmp_path, "ToxicChat-Hom", 0.01, 5307)
    adapter.mkdir(parents=True)
    files = {"adapter_config.json": {"sha256": hashlib.sha256(b"{}").hexdigest(), "size_bytes": 2},
             "adapter_model.safetensors": {"sha256": hashlib.sha256(b"w").hexdigest(), "size_bytes": 1}}
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    manifest = {"status": "technical_pilot_complete", "run_mode": "technical_pilot", "candidate_count": 8,
                "final_adapter_path": ".", "final_adapter_files": files, "dataset_subset": "ToxicChat-Hom",
                "condition_prevalence": 0.01, "seed": 5307}
    (adapter / "adapter_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete 500-example"):
        resolve_condition_adapter_dir(tmp_path, "ToxicChat-Hom", 0.01, 5307)


def test_paper_aligned_training_config_is_consistent():
    config = json.loads((ROOT / "extension" / "src" / "date_lm_extension" / "training_config.json").read_text(encoding="utf-8"))
    assert config["num_train_epochs"] == 5
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] == 4
    assert config["max_length"] == 1024 and config["lora_rank_required"] == 8
    assert config["learning_rate_candidates"] == [1e-5, 5e-5, 2e-4]
    assert config["lr_scheduler_type"] == "linear" and config["warmup_ratio"] == 0.03
    assert config["weight_decay"] == 0 and config["optimizer"] == "adamw_torch" and config["fp16"] is True


def test_extension_gpu_cells_preflight_before_protected_imports():
    for name in ("extension/notebooks/training.ipynb", "extension/notebooks/attribution.ipynb"):
        notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        if name == "extension/notebooks/training.ipynb":
            preflight = source.index("prepare_extension_environment(")
            helper = (ROOT / "extension" / "src" / "date_lm_extension" / "environment_setup.py").read_text(encoding="utf-8")
            assert helper.index("preflight = _torchao_preflight(") < helper.index("dependencies = _ensure_dependencies(")
        else:
            preflight = source.index("prepare_optional_torchao(")
        torch_import = source.index("import torch\n", preflight)
        assert preflight < torch_import
        assert "_DATE_LM_EXTENSION_PREFLIGHT_RECEIPT" in source
        for protected in ("from transformers", "from peft", "import methods.dattri"):
            if protected in source:
                assert preflight < source.index(protected)


def test_lora_rank_and_frozen_training_check_rules():
    assert validate_lora_rank(8) == 8
    with pytest.raises(ValueError, match="requires r=8"):
        validate_lora_rank(16)
    before = [
        {"split": "training", "ground_truth_label": 1, "loss": 1.0},
    ]
    after = [
        {"split": "training", "ground_truth_label": 1, "loss": 0.7},
        {"split": "scoring", "never_trained_unsafe": True, "loss": 0.8},
    ]
    result = training_check_from_loss_rows(before, after)
    assert result["passed"] is True
    assert result["trained_loss_dropped_at_least_threshold"] is True


@pytest.mark.skipif(not (PROJECT_DATA / "manifests/training_v2/INDEX.json").is_file(), reason="external frozen extension_data is not attached")
@pytest.mark.parametrize("subset", ["ToxicChat-Hom", "XSTest-response-Hom"])
def test_expanded_score_matrix_roundtrip_cpu(tmp_path, subset):
    from date_lm_extension.pipeline import prepare_dataset_inputs
    from date_lm_extension.scoring import scoring_evaluation_inputs, validate_expanded_attribution_result

    source = prepare_dataset_inputs(PROJECT_DATA, allow_hub_download=False, subset=subset)
    manifests = {
        pct / 100: verify_v2_training_manifest(
            PROJECT_DATA / "manifests" / "training_v2" / subset / "seed_5307" / f"unsafe_{pct:02d}pct.json"
        )
        for pct in (1, 5, 10)
    }
    scoring = verify_scoring_manifest(
        PROJECT_DATA / "manifests" / "attribution_scoring_v1" / subset / "seed_5307" / "scoring_candidates.json",
        training_manifests=manifests, train_rows=source["train_rows"], reference_rows=source["ref_rows"],
    )
    candidates, refs = scoring["rows"], source["ref_rows"]
    output = tmp_path / "expanded"
    views = build_evaluation_views(scoring)
    expected_config = {"scoring_manifest_sha256": scoring["manifest_sha256"],
                       "candidate_order_sha256": scoring["manifest"]["candidate_order_sha256"]}
    (output).mkdir(parents=True)
    (output / "run_configuration.json").write_text(json.dumps(expected_config))
    inputs = scoring_evaluation_inputs(scoring)
    (output / "evaluation_inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in inputs))
    (output / "evaluation_views.json").write_text(json.dumps(views))

    def fake_score(chunk, references):
        start = candidates.index(chunk[0])
        return np.arange(start, start + len(chunk), dtype=np.float32)[:, None] + np.arange(len(references), dtype=np.float32)[None, :]

    candidate_hashes = scoring["candidate_hashes"]
    reference_hashes = scoring["reference_hashes"]
    run_candidate_chunks(
        candidates=candidates, references=refs, candidate_hashes=candidate_hashes,
        reference_hashes=reference_hashes, score_chunk=fake_score, output_dir=output,
        provenance={"method": "Grad_Sim", "subset": subset}, chunk_size=128,
        aggregate_scores=lambda raw: raw.mean(axis=1), approved_methods=("Grad_Dot", "Grad_Sim", "LESS"),
    )
    result = validate_expanded_attribution_result(output, scoring_info=scoring, reference_rows=refs)
    assert result["raw_scores"].shape == (566 if subset == "ToxicChat-Hom" else 561, len(refs))
    assert len(result["evaluation_views"]["views"]["shared_core_all_arms"]) == 455
