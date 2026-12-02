import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import pytest
import torch
from safetensors.torch import save_file

from date_lm_extension.less_optimizer import (
    LessOptimizerArtifactError,
    build_less_optimizer_payload,
    capture_final_less_optimizer,
    validate_less_optimizer_artifacts,
)
from date_lm_extension.lr_selection import verify_frozen_learning_rate_evidence
from date_lm_extension.training import validate_training_preflight, verify_adapter_artifact
from date_lm_extension.training_backup import (
    create_training_backup,
    restore_training_backup,
    verify_training_backup,
)


class TinyLora(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor([0.5, -0.5]))
        self.lora_B = torch.nn.Parameter(torch.tensor([0.25, 0.75]))

    def forward(self):
        return (self.lora_A.sum() + self.lora_B.sum()) ** 2


def _step_state():
    model = TinyLora()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    optimizer.zero_grad()
    model().backward()
    optimizer.step()
    return model, optimizer


def test_less_export_maps_actual_optimizer_group_positions_to_parameter_names():
    model, optimizer = _step_state()
    state = optimizer.state_dict()
    # Deliberately reverse dict insertion order: the positional optimizer
    # groups, not mapping insertion order, define the parameter/name relation.
    state["state"] = dict(reversed(list(state["state"].items())))
    payload, mapping = build_less_optimizer_payload(
        model=model,
        optimizer=optimizer,
        optimizer_state_dict=state,
        torch_module=torch,
        global_step=1,
        successful_updates=1,
    )
    assert set(payload["state"]) == {"lora_A", "lora_B"}
    assert mapping["parameter_mapping"] == {"lora_A": 0, "lora_B": 1}
    assert all(
        set(value) == {"step", "exp_avg", "exp_avg_sq"}
        for value in payload["state"].values()
    )


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("missing_moment", "moments are incomplete"),
        ("nan_moment", "non-finite"),
        ("wrong_shape", "shape/type mismatch"),
        ("step_mismatch", "inconsistent steps"),
    ],
)
def test_less_export_rejects_invalid_or_nonfinal_optimizer_state(mutation, match):
    model, optimizer = _step_state()
    state = optimizer.state_dict()
    if mutation == "missing_moment":
        del state["state"][0]["exp_avg_sq"]
    elif mutation == "nan_moment":
        state["state"][0]["exp_avg"][0] = float("nan")
    elif mutation == "wrong_shape":
        state["state"][0]["exp_avg"] = torch.zeros(1)
    else:
        state["state"][0]["step"] = torch.tensor(2.0)
    with pytest.raises(LessOptimizerArtifactError, match=match):
        build_less_optimizer_payload(
            model=model,
            optimizer=optimizer,
            optimizer_state_dict=state,
            torch_module=torch,
            global_step=1,
            successful_updates=1,
        )


def _artifact_with_real_optimizer(tmp_path: Path, *, mode="full") -> Path:
    root = tmp_path / "adapter"
    root.mkdir(parents=True)
    (root / "adapter_config.json").write_text(
        json.dumps({"r": 8, "target_modules": ["query_key_value"]})
    )
    config = {
        "run_mode": mode,
        "output_dir": str(root),
        "training_manifest_path": "frozen.json",
        "dataset_subset": "ToxicChat-Hom",
        "seed": 5307,
        "learning_rate": 2e-4,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 500,
    }
    (root / "training_config.json").write_text(json.dumps(config))
    training_manifest_bytes = json.dumps({"synthetic_fixture": True}).encode()
    training_manifest_sha = hashlib.sha256(training_manifest_bytes).hexdigest()
    (root / "training_manifest.json").write_bytes(training_manifest_bytes)
    (root / "formatter_audit.json").write_text("{}")
    (root / "zero_supervision_audit.json").write_text("{}")
    (root / "training_check.json").write_text(json.dumps({"all_losses_finite": True}))
    (root / "truncation_audit.csv").write_text("split\n")
    (root / "losses_before.csv").write_text("split\n")
    (root / "losses_after.csv").write_text("split\n")
    config_identity = {
        k: v
        for k, v in config.items()
        if k not in {"output_dir", "training_manifest_path"}
    }
    config_sha = (
        __import__("hashlib")
        .sha256(
            json.dumps(
                config_identity,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        )
        .hexdigest()
    )
    model, optimizer = _step_state()
    checkpoint = root / "trainer" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    adapter_tensors = {
        name: value.detach().cpu().clone() for name, value in model.named_parameters()
    }
    save_file(adapter_tensors, str(root / "adapter_model.safetensors"))
    save_file(adapter_tensors, str(checkpoint / "adapter_model.safetensors"))
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1}))
    less_report = capture_final_less_optimizer(
        model=model,
        optimizer=optimizer,
        final_checkpoint=checkpoint,
        output_dir=root,
        global_step=1,
        successful_updates=1,
        run_identity={
            "run_mode": mode,
            "dataset_subset": "ToxicChat-Hom",
            "seed": 5307,
            "prevalence": 0.01,
            "training_manifest_sha256": training_manifest_sha,
            "candidate_order_sha256": "b" * 64,
            "dataset_revision": "ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d",
            "base_model": "EleutherAI/pythia-1b",
            "base_revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
            "upstream_commit": "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45",
            "training_config_sha256": config_sha,
        },
        torch_module=torch,
    )
    assert less_report["status"] == "optimizer_state_verified"
    (root / "training_runtime.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "run_mode": mode,
                "training_example_count": 8 if mode == "technical_pilot" else 500,
                "global_step": 1,
                "training_execution": {
                    "optimizer_successful_updates": 1,
                    "optimizer_attempts": [{"skipped": False}],
                    "technical_pilot_validation": {"status": "passed"},
                },
            }
        )
    )
    files = {}
    for path in root.iterdir():
        if path.is_file():
            data = path.read_bytes()
            files[path.name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
    checkpoint_files = {}
    for path in checkpoint.iterdir():
        data = path.read_bytes()
        checkpoint_files[path.name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
    manifest = {
        "status": "technical_pilot_complete"
        if mode == "technical_pilot"
        else "complete",
        "run_mode": mode,
        "final_adapter_path": ".",
        "candidate_count": 8 if mode == "technical_pilot" else 500,
        "final_adapter_files": files,
        "epoch_checkpoint_summaries": [
            {"path": "trainer/checkpoint-1", "files": checkpoint_files}
        ],
        "dataset_subset": "ToxicChat-Hom",
        "condition_prevalence": 0.01,
        "seed": 5307,
        "training_manifest_sha256": training_manifest_sha,
        "candidate_order_sha256": "b" * 64,
        "upstream_commit": "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45",
        "dataset_revision": "ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d",
        "base_model": "EleutherAI/pythia-1b",
        "base_revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
    }
    (root / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2))
    verify_adapter_artifact(root)
    return root


def test_training_backup_verifies_and_restores_in_a_clean_directory(tmp_path):
    root = _artifact_with_real_optimizer(tmp_path)
    out = create_training_backup(root, tmp_path / "download")
    verified = verify_training_backup(out["archive_path"])
    assert verified["status"] == "verified"
    assert verified["less_optimizer"]["parameter_count"] == 2
    restored = restore_training_backup(out["archive_path"], tmp_path / "restored")
    assert restored["status"] == "restored"
    assert verify_adapter_artifact(tmp_path / "restored")["candidate_count"] == 500
    assert (
        validate_less_optimizer_artifacts(tmp_path / "restored", torch_module=torch)[
            "status"
        ]
        == "verified"
    )
    assert (
        restore_training_backup(out["archive_path"], tmp_path / "restored")["status"]
        == "already_restored"
    )


def test_training_backup_refuses_to_overwrite_existing_download(tmp_path):
    root = _artifact_with_real_optimizer(tmp_path)
    first = create_training_backup(root, tmp_path / "download")
    archive = Path(first["archive_path"])
    archive.write_bytes(b"changed")
    with pytest.raises(BadZipFile):
        verify_training_backup(archive)


def test_technical_pilot_backup_is_not_mislabeled_as_full(tmp_path):
    root = _artifact_with_real_optimizer(tmp_path, mode="technical_pilot")
    out = create_training_backup(root, tmp_path / "download")
    assert "LESS_Compatibility_Pilot" in Path(out["archive_path"]).name
    assert out["adapter_identity"]["candidate_count"] == 8
    assert out["adapter_identity"]["run_mode"] == "technical_pilot"


def test_learning_rate_selection_pointer_is_bound_into_backup(tmp_path):
    condition = tmp_path / "condition"
    adapter = _artifact_with_real_optimizer(
        condition / "learning_rate_trials" / "lr_2e-04", mode="learning_rate_pilot"
    )
    import hashlib

    adapter_sha = hashlib.sha256(
        (adapter / "adapter_manifest.json").read_bytes()
    ).hexdigest()
    pointer = {
        "status": "selected",
        "selected_adapter_relative_path": "learning_rate_trials/lr_2e-04/adapter",
        "adapter_manifest_sha256": adapter_sha,
        "selected_learning_rate": 0.0002,
    }
    (condition / "lr_selection.json").write_text(json.dumps(pointer))
    exported = create_training_backup(
        adapter,
        tmp_path / "download",
        condition_root=condition,
        selected_adapter_relative_path="learning_rate_trials/lr_2e-04/adapter",
    )
    verified = verify_training_backup(exported["archive_path"])
    assert (
        verified["backup_manifest"]["learning_rate_selection"][
            "selected_adapter_relative_path"
        ]
        == "learning_rate_trials/lr_2e-04/adapter"
    )


def test_actual_frozen_lr_evidence_zip_selects_2e4_without_claiming_weights():
    from date_lm_extension.paths import default_extension_data_dir, learning_rate_evidence_path

    project_root = Path(__file__).resolve().parents[2]
    data_dir = default_extension_data_dir(project_root)
    archive = learning_rate_evidence_path(data_dir, project_root)
    manifest_path = (
        data_dir
        / "manifests"
        / "training_v2"
        / "ToxicChat-Hom"
        / "seed_5307"
        / "unsafe_10pct.json"
    )
    if not archive.is_file() or not manifest_path.is_file():
        pytest.skip("External frozen extension evidence bundle is not attached")
    manifest_bytes = manifest_path.read_bytes()
    result = verify_frozen_learning_rate_evidence(
        archive,
        training_manifest=json.loads(manifest_bytes),
        training_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
    assert result["status"] == "verified_frozen_selection"
    assert result["selected_learning_rate"] == 2e-4
    assert result["replacement_is_original_adapter"] is False
    assert result["archive_contains_adapter_weights"] is False
    assert [row["learning_rate"] for row in result["trials"]] == [1e-5, 5e-5, 2e-4]
    assert [row["training_check"]["passed"] for row in result["trials"]] == [
        False,
        False,
        True,
    ]


def test_training_notebook_defaults_off_and_wires_verified_less_backup(tmp_path):
    notebook = Path(__file__).resolve().parents[2] / "extension" / "notebooks" / "training.ipynb"
    data = json.loads(notebook.read_text(encoding="utf-8"))
    code = [
        "".join(cell.get("source", []))
        for cell in data["cells"]
        if cell.get("cell_type") == "code"
    ]
    for source in code:
        import ast

        ast.parse(source)
    controls = "\n".join(code)
    assert "RUN_LESS_COMPATIBILITY_PILOT = False" in controls
    assert "RUN_FULL_TRAINING = False" in controls
    assert "restore_training_backup" in controls and 'method="LESS"' in controls
    assert "create_training_backup" in controls
    retry_cells = [
        source for source in code if "RUN_RETRY_COMPLETED_BACKUP_EXPORT" in source
    ]
    assert len(retry_cells) == 1
    assert "train_adapter(" not in retry_cells[0]


def test_cpu_training_preflight_checks_frozen_schedule_and_backup_destination(tmp_path):
    config_path = Path(__file__).resolve().parents[1] / "src" / "date_lm_extension" / "training_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "dataset_subset": "ToxicChat-Hom",
            "lora_config_repo": "DataAttributionEval/Pythia-1b-ToxicChat-Hom",
            "lora_config_revision": "0123a11ce3a36c631a11edbc38e4c614d6dd207a",
            "seed": 5307,
            "run_mode": "full",
            "output_dir": str(tmp_path / "empty_run"),
        }
    )
    manifest = {
        "dataset_subset": "ToxicChat-Hom",
        "seed": 5307,
        "n_examples": 500,
        "upstream_commit": "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45",
        "target_prevalence": 0.01,
    }
    result = validate_training_preflight(
        config, manifest, backup_dir=tmp_path / "download", minimum_free_bytes=0
    )
    assert result["status"] == "ready"
    assert result["expected_full_optimizer_steps"] == 625
    assert (tmp_path / "download").is_dir()
    with pytest.raises(ValueError, match="fp16"):
        validate_training_preflight(
            {**config, "fp16": False},
            manifest,
            backup_dir=tmp_path / "download",
            minimum_free_bytes=0,
        )


def test_attribution_notebook_less_gate_uses_verified_candidate_and_ordered_references():
    notebook = (
        Path(__file__).resolve().parents[2] / "extension" / "notebooks" / "attribution.ipynb"
    )
    data = json.loads(notebook.read_text(encoding="utf-8"))
    source = next("".join(c.get("source", [])) for c in data["cells"] if c["cell_type"] == "code"
                  and "one_candidate_less_checkpoint_runtime_gate" in "".join(c.get("source", [])))
    assert 'less_candidates=scoring_info["rows"][:1]' in source
    assert "scorer(less_candidates,ref_rows)" in source
    assert "score_shape==[1,len(ref_rows)]" in source
    assert 'scorer._reference_ids!=list(scoring_info["reference_ids"])' in source
    assert 'candidate_id=str(scoring_info["candidate_ids"][0])' in source
