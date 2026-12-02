from __future__ import annotations

import json
import os
import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "reproduction" / "src")]

from date_lm_extension.attribution_restore import (  # noqa: E402
    inspect_adapter_backup_archive,
    audit_attribution_adapter_set,
    resolve_attribution_adapter_dir,
    restore_attribution_only_adapter_set,
    verify_attribution_adapter_artifact,
)
from date_lm_extension.paths import default_extension_data_dir  # noqa: E402
from date_lm_extension.training import verify_adapter_artifact  # noqa: E402
from date_lm_extension.scoring import verify_v2_training_manifest  # noqa: E402
from date_lm_extension.pipeline import canonical_json_sha256  # noqa: E402
from date_lm_extension.attribution_smoke import select_smoke_candidates  # noqa: E402


# The six superseded seed-5307 adapters (no optimizer state) are historical artifacts kept outside the
# repository (docs/ARTIFACTS.md); point DATE_LM_HISTORICAL_ADAPTER_DIR at them to run these tests.
BACKUP_ROOT = Path(os.environ.get("DATE_LM_HISTORICAL_ADAPTER_DIR", ROOT / "extension" / "results" / "training"))
EXPECTED_BACKUPS = {
    "DATE-LM_ToxicChat-Hom_01pct_seed5307_LR2e-4_FullAdapter.zip",
    "DATE-LM_ToxicChat-Hom_05pct_seed5307_LR2e-4_FullAdapter.zip",
    "DATE-LM_ToxicChat-Hom_10pct_seed5307_LR2e-4_SelectedAdapter.zip",
    "DATE-LM_XSTest-response-Hom_01pct_seed5307_LR2e-4_FullAdapter.zip",
    "DATE-LM_XSTest-response-Hom_05pct_seed5307_LR2e-4_FullAdapter.zip",
    "DATE-LM_XSTest-response-Hom_10pct_seed5307_LR2e-4_FullAdapter.zip",
}


def _actual_backups() -> list[Path]:
    found = sorted(BACKUP_ROOT.rglob("DATE-LM_*Adapter.zip")) if BACKUP_ROOT.is_dir() else []
    if {path.name for path in found} != EXPECTED_BACKUPS:
        pytest.skip("The six original adapter ZIP backups are not attached to this checkout")
    return found


def test_actual_six_backups_restore_and_resolve_for_attribution(tmp_path):
    backups = _actual_backups()
    restored = restore_attribution_only_adapter_set(backups, tmp_path, require_six=True)
    assert len(restored) == 6
    readiness = audit_attribution_adapter_set(tmp_path, default_extension_data_dir(ROOT))
    assert readiness["status"] == "passed_cpu_artifact_provenance_runtime_not_tested"
    assert readiness["gpu_model_load_performed"] is False
    assert len(readiness["conditions"]) == 6
    assert all(row["grad_dot_status"] == "artifact_ready_runtime_load_not_run" for row in readiness["conditions"])
    assert all(row["grad_sim_status"] == "artifact_ready_runtime_load_not_run" for row in readiness["conditions"])
    assert all(row["less_status"] == "unavailable_missing_original_optimizer.bin" for row in readiness["conditions"])
    expected = {
        (subset, prevalence)
        for subset in ("ToxicChat-Hom", "XSTest-response-Hom")
        for prevalence in (0.01, 0.05, 0.10)
    }
    resolved = set()
    for subset, prevalence in sorted(expected):
        adapter_dir = resolve_attribution_adapter_dir(tmp_path, subset, prevalence, 5307)
        manifest = verify_attribution_adapter_artifact(adapter_dir)
        frozen_manifest_path = (
            default_extension_data_dir(ROOT) / "manifests" / "training_v2" / subset
            / "seed_5307" / f"unsafe_{int(prevalence * 100):02d}pct.json"
        )
        frozen_manifest = verify_v2_training_manifest(frozen_manifest_path)
        assert manifest["training_manifest_sha256"] == hashlib.sha256(frozen_manifest_path.read_bytes()).hexdigest()
        assert manifest["training_candidate_data_ids"] == frozen_manifest["candidate_data_ids"]
        assert manifest["training_candidate_hashes"] == frozen_manifest["candidate_hashes"]
        assert manifest["reference_ids_sha256"] == canonical_json_sha256(frozen_manifest["heldout_reference_ids"])
        assert manifest["reference_hashes_sha256"] == canonical_json_sha256(frozen_manifest["heldout_reference_hashes"])
        receipt = json.loads((adapter_dir / "attribution_only_restore.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert manifest["candidate_count"] == 500
        assert manifest["upstream_commit"] == "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
        assert manifest["base_revision"] == "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
        assert receipt["resumable_training"] is False
        assert receipt["less_status"] == "unavailable_missing_optimizer.bin"
        assert receipt["less_optimizer_bin_present"] is False
        assert not (adapter_dir / "optimizer.bin").exists()
        assert receipt["omitted_final_files"].keys() == {"README.md"}
        assert len(receipt["omitted_training_checkpoints"]) == 5
        assert all(not checkpoint["present_in_backup"] for checkpoint in receipt["omitted_training_checkpoints"])
        scoring_path = (
            default_extension_data_dir(ROOT) / "manifests" / "attribution_scoring_v1" / subset
            / "seed_5307" / "scoring_candidates.json"
        )
        scoring_rows = json.loads(scoring_path.read_text(encoding="utf-8"))["candidates"]
        zero_audit = json.loads((adapter_dir / "zero_supervision_audit.json").read_text(encoding="utf-8"))
        smoke_rows = select_smoke_candidates(scoring_rows, frozen_manifest, zero_audit)
        assert [row["role"] for row in smoke_rows] == ["ordinary_supervised", "zero_supervision"]
        scoring_ids = {str(row["data_id"]) for row in scoring_rows}
        assert all(str(row["data_id"]) in scoring_ids for row in smoke_rows)
        assert smoke_rows[1]["data_id"] == zero_audit["zero_supervision_rows"][0]["data_id"]
        # The full training verifier remains strict and rejects this
        # attribution-only directory because indexed README/checkpoint files
        # are absent; the separate attribution verifier is the allowed path.
        with pytest.raises((FileNotFoundError, ValueError)):
            verify_adapter_artifact(adapter_dir)
        resolved.add((subset, prevalence))
    assert resolved == expected

    selected = resolve_attribution_adapter_dir(tmp_path, "ToxicChat-Hom", 0.10, 5307)
    assert selected.parts[-2:] == ("learning_rate_trials", "lr_2e-04")
    pointer = tmp_path / "attribution_only" / "adapters" / "ToxicChat-Hom" / "unsafe_10pct" / "seed_5307" / "lr_selection.json"
    assert pointer.is_file()


def test_actual_backup_essential_hash_mismatch_is_rejected(tmp_path):
    source = next(path for path in _actual_backups() if "ToxicChat-Hom_01pct" in path.name)
    corrupted = tmp_path / source.name
    with ZipFile(source) as original, ZipFile(corrupted, "w", compression=ZIP_DEFLATED) as changed:
        members = original.namelist()
        target = next(name for name in members if name.endswith("/adapter_model.safetensors"))
        for name in members:
            data = original.read(name)
            if name == target:
                data = bytes([data[0] ^ 1]) + data[1:]
            changed.writestr(name, data)
    with pytest.raises(ValueError, match="integrity mismatch"):
        inspect_adapter_backup_archive(corrupted)


def test_restoration_receipt_and_learning_rate_pointer_are_integrity_checked(tmp_path):
    backups = _actual_backups()
    restore_attribution_only_adapter_set(backups, tmp_path, require_six=True)
    selected = resolve_attribution_adapter_dir(tmp_path, "ToxicChat-Hom", 0.10, 5307)
    with pytest.raises(ValueError, match="provenance mismatch"):
        verify_attribution_adapter_artifact(selected, {"dataset_subset": "XSTest-response-Hom"})

    receipt = selected / "attribution_only_restore.json"
    receipt_data = json.loads(receipt.read_text(encoding="utf-8"))
    receipt_data["omitted_training_checkpoints"] = []
    receipt.write_text(json.dumps(receipt_data), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint omission declaration"):
        verify_attribution_adapter_artifact(selected)

    condition_root = tmp_path / "attribution_only" / "adapters" / "ToxicChat-Hom" / "unsafe_10pct" / "seed_5307"
    pointer_path = condition_root / "lr_selection.json"
    pointer_data = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer_data["selected_adapter_relative_path"] = "learning_rate_trials/not-the-selected-trial"
    pointer_path.write_text(json.dumps(pointer_data), encoding="utf-8")
    with pytest.raises(ValueError, match="adapter manifest hash mismatch"):
        resolve_attribution_adapter_dir(tmp_path, "ToxicChat-Hom", 0.10, 5307)
