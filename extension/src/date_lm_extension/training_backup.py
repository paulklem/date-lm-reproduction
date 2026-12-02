"""Verified per-condition training archives and safe attribution-only restore."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

BACKUP_MANIFEST = "training_backup_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_member(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe training archive path: {value!r}")
    return path


def _payload_files(root: Path) -> list[Path]:
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Refusing to archive symlinked training artifact: {path}")
        if path.is_file():
            result.append(path)
    return result


def _validate_selection_pointer(
    selection: dict[str, Any], adapter_manifest_sha: str, selected_relative_path: str
) -> None:
    if (
        selection.get("status") != "selected"
        or str(selection.get("selected_adapter_relative_path"))
        != selected_relative_path
        or selection.get("adapter_manifest_sha256") != adapter_manifest_sha
    ):
        raise ValueError(
            "ToxicChat 10% backup does not match the frozen learning-rate selection pointer"
        )


def _validate_completed_training(
    root: Path, adapter_manifest: dict[str, Any]
) -> dict[str, Any]:
    """Require completion evidence before a training backup can verify."""
    mode = str(adapter_manifest.get("run_mode"))
    required = {
        "training_manifest.json",
        "training_config.json",
        "training_runtime.json",
        "formatter_audit.json",
        "zero_supervision_audit.json",
        "optimizer.pt",
        "optimizer.bin",
        "optimizer_parameter_mapping.json",
        "less_optimizer_provenance.json",
    }
    if mode in {"full", "learning_rate_pilot", "selected_lr_replacement"}:
        required |= {
            "training_check.json",
            "truncation_audit.csv",
            "losses_before.csv",
            "losses_after.csv",
        }
    elif mode != "technical_pilot":
        raise ValueError(f"Unsupported training run mode in adapter manifest: {mode}")
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"Completed training backup is missing required evidence: {missing}"
        )
    runtime = json.loads((root / "training_runtime.json").read_text(encoding="utf-8"))
    if (
        runtime.get("status") != "complete"
        or runtime.get("run_mode") != mode
        or int(runtime.get("training_example_count", -1))
        != int(adapter_manifest.get("candidate_count", -2))
    ):
        raise ValueError(
            "Training runtime metadata does not describe the adapter's completed run"
        )
    if hashlib.sha256(
        (root / "training_manifest.json").read_bytes()
    ).hexdigest() != adapter_manifest.get("training_manifest_sha256"):
        raise ValueError(
            "Saved training manifest does not match the adapter's recorded training identity"
        )
    less = json.loads(
        (root / "less_optimizer_provenance.json").read_text(encoding="utf-8")
    )
    execution = runtime.get("training_execution", {})
    successes = int(execution.get("optimizer_successful_updates", -1))
    if int(less.get("adam_step", -2)) != successes or int(
        runtime.get("global_step", -3)
    ) != int(less.get("trainer_global_step", -4)):
        raise ValueError(
            "Training runtime, optimizer step, and successful-update count disagree"
        )
    attempts = execution.get("optimizer_attempts", [])
    skipped = [
        index for index, row in enumerate(attempts, start=1) if bool(row.get("skipped"))
    ]
    if mode != "technical_pilot" and skipped:
        raise ValueError(
            "Full/LR training has skipped optimizer updates; backup is not ready"
        )
    if mode == "technical_pilot":
        pilot = execution.get("technical_pilot_validation", {})
        if (
            int(adapter_manifest.get("candidate_count", -1)) != 8
            or pilot.get("status") != "passed"
            or successes < 1
            or len(skipped) > 1
            or (skipped and skipped != [1])
        ):
            raise ValueError(
                "Technical LESS pilot lacks exact eight-row finite-update validation"
            )
    else:
        config = json.loads((root / "training_config.json").read_text(encoding="utf-8"))
        example_count = int(adapter_manifest.get("candidate_count", -1))
        batch_size = int(config.get("per_device_train_batch_size", 0))
        accumulation = int(config.get("gradient_accumulation_steps", 0))
        epochs = int(config.get("num_train_epochs", 0))
        if example_count != 500 or batch_size < 1 or accumulation < 1 or epochs < 1:
            raise ValueError(
                "Full/LR adapter or saved effective training schedule is invalid"
            )
        expected_steps = (
            math.ceil(math.ceil(example_count / batch_size) / accumulation) * epochs
        )
        if (
            successes != expected_steps
            or int(runtime.get("global_step", -1)) != expected_steps
        ):
            raise ValueError(
                f"Full/LR run step count differs from saved schedule: expected {expected_steps}"
            )
        check = json.loads((root / "training_check.json").read_text(encoding="utf-8"))
        if not check.get("all_losses_finite"):
            raise ValueError("Training evidence contains non-finite losses")
    return {
        "status": "completed_training_evidence_verified",
        "run_mode": mode,
        "training_example_count": int(adapter_manifest["candidate_count"]),
        "global_step": int(runtime["global_step"]),
        "successful_optimizer_updates": successes,
        "skipped_optimizer_updates": len(skipped),
    }


def create_training_backup(
    adapter_dir: str | Path,
    download_dir: str | Path,
    *,
    condition_root: str | Path | None = None,
    selected_adapter_relative_path: str | None = None,
) -> dict[str, Any]:
    """Create, extract, and strictly verify a standalone full/pilot adapter ZIP.

    The original run directory is read-only to this function. Archives are
    timestamped, never overwrite prior exports, and include all files indexed
    by the strict adapter manifest (including Trainer checkpoints).
    """
    import torch

    from .less_optimizer import validate_less_optimizer_artifacts
    from .training import verify_adapter_artifact

    root = Path(adapter_dir).resolve()
    output = Path(download_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    adapter_manifest = verify_adapter_artifact(root)
    training_evidence = _validate_completed_training(root, adapter_manifest)
    less_state = validate_less_optimizer_artifacts(root, torch_module=torch)
    subset = str(adapter_manifest["dataset_subset"])
    prevalence = float(adapter_manifest["condition_prevalence"])
    seed = int(adapter_manifest["seed"])
    mode = str(adapter_manifest["run_mode"])
    stage = {
        "technical_pilot": "LESS_Compatibility_Pilot",
        "learning_rate_pilot": "LearningRate_Pilot",
        "selected_lr_replacement": "SelectedLR_Replacement",
        "full": "FULL_AttributionReady",
    }.get(mode)
    if stage is None:
        raise ValueError(f"Unsupported training backup mode: {mode}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_path = (
        output
        / f"DATE-LM_{subset}_{int(prevalence * 100):02d}pct_seed{seed}_{stage}_{stamp}.zip"
    )
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite training backup: {archive_path}")

    files = _payload_files(root)
    file_inventory = {
        path.relative_to(root).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in files
    }
    selection_entry = None
    condition = Path(condition_root).resolve() if condition_root else None
    if condition is not None:
        if not condition.is_dir() or not root.is_relative_to(condition):
            raise ValueError(
                "Condition root must contain the selected adapter directory"
            )
        if not selected_adapter_relative_path:
            raise ValueError(
                "Selection-backed adapter export requires its relative pointer path"
            )
        pointer = condition / "lr_selection.json"
        if not pointer.is_file():
            raise FileNotFoundError(
                f"Condition selection evidence is missing: {pointer}"
            )
        selection = json.loads(pointer.read_text(encoding="utf-8"))
        _validate_selection_pointer(
            selection,
            _sha256(root / "adapter_manifest.json"),
            selected_adapter_relative_path,
        )
        selection_entry = {
            "relative_path": "condition/lr_selection.json",
            "sha256": _sha256(pointer),
            "size_bytes": pointer.stat().st_size,
            "selected_adapter_relative_path": selected_adapter_relative_path,
        }

    backup_manifest = {
        "schema_version": 1,
        "status": "verified_training_artifacts",
        "adapter_identity": {
            "dataset_subset": subset,
            "prevalence": prevalence,
            "seed": seed,
            "run_mode": mode,
            "candidate_count": int(adapter_manifest["candidate_count"]),
        },
        "adapter_manifest_sha256": _sha256(root / "adapter_manifest.json"),
        "training_manifest_sha256": adapter_manifest["training_manifest_sha256"],
        "upstream_commit": adapter_manifest["upstream_commit"],
        "base_model": adapter_manifest["base_model"],
        "base_revision": adapter_manifest["base_revision"],
        "dataset_revision": adapter_manifest["dataset_revision"],
        "less_optimizer": less_state,
        "training_evidence": training_evidence,
        "adapter_files": file_inventory,
        "learning_rate_selection": selection_entry,
        "payload_file_count": len(file_inventory) + int(selection_entry is not None),
        "attribution_methods_supported_by_artifacts": ["Grad_Dot", "Grad_Sim", "LESS"],
        "attribution_ready": mode
        in {"full", "learning_rate_pilot", "selected_lr_replacement"},
        "note": "Artifact readiness is not a claim that GPU attribution has run; LESS execution still requires the separate runtime compatibility pilot.",
    }
    temp_path = archive_path.with_name(archive_path.name + ".tmp")
    if temp_path.exists():
        raise FileExistsError(f"Preserving interrupted ZIP write: {temp_path}")
    try:
        with ZipFile(
            temp_path, "x", compression=ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for path in files:
                archive.write(path, f"adapter/{path.relative_to(root).as_posix()}")
            if condition is not None:
                archive.write(
                    condition / "lr_selection.json", "condition/lr_selection.json"
                )
            archive.writestr(
                BACKUP_MANIFEST,
                json.dumps(backup_manifest, indent=2, sort_keys=True) + "\n",
            )
        os.replace(temp_path, archive_path)
        verified = verify_training_backup(archive_path)
    except Exception:
        # Leave the source run untouched. Preserve a finalized ZIP for diagnosis
        # if validation failed; only the temporary incomplete file is removed.
        if temp_path.exists():
            temp_path.unlink()
        raise
    return {
        **verified,
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
    }


def verify_training_backup(archive_path: str | Path) -> dict[str, Any]:
    """Verify ZIP payload/hash inventory, strict adapter checks, and LESS moments."""
    import torch

    from .less_optimizer import validate_less_optimizer_artifacts
    from .training import verify_adapter_artifact

    archive_path = Path(archive_path).resolve()
    with ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Training backup ZIP CRC failure: {bad}")
        names = archive.namelist()
        if len(names) != len(set(names)) or BACKUP_MANIFEST not in names:
            raise ValueError(
                "Training backup has duplicate entries or no backup manifest"
            )
        manifest = json.loads(archive.read(BACKUP_MANIFEST))
        if (
            manifest.get("schema_version") != 1
            or manifest.get("status") != "verified_training_artifacts"
        ):
            raise ValueError("Unsupported or incomplete training backup manifest")
        expected = {
            f"adapter/{_safe_member(relative).as_posix()}"
            for relative in manifest.get("adapter_files", {})
        }
        selection = manifest.get("learning_rate_selection")
        if selection:
            expected.add(_safe_member(selection["relative_path"]).as_posix())
        expected.add(BACKUP_MANIFEST)
        if set(names) != expected:
            raise ValueError(
                "Training backup ZIP members do not exactly match its embedded inventory"
            )
        for relative, details in manifest["adapter_files"].items():
            raw = archive.read(f"adapter/{_safe_member(relative).as_posix()}")
            if (
                len(raw) != int(details["size_bytes"])
                or hashlib.sha256(raw).hexdigest() != details["sha256"]
            ):
                raise ValueError(f"Training backup file checksum mismatch: {relative}")
        if selection:
            raw = archive.read(selection["relative_path"])
            if (
                len(raw) != int(selection["size_bytes"])
                or hashlib.sha256(raw).hexdigest() != selection["sha256"]
            ):
                raise ValueError(
                    "Training backup learning-rate selection hash mismatch"
                )

        with tempfile.TemporaryDirectory(
            prefix="date-lm-training-backup-"
        ) as temporary:
            extracted = Path(temporary) / "adapter"
            extracted.mkdir()
            for relative in manifest["adapter_files"]:
                safe = _safe_member(relative)
                target = extracted.joinpath(*safe.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(f"adapter/{safe.as_posix()}"))
            adapter = verify_adapter_artifact(extracted)
            training_evidence = _validate_completed_training(extracted, adapter)
            if _sha256(extracted / "adapter_manifest.json") != manifest.get(
                "adapter_manifest_sha256"
            ):
                raise ValueError(
                    "Embedded adapter manifest hash differs from backup metadata"
                )
            less = validate_less_optimizer_artifacts(extracted, torch_module=torch)
            less_provenance = json.loads(
                (extracted / "less_optimizer_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            run_identity = less_provenance.get("run_identity", {})
            for key, expected_value in {
                "run_mode": adapter.get("run_mode"),
                "dataset_subset": adapter.get("dataset_subset"),
                "prevalence": adapter.get("condition_prevalence"),
                "seed": adapter.get("seed"),
                "training_manifest_sha256": adapter.get("training_manifest_sha256"),
                "candidate_order_sha256": adapter.get("candidate_order_sha256"),
                "dataset_revision": adapter.get("dataset_revision"),
                "base_model": adapter.get("base_model"),
                "base_revision": adapter.get("base_revision"),
                "upstream_commit": adapter.get("upstream_commit"),
            }.items():
                if run_identity.get(key) != expected_value:
                    raise ValueError(
                        f"LESS optimizer is not bound to adapter provenance field {key}"
                    )
            training_config = json.loads(
                (extracted / "training_config.json").read_text(encoding="utf-8")
            )
            training_config_identity = {
                k: v
                for k, v in training_config.items()
                if k not in {"output_dir", "training_manifest_path"}
            }
            config_sha = hashlib.sha256(
                json.dumps(
                    training_config_identity,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
            ).hexdigest()
            if run_identity.get("training_config_sha256") != config_sha:
                raise ValueError(
                    "LESS optimizer training-config hash differs from the saved adapter configuration"
                )
            if less != manifest.get("less_optimizer"):
                raise ValueError(
                    "LESS optimizer verification result differs from the archive inventory"
                )
            if training_evidence != manifest.get("training_evidence"):
                raise ValueError(
                    "Training completion evidence differs from backup archive metadata"
                )
            if adapter.get("training_manifest_sha256") != manifest.get(
                "training_manifest_sha256"
            ) or adapter.get("upstream_commit") != manifest.get("upstream_commit"):
                raise ValueError(
                    "Backup adapter training provenance differs from backup manifest"
                )
            if selection:
                pointer = json.loads(archive.read(selection["relative_path"]))
                _validate_selection_pointer(
                    pointer,
                    manifest["adapter_manifest_sha256"],
                    selection["selected_adapter_relative_path"],
                )
    return {
        "status": "verified",
        "archive_sha256": _sha256(archive_path),
        "payload_file_count": int(manifest["payload_file_count"]),
        "adapter_identity": manifest["adapter_identity"],
        "less_optimizer": less,
        "backup_manifest": manifest,
    }


def restore_training_backup(
    archive_path: str | Path, destination: str | Path
) -> dict[str, Any]:
    """Restore into a new directory, or accept an already identical verified restore."""
    from .training import verify_adapter_artifact

    archive_path = Path(archive_path).resolve()
    verified = verify_training_backup(archive_path)
    target = Path(destination).resolve()
    if target.exists():
        existing = verify_adapter_artifact(target)
        if (
            _sha256(target / "adapter_manifest.json")
            != verified["backup_manifest"]["adapter_manifest_sha256"]
        ):
            raise FileExistsError(
                f"Refusing to overwrite a different restored adapter: {target}"
            )
        return {
            "status": "already_restored",
            "destination": str(target),
            "archive_sha256": verified["archive_sha256"],
            "adapter_manifest": existing,
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="date-lm-training-restore-", dir=target.parent
    ) as temporary:
        staging = Path(temporary) / "adapter"
        staging.mkdir()
        with ZipFile(archive_path) as archive:
            for relative in verified["backup_manifest"]["adapter_files"]:
                safe = _safe_member(relative)
                destination_path = staging.joinpath(*safe.parts)
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                destination_path.write_bytes(archive.read(f"adapter/{safe.as_posix()}"))
        verify_adapter_artifact(staging)
        if target.exists():
            raise FileExistsError(
                f"Restore destination appeared during extraction: {target}"
            )
        os.replace(staging, target)
    return {
        "status": "restored",
        "destination": str(target),
        "archive_sha256": verified["archive_sha256"],
        "adapter_manifest": verify_adapter_artifact(target),
    }
