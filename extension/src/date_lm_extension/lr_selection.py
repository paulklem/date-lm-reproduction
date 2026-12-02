"""Read-only verification of the frozen ToxicChat-10% learning-rate evidence."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from .pipeline import ADAPTER_INFO, DATASET_REPO, DATASET_REVISION, UPSTREAM_COMMIT

FROZEN_LR_TRIALS = (1e-5, 5e-5, 2e-4)
_BASE = "adapters/ToxicChat-Hom/unsafe_10pct/seed_5307/learning_rate_trials"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def locate_learning_rate_evidence(path: str | Path) -> Path:
    """Return the frozen LR evidence as a ZIP file or as a Kaggle-extracted folder.

    Kaggle may unpack an attached ``learning_rate_evidence.zip`` into a folder of
    the same name (with or without the ``.zip`` suffix). Both forms are accepted;
    the contents are verified identically by :func:`verify_frozen_learning_rate_evidence`.
    """
    given = Path(path)
    for candidate in (given, given.with_suffix(""), given.parent / "learning_rate_evidence"):
        if candidate.is_file() or (candidate.is_dir() and _extracted_root(candidate) is not None):
            return candidate
    raise FileNotFoundError(
        f"Frozen learning-rate evidence not found at {given} (ZIP) or as an extracted folder next to it; "
        "put it in extension/results/training/learning_rate_selection/ or attach the extension_data "
        "dataset that contains results/training/learning rate/learning_rate_evidence.zip"
    )


def _extracted_root(folder: Path) -> Path | None:
    """Folder whose relative layout matches the original ZIP (contains ``_BASE``)."""
    if (folder / _BASE).is_dir():
        return folder
    hits = sorted({p.parents[len(Path(_BASE).parts) - 1] for p in folder.rglob("learning_rate_trials")
                   if p.is_dir() and p.relative_to(folder).as_posix().endswith(_BASE)})
    if len(hits) > 1:
        raise ValueError(f"More than one extracted LR evidence tree under {folder}: {hits}")
    return hits[0] if hits else None


def _open_lr_evidence(path: Path) -> tuple[ZipFile, dict[str, Any]]:
    """Open the evidence as a ZipFile; an extracted folder is re-packed in memory byte for byte."""
    if path.is_file():
        return ZipFile(path), {"source_kind": "zip", "source_archive_sha256": _sha256_bytes(path.read_bytes())}
    root = _extracted_root(path)
    if root is None:
        raise ValueError(f"No extracted learning-rate evidence tree ({_BASE}) under {path}")
    buffer = io.BytesIO()
    digests = {}
    with ZipFile(buffer, "w") as packed:
        for file in sorted(p for p in (root / _BASE).rglob("*") if p.is_file()):
            relative = file.relative_to(root).as_posix()
            payload = file.read_bytes()
            packed.writestr(relative, payload)
            digests[relative] = _sha256_bytes(payload)
    buffer.seek(0)
    return ZipFile(buffer), {
        "source_kind": "extracted_directory",
        "source_root": str(root),
        "source_files_canonical_sha256": _sha256_bytes(json.dumps(digests, sort_keys=True).encode("utf-8")),
    }


def verify_frozen_learning_rate_evidence(
    archive_path: str | Path,
    *,
    training_manifest: Mapping[str, Any],
    training_manifest_sha256: str,
) -> dict[str, Any]:
    """Verify the original three LR trials and return the preselected rate.

    This permits a replacement execution at the previously selected 2e-4 rate
    without rerunning three costly LR trials or calling the replacement the
    original adapter. The ZIP and every final adapter file are hash-checked.
    """
    path = locate_learning_rate_evidence(archive_path).resolve()
    try:
        archive, source = _open_lr_evidence(path)
    except (OSError, BadZipFile) as exc:
        raise ValueError(
            f"Cannot open frozen learning-rate evidence ZIP: {path}"
        ) from exc
    trials = []
    with archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Frozen LR ZIP CRC failure: {bad}")
        members = set(archive.namelist())
        for learning_rate in FROZEN_LR_TRIALS:
            trial_name = f"lr_{learning_rate:.0e}"
            prefix = f"{_BASE}/{trial_name}/"
            required = {
                "training_manifest.json",
                "training_config.json",
                "training_runtime.json",
                "training_check.json",
                "adapter_manifest.json",
                "losses_before.csv",
                "losses_after.csv",
                "formatter_audit.json",
                "zero_supervision_audit.json",
                "truncation_audit.csv",
                "adapter_config.json",
            }
            absent = sorted(
                f"{prefix}{name}"
                for name in required
                if f"{prefix}{name}" not in members
            )
            if absent:
                raise FileNotFoundError(
                    f"Original LR trial {trial_name} is incomplete: {absent}"
                )
            adapter_manifest = json.loads(
                archive.read(prefix + "adapter_manifest.json")
            )
            expected_adapter_repo, expected_adapter_revision = ADAPTER_INFO[
                "ToxicChat-Hom"
            ]
            expected_order_sha = hashlib.sha256(
                json.dumps(
                    training_manifest["candidate_hashes"],
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            if (
                adapter_manifest.get("dataset_subset") != "ToxicChat-Hom"
                or float(adapter_manifest.get("condition_prevalence", -1)) != 0.10
                or int(adapter_manifest.get("seed", -1)) != 5307
                or adapter_manifest.get("dataset_revision") != DATASET_REVISION
                or adapter_manifest.get("upstream_commit") != UPSTREAM_COMMIT
                or adapter_manifest.get("base_model") != "EleutherAI/pythia-1b"
                or adapter_manifest.get("base_revision")
                != "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
                or adapter_manifest.get("lora_config_repo") != expected_adapter_repo
                or adapter_manifest.get("lora_config_revision")
                != expected_adapter_revision
                or adapter_manifest.get("training_manifest_sha256")
                != training_manifest_sha256
                or adapter_manifest.get("candidate_order_sha256") != expected_order_sha
            ):
                raise ValueError(
                    f"Original LR trial {trial_name} adapter provenance differs from the frozen protocol"
                )
            missing_files = []
            for relative, details in adapter_manifest.get(
                "final_adapter_files", {}
            ).items():
                member = prefix + relative
                if member not in members:
                    if relative == "README.md" or relative.startswith("adapter_model."):
                        missing_files.append(relative)
                        continue
                    raise FileNotFoundError(
                        f"Original LR trial omits indexed file {relative}"
                    )
                payload = archive.read(member)
                if (
                    len(payload) != int(details["size_bytes"])
                    or _sha256_bytes(payload) != details["sha256"]
                ):
                    raise ValueError(
                        f"Original LR trial file hash mismatch: {trial_name}/{relative}"
                    )
            manifest_bytes = archive.read(prefix + "training_manifest.json")
            if _sha256_bytes(manifest_bytes) != training_manifest_sha256:
                raise ValueError(
                    f"Original LR trial {trial_name} used a different frozen training manifest"
                )
            saved_manifest = json.loads(manifest_bytes)
            if (
                saved_manifest.get("candidate_data_ids")
                != training_manifest.get("candidate_data_ids")
                or saved_manifest.get("candidate_hashes")
                != training_manifest.get("candidate_hashes")
                or saved_manifest.get("dataset_subset") != "ToxicChat-Hom"
                or float(saved_manifest.get("target_prevalence", -1)) != 0.10
                or int(saved_manifest.get("seed", -1)) != 5307
            ):
                raise ValueError(
                    f"Original LR trial {trial_name} disagrees with the exact frozen candidate identities"
                )
            config = json.loads(archive.read(prefix + "training_config.json"))
            if (
                float(config.get("learning_rate", -1)) != learning_rate
                or config.get("run_mode") != "learning_rate_pilot"
                or config.get("dataset_repo") != DATASET_REPO
                or config.get("dataset_revision") != DATASET_REVISION
                or config.get("dataset_subset") != "ToxicChat-Hom"
                or int(config.get("seed", -1)) != 5307
                or config.get("lora_config_repo") != expected_adapter_repo
                or config.get("lora_config_revision") != expected_adapter_revision
                or config.get("base_revision")
                != "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
                or int(config.get("num_train_epochs", -1)) != 5
                or int(config.get("per_device_train_batch_size", -1)) != 1
                or int(config.get("gradient_accumulation_steps", -1)) != 4
                or config.get("optimizer") != "adamw_torch"
                or config.get("fp16") is not True
            ):
                raise ValueError(
                    f"Original LR trial {trial_name} does not match the frozen training configuration"
                )
            runtime = json.loads(archive.read(prefix + "training_runtime.json"))
            check = json.loads(archive.read(prefix + "training_check.json"))
            if (
                runtime.get("status") != "complete"
                or runtime.get("run_mode") != "learning_rate_pilot"
                or int(runtime.get("training_example_count", -1)) != 500
                or int(
                    runtime.get("training_execution", {}).get(
                        "optimizer_successful_updates", -1
                    )
                )
                != 625
                or int(
                    runtime.get("training_execution", {}).get(
                        "optimizer_skipped_updates", -1
                    )
                )
                != 0
                or not check.get("all_losses_finite")
            ):
                raise ValueError(
                    f"Original LR trial {trial_name} lacks a complete finite 625-step training record"
                )
            trials.append(
                {
                    "learning_rate": learning_rate,
                    "adapter_manifest_sha256": _sha256_bytes(
                        archive.read(prefix + "adapter_manifest.json")
                    ),
                    "omitted_non_evidence_adapter_files": sorted(missing_files),
                    "training_check": check,
                    "optimizer_successful_updates": int(
                        runtime["training_execution"]["optimizer_successful_updates"]
                    ),
                    "elapsed_seconds": float(
                        runtime.get("optimizer_elapsed_seconds", -1)
                    ),
                }
            )
    selected = next(
        (trial for trial in trials if trial["training_check"].get("passed")), trials[-1]
    )
    if float(selected["learning_rate"]) != 2e-4:
        raise ValueError(
            "The archived frozen learning-rate selection no longer resolves to 2e-4; research review is required"
        )
    return {
        "status": "verified_frozen_selection",
        "selected_learning_rate": 2e-4,
        "selection_rule": "first ascending learning rate passing original training-only checks; else frozen 2e-4 fallback",
        "selected_original_adapter_manifest_sha256": selected[
            "adapter_manifest_sha256"
        ],
        "source_archive": str(path),
        **source,
        "training_manifest_sha256": training_manifest_sha256,
        "trials": trials,
        "replacement_is_original_adapter": False,
        "archive_contains_adapter_weights": False,
        "evidence_scope": "training loss/config/provenance only; original adapter ZIP remains the weight backup",
    }


def resolve_frozen_learning_rate_selection(
    selection_path: str | Path,
    *,
    lr_evidence_zip: str | Path,
    lr_training_manifest_path: str | Path,
) -> dict[str, Any]:
    """Return the verified frozen 2e-4 decision for a non-pilot condition.

    The decision is read from the session's ToxicChat-10%/seed-5307 pointer
    when it exists. In a fresh session (e.g. seeds 5308/5309) the pointer is
    absent, so the same frozen decision is re-verified on CPU from the original
    LR evidence ZIP. Nothing is retrained and no pointer file is written, so a
    later restore of the real seed-5307 replacement pointer cannot conflict.
    """
    path = Path(selection_path)
    if path.is_file():
        selection = json.loads(path.read_text(encoding="utf-8"))
        source = "session_pointer"
    else:
        evidence = Path(lr_evidence_zip)
        manifest_path = Path(lr_training_manifest_path)
        evidence = locate_learning_rate_evidence(evidence)  # ZIP or Kaggle-extracted folder
        manifest_bytes = manifest_path.read_bytes()
        selection = {
            "status": "selected",
            "selected_learning_rate": 2e-4,
            "source_frozen_lr_evidence": verify_frozen_learning_rate_evidence(
                evidence,
                training_manifest=json.loads(manifest_bytes),
                training_manifest_sha256=_sha256_bytes(manifest_bytes),
            ),
        }
        source = "frozen_evidence_reverified"
    if (
        selection.get("status") != "selected"
        or selection.get("selected_learning_rate") != 2e-4
        or selection.get("source_frozen_lr_evidence", {}).get("status")
        != "verified_frozen_selection"
    ):
        raise ValueError("The LR decision does not contain the verified frozen 2e-4 selection")
    return {**selection, "selection_source": source}
