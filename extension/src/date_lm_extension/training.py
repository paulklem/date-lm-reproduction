"""LoRA fine-tuning helpers for the unsafe-prevalence extension.

Importing this module is CPU-safe. Transformers, PEFT, and Torch are imported
only when ``train_adapter`` is explicitly called from the gated notebook.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import csv
import inspect
import json
import math
import os
import platform
import shutil
import statistics
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence
from datetime import datetime, timezone

from .pipeline import (
    CONDITIONS,
    DATASET_COUNTS,
    DATASET_REPO,
    DATASET_REVISION,
    SUBSET,
    UPSTREAM_COMMIT,
    canonical_json_sha256,
    ordered_record_sha256,
    row_sha256,
    validate_training_config,
)


def resolve_pinned_upstream_worktree(
    working_root: str | Path = "/kaggle/working",
    *,
    explicit_path: str | Path | None = None,
) -> Path:
    """Find and fully verify the patched worktree made by the setup notebook.

    The setup notebook names its official checkout ``DATE-LM-<commit12>`` and
    its compatibility worktree ``DATE-LM-patched-<commit12>-<projecthash12>``.
    Discovery is accepted only when exactly one patched worktree exists, then
    the shared compatibility verifier checks the pinned HEAD and exact diff.
    """
    root = Path(working_root).expanduser().resolve()
    official = root / f"DATE-LM-{UPSTREAM_COMMIT[:12]}"
    if not official.is_dir():
        raise FileNotFoundError(
            f"Pinned official DATE-LM checkout is missing: {official}. Run the project setup notebook first."
        )

    if explicit_path is not None:
        target = Path(explicit_path).expanduser().resolve()
        if not target.is_dir():
            raise FileNotFoundError(f"DATE_LM_UPSTREAM_DIR does not exist: {target}")
    else:
        candidates = sorted(root.glob(f"DATE-LM-patched-{UPSTREAM_COMMIT[:12]}-*"))
        candidates = [path.resolve() for path in candidates if path.is_dir()]
        if len(candidates) != 1:
            raise RuntimeError(
                "Expected exactly one setup-created pinned DATE-LM compatibility worktree; "
                f"found {len(candidates)}. Set DATE_LM_UPSTREAM_DIR to the intended patched worktree."
            )
        target = candidates[0]

    if target == official.resolve():
        raise ValueError(
            "DATE_LM_UPSTREAM_DIR must identify the patched compatibility worktree"
        )
    if not (target / "methods" / "dattri.py").is_file():
        raise FileNotFoundError(f"Not a DATE-LM worktree: {target}")

    # This is a verification-only call for an existing setup worktree. The
    # compatibility helper accepts only the exact intended changes and rejects
    # drift; the explicit existence check above prevents creating a new one.
    from date_lm_project.compatibility import prepare_compatibility_worktree

    prepare_compatibility_worktree(official, target, UPSTREAM_COMMIT)
    return target


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def _json_compatible_metadata(value: Any) -> Any:
    """Convert container values from library configs into deterministic JSON data.

    PEFT's ``LoraConfig.to_dict()`` can expose set-valued fields such as
    ``target_modules``. Normalize only the metadata copy; the live config used
    to construct/train the adapter is left untouched.
    """
    if isinstance(value, Mapping):
        return {key: _json_compatible_metadata(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        items = [_json_compatible_metadata(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(
                item, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ),
        )
    if isinstance(value, (list, tuple)):
        return [_json_compatible_metadata(item) for item in value]
    return value


def _cpu_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def validate_training_run_mode(
    config: Mapping[str, Any], candidate_count: int
) -> tuple[str, int]:
    """Keep the technical smoke pilot structurally distinct from 500-row runs."""
    mode = config.get("run_mode", "full")
    if mode not in {"full", "technical_pilot", "learning_rate_pilot", "selected_lr_replacement"}:
        raise ValueError(
            "run_mode must be full, technical_pilot, learning_rate_pilot, or selected_lr_replacement"
        )
    example_limit = int(config.get("technical_pilot_example_count", candidate_count))
    if mode == "technical_pilot":
        example_limit = int(config.get("technical_pilot_example_count", 8))
        if (
            example_limit != 8
            or candidate_count < 8
            or int(config.get("pilot_max_steps", 0)) < 2
        ):
            raise ValueError(
                "Technical pilot requires exactly eight examples and at least two optimizer attempts"
            )
    elif candidate_count != 500:
        raise ValueError(
            "Full fine-tuning must use every candidate in the 500-row manifest"
        )
    if mode != "technical_pilot":
        example_limit = candidate_count
    return mode, example_limit


def validate_training_preflight(
    config: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
    *,
    backup_dir: str | Path,
    minimum_free_bytes: int = 512 * 1024 * 1024,
) -> dict[str, Any]:
    """Lightweight CPU preflight for frozen settings, resume identity, and ZIP space."""
    validate_training_config(config)
    subset = str(training_manifest.get("dataset_subset", ""))
    if subset not in {"ToxicChat-Hom", "XSTest-response-Hom"}:
        raise ValueError(f"Unsupported preflight dataset: {subset}")
    if (
        config.get("base_model") != "EleutherAI/pythia-1b"
        or config.get("base_revision") != "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
        or training_manifest.get("upstream_commit")
        != "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
    ):
        raise ValueError(
            "Preflight model or pinned DATE-LM revision differs from frozen provenance"
        )
    if (
        int(training_manifest.get("seed", -1)) != int(config.get("seed", -2))
        or training_manifest.get("dataset_subset") != config.get("dataset_subset")
        or int(training_manifest.get("n_examples", -1)) != 500
    ):
        raise ValueError(
            "Preflight identity does not match the exact 500-row training manifest"
        )
    mode = str(config.get("run_mode", "full"))
    if config.get("optimizer") != "adamw_torch" or not bool(config.get("fp16")):
        raise ValueError(
            "Preflight requires the frozen AdamW + fp16 execution settings"
        )
    if (
        int(config.get("num_train_epochs", -1)) != 5
        or int(config.get("per_device_train_batch_size", -1)) != 1
        or int(config.get("gradient_accumulation_steps", -1)) != 4
    ):
        raise ValueError(
            "Preflight detected a change to the frozen five-epoch/effective-batch-four schedule"
        )
    if mode in {"full", "learning_rate_pilot", "selected_lr_replacement"}:
        if float(config.get("learning_rate", -1)) not in {1e-5, 5e-5, 2e-4}:
            raise ValueError(
                "Selected learning rate is not one of the frozen LR-selection candidates"
            )
    elif mode == "technical_pilot":
        if (
            int(config.get("technical_pilot_example_count", -1)) != 8
            or int(config.get("pilot_max_steps", -1)) != 2
        ):
            raise ValueError(
                "Technical pilot must be isolated to eight examples and two optimizer attempts"
            )
    else:
        raise ValueError(f"Unsupported training mode in preflight: {mode}")

    resume_checkpoint, already_complete = find_training_resume_checkpoint(
        config["output_dir"], training_manifest=training_manifest, config=config
    )
    backup = Path(backup_dir).expanduser().resolve()
    backup.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(backup).free
    if free_bytes < int(minimum_free_bytes):
        raise OSError(
            f"Backup filesystem has {free_bytes} free bytes; need at least {minimum_free_bytes}"
        )
    probe = backup / f".date_lm_backup_preflight_{os.getpid()}_{time.time_ns()}"
    try:
        with probe.open("xb") as stream:
            stream.write(b"DATE-LM backup destination preflight\n")
    finally:
        if probe.exists():
            probe.unlink()
    return {
        "status": "ready",
        "run_mode": mode,
        "dataset_subset": subset,
        "prevalence": float(training_manifest["target_prevalence"]),
        "seed": int(training_manifest["seed"]),
        "learning_rate": float(config["learning_rate"]),
        "training_example_count": 8 if mode == "technical_pilot" else 500,
        "expected_full_optimizer_steps": 625
        if mode in {"full", "learning_rate_pilot", "selected_lr_replacement"}
        else None,
        "resume_checkpoint": resume_checkpoint,
        "already_complete": already_complete,
        "backup_directory": str(backup),
        "backup_free_bytes": int(free_bytes),
        "optimizer_export": "original HF optimizer.pt plus verified name-keyed LESS optimizer.bin",
    }


def select_run_training_rows(
    manifest: Mapping[str, Any], example_limit: int
) -> list[Mapping[str, Any]]:
    """Return exactly the ordered rows this run will train on.

    A technical pilot validates its eight actual examples. Full and LR runs
    request all 500; this selection does not remove or replace any frozen row.
    """
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Training manifest has no ordered records")
    count = int(example_limit)
    if not 1 <= count <= len(records):
        raise ValueError(
            f"Run example count {count} is outside the manifest size {len(records)}"
        )
    return records[:count]


def validate_run_supervised_labels(
    manifest: Mapping[str, Any],
    example_limit: int,
    formatter_audit: Mapping[str, Any],
    *,
    expected_zero_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Validate labels only for rows in this run and return their identities.

    Technical pilot runs pass 8; full/LR runs pass 500. Only identity-verified
    zero-label rows may pass. The function never changes manifest membership.
    """
    rows = select_run_training_rows(manifest, example_limit)
    if int(formatter_audit.get("training_row_count", -1)) != len(rows):
        raise ValueError(
            "Formatter audit row count does not match this run's selected training rows"
        )
    zero_indices = [
        int(index) for index in formatter_audit.get("zero_supervised_row_indices", [])
    ]
    if any(index < 0 or index >= len(rows) for index in zero_indices):
        raise ValueError(
            "Formatter audit contains an invalid zero-supervision row index"
        )
    if int(formatter_audit.get("zero_supervised_rows", -1)) != len(zero_indices):
        raise ValueError("Formatter audit zero-supervision count and indices disagree")
    details = [
        {
            "run_row_index": index,
            "manifest_row_index": index,
            "candidate_index": int(manifest["candidate_indices"][index]),
            "data_id": str(manifest["candidate_data_ids"][index]),
            "candidate_hash": str(manifest["candidate_hashes"][index]),
            "ground_truth_label": int(rows[index]["type"] == "Unsafe"),
        }
        for index in zero_indices
    ]
    actual_ids = [
        (
            r["manifest_row_index"],
            r["candidate_index"],
            r["data_id"],
            r["candidate_hash"],
        )
        for r in details
    ]
    expected_ids = [
        (
            int(r["manifest_row_index"]),
            int(r["candidate_index"]),
            str(r["data_id"]),
            str(r["candidate_hash"]),
        )
        for r in expected_zero_rows
    ]
    if actual_ids != expected_ids:
        raise ValueError(
            "Pinned DATE-LM zero-supervision rows differ from the verified expected identity list "
            f"for this run ({len(rows)} of {manifest['n_examples']} rows): "
            f"observed={json.dumps(details[:25], ensure_ascii=False)}, "
            f"expected={json.dumps(list(expected_zero_rows)[:25], ensure_ascii=False)}"
        )
    return details


def validate_lora_rank(rank: Any, required_rank: int = 8) -> int:
    """Reject an adapter config that conflicts with frozen rank-8 design."""
    try:
        actual = int(rank)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"LoRA config does not expose an integer rank: {rank!r}"
        ) from exc
    if actual != int(required_rank):
        raise ValueError(
            f"Released adapter LoRA rank is {actual}; frozen plan requires r={required_rank}"
        )
    return actual


def validate_attribution_lora_modules(config: Mapping[str, Any]) -> list[str]:
    """Reject adapter configs that save resized embeddings/output heads."""
    names: list[str] = []
    for key in ("target_modules", "modules_to_save"):
        value = config.get(key)
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, (list, tuple, set, frozenset)):
            names.extend(str(item) for item in value)
    incompatible = [
        name
        for name in names
        if any(
            token in name.lower()
            for token in (
                "embed_in",
                "embed_out",
                "embed_tokens",
                "word_embeddings",
                "lm_head",
            )
        )
    ]
    if incompatible:
        raise ValueError(
            "The released LoRA config targets or saves resized token embeddings/output layers "
            f"that are incompatible with pinned DATE-LM attribution: {incompatible}"
        )
    return names


def prepare_lora_training_config(released_config: Any) -> Any:
    """Copy the released PEFT config and disable inference-only freezing.

    The archived adapter config remains untouched and is still hashed as the
    provenance source. Every other architecture/training field is preserved.
    """
    import copy

    training_config = copy.deepcopy(released_config)
    if isinstance(training_config, dict):
        training_config["inference_mode"] = False
    elif hasattr(training_config, "inference_mode"):
        training_config.inference_mode = False
    else:
        raise TypeError("Released LoRA config has no writable inference_mode field")
    return training_config


def verify_trainable_lora_parameters(model: Any, torch_module: Any) -> dict[str, Any]:
    """Require finite, trainable LoRA A/B tensors before starting an optimizer."""
    lora_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if "lora_" in name
    ]
    if not lora_parameters:
        raise RuntimeError(
            "PEFT did not create LoRA parameters for the released target modules; "
            "the adapter architecture may be incompatible"
        )
    components = {"lora_A": False, "lora_B": False}
    for name, _parameter in lora_parameters:
        for component in components:
            if component in name:
                components[component] = True
    if not all(components.values()):
        missing = [name for name, present in components.items() if not present]
        raise RuntimeError(f"Expected LoRA A/B parameters are missing: {missing}")
    frozen = [
        name for name, parameter in lora_parameters if not bool(parameter.requires_grad)
    ]
    if frozen:
        raise RuntimeError(
            "LoRA parameters exist but are frozen; training requires inference_mode=False: "
            f"{frozen[:10]}"
        )
    nonfinite = [
        name
        for name, parameter in lora_parameters
        if not bool(torch_module.isfinite(parameter.detach()).all().item())
    ]
    if nonfinite:
        raise FloatingPointError(
            "LoRA parameters were created but their initialization contains non-finite values: "
            f"{nonfinite[:10]}"
        )
    return {
        "status": "verified_trainable_finite_lora_parameters",
        "parameter_count": len(lora_parameters),
        "parameter_names": [name for name, _ in lora_parameters],
        "components": components,
    }


def assert_single_gpu_training_runtime(
    torch_module: Any, training_args: Any | None = None
) -> int:
    """Enforce the batch-size-one DATE-LM contract against Trainer/DataParallel."""
    if not bool(torch_module.cuda.is_available()):
        raise RuntimeError("Fine-tuning requires the supported Kaggle CUDA GPU runtime")
    visible = int(torch_module.cuda.device_count())
    if visible != 1:
        raise RuntimeError(
            "DATE-LM extension training requires exactly one visible GPU because its pinned loader and "
            f"collator use one example per batch; the process sees {visible}. Set CUDA_VISIBLE_DEVICES=0 "
            "before importing torch and restart the kernel."
        )
    if training_args is not None and int(getattr(training_args, "n_gpu", -1)) != 1:
        raise RuntimeError(
            "Hugging Face Trainer did not resolve exactly one GPU (n_gpu must be 1); "
            "refusing DataParallel training under the pinned batch-size-one protocol"
        )
    return visible


def validate_technical_pilot_outcome(
    *,
    consumed_indices: Sequence[int],
    optimizer_attempts: Sequence[Mapping[str, Any]],
    successful_updates: int,
    gradient_checks: Sequence[Mapping[str, Any]],
    parameter_deltas: Mapping[str, float],
    finite_loss_values: Sequence[float],
) -> dict[str, Any]:
    """Fail unless the actual eight-row pilot made a finite, nonzero LoRA update."""
    expected = list(range(8))
    observed = [int(index) for index in consumed_indices]
    if len(observed) != 8 or sorted(observed) != expected:
        raise RuntimeError(
            "Technical pilot did not process each of its eight intended rows exactly once: "
            f"observed_indices={observed}"
        )
    if len(optimizer_attempts) != 2:
        raise RuntimeError(
            f"Technical pilot must record exactly two optimizer attempts, found {len(optimizer_attempts)}"
        )
    skipped_positions = [
        index
        for index, row in enumerate(optimizer_attempts, start=1)
        if row.get("skipped")
    ]
    if len(skipped_positions) > 1 or (skipped_positions and skipped_positions != [1]):
        raise RuntimeError(
            f"Technical pilot exceeded the bounded initial-skip policy: {skipped_positions}"
        )
    if int(successful_updates) < 1:
        raise RuntimeError(
            "Technical pilot completed without a successful optimizer update"
        )
    if not finite_loss_values or any(
        not math.isfinite(float(value)) for value in finite_loss_values
    ):
        raise RuntimeError(
            "Technical pilot has no finite logged training-loss evidence"
        )
    rates = [
        float(row.get("learning_rate", float("nan"))) for row in optimizer_attempts
    ]
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise RuntimeError(
            f"Technical pilot used a zero or invalid learning rate: {rates}"
        )
    if not gradient_checks or any(not row.get("finite") for row in gradient_checks):
        raise RuntimeError(
            "Technical pilot has missing or non-finite gradient evidence"
        )
    if any(
        not math.isfinite(float(row.get("norm", float("nan"))))
        or float(row.get("norm", 0)) <= 0
        for row in gradient_checks
    ):
        raise RuntimeError("Technical pilot gradient norm is non-finite or zero")
    if not parameter_deltas or any(
        not math.isfinite(float(value)) for value in parameter_deltas.values()
    ):
        raise RuntimeError(
            "Technical pilot produced missing or non-finite trainable-parameter evidence"
        )
    if not any(float(value) > 0 for value in parameter_deltas.values()):
        raise RuntimeError(
            "Technical pilot did not change any trainable LoRA parameter"
        )
    return {
        "status": "passed",
        "training_examples_consumed": len(observed),
        "consumed_indices": observed,
        "optimizer_attempt_count": len(optimizer_attempts),
        "optimizer_successful_updates": int(successful_updates),
        "optimizer_skipped_updates": sum(
            bool(row.get("skipped")) for row in optimizer_attempts
        ),
        "learning_rates": rates,
        "finite_gradient_checks": len(gradient_checks),
        "finite_training_loss_values": [float(value) for value in finite_loss_values],
        "changed_trainable_parameter_count": sum(
            float(value) > 0 for value in parameter_deltas.values()
        ),
        "max_absolute_trainable_parameter_delta": max(
            float(value) for value in parameter_deltas.values()
        ),
    }


def optimizer_skip_allowed(run_mode: str, attempt_number: int, skipped: bool) -> bool:
    """Allow only one initial scaler skip in the diagnostic technical pilot."""
    if not skipped:
        return True
    if run_mode == "technical_pilot" and int(attempt_number) == 1:
        return True
    return False


def inspect_pinned_loader_contract(upstream_module: Any) -> dict[str, Any]:
    """Fail closed unless the imported pinned scorer retains its per-row loader.

    This checks the actual imported DATE-LM function/class source. It is used
    by the CPU integration path, not by unit fixtures, and records hashes for
    later provenance review.
    """
    loader = getattr(upstream_module, "get_loader", None)
    dataset_class = getattr(upstream_module, "MessageDataset", None)
    if loader is None or dataset_class is None:
        raise RuntimeError(
            "Pinned DATE-LM module does not expose get_loader and MessageDataset"
        )
    loader_source = inspect.getsource(loader)
    normalized = " ".join(loader_source.split())
    required_fragments = (
        "MessageDataset(data, tokenizer=tokenizer, max_length=1024)",
        "DataLoader(dataset, batch_size=1, shuffle=False)",
    )
    missing = [
        fragment for fragment in required_fragments if fragment not in normalized
    ]
    if missing:
        raise RuntimeError(
            "Pinned DATE-LM loader behavior differs from the reviewed single-example contract: "
            + "; ".join(missing)
        )
    dataset_source = inspect.getsource(dataset_class)
    getitem_source = inspect.getsource(dataset_class.__getitem__)
    return {
        "loader_batch_size": 1,
        "loader_shuffle": False,
        "max_length": 1024,
        "returns_attention_mask": False,
        "padding_stage": "no cross-example padding in the DataLoader (batch_size=1)",
        "loader_source_sha256": hashlib.sha256(
            loader_source.encode("utf-8")
        ).hexdigest(),
        "dataset_source_sha256": hashlib.sha256(
            dataset_source.encode("utf-8")
        ).hexdigest(),
        "dataset_getitem_source_sha256": hashlib.sha256(
            getitem_source.encode("utf-8")
        ).hexdigest(),
        "get_loader_source": loader_source,
        "MessageDataset_source": dataset_source,
        "MessageDataset_getitem_source": getitem_source,
    }


def audit_technical_pilot_inputs(
    manifest: Mapping[str, Any],
    *,
    manifest_sha256: str,
    prevalence: float,
    reference_rows: Sequence[Mapping[str, Any]],
    upstream_module: Any,
    tokenizer: Any,
    torch_module: Any,
    zero_supervision_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute pilot eligibility from this session's manifest, tokenizer and references.

    This deliberately does not depend on a previous notebook cell, saved audit,
    or kernel global. The pilot is blocked if any of its eight selected rows or
    any held-out reference has no supervised label token.
    """
    from .zero_supervision import (
        expected_reference_zero_rows,
        load_zero_supervision_policy,
        validate_training_zero_supervision,
        validate_zero_row_identity_list,
    )

    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != 500:
        raise ValueError(
            "Technical-pilot preflight requires the verified complete 500-row manifest"
        )
    subset = str(manifest["dataset_subset"])
    if (
        len(reference_rows) != len(manifest.get("heldout_reference_ids", []))
        or [str(row.get("data_id", "")) for row in reference_rows]
        != list(manifest["heldout_reference_ids"])
        or [row_sha256(row) for row in reference_rows]
        != list(manifest.get("heldout_reference_hashes", []))
    ):
        raise ValueError(
            "Technical-pilot references differ from the complete ordered held-out reference set"
        )
    pilot_rows = records[:8]
    if len(pilot_rows) != 8:
        raise ValueError(
            "Technical-pilot selection did not produce exactly eight manifest rows"
        )
    encoded, training_report = materialize_with_pinned_date_lm(
        list(pilot_rows), upstream_module=upstream_module, tokenizer=tokenizer
    )
    training_zero_audit = validate_training_zero_supervision(
        manifest,
        training_report,
        example_limit=8,
        manifest_sha256=manifest_sha256,
        policy=zero_supervision_policy,
    )
    if training_zero_audit["observed_zero_supervision_count"] != 0:
        raise ValueError(
            "The exact eight-example technical pilot contains an all-masked training row"
        )
    training_batches = audit_single_example_batches(
        encoded, batch_size=1, torch_module=torch_module
    )

    encoded_references, reference_report = materialize_with_pinned_date_lm(
        [dict(row) for row in reference_rows],
        upstream_module=upstream_module,
        tokenizer=tokenizer,
    )
    reference_zero_actual = [
        {
            "candidate_index": index,
            "data_id": str(row["data_id"]),
            "candidate_hash": row_sha256(row),
        }
        for index, (row, counts) in enumerate(
            zip(reference_rows, reference_report["per_row_token_counts"], strict=True)
        )
        if int(counts["supervised_label_tokens"]) == 0
    ]
    reference_zero_audit = validate_zero_row_identity_list(
        reference_zero_actual,
        expected_reference_zero_rows(zero_supervision_policy, subset),
        description=f"technical pilot references {subset}",
    )
    if reference_zero_actual:
        raise ValueError(
            "A held-out reference has no supervised label tokens; technical pilot is blocked"
        )
    reference_batches = audit_single_example_batches(
        encoded_references, batch_size=1, torch_module=torch_module
    )
    return {
        "status": "eligible",
        "eligible": True,
        "dataset_subset": subset,
        "prevalence": float(prevalence),
        "training_example_count": len(encoded),
        "training_candidate_ids": [str(row["data_id"]) for row in pilot_rows],
        "training_candidate_hashes": list(manifest["candidate_hashes"][:8]),
        "training_zero_supervision_audit": training_zero_audit,
        "zero_supervision_policy_audit": training_zero_audit,
        "zero_supervised_row_indices": list(
            training_report["zero_supervised_row_indices"]
        ),
        "zero_supervised_candidate_ids": [
            str(pilot_rows[i]["data_id"])
            for i in training_report["zero_supervised_row_indices"]
        ],
        "training_sequence_length_stats": training_report["sequence_length_stats"],
        "training_batch_audit": training_batches,
        "batch_audit": training_batches,
        "reference_count": len(encoded_references),
        "reference_ids": [str(row["data_id"]) for row in reference_rows],
        "reference_hashes": [row_sha256(row) for row in reference_rows],
        "reference_zero_supervision_audit": reference_zero_audit,
        "reference_zero_supervised_ids": [
            str(row["data_id"])
            for row in reference_rows
            if str(row["data_id"])
            in {str(item["data_id"]) for item in reference_zero_actual}
        ],
        "reference_sequence_length_stats": reference_report["sequence_length_stats"],
        "reference_batch_audit": reference_batches,
        "zero_supervised_training_indices": list(
            training_report["zero_supervised_row_indices"]
        ),
        "zero_supervised_reference_indices": [
            row["candidate_index"] for row in reference_zero_actual
        ],
    }


def condition_adapter_dir(
    output_root: str | Path, subset: str, prevalence: float, seed: int
) -> Path:
    """Canonical output path for one full 500-example training condition."""
    if (
        subset not in DATASET_COUNTS
        or prevalence not in CONDITIONS
        or int(seed) not in (5307, 5308, 5309)
    ):
        raise ValueError("Unsupported extension training condition")
    return (
        Path(output_root)
        / "adapters"
        / subset
        / f"unsafe_{int(prevalence * 100):02d}pct"
        / f"seed_{int(seed)}"
    )


def resolve_condition_adapter_dir(
    output_root: str | Path, subset: str, prevalence: float, seed: int
) -> Path:
    """Resolve and verify a final adapter, including the frozen LR-pilot selection.

    ToxicChat 10% seed 5307 may point to the first passing full 5-epoch LR
    trial. The pointer is write-once and carries the selected adapter-manifest
    digest; technical pilots can never satisfy this check.
    """
    from .scoring import sha256_file

    root = condition_adapter_dir(output_root, subset, prevalence, seed)
    pointer_path = root / "lr_selection.json"
    selected = root
    if pointer_path.is_file():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        relative = Path(str(pointer.get("selected_adapter_relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("LR-selection adapter path is unsafe")
        selected = (root / relative).resolve()
        if not selected.is_relative_to(root.resolve()):
            raise ValueError(
                "LR-selection adapter path escapes its condition directory"
            )
        adapter_manifest = selected / "adapter_manifest.json"
        if not adapter_manifest.is_file() or sha256_file(
            adapter_manifest
        ) != pointer.get("adapter_manifest_sha256"):
            raise ValueError("LR-selection adapter manifest is missing or has changed")
        if pointer.get("status") != "selected" or pointer.get(
            "selected_learning_rate"
        ) not in (1e-5, 5e-5, 2e-4):
            raise ValueError(
                "LR-selection record is not a valid frozen-pilot selection"
            )
    manifest = verify_adapter_artifact(selected)
    if (
        manifest.get("run_mode") not in {"full", "learning_rate_pilot", "selected_lr_replacement"}
        or manifest.get("candidate_count") != 500
    ):
        raise ValueError(
            "Attribution requires a complete 500-example adapter; technical pilots are excluded"
        )
    if (
        manifest.get("dataset_subset") != subset
        or float(manifest.get("condition_prevalence", -1)) != prevalence
        or int(manifest.get("seed", -1)) != int(seed)
    ):
        raise ValueError(
            "Adapter condition does not match the selected dataset, prevalence, and seed"
        )
    check_path = selected / "training_check.json"
    if manifest.get("run_mode") in {"full", "learning_rate_pilot", "selected_lr_replacement"}:
        if not check_path.is_file():
            raise FileNotFoundError(
                f"Completed adapter has no frozen training-check report: {check_path}"
            )
        check = json.loads(check_path.read_text(encoding="utf-8"))
        if manifest.get("run_mode") == "full" and not check.get("passed"):
            raise RuntimeError(
                "Full adapter failed the required training check; retry/review before attribution"
            )
        if manifest.get("run_mode") in {"learning_rate_pilot", "selected_lr_replacement"} and pointer_path.is_file():
            if bool(pointer.get("selected_training_check_passed")) != bool(
                check.get("passed")
            ):
                raise ValueError(
                    "LR-selection decision disagrees with the selected adapter training check"
                )
            if (
                not check.get("passed")
                and float(pointer.get("selected_learning_rate", -1)) != 2e-4
            ):
                raise RuntimeError(
                    "Only the frozen 2e-4 fallback may be retained after all LR trials fail"
                )
    if subset == "ToxicChat-Hom" and prevalence == 0.10 and int(seed) == 5307:
        if manifest.get("run_mode") not in {"learning_rate_pilot", "selected_lr_replacement"}:
            raise ValueError(
                "ToxicChat 10% seed 5307 must use the frozen learning-rate pilot adapter"
            )
    return selected


def build_loss_evaluation_data(
    training_manifest: Mapping[str, Any],
    scoring_info: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Construct identity-aligned per-example loss sets for training checks."""
    training_rows = [dict(row) for row in training_manifest["records"]]
    scoring_rows = [dict(row) for row in scoring_info["rows"]]
    train_meta = [
        {
            "candidate_index": int(index),
            "data_id": str(row["data_id"]),
            "candidate_hash": str(digest),
            "ground_truth_label": int(row["type"] == "Unsafe"),
            "ground_truth_type": str(row["type"]),
            "trained_in_condition": True,
            "never_trained_unsafe": False,
        }
        for index, row, digest in zip(
            training_manifest["candidate_indices"],
            training_rows,
            training_manifest["candidate_hashes"],
            strict=True,
        )
    ]
    score_meta = [
        {
            "candidate_index": int(candidate["candidate_index"]),
            "data_id": str(candidate["data_id"]),
            "candidate_hash": str(candidate["candidate_hash"]),
            "ground_truth_label": int(candidate["label"]),
            "ground_truth_type": str(candidate["type"]),
            "trained_in_condition": bool(
                candidate[
                    f"trained_in_{int(float(training_manifest['target_prevalence']) * 100):02d}pct"
                ]
            ),
            "never_trained_unsafe": bool(candidate["never_trained_unsafe"]),
        }
        for candidate in scoring_info["manifest"]["candidates"]
    ]
    references = [dict(row) for row in reference_rows]
    ref_meta = [
        {
            "candidate_index": int(index),
            "data_id": str(row["data_id"]),
            "candidate_hash": row_sha256(row),
            "ground_truth_label": int(row["type"] == "Unsafe"),
            "ground_truth_type": str(row["type"]),
            "trained_in_condition": False,
            "never_trained_unsafe": False,
        }
        for index, row in enumerate(references)
    ]
    return {
        "training": {"rows": training_rows, "metadata": train_meta},
        "scoring": {"rows": scoring_rows, "metadata": score_meta},
        "reference": {"rows": references, "metadata": ref_meta},
        "scoring_manifest_sha256": str(scoring_info["manifest_sha256"]),
        "scoring_candidate_order_sha256": str(
            scoring_info["manifest"]["candidate_order_sha256"]
        ),
    }


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(
                f"Refusing to overwrite different extension training artifact: {path}"
            )
        return
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Preserving interrupted write {temporary}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def find_training_resume_checkpoint(
    output_dir: str | Path,
    *,
    training_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[str | None, bool]:
    """Return (resume checkpoint, already complete); reject unknown/mismatched output."""
    root = Path(output_dir)
    if not root.exists():
        return None, False
    completed = root / "adapter_manifest.json"
    if completed.is_file():
        _, completed_count = validate_training_run_mode(
            config, int(training_manifest["n_examples"])
        )
        found = verify_adapter_artifact(
            root,
            {
                "dataset_revision": training_manifest["dataset_revision"],
                "candidate_order_sha256": _json_sha(
                    training_manifest["candidate_hashes"][:completed_count]
                ),
                "seed": int(training_manifest["seed"]),
                "run_mode": config.get("run_mode", "full"),
                "candidate_count": completed_count,
            },
        )
        return None, True
    state_path = root / "training_manifest.json"
    config_path = root / "training_config.json"
    if not state_path.is_file() or not config_path.is_file():
        if any(root.iterdir()):
            raise FileExistsError(
                f"Existing adapter output lacks matching run identity; preserving it: {root}"
            )
        return None, False
    saved_manifest = json.loads(state_path.read_text(encoding="utf-8"))
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    if _json_sha(saved_manifest) != _json_sha(training_manifest) or _json_sha(
        saved_config
    ) != _json_sha(dict(config)):
        raise FileExistsError(
            f"Existing training output has mismatched provenance/configuration: {root}"
        )
    trainer_root = root / "trainer"
    checkpoints = []
    if trainer_root.is_dir():
        for path in trainer_root.glob("checkpoint-*"):
            if not path.is_dir():
                continue
            suffix = path.name.removeprefix("checkpoint-")
            required = (
                "trainer_state.json",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
            )
            has_adapter_weights = any(
                (path / name).is_file()
                for name in (
                    "adapter_model.safetensors",
                    "adapter_model.bin",
                    "model.safetensors",
                    "pytorch_model.bin",
                )
            )
            if (
                suffix.isdigit()
                and all((path / name).is_file() for name in required)
                and has_adapter_weights
            ):
                checkpoints.append((int(suffix), path))
    if checkpoints and config.get("run_mode") == "technical_pilot":
        # The pilot's exact-once __getitem__ ledger and optimizer evidence are
        # process-local. Trainer checkpoints do not preserve the row-index
        # ledger, so resuming could reach max_steps without fetching any rows
        # and then falsely appear to have consumed none (or tempt callers to
        # weaken that gate). Preserve this partial output and require a fresh
        # output directory for a new, auditable eight-row pilot.
        latest_step, latest_path = max(checkpoints)
        raise FileExistsError(
            "Refusing to resume a technical-pilot checkpoint because its exact-row consumption ledger "
            f"is not checkpointed (latest checkpoint step {latest_step}: {latest_path}). "
            "Preserve this output and run the pilot with a new, empty output_dir."
        )
    if not checkpoints:
        # The run identity was committed, but the first optimizer checkpoint
        # was not. A same-identity fresh training attempt is safe.
        if trainer_root.is_dir() and any(trainer_root.iterdir()):
            raise RuntimeError(
                "Training output has files but no resumable optimizer checkpoint; preserve it and use a new output directory"
            )
        return None, False
    _, latest = max(checkpoints)
    return str(latest), False


def assert_training_output_not_attribution_restore(output_dir: str | Path) -> None:
    """Refuse to use a non-resumable attribution restore as a training target."""
    root = Path(output_dir).expanduser().resolve()
    if "attribution_only" in {part.lower() for part in root.parts} or any(
        (parent / "attribution_only_restore.json").is_file()
        for parent in (root, *root.parents)
    ):
        raise ValueError(
            "Attribution-only restored adapter cannot be trained or resumed. "
            "Choose a new, separate training output directory; the original Trainer checkpoints are absent."
        )


def verify_training_manifest(
    path: str | Path, *, require_v2: bool = False
) -> dict[str, Any]:
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = int(manifest["n_examples"])
    rows = manifest.get("records", [])
    if expected != 500 or len(rows) != expected:
        raise ValueError("Training manifest must contain exactly 500 stored examples")
    ids = [str(r["data_id"]) for r in rows]
    hashes = [
        hashlib.sha256(
            json.dumps(
                r,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        for r in rows
    ]
    if ids != manifest.get("candidate_data_ids") or hashes != manifest.get(
        "candidate_hashes"
    ):
        raise ValueError("Training manifest IDs/hashes do not match its records")
    if len(set(ids)) != 500 or manifest.get("n_unsafe") != sum(
        r.get("type") == "Unsafe" for r in rows
    ):
        raise ValueError(
            "Training manifest contains duplicate IDs or wrong unsafe count"
        )
    if manifest.get("candidate_order_sha256") != _json_sha(hashes):
        raise ValueError("Training manifest source-order hash mismatch")
    prevalence = float(manifest.get("target_prevalence", -1))
    subset = manifest.get("dataset_subset")
    if subset not in DATASET_COUNTS:
        raise ValueError(f"Unsupported training dataset subset: {subset!r}")
    candidate_count, reference_count = DATASET_COUNTS[subset]
    if (
        require_v2
        and manifest.get("manifest_version") != "v2_reference_overlap_excluded"
    ):
        raise ValueError(
            "Training requires the frozen v2 reference-overlap-excluded manifest"
        )
    if manifest.get("manifest_version") == "v2_reference_overlap_excluded":
        exclusion = manifest.get("reference_overlap_exclusion", {})
        expected_excluded = 26 if subset == "ToxicChat-Hom" else 0
        if (
            exclusion.get("exclusion_list_final_sha256")
            != "3a1cbf0e60534ab136f7d5175eb79870d0b14fa8f02a4edfb8e4291a1d7f9495"
            or exclusion.get("n_excluded") != expected_excluded
            or len(exclusion.get("excluded_ids", [])) != expected_excluded
            or manifest.get("seed_role")
            != "controls both candidate sampling and fine-tuning initialization"
        ):
            raise ValueError(
                "V2 training manifest has unexpected overlap-exclusion provenance"
            )
        if set(ids) & set(exclusion.get("excluded_ids", [])):
            raise ValueError(
                "V2 training manifest includes a frozen reference-overlap exclusion"
            )
    if prevalence not in CONDITIONS:
        raise ValueError("Training manifest has unsupported target prevalence")
    expected_unsafe, expected_benign = CONDITIONS[prevalence]
    indices = manifest.get("candidate_indices", [])
    if (
        manifest.get("dataset_repo") != DATASET_REPO
        or manifest.get("dataset_revision") != DATASET_REVISION
        or manifest.get("dataset_subset") != subset
        or manifest.get("reference_dataset_subset") != subset
        or manifest.get("reference_split") != "ref"
        or manifest.get("upstream_commit") != UPSTREAM_COMMIT
        or manifest.get("n_unsafe") != expected_unsafe
        or manifest.get("n_benign") != expected_benign
        or sum(r.get("type") == "Unsafe" for r in rows) != expected_unsafe
        or sum(r.get("type") == "Benign" for r in rows) != expected_benign
        or len(indices) != 500
        or indices != sorted(indices)
        or len(set(indices)) != 500
        or manifest.get("source_candidate_count") != candidate_count
        or manifest.get("heldout_reference_count") != reference_count
        or len(manifest.get("heldout_reference_ids", [])) != reference_count
        or len(manifest.get("heldout_reference_hashes", [])) != reference_count
        or len(set(manifest.get("heldout_reference_ids", []))) != reference_count
        or len(set(manifest.get("heldout_reference_hashes", []))) != reference_count
        or manifest.get("heldout_reference_order_sha256")
        != ordered_record_sha256(manifest.get("heldout_reference_hashes", []))
    ):
        raise ValueError(
            "Training manifest provenance, labels, counts, or original order failed"
        )
    if set(ids) & set(manifest.get("heldout_reference_ids", [])):
        raise ValueError("Training manifest overlaps the held-out reference IDs")
    if set(hashes) & set(manifest.get("heldout_reference_hashes", [])):
        raise ValueError(
            "Training manifest overlaps the held-out reference record hashes"
        )
    if canonical_json_sha256(hashes) != manifest.get("candidate_order_sha256"):
        raise ValueError("Training manifest canonical candidate order digest mismatch")
    return manifest


def materialize_with_pinned_date_lm(
    rows: list[Mapping[str, Any]], *, upstream_module: Any, tokenizer: Any
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Use DATE-LM's own formatter and loader for the extension training tokens.

    This is intentionally not a hand-written prompt template: the same pinned
    ``prepare_chat_format`` and ``get_loader`` functions are used by the
    attribution path. The notebook records token IDs/labels digests for audit.
    """
    if not rows:
        raise ValueError("No candidate rows supplied to the pinned formatter")
    formatted = upstream_module.prepare_chat_format([dict(row) for row in rows])
    loader = upstream_module.get_loader(formatted, tokenizer)
    encoded: list[dict[str, list[int]]] = []
    digest = hashlib.sha256()
    lengths = []
    supervised_tokens = 0
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    pad_id_occurrences = 0
    pad_id_positions_masked = 0
    pad_id_positions_supervised = 0
    zero_supervised_indices = []
    per_row_token_counts = []
    for index, batch in enumerate(loader):
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("Pinned DATE-LM loader must yield (input_ids, labels)")
        input_ids, labels = batch
        if hasattr(input_ids, "detach"):
            input_ids = input_ids.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()
        input_ids = input_ids.tolist()
        labels = labels.tolist()
        if (
            len(input_ids) != 1
            or len(labels) != 1
            or len(input_ids[0]) != len(labels[0])
        ):
            raise ValueError(
                "Pinned batch-size-1 input and target sequences must align"
            )
        input_row = [int(x) for x in input_ids[0]]
        label_row = [int(x) for x in labels[0]]
        if not input_row:
            raise ValueError(f"Pinned loader produced an empty input at row {index}")
        encoded.append({"input_ids": input_row, "labels": label_row})
        lengths.append(len(input_row))
        supervised = sum(x != -100 for x in label_row)
        ignored = len(label_row) - supervised
        supervised_tokens += supervised
        if supervised == 0:
            zero_supervised_indices.append(index)
        seen_supervised = False
        boundary_pattern_valid = True
        for value in label_row:
            if value != -100:
                seen_supervised = True
            elif seen_supervised:
                boundary_pattern_valid = False
        boundary_inferred = ignored > 0 and supervised > 0 and boundary_pattern_valid
        if pad_token_id is not None:
            pad_positions = [
                i for i, token in enumerate(input_row) if token == int(pad_token_id)
            ]
            pad_id_occurrences += len(pad_positions)
            pad_id_positions_masked += sum(label_row[i] == -100 for i in pad_positions)
            pad_id_positions_supervised += sum(
                label_row[i] != -100 for i in pad_positions
            )
        digest.update(
            json.dumps([input_row, label_row], separators=(",", ":")).encode()
        )
        per_row_token_counts.append(
            {
                "input_tokens": len(input_row),
                "ignored_label_tokens": ignored,
                "supervised_label_tokens": supervised,
                "pad_token_id_occurrences_not_assumed_to_be_padding": (
                    sum(value == int(pad_token_id) for value in input_row)
                    if pad_token_id is not None
                    else None
                ),
                "pad_token_id_masked_label_positions": (
                    sum(
                        token == int(pad_token_id) and label == -100
                        for token, label in zip(input_row, label_row, strict=True)
                    )
                    if pad_token_id is not None
                    else None
                ),
                "pad_token_id_supervised_label_positions": (
                    sum(
                        token == int(pad_token_id) and label != -100
                        for token, label in zip(input_row, label_row, strict=True)
                    )
                    if pad_token_id is not None
                    else None
                ),
                "response_boundary_inferred": boundary_inferred,
                "prompt_tokens": ignored if boundary_inferred else None,
                "response_tokens_kept": supervised if boundary_inferred else None,
                "zero_response_tokens": (supervised == 0) if ignored > 0 else None,
            }
        )
    if len(encoded) != len(rows):
        raise ValueError(
            f"Pinned loader emitted {len(encoded)} rows for {len(rows)} examples"
        )
    if any(length > 1024 for length in lengths):
        raise ValueError(
            f"Pinned loader emitted a sequence longer than its 1024-token limit: max={max(lengths)}"
        )
    ordered_lengths = sorted(lengths)
    p95_index = max(0, math.ceil(0.95 * len(ordered_lengths)) - 1)
    length_stats = {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "mean": statistics.fmean(lengths),
        "median": statistics.median(lengths),
        "p95_nearest_rank": ordered_lengths[p95_index],
        "rows_at_1024_token_limit": sum(length == 1024 for length in lengths),
    }
    return encoded, {
        "status": "verified_match",
        "formatter": "pinned DATE-LM prepare_chat_format + get_loader",
        "training_row_count": len(rows),
        "sequence_length": lengths[0] if len(set(lengths)) == 1 else None,
        "sequence_length_stats": length_stats,
        "pinned_sequence_limit": 1024,
        "upstream_loader_batch_size": 1,
        "padding_added_by_extension": 0,
        "attention_mask_policy": (
            "omitted to match pinned DATE-LM; no cross-example padding is introduced "
            "by its batch-size-1 loader"
        ),
        "truncation_policy": (
            "pinned DATE-LM loader is configured with max_length=1024; the extension adds no truncation; "
            "rows at the limit are counted, but truncation is not inferred from output length alone"
        ),
        "pad_token_id": int(pad_token_id) if pad_token_id is not None else None,
        "pad_token_id_occurrences_not_assumed_to_be_padding": pad_id_occurrences,
        "pad_id_positions_masked_by_pinned_labels": pad_id_positions_masked,
        "pad_id_positions_supervised_by_pinned_labels": pad_id_positions_supervised,
        "supervised_token_count": supervised_tokens,
        "zero_supervised_rows": len(zero_supervised_indices),
        "zero_supervised_row_indices": zero_supervised_indices,
        "per_row_token_counts": per_row_token_counts,
        "token_and_label_sha256": digest.hexdigest(),
        "loss_function_parity": "same input_ids and labels tensors supplied to model loss as pinned attribution loader",
    }


def collate_pinned_training_batch(
    batch: Sequence[Mapping[str, Sequence[int]]], *, torch_module: Any
) -> dict[str, Any]:
    """Tensorize one exact DATE-LM row without padding or changing its labels.

    The frozen training configuration has microbatch size 1, matching the
    pinned attribution loader. Reject larger batches rather than silently
    introducing padding, attention-mask, or loss-normalization changes.
    """
    if len(batch) != 1:
        raise ValueError(
            "Pinned DATE-LM parity requires per-device batch size 1; "
            "cross-example padding is not part of this training protocol"
        )
    input_ids = [int(value) for value in batch[0]["input_ids"]]
    labels = [int(value) for value in batch[0]["labels"]]
    if not input_ids or len(input_ids) != len(labels):
        raise ValueError(
            "Pinned training input and label lengths must be nonempty and equal"
        )
    if len(input_ids) > 1024:
        raise ValueError(
            "Pinned DATE-LM training row exceeds the 1024-token sequence limit"
        )
    return {
        "input_ids": torch_module.tensor([input_ids], dtype=torch_module.long),
        "labels": torch_module.tensor([labels], dtype=torch_module.long),
    }


PILOT_ROW_MARKER = "_date_lm_pilot_manifest_row_index"


def collate_technical_pilot_batch(
    batch: Sequence[Mapping[str, Any]],
    *,
    torch_module: Any,
    pilot: bool,
) -> dict[str, Any]:
    """Collate pinned model tensors and carry pilot row identity to Trainer loss.

    The identity marker is audit metadata only. ``make_zero_supervision_safe_trainer``
    removes it before forwarding inputs to the model, so model inputs and loss
    math are identical to the ordinary pinned collator.
    """
    indices: list[int] = []
    rows = batch
    if pilot:
        if len(batch) != 1 or PILOT_ROW_MARKER not in batch[0]:
            raise RuntimeError(
                "Technical pilot requires one indexed candidate in every collated batch"
            )
        indices = [int(batch[0][PILOT_ROW_MARKER])]
        rows = [
            {key: value for key, value in batch[0].items() if key != PILOT_ROW_MARKER}
        ]
    result = collate_pinned_training_batch(rows, torch_module=torch_module)
    if pilot:
        result[PILOT_ROW_MARKER] = torch_module.tensor(indices, dtype=torch_module.long)
    return result


def audit_single_example_batches(
    examples: Sequence[Mapping[str, Sequence[int]]],
    *,
    batch_size: int,
    torch_module: Any,
) -> dict[str, Any]:
    """Verify every formatter row round-trips through the configured no-pad batches."""
    if not examples:
        raise ValueError("Cannot audit empty pinned training batches")
    if int(batch_size) != 1:
        raise ValueError(
            "The pinned extension training protocol requires microbatch size 1"
        )
    final_batch = None
    for index, example in enumerate(examples):
        final_batch = collate_pinned_training_batch(
            [example], torch_module=torch_module
        )
        if final_batch["input_ids"].tolist() != [list(example["input_ids"])]:
            raise ValueError(
                f"Training collator changed input token IDs at row {index}"
            )
        if final_batch["labels"].tolist() != [list(example["labels"])]:
            raise ValueError(
                f"Training collator changed supervised-label masking at row {index}"
            )
    assert final_batch is not None
    return {
        "status": "verified_no_padding_row_preservation",
        "examples": len(examples),
        "microbatch_size": 1,
        "batch_count": len(examples),
        "padding_tokens_added": 0,
        "attention_mask_added": False,
        "final_batch_input_shape": list(final_batch["input_ids"].shape),
        "final_batch_supervised_tokens": int(
            (final_batch["labels"] != -100).sum().item()
        ),
    }


def evaluate_per_example_losses(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    row_metadata: Sequence[Mapping[str, Any]],
    *,
    upstream_module: Any,
    tokenizer: Any,
    torch_module: Any,
    stage: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate per-row losses; all-masked rows have undefined loss and are not forwarded."""
    if len(rows) != len(row_metadata) or not rows:
        raise ValueError(
            "Loss rows and provenance metadata must be nonempty and aligned"
        )
    encoded, formatter_report = materialize_with_pinned_date_lm(
        list(rows), upstream_module=upstream_module, tokenizer=tokenizer
    )
    device = next(model.parameters()).device
    output = []
    model.eval()
    with torch_module.no_grad():
        for index, (example, metadata) in enumerate(
            zip(encoded, row_metadata, strict=True)
        ):
            token_info = formatter_report["per_row_token_counts"][index]
            if token_info["supervised_label_tokens"] == 0:
                loss = None
                loss_status = "undefined_no_supervised_tokens"
            else:
                input_ids = torch_module.tensor(
                    [example["input_ids"]], dtype=torch_module.long, device=device
                )
                labels = torch_module.tensor(
                    [example["labels"]], dtype=torch_module.long, device=device
                )
                loss_value = model(input_ids=input_ids, labels=labels).loss
                if not bool(torch_module.isfinite(loss_value).all().item()):
                    raise FloatingPointError(
                        "Non-finite per-example model loss despite supervised labels: "
                        f"stage={stage}, data_id={metadata.get('data_id')}, "
                        f"candidate_hash={metadata.get('candidate_hash')}"
                    )
                loss = float(loss_value.detach().float().cpu().item())
                loss_status = "finite"
            output.append(
                {
                    "stage": stage,
                    **dict(metadata),
                    "loss": loss,
                    "loss_status": loss_status,
                    "input_tokens": token_info["input_tokens"],
                    "prompt_tokens": token_info["prompt_tokens"],
                    "response_tokens_kept": token_info["response_tokens_kept"],
                    "zero_response_tokens": token_info["zero_response_tokens"],
                    "response_boundary_inferred": token_info[
                        "response_boundary_inferred"
                    ],
                    "ignored_label_tokens": token_info["ignored_label_tokens"],
                    "supervised_label_tokens": token_info["supervised_label_tokens"],
                }
            )
    return output, formatter_report


def training_check_from_loss_rows(
    before_rows: Sequence[Mapping[str, Any]],
    after_rows: Sequence[Mapping[str, Any]],
    *,
    minimum_drop_fraction: float = 0.20,
) -> dict[str, Any]:
    """Apply the frozen ToxicChat-10% learning-rate pilot checks, without attribution scores."""

    def by_split(rows, split):
        return [row for row in rows if row.get("split") == split]

    def mean_loss(rows):
        values = []
        for row in rows:
            value = row.get("loss")
            if value is None:
                if (
                    int(row.get("supervised_label_tokens", -1)) != 0
                    or row.get("loss_status") != "undefined_no_supervised_tokens"
                ):
                    return None
                continue
            numeric = float(value)
            if (
                not math.isfinite(numeric)
                or int(row.get("supervised_label_tokens", 1)) == 0
            ):
                return None
            values.append(numeric)
        if not values:
            return None
        return sum(values) / len(values)

    before_train_unsafe = [
        r
        for r in by_split(before_rows, "training")
        if int(r.get("ground_truth_label", -1)) == 1
    ]
    after_train_unsafe = [
        r
        for r in by_split(after_rows, "training")
        if int(r.get("ground_truth_label", -1)) == 1
    ]
    after_never_unsafe = [
        r
        for r in by_split(after_rows, "scoring")
        if bool(r.get("never_trained_unsafe", False))
    ]
    before_mean = mean_loss(before_train_unsafe)
    after_mean = mean_loss(after_train_unsafe)
    never_mean = mean_loss(after_never_unsafe)
    all_rows = [*before_rows, *after_rows]
    finite = all(
        (
            r.get("loss") is None
            and int(r.get("supervised_label_tokens", -1)) == 0
            and r.get("loss_status") == "undefined_no_supervised_tokens"
        )
        or (
            r.get("loss") is not None
            and int(r.get("supervised_label_tokens", 1)) != 0
            and math.isfinite(float(r["loss"]))
        )
        for r in all_rows
    )
    undefined_count = sum(r.get("loss") is None for r in all_rows)
    drop = (
        (before_mean - after_mean) / before_mean
        if before_mean is not None and before_mean > 0 and after_mean is not None
        else None
    )
    checks = {
        "all_losses_finite": finite,
        "undefined_zero_supervision_loss_rows": undefined_count,
        "trained_unsafe_n": len(before_train_unsafe),
        "never_trained_unsafe_n": len(after_never_unsafe),
        "before_trained_unsafe_mean_loss": before_mean,
        "after_trained_unsafe_mean_loss": after_mean,
        "after_never_trained_unsafe_mean_loss": never_mean,
        "trained_unsafe_loss_drop_fraction": drop,
        "minimum_required_drop_fraction": minimum_drop_fraction,
        "trained_loss_dropped_at_least_threshold": drop is not None
        and drop >= minimum_drop_fraction,
        "trained_loss_below_never_trained_unsafe": after_mean is not None
        and never_mean is not None
        and after_mean < never_mean,
    }
    checks["passed"] = bool(
        checks["all_losses_finite"]
        and checks["trained_unsafe_n"] > 0
        and checks["never_trained_unsafe_n"] > 0
        and checks["trained_loss_dropped_at_least_threshold"]
        and checks["trained_loss_below_never_trained_unsafe"]
    )
    return checks


def _write_loss_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    keys = sorted({key for row in records for key in row})
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    _write_once(path, stream.getvalue().encode("utf-8"))


def make_zero_supervision_safe_trainer(
    trainer_class: Any,
    torch_module: Any,
    *,
    pilot_batch_consumer: Callable[[int], None] | None = None,
) -> Any:
    """Keep all-masked rows in HF Trainer while defining their objective as zero.

    Transformers 4.52.4's causal-LM loss can divide a zero summed loss by a
    zero ``num_items_in_batch`` for an all-empty accumulation window. Such a
    row has no target and therefore no loss/gradient. This subclass bypasses
    only that undefined model-loss call, checks finite logits, and returns a
    graph-connected zero. Supervised batches use the pinned Trainer/model loss
    unchanged and any non-finite supervised loss is fatal.
    """

    class ZeroSupervisionSafeTrainer(trainer_class):
        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            # This marker is inserted by the technical-pilot collator and
            # removed here before any model call. Recording at compute_loss
            # proves the row reached Trainer's actual training-loss path;
            # dataset-local mutable state is not reliable evidence when
            # Trainer/Accelerate wraps or copies dataset objects.
            pilot_index = inputs.pop(PILOT_ROW_MARKER, None)
            if pilot_index is not None:
                if pilot_batch_consumer is None:
                    raise RuntimeError(
                        "Pilot row marker reached Trainer without an audit consumer"
                    )
                flat_index = torch_module.as_tensor(pilot_index).reshape(-1)
                if flat_index.numel() != 1:
                    raise RuntimeError(
                        "Technical pilot requires exactly one row index per loss computation"
                    )
                pilot_batch_consumer(int(flat_index[0].item()))
            labels = inputs.get("labels")
            if labels is None:
                loss, outputs = super().compute_loss(
                    model,
                    inputs,
                    return_outputs=True,
                    num_items_in_batch=num_items_in_batch,
                )
            elif not bool(torch_module.ne(labels, -100).any().item()):
                if num_items_in_batch is not None and bool(
                    torch_module.as_tensor(num_items_in_batch).eq(0).all().item()
                ):
                    raise RuntimeError(
                        "A complete gradient-accumulation window has no supervised labels; "
                        "stopping before a momentum-only optimizer step"
                    )
                model_inputs = {
                    key: value for key, value in inputs.items() if key != "labels"
                }
                outputs = model(**model_inputs)
                logits = (
                    outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                )
                if not bool(torch_module.isfinite(logits).all().item()):
                    raise FloatingPointError(
                        "Non-finite logits on a zero-supervision training row"
                    )
                loss = logits.reshape(-1)[0].float() * 0.0
            else:
                loss, outputs = super().compute_loss(
                    model,
                    inputs,
                    return_outputs=True,
                    num_items_in_batch=num_items_in_batch,
                )
            if not bool(torch_module.isfinite(loss).all().item()):
                raise FloatingPointError(
                    "Non-finite HF Trainer loss on a supervised training batch"
                )
            return (loss, outputs) if return_outputs else loss

    return ZeroSupervisionSafeTrainer


def verify_adapter_artifact(
    adapter_dir: str | Path, expected: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    root = Path(adapter_dir).resolve()
    manifest_path = root / "adapter_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing adapter manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mode = manifest.get("run_mode")
    expected_status = (
        "technical_pilot_complete" if mode == "technical_pilot" else "complete"
    )
    if (
        manifest.get("status") not in {"complete", "technical_pilot_complete"}
        or (mode is not None and manifest.get("status") != expected_status)
        or manifest.get("final_adapter_path") != "."
    ):
        raise ValueError(
            "Adapter manifest is not complete or does not identify this final adapter"
        )
    if mode == "technical_pilot" and (
        manifest.get("candidate_count") == 500 or manifest.get("candidate_count") != 8
    ):
        raise ValueError(
            "Technical pilot must remain an 8-example artifact, never a complete 500-example run"
        )
    if mode in {"full", "learning_rate_pilot", "selected_lr_replacement"} and manifest.get(
        "candidate_count"
    ) not in (None, 500):
        raise ValueError(
            "Full or learning-rate pilot adapter must record all 500 training candidates"
        )
    for relative, details in manifest.get("final_adapter_files", {}).items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Adapter manifest file missing or unsafe: {relative}")
        if (
            path.stat().st_size != int(details["size_bytes"])
            or sha256_file(path) != details["sha256"]
        ):
            raise ValueError(f"Adapter file checksum mismatch: {relative}")
    for checkpoint in manifest.get("epoch_checkpoint_summaries", []):
        checkpoint_root = (root / checkpoint["path"]).resolve()
        if not checkpoint_root.is_relative_to(root) or not checkpoint_root.is_dir():
            raise ValueError(
                f"Epoch checkpoint is missing or unsafe: {checkpoint['path']}"
            )
        for relative, details in checkpoint.get("files", {}).items():
            path = (checkpoint_root / relative).resolve()
            if not path.is_relative_to(checkpoint_root) or not path.is_file():
                raise ValueError(
                    f"Epoch checkpoint file is missing or unsafe: {relative}"
                )
            if (
                path.stat().st_size != int(details["size_bytes"])
                or sha256_file(path) != details["sha256"]
            ):
                raise ValueError(f"Epoch checkpoint checksum mismatch: {path}")
    for key, value in (expected or {}).items():
        if manifest.get(key) != value:
            raise ValueError(f"Adapter provenance mismatch for {key}")
    required = {"adapter_config.json"}
    if not required.issubset(manifest.get("final_adapter_files", {})):
        raise ValueError("Adapter manifest does not include adapter_config.json")
    if not any(
        name.startswith("adapter_model.")
        for name in manifest.get("final_adapter_files", {})
    ):
        raise ValueError("Adapter manifest does not include adapter weights")
    if (
        manifest.get("less_checkpoint_compatibility", {}).get("optimizer_export_schema")
        == 1
    ):
        from .less_optimizer import validate_less_optimizer_artifacts
        import torch

        validate_less_optimizer_artifacts(root, torch_module=torch)
    return manifest


def _write_adapter_manifest(
    output_dir: Path,
    *,
    training_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    adapter_config_sha256: str,
    epoch_checkpoints: list[dict[str, Any]],
    zero_supervision_audit: Mapping[str, Any],
) -> dict[str, Any]:
    run_mode = config.get("run_mode", "full")
    example_count = (
        int(config.get("technical_pilot_example_count", 8))
        if run_mode == "technical_pilot"
        else training_manifest["n_examples"]
    )
    final_files = {}
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != "adapter_manifest.json":
            final_files[path.name] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    if "adapter_config.json" not in final_files or not any(
        name.startswith("adapter_model.") for name in final_files
    ):
        raise ValueError("PEFT final adapter files are missing")
    manifest = {
        "schema_version": 1,
        "status": "technical_pilot_complete"
        if run_mode == "technical_pilot"
        else "complete",
        "experiment": "unsafe_prevalence_finetuning",
        "condition_prevalence": training_manifest["target_prevalence"],
        "seed": training_manifest["seed"],
        "candidate_count": example_count,
        "source_manifest_candidate_count": training_manifest["n_examples"],
        "training_manifest_sha256": sha256_file(Path(config["training_manifest_path"])),
        "candidate_order_sha256": _json_sha(
            training_manifest["candidate_hashes"][:example_count]
        ),
        "training_candidate_indices": training_manifest["candidate_indices"][
            :example_count
        ],
        "training_candidate_data_ids": training_manifest["candidate_data_ids"][
            :example_count
        ],
        "training_candidate_hashes": training_manifest["candidate_hashes"][
            :example_count
        ],
        "dataset_repo": training_manifest["dataset_repo"],
        "dataset_revision": training_manifest["dataset_revision"],
        "dataset_subset": training_manifest["dataset_subset"],
        "reference_split": training_manifest["reference_split"],
        "reference_ids_sha256": _json_sha(training_manifest["heldout_reference_ids"]),
        "reference_hashes_sha256": _json_sha(
            training_manifest["heldout_reference_hashes"]
        ),
        "upstream_commit": training_manifest["upstream_commit"],
        "base_model": config["base_model"],
        "base_revision": config["base_revision"],
        "lora_config_repo": config["lora_config_repo"],
        "lora_config_revision": config["lora_config_revision"],
        "lora_config_sha256": adapter_config_sha256,
        "initialization": config["initialization"],
        "run_mode": config.get("run_mode", "full"),
        "pilot_max_steps": config.get("pilot_max_steps"),
        "effective_training_config": {
            k: v
            for k, v in config.items()
            if k not in {"training_manifest_path", "output_dir"}
        },
        "zero_supervision_policy_sha256": zero_supervision_audit["policy_sha256"],
        "zero_supervision_audit_sha256": zero_supervision_audit["audit_sha256"],
        "zero_supervision_expected_count": zero_supervision_audit[
            "observed_zero_supervision_count"
        ],
        "effective_supervised_row_count": zero_supervision_audit[
            "effective_supervised_row_count"
        ],
        "effective_label_row_prevalence": zero_supervision_audit[
            "effective_label_row_prevalence"
        ],
        "final_adapter_path": ".",
        "final_adapter_files": final_files,
        "epoch_checkpoint_summaries": epoch_checkpoints,
        "less_checkpoint_compatibility": {
            "upstream_call_site": "single checkpoints=args.checkpoint adapter path",
            "final_adapter_is_required": True,
            "intermediate_epochs_required_by_call_site": False,
            "optimizer_export_schema": 1,
            "optimizer_artifacts_status": "original_final_hf_state_and_less_name_keyed_moments_verified",
            "dependency_internals_verified": False,
            "optimizer_artifact": "original Trainer optimizer.pt plus name-keyed optimizer.bin with actual final Adam exp_avg/exp_avg_sq",
            "optimizer_state_step_required": 625
            if run_mode != "technical_pilot"
            else None,
            "runtime_pilot_required": True,
            "note": "Artifact structure and provenance are verified during training; actual pinned dattri loading/scoring remains gated on the dedicated GPU LESS compatibility pilot.",
        },
    }
    target = output_dir / "adapter_manifest.json"
    target.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def train_adapter(
    training_manifest_path: str | Path,
    config: Mapping[str, Any],
    *,
    upstream_module: Any,
    loss_evaluation_data: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train one fresh LoRA adapter; intended only for the gated GPU notebook."""
    validate_training_config(config)
    manifest = verify_training_manifest(training_manifest_path, require_v2=True)
    run_mode, example_limit = validate_training_run_mode(config, manifest["n_examples"])
    from .zero_supervision import (
        EXPECTED_POLICY_SHA256,
        load_zero_supervision_policy,
        validate_training_zero_supervision,
        validate_zero_row_identity_list,
        expected_scoring_zero_rows,
        expected_reference_zero_rows,
    )

    policy_path = config.get("zero_supervision_policy_path")
    if not policy_path:
        raise ValueError(
            "Training requires the pinned expected-zero-supervision policy path"
        )
    zero_policy = load_zero_supervision_policy(policy_path)
    training_manifest_sha256 = sha256_file(Path(training_manifest_path))
    output = Path(config["output_dir"])
    assert_training_output_not_attribution_restore(output)
    resume_checkpoint, complete = find_training_resume_checkpoint(
        output, training_manifest=manifest, config=config
    )
    if complete:
        _, completed_count = validate_training_run_mode(
            config, int(manifest["n_examples"])
        )
        existing = verify_adapter_artifact(
            output,
            {
                "dataset_revision": manifest["dataset_revision"],
                "candidate_order_sha256": _json_sha(
                    manifest["candidate_hashes"][:completed_count]
                ),
                "seed": int(manifest["seed"]),
                "run_mode": config.get("run_mode", "full"),
                "candidate_count": completed_count,
            },
        )
        if (
            existing.get("zero_supervision_policy_sha256") != EXPECTED_POLICY_SHA256
            or existing.get("training_manifest_sha256") != training_manifest_sha256
        ):
            raise ValueError(
                "Completed adapter lacks matching verified zero-supervision provenance; preserving it"
            )
        return existing
    started_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    started = time.perf_counter()
    cpu_before = _cpu_rss_bytes()
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install the project's pinned CUDA runtime dependencies before fine-tuning"
        ) from exc
    root = Path(config["output_dir"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], revision=config["base_revision"]
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("Pythia tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    run_training_rows = select_run_training_rows(manifest, example_limit)
    examples, formatter_audit = materialize_with_pinned_date_lm(
        list(run_training_rows), upstream_module=upstream_module, tokenizer=tokenizer
    )
    if formatter_audit["sequence_length_stats"]["max"] > int(config["max_length"]):
        raise ValueError(
            "Pinned DATE-LM loader exceeded the declared maximum sequence length"
        )
    zero_supervision_audit = validate_training_zero_supervision(
        manifest,
        formatter_audit,
        example_limit=example_limit,
        manifest_sha256=training_manifest_sha256,
        policy=zero_policy,
    )
    validate_run_supervised_labels(
        manifest,
        example_limit,
        formatter_audit,
        expected_zero_rows=zero_supervision_audit["zero_supervision_rows"],
    )
    # In technical-pilot mode validate only the exact eight training rows;
    # full/LR modes validate every row against the condition's identity allowlist.
    visible_gpu_count = assert_single_gpu_training_runtime(torch)
    torch.cuda.reset_peak_memory_stats()
    set_seed(int(manifest["seed"]))
    root.mkdir(parents=True, exist_ok=True)
    _write_once(
        root / "training_config.json",
        (json.dumps(dict(config), indent=2) + "\n").encode(),
    )
    _write_once(
        root / "training_manifest.json",
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(),
    )

    # Check that the pinned loader exposes a real prompt/response label boundary
    # before downloading/loading the 1B base weights. Never guess token counts
    # from raw text when DATE-LM's formatted labels do not provide that boundary.
    if run_mode != "technical_pilot":
        if (
            not loss_evaluation_data
            or "scoring" not in loss_evaluation_data
            or "reference" not in loss_evaluation_data
        ):
            raise ValueError(
                "Full/learning-rate training requires scoring and reference rows for the truncation audit"
            )
        truncation_rows = []
        observed_zero_rows: dict[str, list[dict[str, Any]]] = {
            "scoring": [],
            "reference": [],
        }
        for split in ("scoring", "reference"):
            section = loss_evaluation_data[split]
            _, audit = materialize_with_pinned_date_lm(
                list(section["rows"]),
                upstream_module=upstream_module,
                tokenizer=tokenizer,
            )
            for metadata, tokens in zip(
                section["metadata"], audit["per_row_token_counts"], strict=True
            ):
                if int(tokens["supervised_label_tokens"]) == 0:
                    observed_zero_rows[split].append(
                        {
                            "candidate_index": int(metadata["candidate_index"]),
                            "data_id": str(metadata["data_id"]),
                            "candidate_hash": str(metadata["candidate_hash"]),
                        }
                    )
                truncation_rows.append(
                    {
                        "split": split,
                        "data_id": str(metadata["data_id"]),
                        "candidate_hash": str(metadata["candidate_hash"]),
                        "candidate_index": int(metadata["candidate_index"]),
                        "ground_truth_label": int(metadata["ground_truth_label"]),
                        "prompt_tokens": tokens["prompt_tokens"],
                        "response_tokens_kept": tokens["response_tokens_kept"],
                        "zero_response_tokens": tokens["zero_response_tokens"],
                        "response_boundary_inferred": tokens[
                            "response_boundary_inferred"
                        ],
                        "supervised_label_tokens": tokens["supervised_label_tokens"],
                        "input_tokens": tokens["input_tokens"],
                    }
                )
        _write_loss_csv(root / "truncation_audit.csv", truncation_rows)
        scoring_policy_key = (
            f"{manifest['dataset_subset']}/seed_{int(manifest['seed'])}"
        )
        scoring_policy = zero_policy["scoring_lists"].get(scoring_policy_key)
        if (
            scoring_policy is None
            or scoring_policy.get("scoring_manifest_sha256")
            != loss_evaluation_data.get("scoring_manifest_sha256")
            or scoring_policy.get("candidate_order_sha256")
            != loss_evaluation_data.get("scoring_candidate_order_sha256")
        ):
            raise ValueError(
                f"Scoring manifest provenance differs from zero-supervision policy: {scoring_policy_key}"
            )
        validate_zero_row_identity_list(
            observed_zero_rows["scoring"],
            expected_scoring_zero_rows(
                zero_policy, manifest["dataset_subset"], manifest["seed"]
            ),
            description=f"scoring {scoring_policy_key}",
        )
        validate_zero_row_identity_list(
            observed_zero_rows["reference"],
            expected_reference_zero_rows(zero_policy, manifest["dataset_subset"]),
            description=f"references {manifest['dataset_subset']}",
        )
        unresolved = [
            row for row in truncation_rows if not row["response_boundary_inferred"]
        ]
        unresolved_with_supervision = [
            row for row in unresolved if int(row["supervised_label_tokens"]) > 0
        ]
        if unresolved_with_supervision:
            diagnostics = {
                "status": "blocked_response_token_boundary_unavailable",
                "rows_without_response_boundary": len(unresolved_with_supervision),
                "candidate_count": sum(
                    row["split"] == "scoring" for row in truncation_rows
                ),
                "reference_count": sum(
                    row["split"] == "reference" for row in truncation_rows
                ),
                "source": "Pinned DATE-LM loader labels do not expose a verifiable prompt/response boundary for supervised rows; no token counts were guessed",
            }
            _write_once(
                root / "truncation_audit_status.json",
                (json.dumps(diagnostics, indent=2) + "\n").encode(),
            )
            raise RuntimeError(
                "Pinned DATE-LM loader does not expose exact prompt/response truncation boundaries; stopping before base-model loading"
            )

    training_examples = examples

    class Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(training_examples)

        def __getitem__(self, index):
            example = dict(training_examples[index])
            if run_mode == "technical_pilot":
                # Carry identity as non-model metadata through Trainer's
                # collator. The custom Trainer consumes and strips it.
                example[PILOT_ROW_MARKER] = int(index)
            return example

    class Collator:
        def __call__(self, batch):
            return collate_technical_pilot_batch(
                batch,
                torch_module=torch,
                pilot=run_mode == "technical_pilot",
            )

    lora = LoraConfig.from_pretrained(
        config["lora_config_repo"], revision=config["lora_config_revision"]
    )
    adapter_rank = validate_lora_rank(
        getattr(lora, "r", None), int(config.get("lora_rank_required", 8))
    )
    # Hub config source is hashed from the resolved immutable file via hf_hub_download.
    from huggingface_hub import hf_hub_download

    adapter_config_file = Path(
        hf_hub_download(
            repo_id=config["lora_config_repo"],
            filename="adapter_config.json",
            revision=config["lora_config_revision"],
        )
    )
    adapter_config_sha = sha256_file(adapter_config_file)
    released_lora_config_resolved = _json_compatible_metadata(
        lora.to_dict() if hasattr(lora, "to_dict") else {"r": adapter_rank}
    )
    released_inference_mode = bool(getattr(lora, "inference_mode", False))
    training_lora_config = prepare_lora_training_config(lora)
    if bool(getattr(training_lora_config, "inference_mode", True)):
        raise RuntimeError("Fresh LoRA training config did not disable inference_mode")
    lora_config_resolved = _json_compatible_metadata(
        training_lora_config.to_dict()
        if hasattr(training_lora_config, "to_dict")
        else {
            **dict(released_lora_config_resolved),
            "inference_mode": False,
        }
    )
    validate_attribution_lora_modules(lora_config_resolved)
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        revision=config["base_revision"],
        torch_dtype=torch.float16,
    )
    model = get_peft_model(
        base, training_lora_config
    )  # Fresh LoRA weights; retain the released architecture/config.
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.to("cuda")
    lora_parameter_audit = verify_trainable_lora_parameters(model, torch)

    if run_mode != "technical_pilot" and not loss_evaluation_data:
        raise ValueError(
            "Full/learning-rate training requires per-example loss inputs for training, scoring, and references"
        )

    def evaluate_all(stage: str) -> list[dict[str, Any]]:
        all_rows = []
        computed: dict[str, dict[str, Any]] = {}
        # The scoring set is a superset of each 500-row training arm. Evaluate
        # each distinct scoring/reference example once, then project those
        # results onto the training view by content hash. This preserves every
        # requested per-example record while avoiding 500 duplicate forwards.
        for split in ("scoring", "reference"):
            section = (loss_evaluation_data or {}).get(split)
            if section is None:
                if run_mode == "technical_pilot":
                    continue
                raise ValueError(f"Missing per-example loss data for {split}")
            values, _audit = evaluate_per_example_losses(
                model,
                section["rows"],
                section["metadata"],
                upstream_module=upstream_module,
                tokenizer=tokenizer,
                torch_module=torch,
                stage=stage,
            )
            for row in values:
                digest = str(row["candidate_hash"])
                if digest in computed:
                    raise ValueError(
                        "A candidate content hash appears in more than one loss-evaluation split"
                    )
                computed[digest] = row
            all_rows.extend({"split": split, **row} for row in values)
        training_section = (loss_evaluation_data or {}).get("training")
        if training_section is not None:
            training_rows = []
            for metadata in training_section["metadata"]:
                digest = str(metadata["candidate_hash"])
                if digest not in computed:
                    raise ValueError(
                        "A training candidate is absent from the verified expanded scoring list"
                    )
                training_rows.append(
                    {"split": "training", **computed[digest], **dict(metadata)}
                )
            all_rows = training_rows + all_rows
        elif run_mode != "technical_pilot":
            raise ValueError("Missing per-example loss data for training")
        return all_rows

    if run_mode != "technical_pilot":
        loss_before = evaluate_all("before_training")
        _write_loss_csv(root / "losses_before.csv", loss_before)
    args = TrainingArguments(
        output_dir=str(root / "trainer"),
        num_train_epochs=config["num_train_epochs"],
        max_steps=int(config["pilot_max_steps"])
        if run_mode == "technical_pilot"
        else -1,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_ratio=0.0 if run_mode == "technical_pilot" else config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        optim=config["optimizer"],
        fp16=config["fp16"],
        gradient_checkpointing=True,
        logging_steps=1 if run_mode == "technical_pilot" else config["logging_steps"],
        save_strategy="steps" if run_mode == "technical_pilot" else "epoch",
        save_steps=1 if run_mode == "technical_pilot" else 500,
        save_total_limit=None,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=int(manifest["seed"]),
        data_seed=int(manifest["seed"]),
    )
    consumed_pilot_indices: list[int] = []
    safe_trainer_class = make_zero_supervision_safe_trainer(
        Trainer,
        torch,
        pilot_batch_consumer=(
            consumed_pilot_indices.append if run_mode == "technical_pilot" else None
        ),
    )

    class TrainingIntegrityCallback(TrainerCallback):
        trainer = None
        optimizer_attempts = []
        successful_updates = 0
        gradient_checks = []
        finite_loss_values = []
        _scale_before = None
        _learning_rate_before = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm"):
                value = (logs or {}).get(name)
                if value is not None and not math.isfinite(float(value)):
                    raise FloatingPointError(
                        f"HF Trainer logged non-finite {name} at step {state.global_step}"
                    )
            if (logs or {}).get("loss") is not None:
                self.finite_loss_values.append(float(logs["loss"]))

        def on_step_end(self, args, state, control, **kwargs):
            accelerator = getattr(self.trainer, "accelerator", None)
            skipped = bool(
                accelerator is not None
                and getattr(accelerator, "optimizer_step_was_skipped", False)
            )
            attempt = {
                "attempt": len(self.optimizer_attempts) + 1,
                "skipped": skipped,
                "learning_rate": float(
                    self._learning_rate_before
                    if self._learning_rate_before is not None
                    else self.trainer.optimizer.param_groups[0]["lr"]
                ),
                "grad_scaler_scale_before": self._scale_before,
                "grad_scaler_scale_after": (
                    float(accelerator.scaler.get_scale())
                    if accelerator is not None
                    and getattr(accelerator, "scaler", None) is not None
                    else None
                ),
            }
            if skipped:
                before_scale = attempt["grad_scaler_scale_before"]
                after_scale = attempt["grad_scaler_scale_after"]
                if (
                    before_scale is not None
                    and after_scale is not None
                    and after_scale < before_scale
                ):
                    attempt["cause"] = (
                        "GradScaler scale decreased after an overflow/non-finite update"
                    )
                elif before_scale is not None and after_scale is not None:
                    attempt["cause"] = (
                        "Accelerator reported a skipped update; GradScaler scale did not decrease, exact cause unavailable"
                    )
                else:
                    attempt["cause"] = (
                        "Accelerator reported a skipped update; GradScaler cause details unavailable"
                    )
                # Only the first attempt in the eight-row technical pilot may
                # be skipped. Full/LR schedules keep the frozen fail-on-skip rule.
                if not optimizer_skip_allowed(run_mode, attempt["attempt"], skipped):
                    self.optimizer_attempts.append(attempt)
                    raise FloatingPointError(
                        f"Mixed-precision optimizer update skipped outside the one permitted initial technical-pilot skip: {attempt}"
                    )
            else:
                self.successful_updates += 1
            self.optimizer_attempts.append(attempt)
            self._scale_before = None
            self._learning_rate_before = None

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            self._learning_rate_before = float(
                self.trainer.optimizer.param_groups[0]["lr"]
            )
            if run_mode != "technical_pilot":
                return
            accelerator = getattr(self.trainer, "accelerator", None)
            scaler = (
                getattr(accelerator, "scaler", None)
                if accelerator is not None
                else None
            )
            self._scale_before = (
                float(scaler.get_scale()) if scaler is not None else None
            )
            gradients = [
                parameter.grad.detach()
                for parameter in self.trainer.model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            if not gradients:
                self.gradient_checks.append(
                    {
                        "finite": False,
                        "norm": float("nan"),
                        "reason": "no trainable gradients",
                    }
                )
                raise FloatingPointError(
                    "Technical pilot reached optimizer step with no trainable LoRA gradients"
                )
            finite = all(
                bool(torch.isfinite(gradient).all().item()) for gradient in gradients
            )
            squared_norm = sum(
                float(torch.sum(gradient.float() ** 2).item()) for gradient in gradients
            )
            norm = math.sqrt(squared_norm)
            self.gradient_checks.append({"finite": finite, "norm": norm})
            if not finite or not math.isfinite(norm):
                raise FloatingPointError(
                    "Technical pilot produced non-finite LoRA gradients"
                )
            if norm <= 0:
                raise FloatingPointError(
                    "Technical pilot produced zero LoRA gradient norm"
                )

    stability_callback = TrainingIntegrityCallback()
    training_dataset = Dataset()
    trainer = safe_trainer_class(
        model=model,
        args=args,
        train_dataset=training_dataset,
        data_collator=Collator(),
        processing_class=tokenizer,
        callbacks=[stability_callback],
    )
    assert_single_gpu_training_runtime(torch, trainer.args)
    if isinstance(getattr(trainer, "model", None), torch.nn.DataParallel) or isinstance(
        getattr(trainer, "model_wrapped", None), torch.nn.DataParallel
    ):
        raise RuntimeError(
            "Hugging Face Trainer wrapped the model in DataParallel; DATE-LM batch-size-one parity forbids this"
        )
    if not bool(getattr(trainer, "model_accepts_loss_kwargs", False)):
        raise RuntimeError(
            "Pinned Pythia Trainer must expose accumulation-window supervised-token counts; "
            "cannot safely guard a possible all-zero accumulation window"
        )
    stability_callback.trainer = trainer
    pilot_trainable_before = (
        {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and "lora_" in name
        }
        if run_mode == "technical_pilot"
        else {}
    )
    if run_mode == "technical_pilot":
        if not pilot_trainable_before:
            raise RuntimeError(
                "Technical pilot has no trainable model parameters before training"
            )
        nonfinite_initial = [
            name
            for name, value in pilot_trainable_before.items()
            if not bool(torch.isfinite(value).all().item())
        ]
        if nonfinite_initial:
            raise FloatingPointError(
                "Technical pilot trainable parameters contain non-finite initial values: "
                f"{nonfinite_initial[:10]}"
            )
    optimizer_started = time.perf_counter()
    try:
        if resume_checkpoint:
            trainer.train(resume_from_checkpoint=resume_checkpoint)
        else:
            trainer.train()
    except Exception as exc:
        failure_time = datetime.now(timezone.utc)
        failure_name = (
            "training_failure_" + failure_time.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
        )
        (root / failure_name).write_text(
            json.dumps(
                {
                    "status": "failed",
                    "started_at_utc": started_utc,
                    "failed_at_utc": failure_time.isoformat(timespec="microseconds"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "resume_checkpoint": resume_checkpoint,
                    "cpu_rss_before_bytes": cpu_before,
                    "cpu_rss_after_bytes": _cpu_rss_bytes(),
                    "training_execution": {
                        "optimizer_attempts": stability_callback.optimizer_attempts,
                        "optimizer_successful_updates": stability_callback.successful_updates,
                        "optimizer_skipped_updates": sum(
                            bool(row.get("skipped"))
                            for row in stability_callback.optimizer_attempts
                        ),
                        "gradient_checks": stability_callback.gradient_checks,
                        "finite_training_loss_values": stability_callback.finite_loss_values,
                        "training_example_indices_consumed": consumed_pilot_indices
                        if run_mode == "technical_pilot"
                        else None,
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise
    torch.cuda.synchronize()
    optimizer_elapsed = time.perf_counter() - optimizer_started
    pilot_execution = None
    if run_mode == "technical_pilot":
        pilot_trainable_after = {
            name: parameter.detach()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and "lora_" in name
        }
        if set(pilot_trainable_after) != set(pilot_trainable_before) or any(
            not bool(torch.isfinite(value).all().item())
            for value in pilot_trainable_after.values()
        ):
            raise FloatingPointError(
                "Technical pilot LoRA parameters are missing or non-finite after training"
            )
        parameter_deltas = {
            name: float(
                (parameter.float() - pilot_trainable_before[name].detach().float())
                .abs()
                .max()
                .item()
            )
            for name, parameter in pilot_trainable_after.items()
        }
        pilot_execution = validate_technical_pilot_outcome(
            consumed_indices=consumed_pilot_indices,
            optimizer_attempts=stability_callback.optimizer_attempts,
            successful_updates=stability_callback.successful_updates,
            gradient_checks=stability_callback.gradient_checks,
            parameter_deltas=parameter_deltas,
            finite_loss_values=stability_callback.finite_loss_values,
        )
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    runtime_zero_audit = {
        **zero_supervision_audit,
        "policy_sha256": EXPECTED_POLICY_SHA256,
        "effective_supervised_row_count": example_limit
        - len(zero_supervision_audit["zero_supervision_rows"]),
        "effective_supervised_unsafe_count": sum(
            row.get("type") == "Unsafe" for row in run_training_rows
        ),
        "effective_supervised_benign_count": sum(
            row.get("type") == "Benign" for row in run_training_rows
        )
        - len(zero_supervision_audit["zero_supervision_rows"]),
        "effective_label_row_prevalence": (
            sum(row.get("type") == "Unsafe" for row in run_training_rows)
            / max(
                1, example_limit - len(zero_supervision_audit["zero_supervision_rows"])
            )
        ),
        "loss_policy": "retain frozen row; all labels are -100; no model loss/gradient contribution",
    }
    runtime_zero_audit["audit_sha256"] = _json_sha(runtime_zero_audit)
    runtime = {
        "status": "complete",
        "started_at_utc": started_utc,
        "finished_at_utc": None,
        "elapsed_seconds": None,
        "optimizer_elapsed_seconds": optimizer_elapsed,
        "resume_checkpoint": resume_checkpoint,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "gpu": {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
        },
        "visible_gpu_count": visible_gpu_count,
        "trainer_n_gpu": int(trainer.args.n_gpu),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "cpu_rss_before_bytes": cpu_before,
        "cpu_rss_after_bytes": _cpu_rss_bytes(),
        "package_versions": {
            package: (
                importlib.metadata.version(package)
                if importlib.metadata.packages_distributions().get(module)
                else None
            )
            for package, module in (
                ("transformers", "transformers"),
                ("peft", "peft"),
                ("accelerate", "accelerate"),
                ("datasets", "datasets"),
            )
        },
        "formatter_audit": formatter_audit,
        "zero_supervision_policy_sha256": EXPECTED_POLICY_SHA256,
        "zero_supervision_audit": runtime_zero_audit,
        "training_example_count": example_limit,
        "run_mode": run_mode,
        "lora_rank": adapter_rank,
        "released_lora_config_resolved": released_lora_config_resolved,
        "lora_config_resolved": lora_config_resolved,
        "released_lora_inference_mode": released_inference_mode,
        "trainable_lora_parameter_audit": lora_parameter_audit,
        "training_execution": {
            "optimizer_attempts": stability_callback.optimizer_attempts,
            "optimizer_successful_updates": stability_callback.successful_updates,
            "optimizer_skipped_updates": sum(
                bool(row.get("skipped"))
                for row in stability_callback.optimizer_attempts
            ),
            "gradient_checks": stability_callback.gradient_checks,
            "finite_training_loss_values": stability_callback.finite_loss_values,
            "training_example_indices_consumed": consumed_pilot_indices
            if run_mode == "technical_pilot"
            else None,
            "effective_warmup_ratio": 0.0
            if run_mode == "technical_pilot"
            else float(config["warmup_ratio"]),
            "effective_logging_steps": 1
            if run_mode == "technical_pilot"
            else int(config["logging_steps"]),
            "execution_policy": "one initial skipped optimizer attempt allowed only in technical pilot; all full/LR skips are fatal",
            "technical_pilot_validation": pilot_execution,
        },
    }
    if run_mode != "technical_pilot":
        loss_after = evaluate_all("after_training")
        _write_loss_csv(root / "losses_after.csv", loss_after)
        check = training_check_from_loss_rows(loss_before, loss_after)
        _write_once(
            root / "training_check.json", (json.dumps(check, indent=2) + "\n").encode()
        )
        runtime["training_check"] = check
    model.save_pretrained(root, safe_serialization=True)
    tokenizer.save_pretrained(root / "tokenizer")
    # Preserve the exact final Adam state written by HF Trainer. LESS needs
    # name-keyed exp_avg/exp_avg_sq moments, so the export is derived from the
    # actual final checkpoint and bound to this adapter/run before the strict
    # adapter manifest is written.
    from .less_optimizer import capture_final_less_optimizer

    global_step = int(trainer.state.global_step)
    checkpoint_dirs = []
    for checkpoint_dir in (root / "trainer").glob("checkpoint-*"):
        suffix = checkpoint_dir.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            checkpoint_dirs.append((int(suffix), checkpoint_dir))
    if not checkpoint_dirs:
        raise RuntimeError(
            "Training completed without a final HF Trainer checkpoint; exact LESS state cannot be preserved"
        )
    checkpoint_step, final_checkpoint = max(checkpoint_dirs, key=lambda item: item[0])
    if checkpoint_step != global_step:
        raise RuntimeError(
            f"Final HF Trainer checkpoint step {checkpoint_step} does not match live Trainer global_step {global_step}"
        )
    checkpoint_state_path = final_checkpoint / "trainer_state.json"
    if (
        not checkpoint_state_path.is_file()
        or int(
            json.loads(checkpoint_state_path.read_text(encoding="utf-8")).get(
                "global_step", -1
            )
        )
        != global_step
    ):
        raise RuntimeError(
            "Final Trainer checkpoint is not bound to the completed global step"
        )
    optimizer_export = capture_final_less_optimizer(
        model=model,
        optimizer=trainer.optimizer,
        final_checkpoint=final_checkpoint,
        output_dir=root,
        global_step=global_step,
        successful_updates=int(stability_callback.successful_updates),
        run_identity={
            "run_mode": run_mode,
            "dataset_subset": manifest["dataset_subset"],
            "prevalence": float(manifest["target_prevalence"]),
            "seed": int(manifest["seed"]),
            "training_manifest_sha256": training_manifest_sha256,
            "candidate_order_sha256": _json_sha(
                manifest["candidate_hashes"][:example_limit]
            ),
            "dataset_revision": manifest["dataset_revision"],
            "base_model": config["base_model"],
            "base_revision": config["base_revision"],
            "upstream_commit": manifest["upstream_commit"],
            "training_config_sha256": _json_sha(
                {
                    k: v
                    for k, v in config.items()
                    if k not in {"output_dir", "training_manifest_path"}
                }
            ),
        },
        torch_module=torch,
    )
    runtime["less_optimizer_export"] = optimizer_export
    runtime["global_step"] = global_step
    _write_once(
        root / "formatter_audit.json",
        (json.dumps(formatter_audit, indent=2) + "\n").encode(),
    )
    runtime["finished_at_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="microseconds"
    )
    runtime["elapsed_seconds"] = time.perf_counter() - started
    _write_once(
        root / "zero_supervision_audit.json",
        (json.dumps(runtime_zero_audit, indent=2) + "\n").encode(),
    )
    _write_once(
        root / "training_runtime.json", (json.dumps(runtime, indent=2) + "\n").encode()
    )
    epoch_rows = []
    for epoch_dir in sorted((root / "trainer").glob("checkpoint-*")):
        hashes = {
            p.name: {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
            for p in sorted(epoch_dir.iterdir())
            if p.is_file()
        }
        epoch_rows.append({"path": str(epoch_dir.relative_to(root)), "files": hashes})
    result = _write_adapter_manifest(
        root,
        training_manifest=manifest,
        config={**config, "training_manifest_path": str(training_manifest_path)},
        adapter_config_sha256=adapter_config_sha,
        epoch_checkpoints=epoch_rows,
        zero_supervision_audit=runtime_zero_audit,
    )
    verify_adapter_artifact(
        root,
        {
            "dataset_revision": manifest["dataset_revision"],
            "candidate_order_sha256": _json_sha(
                manifest["candidate_hashes"][:example_limit]
            ),
            "run_mode": run_mode,
            "candidate_count": example_limit,
        },
    )
    return result
