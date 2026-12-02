"""Preserve the exact final HF Adam state in the name-keyed format used by LESS.

DATE-LM's pinned wrapper passes one adapter directory to ``IFAttributorLESS``.
The attributor loads ``optimizer.bin`` and looks up ``exp_avg`` and
``exp_avg_sq`` by the model's named trainable parameters. This module exports
those tensors from the actual final Trainer checkpoint; it never estimates or
initializes optimizer moments.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class LessOptimizerArtifactError(RuntimeError):
    """Raised when the final optimizer state cannot be bound safely to an adapter."""


def inspect_pinned_less_contract() -> dict[str, Any]:
    """Fingerprint and check the LESS implementation loaded by the pinned worktree.

    This is a runtime check, not a substitute for executing the LESS pilot. The
    pilot report records the complete source-tree digest and the concrete class
    source observed in Kaggle.
    """
    try:
        module = importlib.import_module("dattri.algorithm.influence_function")
        attributor = module.IFAttributorLESS
        source = inspect.getsource(attributor)
        module_root = Path(module.__file__).resolve().parent.parent
    except (ImportError, AttributeError, OSError) as exc:
        raise LessOptimizerArtifactError(
            "Could not inspect IFAttributorLESS from the active pinned DATE-LM worktree"
        ) from exc
    required = ("optimizer.bin", "exp_avg", "exp_avg_sq")
    missing = [token for token in required if token not in source]
    if missing:
        raise LessOptimizerArtifactError(
            "Active IFAttributorLESS source does not expose the verified name-keyed Adam optimizer contract: "
            + ", ".join(missing)
        )
    files = sorted(module_root.rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(module_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(hashlib.sha256(path.read_bytes()).hexdigest()))
    return {
        "class": f"{attributor.__module__}.{attributor.__qualname__}",
        "class_source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "dattri_source_root": str(module_root),
        "dattri_source_tree_sha256": digest.hexdigest(),
        "required_contract_tokens": list(required),
        "class_source": source,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise FileExistsError(f"Refusing to overwrite optimizer artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(
            f"Preserving interrupted optimizer-artifact write: {temporary}"
        )
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _torch_load(torch_module: Any, path: Path) -> Any:
    try:
        return torch_module.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older supported torch releases do not accept weights_only
        return torch_module.load(path, map_location="cpu")


def _tensor_equal(torch_module: Any, left: Any, right: Any) -> bool:
    return (
        isinstance(left, torch_module.Tensor)
        and isinstance(right, torch_module.Tensor)
        and tuple(left.shape) == tuple(right.shape)
        and left.dtype == right.dtype
        and bool(torch_module.equal(left.detach().cpu(), right.detach().cpu()))
    )


def _verify_saved_adapter_matches_final_checkpoint(
    root: Path, checkpoint: Path, torch_module: Any
) -> dict[str, Any]:
    """Require root adapter tensors to equal the adapter saved with final optimizer.pt."""
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise LessOptimizerArtifactError(
            "safetensors is required to bind optimizer moments to saved adapter weights"
        ) from exc
    current_path = root / "adapter_model.safetensors"
    checkpoint_path = checkpoint / "adapter_model.safetensors"
    if not current_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Final adapter and final Trainer checkpoint must both contain adapter_model.safetensors"
        )
    current = load_file(str(current_path), device="cpu")
    saved = load_file(str(checkpoint_path), device="cpu")
    if set(current) != set(saved) or not current:
        raise LessOptimizerArtifactError(
            "Saved adapter tensor keys differ from the final Trainer checkpoint"
        )
    digest = hashlib.sha256()
    for name in sorted(current):
        left, right = current[name], saved[name]
        if not _tensor_equal(torch_module, left, right):
            raise LessOptimizerArtifactError(
                f"Saved adapter tensor differs from the optimizer checkpoint: {name}"
            )
        digest.update(name.encode("utf-8"))
        digest.update(str(left.dtype).encode("ascii"))
        digest.update(
            json.dumps(list(left.shape), separators=(",", ":")).encode("ascii")
        )
        digest.update(left.contiguous().view(torch_module.uint8).numpy().tobytes())
    return {
        "tensor_count": len(current),
        "parameter_tensor_sha256": digest.hexdigest(),
        "adapter_file_sha256": _sha256(current_path),
        "checkpoint_adapter_file_sha256": _sha256(checkpoint_path),
    }


def _validate_live_state_matches_checkpoint(
    torch_module: Any, live: Mapping[str, Any], saved: Mapping[str, Any]
) -> None:
    """Compare every group and state field that identifies the live final moments."""
    if len(live.get("param_groups", [])) != len(saved.get("param_groups", [])):
        raise LessOptimizerArtifactError(
            "Final optimizer checkpoint group count differs from live Trainer optimizer"
        )
    for group_index, (live_group, saved_group) in enumerate(
        zip(live["param_groups"], saved["param_groups"], strict=True)
    ):
        live_ids, saved_ids = (
            live_group.get("params", []),
            saved_group.get("params", []),
        )
        if len(live_ids) != len(saved_ids):
            raise LessOptimizerArtifactError(
                f"Final optimizer parameter group {group_index} has a different parameter count"
            )
        # Param IDs are assigned by state_dict serialization. Verify the semantic
        # hyperparameters and positions, without relying on map insertion order.
        for key in (set(live_group) | set(saved_group)) - {"params"}:
            a, b = live_group.get(key), saved_group.get(key)
            if isinstance(a, torch_module.Tensor) or isinstance(b, torch_module.Tensor):
                if not _tensor_equal(torch_module, a, b):
                    raise LessOptimizerArtifactError(
                        f"Optimizer group setting {key!r} differs from the final checkpoint"
                    )
            elif a != b:
                raise LessOptimizerArtifactError(
                    f"Optimizer group setting {key!r} differs from the final checkpoint"
                )
    live_state, saved_state = live.get("state", {}), saved.get("state", {})
    if set(live_state) != set(saved_state):
        raise LessOptimizerArtifactError(
            "Final optimizer state IDs differ from the live Trainer optimizer"
        )
    for state_id in live_state:
        a_state, b_state = live_state[state_id], saved_state[state_id]
        if set(a_state) != set(b_state):
            raise LessOptimizerArtifactError(
                f"Optimizer state fields differ for parameter ID {state_id}"
            )
        for key in a_state:
            a, b = a_state[key], b_state[key]
            equal = (
                _tensor_equal(torch_module, a, b)
                if isinstance(a, torch_module.Tensor)
                or isinstance(b, torch_module.Tensor)
                else a == b
            )
            if not bool(equal):
                raise LessOptimizerArtifactError(
                    f"Final optimizer field {key!r} differs for parameter ID {state_id}"
                )


def build_less_optimizer_payload(
    *,
    model: Any,
    optimizer: Any,
    optimizer_state_dict: Mapping[str, Any],
    torch_module: Any,
    global_step: int,
    successful_updates: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the exact name-keyed ``{"state": ...}`` payload consumed by LESS.

    Parameter IDs are related to names by the live optimizer group positions,
    not dict order. Every trainable LoRA parameter must appear exactly once and
    have finite, shape-matched Adam moments.
    """
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    lora_named = [
        (name, parameter) for name, parameter in named if "lora_" in name.lower()
    ]
    if not lora_named or len(lora_named) != len(named):
        raise LessOptimizerArtifactError(
            "LESS export requires an optimizer containing only the trainable LoRA parameters"
        )
    name_by_object = {id(parameter): name for name, parameter in named}
    if len(name_by_object) != len(named):
        raise LessOptimizerArtifactError(
            "Model has aliased trainable parameters; name mapping is ambiguous"
        )

    groups = optimizer_state_dict.get("param_groups")
    if not isinstance(groups, list) or not groups:
        raise LessOptimizerArtifactError(
            "Trainer optimizer checkpoint has no parameter groups"
        )
    id_to_name: dict[Any, str] = {}
    group_records = []
    live_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(live_groups, list) or len(live_groups) != len(groups):
        raise LessOptimizerArtifactError(
            "Live optimizer groups do not align with the saved optimizer state"
        )
    for group_index, (live_group, state_group) in enumerate(
        zip(live_groups, groups, strict=True)
    ):
        live_params = live_group.get("params", [])
        state_ids = state_group.get("params", [])
        if len(live_params) != len(state_ids):
            raise LessOptimizerArtifactError(
                f"Optimizer group {group_index} position counts differ"
            )
        names = []
        for parameter, state_id in zip(live_params, state_ids, strict=True):
            name = name_by_object.get(id(parameter))
            if name is None or state_id in id_to_name:
                raise LessOptimizerArtifactError(
                    "Optimizer parameter ID mapping is missing or ambiguous"
                )
            id_to_name[state_id] = name
            names.append(name)
        group_records.append(
            {"group_index": group_index, "parameter_names_in_group_order": names}
        )
    if set(id_to_name.values()) != {name for name, _ in named} or len(
        id_to_name
    ) != len(named):
        raise LessOptimizerArtifactError(
            "Optimizer groups do not cover every trainable LoRA parameter exactly once"
        )

    state_table = optimizer_state_dict.get("state", {})
    if set(state_table) != set(id_to_name):
        missing = sorted(set(id_to_name) - set(state_table), key=str)
        extra = sorted(set(state_table) - set(id_to_name), key=str)
        raise LessOptimizerArtifactError(
            f"Optimizer state coverage differs (missing={missing[:5]}, extra={extra[:5]})"
        )
    parameter_by_name = dict(named)
    less_state: dict[str, dict[str, Any]] = {}
    step_values: set[int] = set()
    tensor_inventory = {}
    for state_id, name in id_to_name.items():
        source_state = state_table[state_id]
        if not {"step", "exp_avg", "exp_avg_sq"}.issubset(source_state):
            raise LessOptimizerArtifactError(
                f"Adam step/moments are incomplete for {name}"
            )
        step_value = source_state["step"]
        if isinstance(step_value, torch_module.Tensor):
            if step_value.numel() != 1 or not bool(
                torch_module.isfinite(step_value).all().item()
            ):
                raise LessOptimizerArtifactError(f"Adam step is invalid for {name}")
            step = int(step_value.detach().cpu().item())
        else:
            step = int(step_value)
        if step < 1:
            raise LessOptimizerArtifactError(
                f"Adam state for {name} has no successful update"
            )
        step_values.add(step)
        moments = {}
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = source_state[key]
            parameter = parameter_by_name[name]
            if not isinstance(tensor, torch_module.Tensor) or tuple(
                tensor.shape
            ) != tuple(parameter.shape):
                raise LessOptimizerArtifactError(
                    f"Adam {key} shape/type mismatch for {name}"
                )
            if tensor.dtype != parameter.dtype:
                raise LessOptimizerArtifactError(
                    f"Adam {key} dtype {tensor.dtype} differs from parameter dtype {parameter.dtype} for {name}"
                )
            tensor = tensor.detach().cpu().contiguous().clone()
            if not bool(torch_module.isfinite(tensor).all().item()):
                raise LessOptimizerArtifactError(
                    f"Adam {key} contains non-finite values for {name}"
                )
            moments[key] = tensor
            tensor_inventory[f"{name}/{key}"] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
        less_state[name] = {"step": step, **moments}

    if len(step_values) != 1:
        raise LessOptimizerArtifactError(
            f"Trainable Adam states have inconsistent steps: {sorted(step_values)}"
        )
    final_step = next(iter(step_values))
    if final_step != int(successful_updates):
        raise LessOptimizerArtifactError(
            f"Adam moments record step {final_step}, but Trainer recorded {successful_updates} successful updates"
        )
    if final_step > int(global_step):
        raise LessOptimizerArtifactError(
            "Adam state step exceeds the Trainer global step"
        )
    return {"state": less_state}, {
        "parameter_names": sorted(less_state),
        "parameter_mapping": {
            name: int(state_id) for state_id, name in id_to_name.items()
        },
        "parameter_groups": group_records,
        "adam_step": final_step,
        "trainer_global_step": int(global_step),
        "successful_optimizer_updates": int(successful_updates),
        "tensor_inventory": tensor_inventory,
    }


def capture_final_less_optimizer(
    *,
    model: Any,
    optimizer: Any,
    final_checkpoint: str | Path,
    output_dir: str | Path,
    global_step: int,
    successful_updates: int,
    run_identity: Mapping[str, Any],
    torch_module: Any,
) -> dict[str, Any]:
    """Copy the actual final HF optimizer file and export its LESS representation."""
    source = Path(final_checkpoint).resolve()
    root = Path(output_dir).resolve()
    source_optimizer = source / "optimizer.pt"
    if not source_optimizer.is_file():
        raise FileNotFoundError(
            f"Final HF Trainer checkpoint has no optimizer.pt: {source_optimizer}"
        )
    adapter_binding = _verify_saved_adapter_matches_final_checkpoint(
        root, source, torch_module
    )
    live_state = optimizer.state_dict()
    saved_state = _torch_load(torch_module, source_optimizer)
    if not isinstance(saved_state, Mapping):
        raise LessOptimizerArtifactError(
            "Final checkpoint optimizer.pt is not a state dictionary"
        )
    _validate_live_state_matches_checkpoint(torch_module, live_state, saved_state)

    less_payload, mapping_report = build_less_optimizer_payload(
        model=model,
        optimizer=optimizer,
        optimizer_state_dict=saved_state,
        torch_module=torch_module,
        global_step=global_step,
        successful_updates=successful_updates,
    )

    raw_optimizer = source_optimizer.read_bytes()
    _write_once(root / "optimizer.pt", raw_optimizer)
    less_path = root / "optimizer.bin"
    if less_path.exists():
        existing = _torch_load(torch_module, less_path)
        # Byte serialization can differ across process launches; preserve an
        # existing file only if its verified tensor payload is exactly equal.
        if set(existing.get("state", {})) != set(less_payload["state"]):
            raise FileExistsError(
                f"Existing LESS optimizer belongs to a different state: {less_path}"
            )
        for name, fields in less_payload["state"].items():
            if set(existing["state"][name]) != set(fields) or any(
                (
                    not _tensor_equal(torch_module, existing["state"][name][key], value)
                    if isinstance(value, torch_module.Tensor)
                    else existing["state"][name][key] != value
                )
                for key, value in fields.items()
            ):
                raise FileExistsError(
                    f"Existing LESS optimizer moments differ for {name}; preserving file"
                )
    else:
        temp_path = less_path.with_name(less_path.name + ".tmp")
        if temp_path.exists():
            raise FileExistsError(
                f"Preserving interrupted LESS optimizer write: {temp_path}"
            )
        torch_module.save(less_payload, temp_path)
        os.replace(temp_path, less_path)

    map_payload = {"schema_version": 1, **mapping_report}
    map_bytes = (
        json.dumps(map_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    _write_once(root / "optimizer_parameter_mapping.json", map_bytes)
    adapter_files = {
        p.name: {"sha256": _sha256(p), "size_bytes": p.stat().st_size}
        for p in sorted(root.iterdir())
        if p.is_file() and p.name.startswith(("adapter_model.", "adapter_config."))
    }
    if (
        not any(name.startswith("adapter_model.") for name in adapter_files)
        or "adapter_config.json" not in adapter_files
    ):
        raise LessOptimizerArtifactError(
            "Saved adapter weights/config are required before binding optimizer provenance"
        )
    report = {
        "schema_version": 1,
        "status": "optimizer_state_verified",
        "format": "dattri IFAttributorLESS optimizer.bin name-keyed state",
        "source_optimizer_checkpoint": str(source_optimizer.name),
        "source_optimizer_sha256": _sha256(root / "optimizer.pt"),
        "less_optimizer_file": "optimizer.bin",
        "less_optimizer_sha256": _sha256(less_path),
        "parameter_mapping_file": "optimizer_parameter_mapping.json",
        "parameter_mapping_sha256": hashlib.sha256(map_bytes).hexdigest(),
        "adapter_files": adapter_files,
        "adapter_state_binding": adapter_binding,
        "run_identity": dict(run_identity),
        **mapping_report,
    }
    report_path = root / "less_optimizer_provenance.json"
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    _write_once(report_path, report_bytes)
    validate_less_optimizer_artifacts(root, torch_module=torch_module)
    return report


def validate_less_optimizer_artifacts(
    root: str | Path, *, torch_module: Any
) -> dict[str, Any]:
    """Validate local original + LESS optimizer artifacts and their hashes."""
    root = Path(root).resolve()
    original, less, mapping_path, provenance_path = (
        root / "optimizer.pt",
        root / "optimizer.bin",
        root / "optimizer_parameter_mapping.json",
        root / "less_optimizer_provenance.json",
    )
    if not all(
        path.is_file() for path in (original, less, mapping_path, provenance_path)
    ):
        raise FileNotFoundError(
            "Attribution-ready LESS state requires optimizer.pt, optimizer.bin, mapping, and provenance"
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if provenance.get("source_optimizer_sha256") != _sha256(original) or provenance.get(
        "less_optimizer_sha256"
    ) != _sha256(less):
        raise LessOptimizerArtifactError(
            "Optimizer provenance file hashes do not match the optimizer files"
        )
    if provenance.get("parameter_mapping_sha256") != _sha256(mapping_path):
        raise LessOptimizerArtifactError("Optimizer parameter mapping hash mismatch")
    payload = _torch_load(torch_module, less)
    original_payload = _torch_load(torch_module, original)
    states = payload.get("state") if isinstance(payload, Mapping) else None
    names = set(mapping.get("parameter_names", []))
    if not isinstance(states, Mapping) or set(states) != names or not names:
        raise LessOptimizerArtifactError(
            "LESS optimizer state names do not match the verified parameter mapping"
        )
    original_states = (
        original_payload.get("state") if isinstance(original_payload, Mapping) else None
    )
    parameter_mapping = mapping.get("parameter_mapping")
    if not isinstance(original_states, Mapping) or not isinstance(
        parameter_mapping, Mapping
    ):
        raise LessOptimizerArtifactError(
            "Original optimizer state or name mapping is malformed"
        )
    if set(parameter_mapping) != names or len(set(parameter_mapping.values())) != len(
        names
    ):
        raise LessOptimizerArtifactError(
            "Optimizer parameter-name mapping is not one-to-one"
        )
    step = int(mapping.get("adam_step", -1))
    if step < 1:
        raise LessOptimizerArtifactError("LESS optimizer has no completed Adam update")
    for name, state in states.items():
        if int(state.get("step", -1)) != step or not {"exp_avg", "exp_avg_sq"}.issubset(
            state
        ):
            raise LessOptimizerArtifactError(
                f"LESS moments/step are incomplete for {name}"
            )
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if not isinstance(value, torch_module.Tensor) or not bool(
                torch_module.isfinite(value).all().item()
            ):
                raise LessOptimizerArtifactError(
                    f"LESS {key} is missing or non-finite for {name}"
                )
            source_state = original_states.get(parameter_mapping[name])
            if not isinstance(source_state, Mapping) or key not in source_state:
                raise LessOptimizerArtifactError(
                    f"Original HF optimizer omits {key} for mapped parameter {name}"
                )
            if not _tensor_equal(torch_module, value, source_state[key]):
                raise LessOptimizerArtifactError(
                    f"LESS {key} differs from original HF optimizer state for {name}"
                )
        source_step = original_states[parameter_mapping[name]].get("step")
        if isinstance(source_step, torch_module.Tensor):
            source_step = int(source_step.detach().cpu().item())
        if int(source_step) != int(state["step"]):
            raise LessOptimizerArtifactError(
                f"LESS Adam step differs from original HF optimizer state for {name}"
            )
    return {
        "status": "verified",
        "parameter_count": len(names),
        "adam_step": step,
        "optimizer_pt_sha256": _sha256(original),
        "optimizer_bin_sha256": _sha256(less),
    }
