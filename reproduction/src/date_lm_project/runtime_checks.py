"""Small deterministic checks for dependency and CUDA runtime safety."""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping
from typing import Any

from packaging.version import InvalidVersion, Version


class RuntimePreflightError(RuntimeError):
    pass


def dependency_preflight(
    *,
    torch_before: str,
    torch_after: str,
    torchao_version: str | None,
    torchao_module_loaded: bool = False,
    dependent_modules_preloaded: bool = False,
) -> dict[str, Any]:
    """Check PEFT's torchao gate without changing the runtime Torch installation.

    PEFT 0.15.2 accepts torchao >= 0.4.0. This DATE-LM path does not use
    torchao, so older/unknown installations can be removed before PEFT imports.
    A restart is needed only if an incompatible package was already imported or
    one of the pinned application modules was imported before dependency setup.
    """
    if torch_before != torch_after:
        raise RuntimePreflightError(
            f"Torch changed from {torch_before} to {torch_after}; restore the runtime before continuing."
        )
    if dependent_modules_preloaded:
        return {
            "status": "restart_required",
            "action": "restart_before_import_validation",
            "reason": "Transformers, PEFT, Accelerate, or DATE-LM modules were imported before dependency validation.",
        }

    if torchao_version is None:
        return {
            "status": "ready",
            "action": "none",
            "torch_version": torch_after,
            "torchao_version": None,
        }

    try:
        compatible = Version(torchao_version) >= Version("0.4.0")
    except InvalidVersion:
        compatible = False
    if compatible:
        return {
            "status": "ready",
            "action": "keep_torchao",
            "torch_version": torch_after,
            "torchao_version": torchao_version,
            "reason": "Version satisfies PEFT 0.15.2's optional torchao minimum (0.4.0).",
        }
    if torchao_module_loaded:
        return {
            "status": "restart_required",
            "action": "restart_to_remove_loaded_torchao",
            "torch_version": torch_after,
            "torchao_version": torchao_version,
            "reason": "An incompatible torchao version is already imported and cannot safely be unloaded from this Python process.",
        }
    return {
        "status": "remove_optional_then_continue",
        "action": "uninstall_torchao_before_peft_import",
        "torch_version": torch_after,
        "torchao_version": torchao_version,
        "reason": "PEFT 0.15.2 rejects torchao versions below 0.4.0; DATE-LM's unquantized Pythia/LoRA path does not use torchao.",
    }


def prepare_optional_torchao(
    *,
    torch_before: str,
    torchao_version: str | None,
    torchao_module_loaded: bool = False,
    dependent_modules_preloaded: bool = False,
    uninstall_torchao: Callable[[], str] | None = None,
    current_torch_version: Callable[[], str] | None = None,
    current_torchao_version: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Apply the safe pre-import torchao action and verify its postconditions.

    The callbacks keep package-manager effects in the notebook, while making
    the decision and same-process behavior deterministic and unit-testable.
    """
    after = current_torch_version() if current_torch_version else torch_before
    decision = dependency_preflight(
        torch_before=torch_before,
        torch_after=after,
        torchao_version=torchao_version,
        torchao_module_loaded=torchao_module_loaded,
        dependent_modules_preloaded=dependent_modules_preloaded,
    )
    if decision["status"] != "remove_optional_then_continue":
        if decision["status"] == "restart_required":
            raise RuntimePreflightError(decision["reason"])
        return decision
    if uninstall_torchao is None or current_torchao_version is None or current_torch_version is None:
        raise RuntimePreflightError(
            "An incompatible torchao installation must be removed and verified before importing PEFT."
        )
    uninstall_output = uninstall_torchao()
    torch_after = current_torch_version()
    if torch_after != torch_before:
        raise RuntimePreflightError(
            f"Torch changed from {torch_before} to {torch_after} while removing optional torchao."
        )
    remaining = current_torchao_version()
    if remaining is not None:
        raise RuntimePreflightError(
            f"torchao {remaining} remains installed after uninstall; refusing to import PEFT."
        )
    return {
        "status": "ready",
        "action": "removed_incompatible_torchao_in_current_process",
        "torch_version": torch_after,
        "torchao_version": None,
        "removed_torchao_version": torchao_version,
        "uninstall_output": uninstall_output,
        "reason": decision["reason"],
    }


def memory_preflight(
    snapshot: Mapping[str, Any],
    *,
    measured_peak_delta_bytes: int,
    safety_fraction: float = 0.25,
    minimum_margin_bytes: int = 0,
) -> dict[str, Any]:
    """Compare actual free VRAM to a prior measured peak increment plus margin."""
    free = int(snapshot.get("free_bytes", -1))
    if free < 0 or measured_peak_delta_bytes < 0 or not 0 <= safety_fraction < 2:
        raise ValueError("Invalid memory snapshot or measured peak delta")
    total = max(0, int(snapshot.get("total_bytes", 0)))
    margin = max(
        minimum_margin_bytes,
        int(measured_peak_delta_bytes * safety_fraction),
        int(total * 0.05),
    )
    required = int(measured_peak_delta_bytes) + margin
    return {
        "safe": free >= required,
        "free_bytes": free,
        "measured_peak_delta_bytes": int(measured_peak_delta_bytes),
        "safety_margin_bytes": margin,
        "required_free_bytes": required,
        "shortfall_bytes": max(0, required - free),
    }


def cleanup_cuda(torch_module: Any) -> dict[str, Any]:
    """Collect Python references and release unused CUDA allocator blocks safely."""
    collected = gc.collect()
    if not torch_module.cuda.is_available():
        return {"cuda_available": False, "gc_collected": collected}
    torch_module.cuda.synchronize()
    before = {
        "allocated_bytes": int(torch_module.cuda.memory_allocated()),
        "reserved_bytes": int(torch_module.cuda.memory_reserved()),
    }
    torch_module.cuda.empty_cache()
    free, total = torch_module.cuda.mem_get_info()
    return {
        "cuda_available": True,
        "gc_collected": collected,
        "before": before,
        "free_bytes": int(free),
        "total_bytes": int(total),
        "allocated_bytes": int(torch_module.cuda.memory_allocated()),
        "reserved_bytes": int(torch_module.cuda.memory_reserved()),
    }
