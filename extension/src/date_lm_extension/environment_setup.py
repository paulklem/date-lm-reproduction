"""Safe Kaggle setup for the pinned DATE-LM extension runtime.

This prepares only public source/dependencies under the writable runtime. It
never inspects or fabricates the project's source manifest and never writes to
an attached Kaggle Dataset.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

OFFICIAL_URL = "https://github.com/DataAttributionEval/DATE-LM.git"
PINNED_COMMIT = "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
TORCHAO_RECEIPT_KEY = "_DATE_LM_EXTENSION_PREFLIGHT_RECEIPT"
PROTECTED_IMPORTS = (
    "transformers", "peft", "accelerate", "dattri", "litgpt", "methods", "model_utils"
)


def _run(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(
        args, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout.rstrip("\r\n")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _meaningful_status_lines(status: str) -> list[str]:
    # Import lazily so extension setup stays independent of the project source
    # package during its first path bootstrap.
    from date_lm_project.compatibility import meaningful_porcelain_lines
    return meaningful_porcelain_lines(status)


def import_pinned_date_lm_attributor(worktree: str | Path):
    """Import DATE-LM's real methods.dattri from the verified patched worktree.

    Upstream ``methods/dattri.py`` imports ``model_utils`` as a top-level
    module. The DATE-LM repository root alone cannot resolve that sibling;
    its ``methods`` directory must also be on ``sys.path``. We verify both
    origins and refuse to reuse modules loaded from another checkout.
    """
    from date_lm_project.compatibility import (
        meaningful_porcelain_lines,
        prepare_compatibility_worktree,
    )

    root = Path(worktree).expanduser().resolve()
    methods_dir = root / "methods"
    model_utils_candidates = (root / "model_utils.py", methods_dir / "model_utils.py")
    model_utils_sources = [path for path in model_utils_candidates if path.is_file()]
    if not model_utils_sources:
        raise FileNotFoundError(
            "Pinned DATE-LM checkout has no model_utils.py at the repository root or methods/: "
            f"{root}"
        )
    # dattri.py inserts the repository root at sys.path[0] before its import,
    # so use that source if both locations exist, matching upstream resolution.
    expected_model_utils = model_utils_sources[0]
    expected = {
        "model_utils": expected_model_utils,
        "methods.dattri": methods_dir / "dattri.py",
    }
    for module_name, file_path in expected.items():
        if not file_path.is_file():
            raise FileNotFoundError(f"Pinned DATE-LM source is missing {file_path}")
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            loaded_path = getattr(loaded, "__file__", None)
            if loaded_path is None or Path(loaded_path).resolve() != file_path.resolve():
                raise RuntimeError(
                    f"{module_name} was already imported from {loaded_path!r}; "
                    "restart the kernel before loading the pinned DATE-LM worktree"
                )
    head = _run(["git", "rev-parse", "HEAD"], cwd=root)
    if head != PINNED_COMMIT:
        raise RuntimeError(f"DATE-LM methods import requires pinned HEAD {PINNED_COMMIT}; got {head}")
    official = root.parent / f"DATE-LM-{PINNED_COMMIT[:12]}"
    if not (official / ".git").exists():
        raise FileNotFoundError(f"Pinned official DATE-LM checkout is missing: {official}")
    # Re-run the shared exact-source/diff verifier immediately before import;
    # matching only filenames or diff sizes is not sufficient provenance.
    prepare_compatibility_worktree(official, root, PINNED_COMMIT)
    changed = set(_run(["git", "diff", "HEAD", "--name-only"], cwd=root).splitlines())
    expected_changed = {"methods/dattri.py", "evaluation/evaluate_application.py"}
    if changed != expected_changed:
        raise RuntimeError(f"Patched DATE-LM source identity changed: {sorted(changed)}")
    numstat = set(_run(["git", "diff", "HEAD", "--numstat"], cwd=root).splitlines())
    if numstat != {"2\t2\tmethods/dattri.py", "1\t0\tevaluation/evaluate_application.py"}:
        raise RuntimeError("Patched DATE-LM source has unexpected compatibility diff sizes")
    diff_check = subprocess.run(
        ["git", "diff", "HEAD", "--check"], cwd=root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if diff_check.returncode:
        raise RuntimeError("Patched DATE-LM source failed git diff --check: " + diff_check.stdout)
    status = _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root)
    unexpected_status = meaningful_porcelain_lines(status)
    if unexpected_status != [" M evaluation/evaluate_application.py", " M methods/dattri.py"]:
        raise RuntimeError(f"Patched DATE-LM worktree status is unexpected: {unexpected_status}")

    # Upstream itself prepends root before importing model_utils. Keep the
    # methods directory available after root for checkouts that store the
    # helper beside dattri.py instead.
    path_entries = {str(root), str(methods_dir)}
    sys.path[:] = [entry for entry in sys.path if str(Path(entry or ".").resolve()) not in path_entries]
    sys.path[0:0] = [str(root), str(methods_dir)]
    importlib.invalidate_caches()
    upstream_dattri = importlib.import_module("methods.dattri")
    model_utils = importlib.import_module("model_utils")
    for module_name, module in (("methods.dattri", upstream_dattri), ("model_utils", model_utils)):
        origin = Path(module.__file__).resolve() if getattr(module, "__file__", None) else None
        if origin != expected[module_name].resolve():
            raise ImportError(
                f"Resolved {module_name} from {origin}; expected pinned source {expected[module_name]}"
            )
    return upstream_dattri


def _requirement_pins(path: Path) -> list[tuple[str, str]]:
    pins = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*==\s*([A-Za-z0-9_.+-]+)", item)
        if match:
            pins.append((match.group(1), match.group(2)))
    if not pins:
        raise ValueError(f"No exact package pins found in {path}")
    return pins


def _torchao_preflight(
    *, preflight_receipt: Mapping[str, str] | None,
) -> dict[str, Any]:
    from date_lm_project.runtime_checks import prepare_optional_torchao, RuntimePreflightError
    from importlib.util import find_spec

    torch_before = _version("torch")
    if torch_before is None:
        raise RuntimeError("Kaggle PyTorch distribution metadata is missing")
    torchao_before = _version("torchao")
    if torchao_before is None:
        try:
            torchao_before = "unknown" if find_spec("torchao") is not None else None
        except (ImportError, ValueError):
            torchao_before = "unknown"
    if preflight_receipt is not None:
        if (torch_before != preflight_receipt.get("torch_version")
                or _version("torchao") != preflight_receipt.get("torchao_version_after")):
            raise RuntimeError("The runtime changed after dependency preflight; inspect package changes before continuing")
        return {"status": "ready", "action": "reused_verified_same_process_preflight",
                "torch_version": torch_before, "torchao_version": _version("torchao")}

    preloaded = sorted(
        name for name in sys.modules
        if any(name == root or name.startswith(root + ".") for root in PROTECTED_IMPORTS)
    )
    torchao_loaded = any(name == "torchao" or name.startswith("torchao.") for name in sys.modules)

    def uninstall() -> str:
        return subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
            check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        ).stdout

    try:
        result = prepare_optional_torchao(
            torch_before=torch_before, torchao_version=torchao_before,
            torchao_module_loaded=torchao_loaded, dependent_modules_preloaded=bool(preloaded),
            uninstall_torchao=uninstall,
            current_torch_version=lambda: _version("torch") or "",
            current_torchao_version=lambda: _version("torchao"),
        )
    except RuntimePreflightError as exc:
        raise RuntimeError(f"Dependency preflight cannot safely continue: {exc}") from exc
    if result["status"] != "ready":
        raise RuntimeError(f"Dependency preflight did not reach ready status: {result}")
    return result


def _ensure_dependencies(project: Path, *, protected_were_loaded: bool) -> dict[str, Any]:
    requirements = project / "requirements-gpu.txt"
    if not requirements.is_file():
        raise FileNotFoundError(f"Extension dependency pins are missing: {requirements}")
    pins = _requirement_pins(requirements)

    def mismatches() -> list[tuple[str, str, str | None]]:
        return [(name, expected, _version(name)) for name, expected in pins
                if _version(name) != expected]

    before_torch = _version("torch")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Kaggle's CUDA-enabled PyTorch must be present before extension setup") from exc
    torch_runtime_before = str(torch.__version__)
    torch_cuda_before = torch.version.cuda
    if before_torch != torch_runtime_before:
        raise RuntimeError(f"PyTorch runtime/distribution versions disagree: {torch_runtime_before} vs {before_torch}")
    missing = mismatches()
    install_output = None
    if missing:
        if protected_were_loaded:
            details = ", ".join(f"{name}: expected {expected}, found {actual}" for name, expected, actual in missing)
            raise RuntimeError(
                "Pinned dependencies differ after protected libraries were imported; refusing an in-process package swap: "
                + details
            )
        install_output = _run([
            sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed",
            "-r", str(requirements),
        ])
    after_torch = _version("torch")
    if before_torch != after_torch or str(torch.__version__) != torch_runtime_before:
        raise RuntimeError(f"Dependency resolution changed Kaggle PyTorch from {before_torch} to {after_torch}; stop")
    missing = mismatches()
    if missing:
        details = ", ".join(f"{name}: expected {expected}, found {actual}" for name, expected, actual in missing)
        raise RuntimeError("Kaggle dependencies do not match requirements-gpu.txt: " + details)
    return {"requirements_file": str(requirements), "pins": dict(pins),
            "versions": {name: _version(name) for name, _ in pins},
            "install_performed": install_output is not None,
            "install_output_sha256": hashlib.sha256(install_output.encode()).hexdigest() if install_output else None,
            "torch_version_before_after": [before_torch, after_torch],
            "torch_runtime_version": torch_runtime_before,
            "torch_cuda_runtime": torch_cuda_before}


def _prepare_official_checkout(working_root: Path) -> Path:
    official = working_root / f"DATE-LM-{PINNED_COMMIT[:12]}"
    if official.exists():
        if not (official / ".git").exists():
            raise RuntimeError(f"Preserving existing non-Git path; choose another Kaggle working root: {official}")
        remote = _run(["git", "remote", "get-url", "origin"], cwd=official).rstrip("/")
        if remote.removesuffix(".git") != OFFICIAL_URL.removesuffix(".git"):
            raise RuntimeError(f"Existing DATE-LM checkout has unexpected origin {remote}; it was not changed")
        head = _run(["git", "rev-parse", "HEAD"], cwd=official)
        status = _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=official)
        if head != PINNED_COMMIT or _meaningful_status_lines(status):
            raise RuntimeError(f"Existing DATE-LM checkout is not clean at the required commit; preserve and inspect: {official}")
    else:
        staging = working_root / f".DATE-LM-{PINNED_COMMIT[:12]}.clone"
        if staging.exists():
            raise RuntimeError(f"An interrupted clone exists at {staging}; inspect it and choose a clean staging path")
        _run(["git", "clone", "--no-checkout", OFFICIAL_URL, str(staging)])
        _run(["git", "fetch", "--no-tags", "origin", PINNED_COMMIT], cwd=staging)
        _run(["git", "checkout", "--detach", PINNED_COMMIT], cwd=staging)
        if (staging / ".gitmodules").is_file():
            _run(["git", "submodule", "sync", "--recursive"], cwd=staging)
            _run(["git", "submodule", "update", "--init", "--recursive"], cwd=staging)
        if _run(["git", "rev-parse", "HEAD"], cwd=staging) != PINNED_COMMIT:
            raise RuntimeError("Fresh DATE-LM clone did not resolve to the exact pinned commit")
        staging_status = _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=staging)
        if _meaningful_status_lines(staging_status):
            raise RuntimeError(f"Fresh pinned DATE-LM clone is not clean; inspect {staging}")
        staging.replace(official)

    if (official / ".gitmodules").is_file():
        _run(["git", "submodule", "sync", "--recursive"], cwd=official)
        _run(["git", "submodule", "update", "--init", "--recursive"], cwd=official)
    remote = _run(["git", "remote", "get-url", "origin"], cwd=official).rstrip("/")
    head = _run(["git", "rev-parse", "HEAD"], cwd=official)
    status = _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=official)
    if remote.removesuffix(".git") != OFFICIAL_URL.removesuffix(".git"):
        raise RuntimeError(f"DATE-LM checkout origin changed unexpectedly: {remote}")
    if head != PINNED_COMMIT or _meaningful_status_lines(status):
        raise RuntimeError("DATE-LM checkout failed final commit/cleanliness verification")
    return official


def prepare_extension_environment(
    project_dir: str | Path,
    output_dir: str | Path,
    *,
    working_root: str | Path = "/kaggle/working",
    preflight_receipt: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Install/verify pinned app dependencies and prepare exact upstream worktrees.

    Existing Kaggle inputs are read-only. All clones, patches, and reports are
    created below ``working_root``/``output_dir``. A prior same-process
    preflight receipt permits safe continuation after a notebook cell failed
    after imports; dependencies are verified but never reinstalled then.
    """
    project = Path(project_dir).expanduser().resolve()
    working = Path(working_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not (project / "reproduction" / "src" / "date_lm_project" / "compatibility.py").is_file():
        raise FileNotFoundError(f"Project compatibility utility not found under {project}")
    if not working.is_dir() or not output.is_relative_to(working):
        raise ValueError("Kaggle working/output paths must exist and generated output must stay under /kaggle/working")

    protected_were_loaded = any(
        name == root or name.startswith(root + ".") for name in sys.modules for root in PROTECTED_IMPORTS
    )
    preflight = _torchao_preflight(preflight_receipt=preflight_receipt)
    receipt = {"torch_version": preflight["torch_version"],
               "torchao_version_after": preflight.get("torchao_version")}
    dependencies = _ensure_dependencies(project, protected_were_loaded=protected_were_loaded)

    official = _prepare_official_checkout(working)
    from date_lm_project.compatibility import prepare_compatibility_worktree
    patched = working / f"DATE-LM-patched-{PINNED_COMMIT[:12]}-extension-v1"
    patch_result = prepare_compatibility_worktree(official, patched, PINNED_COMMIT)
    if (patched / ".gitmodules").is_file():
        _run(["git", "submodule", "sync", "--recursive"], cwd=patched)
        _run(["git", "submodule", "update", "--init", "--recursive"], cwd=patched)
    # Re-run the fail-closed verifier after submodule materialization.
    patch_result = prepare_compatibility_worktree(official, patched, PINNED_COMMIT)
    changed = set(_run(["git", "diff", "HEAD", "--name-only"], cwd=patched).splitlines())
    expected = {"methods/dattri.py", "evaluation/evaluate_application.py"}
    if changed != expected or not (patched / "dattri" / "__init__.py").is_file():
        raise RuntimeError(f"Patched DATE-LM worktree identity is invalid: changed={sorted(changed)}")
    os.environ["DATE_LM_UPSTREAM_DIR"] = str(patched)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "official_remote": _run(["git", "remote", "get-url", "origin"], cwd=official),
        "official_checkout": str(official),
        "official_commit": _run(["git", "rev-parse", "HEAD"], cwd=official),
        "official_status": _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=official),
        "patched_worktree": str(patched),
        "vendored_dattri_source": str(patched / "dattri"),
        "patched_commit": _run(["git", "rev-parse", "HEAD"], cwd=patched),
        "patched_status": _run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=patched),
        "compatibility": patch_result,
        "torchao_preflight": {k: v for k, v in preflight.items() if k != "uninstall_output"},
        "dependencies": dependencies,
        "project_source_manifest_used": False,
        "generated_files_root": str(working),
    }
    if report["official_commit"] != PINNED_COMMIT or report["patched_commit"] != PINNED_COMMIT:
        raise RuntimeError("Official and patched DATE-LM worktrees do not both match the pinned commit")
    if _meaningful_status_lines(report["official_status"]) or _meaningful_status_lines(report["patched_status"]) != [
        " M evaluation/evaluate_application.py", " M methods/dattri.py"
    ]:
        raise RuntimeError("DATE-LM worktree status differs from the expected clean/source-patched identities")

    output.mkdir(parents=True, exist_ok=True)
    log_root = output / "environment" / "date_lm_setup"
    log_root.mkdir(parents=True, exist_ok=True)
    report_path = log_root / f"{PINNED_COMMIT[:12]}-{patch_result['compatibility_diff_sha256'][:12]}.json"
    payload = (json.dumps(report, indent=2) + "\n").encode()
    if report_path.exists() and report_path.read_bytes() != payload:
        # Timestamp changes across reruns, so use a timestamped immutable record.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        report_path = log_root / f"{PINNED_COMMIT[:12]}-{patch_result['compatibility_diff_sha256'][:12]}-{stamp}.json"
    if not report_path.exists():
        report_path.write_bytes(payload)
    report["setup_report_path"] = str(report_path)
    report["preflight_receipt"] = receipt
    return report
