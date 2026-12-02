"""Resolve DATE-LM's vendored ``dattri`` package without site-package shadowing."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType


def activate_upstream_dattri(repository_root: str | Path) -> ModuleType:
    """Load `dattri` from one specific DATE-LM checkout or fail loudly.

    A preloaded or installed `dattri` package can otherwise silently win over
    the pinned source tree. Clear that module namespace, prepend the checkout,
    and verify the imported module's origin before returning it.
    """
    root = Path(repository_root).resolve()
    package_dir = root / "dattri"
    init_file = package_dir / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(
            f"Expected DATE-LM's dattri package at {init_file}. "
            "Initialize the pinned repository submodules before importing."
        )

    for name in tuple(sys.modules):
        if name == "dattri" or name.startswith("dattri."):
            del sys.modules[name]
    root_str = str(root)
    sys.path[:] = [
        entry for entry in sys.path if str(Path(entry or ".").resolve()) != root_str
    ]
    sys.path.insert(0, root_str)
    importlib.invalidate_caches()

    module = importlib.import_module("dattri")
    origin = (
        Path(module.__file__).resolve() if getattr(module, "__file__", None) else None
    )
    try:
        if origin is None:
            raise ValueError("module has no concrete __file__")
        origin.relative_to(package_dir.resolve())
    except ValueError as exc:
        for name in tuple(sys.modules):
            if name == "dattri" or name.startswith("dattri."):
                del sys.modules[name]
        raise ImportError(
            f"Resolved dattri from {origin}, expected the pinned DATE-LM source under {package_dir}"
        ) from exc
    return module
