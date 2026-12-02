"""Project directory bootstrap and source provenance helpers (standard library only)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

_PROJECT_MARKER = Path("reproduction/src/date_lm_project/project_setup.py")
_CANONICAL_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    ".huggingface",
    "logs",
    "outputs",
    "artifacts",
    "checkpoints",
    "models",
    "upstream",
    "wandb",
    "tensorboard",
    "dist",
    "DATE-LM",  # pinned upstream submodule; verified by its Git commit, not by this hash
    "presentation",
    "quickstart_output",
}
# Data and result folders: only their README/.gitkeep belong to the portable source tree.
_CANONICAL_DATA_DIRS = {("extension", "data"), ("extension", "results"), ("reproduction", "results")}
_CANONICAL_DATA_KEEP = {".gitkeep", "README.md"}
_CANONICAL_SKIP_NAMES = {"project_source_manifest.json", ".DS_Store", "Thumbs.db"}
_CANONICAL_SKIP_SUFFIXES = {
    ".pyc",
    ".log",
    ".tmp",
    ".safetensors",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".gguf",
    ".zip",
}


def find_project_root(path: str | Path) -> Path:
    """Return the directory containing the expected project marker."""
    candidate = Path(path).expanduser().resolve()
    if (candidate / _PROJECT_MARKER).is_file():
        return candidate
    matches = (
        [
            child.resolve()
            for child in candidate.iterdir()
            if child.is_dir() and (child / _PROJECT_MARKER).is_file()
        ]
        if candidate.is_dir()
        else []
    )
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Expected {_PROJECT_MARKER.as_posix()} at {candidate} or in exactly one child directory"
    )


def _validate_zip_members(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if member.is_absolute() or ".." in member.parts or "\\" in info.filename:
            raise ValueError(f"Unsafe path in project ZIP: {info.filename!r}")
        target = (root / Path(*member.parts)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(
                f"ZIP member escapes extraction directory: {info.filename!r}"
            )
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(
                f"Symbolic links are not allowed in project ZIPs: {info.filename!r}"
            )


def extract_project_zip(zip_path: str | Path, destination: str | Path) -> Path:
    """Safely extract a project ZIP without replacing an existing directory."""
    archive_path = Path(zip_path).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if destination_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing project directory: {destination_path}"
        )
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="date_lm_zip_") as temp_name:
        staging = Path(temp_name)
        with zipfile.ZipFile(archive_path) as archive:
            _validate_zip_members(archive, staging)
            archive.extractall(staging)
        project_root = find_project_root(staging)
        shutil.move(str(project_root), str(destination_path))
    return destination_path


def project_zip_tree_sha256(zip_path: str | Path) -> str:
    """Hash a ZIP's project source tree after safe extraction to a temporary directory."""
    archive_path = Path(zip_path).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="date_lm_zip_hash_") as temp_name:
        staging = Path(temp_name)
        with zipfile.ZipFile(archive_path) as archive:
            _validate_zip_members(archive, staging)
            archive.extractall(staging)
        project_root = find_project_root(staging)
        return _tree_sha256(project_root)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_project_files(project_dir: str | Path) -> list[tuple[str, Path]]:
    """Return the exact portable source file list used for ZIPs and tree hashes.

    Relative POSIX names are sorted by UTF-8 bytes so Windows and Linux produce
    the same order regardless of their native path comparison rules.
    """
    root = Path(project_dir).expanduser().resolve()
    entries: list[tuple[str, Path]] = []
    for current, directories, filenames in os.walk(root, topdown=True):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root)
        parts = relative_dir.parts
        if tuple(parts[:2]) in _CANONICAL_DATA_DIRS:
            directories.clear()
            filenames = [name for name in filenames if name in _CANONICAL_DATA_KEEP]
        else:
            directories[:] = sorted(
                name for name in directories
                if name not in _CANONICAL_SKIP_DIRS and not name.endswith(".egg-info")
            )
        for filename in filenames:
            path = current_path / filename
            relative_name = path.relative_to(root).as_posix()
            if (
                filename in _CANONICAL_SKIP_NAMES
                or path.suffix.lower() in _CANONICAL_SKIP_SUFFIXES
            ):
                continue
            entries.append((relative_name, path))
    return sorted(entries, key=lambda entry: entry[0].encode("utf-8"))


def _tree_sha256(project_dir: Path) -> str:
    digest = hashlib.sha256()
    for relative_name, path in canonical_project_files(project_dir):
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def source_provenance(
    project_dir: str | Path, archive_path: str | Path | None = None
) -> dict[str, Any]:
    """Record a Git revision when available plus a content digest for any source form."""
    root = find_project_root(project_dir)
    git_commit = None
    git_dirty = None
    if (root / ".git").exists():
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        if commit.returncode == 0:
            git_commit = commit.stdout.strip()
            dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                check=False,
                capture_output=True,
                text=True,
            )
            git_dirty = dirty.stdout.strip() if dirty.returncode == 0 else None
    tree_sha = _tree_sha256(root)
    revision_manifest_path = root / "project_source_manifest.json"
    if revision_manifest_path.is_file():
        revision_manifest = json.loads(
            revision_manifest_path.read_text(encoding="utf-8")
        )
        expected_tree = revision_manifest.get("project_tree_sha256")
        if expected_tree and expected_tree != tree_sha:
            raise ValueError(
                "Project source manifest does not match the extracted source tree"
            )
        if git_commit is None:
            git_commit = revision_manifest.get("project_git_commit")
            git_dirty = revision_manifest.get("project_git_dirty")
    return {
        "project_git_commit": git_commit,
        "project_git_dirty": git_dirty,
        "project_tree_sha256": tree_sha,
        "project_zip_sha256": sha256_file(archive_path)
        if archive_path is not None
        else None,
        "project_dir": str(root),
    }


def write_json_atomic(path: str | Path, value: dict[str, Any]) -> None:
    """Write a JSON object atomically, preserving any prior file on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, target)
