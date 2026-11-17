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

_PROJECT_MARKER = Path("docs/PROJECT_STATE.md")
_IGNORE_TREE_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".huggingface", "inputs", "results", "datasets", "logs", "outputs", "artifacts", "checkpoints", "models", "upstream", "wandb", "tensorboard", "dist"}


def find_project_root(path: str | Path) -> Path:
    """Return the directory containing the expected project marker."""
    candidate = Path(path).expanduser().resolve()
    if (candidate / _PROJECT_MARKER).is_file():
        return candidate
    matches = [child.resolve() for child in candidate.iterdir()
               if child.is_dir() and (child / _PROJECT_MARKER).is_file()] if candidate.is_dir() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Expected {_PROJECT_MARKER.as_posix()} at {candidate} or in exactly one child directory")


def _validate_zip_members(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if member.is_absolute() or ".." in member.parts or "\\" in info.filename:
            raise ValueError(f"Unsafe path in project ZIP: {info.filename!r}")
        target = (root / Path(*member.parts)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"ZIP member escapes extraction directory: {info.filename!r}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(f"Symbolic links are not allowed in project ZIPs: {info.filename!r}")


def extract_project_zip(zip_path: str | Path, destination: str | Path) -> Path:
    """Safely extract a project ZIP without replacing an existing directory."""
    archive_path = Path(zip_path).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if destination_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing project directory: {destination_path}")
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


def _tree_sha256(project_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in project_dir.rglob("*") if p.is_file()):
        relative = path.relative_to(project_dir)
        if any(part in _IGNORE_TREE_DIRS for part in relative.parts):
            continue
        if path.name == "project_source_manifest.json":
            continue
        if path.name in {".DS_Store", "Thumbs.db"} or path.suffix.lower() in {
            ".pyc", ".log", ".tmp", ".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".zip"
        }:
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def source_provenance(project_dir: str | Path, archive_path: str | Path | None = None) -> dict[str, Any]:
    """Record a Git revision when available plus a content digest for any source form."""
    root = find_project_root(project_dir)
    git_commit = None
    git_dirty = None
    if (root / ".git").exists():
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                check=False, capture_output=True, text=True)
        if commit.returncode == 0:
            git_commit = commit.stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                   check=False, capture_output=True, text=True)
            git_dirty = dirty.stdout.strip() if dirty.returncode == 0 else None
    tree_sha = _tree_sha256(root)
    revision_manifest_path = root / "project_source_manifest.json"
    if revision_manifest_path.is_file():
        revision_manifest = json.loads(revision_manifest_path.read_text(encoding="utf-8"))
        expected_tree = revision_manifest.get("project_tree_sha256")
        if expected_tree and expected_tree != tree_sha:
            raise ValueError("Project source manifest does not match the extracted source tree")
        if git_commit is None:
            git_commit = revision_manifest.get("project_git_commit")
            git_dirty = revision_manifest.get("project_git_dirty")
    return {
        "project_git_commit": git_commit,
        "project_git_dirty": git_dirty,
        "project_tree_sha256": tree_sha,
        "project_zip_sha256": sha256_file(archive_path) if archive_path is not None else None,
        "project_dir": str(root),
    }


def write_json_atomic(path: str | Path, value: dict[str, Any]) -> None:
    """Write a JSON object atomically, preserving any prior file on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, target)
