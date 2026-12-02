"""Verified, no-overwrite export and restore for extension_data."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _role(relative: str) -> tuple[str, bool]:
    if relative.startswith(("datasets/", "manifests/", "inputs/", "results/")):
        return "analysis_or_scoring_input", True
    if "/checkpoint-" in relative:
        return "training_resume_checkpoint", False
    if relative.startswith("adapters/"):
        return "fine_tuned_adapter", True
    if relative.endswith((".png", ".log", ".txt")):
        return "diagnostic_or_figure", False
    return "supporting_extension_artifact", True


def create_extension_archive(
    extension_data_dir: str | Path,
    output_dir: str | Path,
    *,
    stage: str = "snapshot",
) -> dict[str, Any]:
    """Create a unique, verified ZIP directly in output_dir; omit old ZIPs."""
    source = Path(extension_data_dir).resolve()
    output = Path(output_dir).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Extension data directory not found: {source}")
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_path = output / f"date_lm_extension_{stage}_{stamp}.zip"
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite extension archive: {archive_path}")
    members = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() == ".zip" or path.name.endswith((".tmp", ".lock")):
            continue
        relative = path.relative_to(source).as_posix()
        role, required = _role(relative)
        members.append((relative, path, role, required))
    if not members:
        raise ValueError("No extension artifacts found to export")
    files = {
        relative: {
            "sha256": _hash(path), "size_bytes": path.stat().st_size,
            "role": role, "required_for_analysis_or_scoring": required,
        }
        for relative, path, role, required in members
    }
    export_manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "stage": stage,
        "source_directory_role": "configured extension_data root; path intentionally omitted",
        "payload_root": "extension_data/",
        "payload_file_count": len(files),
        "files": files,
    }
    temp_path = archive_path.with_suffix(".zip.tmp")
    if temp_path.exists():
        raise FileExistsError(f"Preserving interrupted extension export: {temp_path}")
    try:
        with ZipFile(temp_path, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for relative, path, _role_name, _required in members:
                archive.write(path, f"extension_data/{relative}")
            archive.writestr("extension_checkpoint_manifest.json", json.dumps(export_manifest, indent=2, sort_keys=True))
        os.replace(temp_path, archive_path)
        verified = verify_extension_archive(archive_path)
        return {**verified, "archive_path": str(archive_path), "archive_size_bytes": archive_path.stat().st_size}
    except Exception:
        # Preserve the temp ZIP as evidence if construction or verification failed.
        raise


def verify_extension_archive(archive_path: str | Path) -> dict[str, Any]:
    path = Path(archive_path)
    archive_sha = _hash(path)
    try:
        with ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Extension archive CRC failure at {bad}")
            manifest = json.loads(archive.read("extension_checkpoint_manifest.json"))
            members = set(archive.namelist())
            files = manifest.get("files", {})
            if len(files) != int(manifest.get("payload_file_count", -1)) or not files:
                raise ValueError("Extension archive manifest file count is inconsistent")
            for relative, details in files.items():
                candidate = PurePosixPath(relative)
                if candidate.is_absolute() or ".." in candidate.parts:
                    raise ValueError(f"Unsafe extension archive path: {relative}")
                member = f"extension_data/{candidate.as_posix()}"
                if member not in members:
                    raise ValueError(f"Extension archive missing {member}")
                payload = archive.read(member)
                if len(payload) != int(details["size_bytes"]) or hashlib.sha256(payload).hexdigest() != details["sha256"]:
                    raise ValueError(f"Extension archive file checksum mismatch: {member}")
            return {"status": "verified", "archive_sha256": archive_sha, "payload_file_count": len(files), "manifest": manifest}
    except (BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid extension archive: {path}") from exc


def restore_extension_archive(archive_path: str | Path, destination: str | Path) -> dict[str, Any]:
    """Verify first; restore without replacing any different existing artifact."""
    verified = verify_extension_archive(archive_path)
    target = Path(destination).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        pending = []
        for relative, details in verified["manifest"]["files"].items():
            payload = archive.read(f"extension_data/{relative}")
            dest = (target / relative).resolve()
            if not dest.is_relative_to(target):
                raise ValueError(f"Unsafe restore path: {relative}")
            if dest.exists():
                if not dest.is_file() or dest.stat().st_size != int(details["size_bytes"]) or _hash(dest) != details["sha256"]:
                    raise FileExistsError(f"Restore conflict; preserving existing file: {dest}")
            else:
                pending.append((dest, payload))
        # All conflicts are checked before the first new file is written.
        staged = []
        try:
            for dest, payload in pending:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".restore.tmp", delete=False) as temp:
                    temp.write(payload)
                    staged.append((Path(temp.name), dest))
            for temp, dest in staged:
                os.replace(temp, dest)
        except Exception:
            for temp, _dest in staged:
                temp.unlink(missing_ok=True)
            raise
    return {"status": "restored", "destination": str(target), "archive_sha256": verified["archive_sha256"], "restored_file_count": len(pending)}
