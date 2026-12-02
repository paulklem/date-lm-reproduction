"""Locate per-condition training backups among attached inputs.

Kaggle may attach an uploaded ``.zip`` either unchanged or already extracted
into a folder. Both forms are accepted here. A backup is identified only by the
``training_backup_manifest.json`` it carries (dataset, prevalence, seed, run
mode, candidate count), never by its file name. An extracted folder is checked
file-by-file against that manifest and rebuilt into a ZIP under the writable
working directory, so the existing strict ``verify_training_backup`` /
``restore_training_backup`` path (including the LESS optimizer tensor checks)
is reused unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

BACKUP_MANIFEST = "training_backup_manifest.json"
ATTRIBUTION_READY_MODES = frozenset({"full", "learning_rate_pilot", "selected_lr_replacement"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe(relative: str) -> PurePosixPath:
    value = PurePosixPath(relative)
    if value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError(f"Unsafe backup member path: {relative!r}")
    return value


def _identity_matches(manifest: Mapping[str, Any], subset: str, prevalence: float, seed: int) -> bool:
    identity = manifest.get("adapter_identity", {})
    return (
        manifest.get("schema_version") == 1
        and manifest.get("status") == "verified_training_artifacts"
        and identity.get("dataset_subset") == subset
        and abs(float(identity.get("prevalence", -1.0)) - float(prevalence)) < 1e-12
        and int(identity.get("seed", -1)) == int(seed)
        and int(identity.get("candidate_count", -1)) == 500
        and identity.get("run_mode") in ATTRIBUTION_READY_MODES
    )


def _zip_manifest(path: Path) -> dict[str, Any] | None:
    try:
        with ZipFile(path) as archive:
            if BACKUP_MANIFEST not in archive.namelist():
                return None
            return json.loads(archive.read(BACKUP_MANIFEST))
    except (BadZipFile, OSError, json.JSONDecodeError, KeyError):
        return None


def find_training_backup(
    search_roots: Iterable[str | Path], subset: str, prevalence: float, seed: int
) -> dict[str, Any]:
    """Return the single attached backup whose embedded identity matches.

    Historical attribution-only adapter ZIPs carry no training backup manifest
    and therefore can never be selected. If the same backup is attached both as
    a ZIP and as an extracted folder (same adapter-manifest digest), the ZIP is
    preferred. Two different backups for one condition is an error.
    """
    found: dict[str, list[dict[str, Any]]] = {}
    for root in search_roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if path.is_file() and path.suffix.lower() == ".zip":
                manifest = _zip_manifest(path)
                kind = "zip"
                location = path
            elif path.is_file() and path.name == BACKUP_MANIFEST:
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                kind = "extracted_directory"
                location = path.parent
            else:
                continue
            if manifest is None or not _identity_matches(manifest, subset, prevalence, seed):
                continue
            digest = str(manifest.get("adapter_manifest_sha256", ""))
            found.setdefault(digest, []).append(
                {"kind": kind, "path": location.resolve(), "backup_manifest": manifest}
            )
    if not found:
        raise FileNotFoundError(
            f"No attached training backup (ZIP or extracted folder) carries identity "
            f"{subset} {prevalence:.0%} seed {seed} with 500 candidates"
        )
    if len(found) != 1:
        described = {digest[:12]: [str(item["path"]) for item in items] for digest, items in found.items()}
        raise RuntimeError(
            f"Multiple different training backups match {subset} {prevalence:.0%} seed {seed}; "
            f"attach exactly one: {described}"
        )
    (digest, items), = found.items()
    items.sort(key=lambda item: (item["kind"] != "zip", str(item["path"])))
    chosen = items[0]
    return {**chosen, "adapter_manifest_sha256": digest, "alternatives": [str(i["path"]) for i in items[1:]]}


def _expected_members(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    members: dict[str, Mapping[str, Any]] = {}
    for relative, details in manifest.get("adapter_files", {}).items():
        members[f"adapter/{_safe(relative).as_posix()}"] = details
    selection = manifest.get("learning_rate_selection")
    if selection:
        members[_safe(selection["relative_path"]).as_posix()] = selection
    return members


def materialize_training_backup_archive(
    source: str | Path, work_dir: str | Path
) -> dict[str, Any]:
    """Return a verified ZIP path for a backup given as a ZIP or an extracted folder.

    A ZIP is verified in place. A folder must contain exactly the files listed
    in its ``training_backup_manifest.json`` with matching sizes and SHA-256;
    it is then re-packed (write-once) under ``work_dir`` and verified with the
    project's strict ``verify_training_backup``.
    """
    from .training_backup import verify_training_backup

    source = Path(source).expanduser().resolve()
    if source.is_file():
        verified = verify_training_backup(source)
        return {"archive_path": str(source), "source_kind": "zip", "verified": verified}
    if not source.is_dir():
        raise FileNotFoundError(f"Training backup not found: {source}")
    manifest_path = source / BACKUP_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Extracted backup folder has no {BACKUP_MANIFEST}: {source}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = _expected_members(manifest)
    present = {
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and path.name != BACKUP_MANIFEST
    }
    missing = sorted(set(expected) - present)
    extra = sorted(present - set(expected))
    if missing or extra:
        raise ValueError(
            f"Extracted backup folder does not match its inventory (missing={missing[:5]}, extra={extra[:5]})"
        )
    for relative, details in expected.items():
        path = source.joinpath(*PurePosixPath(relative).parts)
        if path.stat().st_size != int(details["size_bytes"]) or _sha256(path) != details["sha256"]:
            raise ValueError(f"Extracted backup file checksum mismatch: {relative}")
    identity = manifest["adapter_identity"]
    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    name = (
        f"DATE-LM_{identity['dataset_subset']}_{int(round(float(identity['prevalence']) * 100)):02d}pct_"
        f"seed{int(identity['seed'])}_rebuilt_{str(manifest['adapter_manifest_sha256'])[:16]}.zip"
    )
    target = work / name
    if not target.exists():
        temporary = target.with_name(target.name + ".tmp")
        if temporary.exists():
            raise FileExistsError(f"Preserving interrupted rebuilt-backup write: {temporary}")
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for relative in sorted(expected):
                archive.write(source.joinpath(*PurePosixPath(relative).parts), relative)
            archive.writestr(BACKUP_MANIFEST, manifest_bytes)
        os.replace(temporary, target)
    verified = verify_training_backup(target)
    if verified["backup_manifest"] != manifest:
        raise ValueError(f"Existing rebuilt backup differs from the attached folder: {target}")
    return {
        "archive_path": str(target),
        "source_kind": "extracted_directory",
        "source_directory": str(source),
        "verified": verified,
    }
