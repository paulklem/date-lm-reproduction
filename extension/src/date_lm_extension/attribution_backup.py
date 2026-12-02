"""Per-condition, independently verifiable backups of completed attribution results.

One ZIP holds every *validated* method result for one (dataset, prevalence,
seed) adapter, plus the adapter's identity/provenance files, the LESS runtime
gate report when LESS is included, source-file digests, and a manifest. Model
weights are not duplicated; they live in the training backup whose identity is
recorded here.

Verification re-reads the real score arrays: every method directory is
extracted and checked with ``date_lm_extension.scoring.validate_expanded_attribution_result``
(IDs, hashes, complete ordered references, evaluation inputs/views, finite
matrix, checksums, mean aggregation), and every method must cite the same
adapter manifest digest as the backup. Creating a backup never recomputes or
modifies attribution, so a failed export can simply be retried.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

BACKUP_MANIFEST = "attribution_backup_manifest.json"
METHOD_ORDER = ("Grad_Dot", "Grad_Sim", "LESS")
SCORE_DIRECTION = (
    "Each scores.json value is torch.mean over the complete ordered reference set of the pinned "
    "DATE-LM attributor's candidate-by-reference scores (raw matrix saved alongside). Higher = the "
    "candidate is ranked as more influential on the unsafe references, i.e. more likely unsafe; "
    "ranking metrics treat label 1 (Unsafe) as the positive class with higher scores ranked first."
)
ADAPTER_IDENTITY_FILES = (
    "adapter_manifest.json", "adapter_config.json", "training_config.json", "training_check.json",
    "training_runtime.json", "zero_supervision_audit.json", "less_optimizer_provenance.json",
    "optimizer_parameter_mapping.json",
)
SOURCE_GLOBS = (
    "extension/src/date_lm_extension/*.py", "extension/src/date_lm_extension/*.json",
    "reproduction/src/date_lm_project/*.py", "reproduction/configs/*.yaml",
    "extension/notebooks/attribution.ipynb", "extension/notebooks/analysis.ipynb",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe(relative: str) -> PurePosixPath:
    value = PurePosixPath(relative)
    if value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError(f"Unsafe attribution backup path: {relative!r}")
    return value


def condition_result_root(subset: str, prevalence: float, seed: int) -> PurePosixPath:
    return PurePosixPath("results", "retrained_attribution", subset,
                         f"unsafe_{int(round(prevalence * 100)):02d}pct", f"seed_{int(seed)}")


def method_result_relative(subset: str, prevalence: float, seed: int, method: str, chunk_size: int) -> PurePosixPath:
    if method not in METHOD_ORDER:
        raise ValueError(f"Unknown attribution method: {method}")
    return condition_result_root(subset, prevalence, seed) / method / f"chunk_size_{int(chunk_size)}"


def less_gate_report_relative(subset: str, prevalence: float, seed: int) -> PurePosixPath:
    return PurePosixPath("validation", "less_checkpoint_compatibility", subset,
                         f"unsafe_{int(round(prevalence * 100)):02d}pct", f"seed_{int(seed)}", "less_runtime_gate.json")


def _validate_less_gate(gate: Mapping[str, Any], *, subset: str, adapter_sha: str, optimizer_sha: str | None) -> None:
    if (gate.get("status") != "passed" or gate.get("subset") != subset
            or gate.get("adapter_manifest_sha256") != adapter_sha
            or not optimizer_sha or gate.get("optimizer_bin_sha256") != optimizer_sha):
        raise ValueError("LESS results require a passing runtime gate report for this exact adapter and optimizer.bin")


def _validate_method_dir(result_dir: Path, method: str, *, subset: str, prevalence: float, seed: int,
                         adapter_sha: str, scoring_info: Mapping[str, Any],
                         reference_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from .scoring import validate_expanded_attribution_result

    checked = validate_expanded_attribution_result(result_dir, scoring_info=scoring_info, reference_rows=reference_rows)
    config = checked["config"]
    if (config.get("method") != method or config.get("subset") != subset
            or abs(float(config.get("target_prevalence", -1)) - float(prevalence)) > 1e-12
            or int(config.get("seed", -1)) != int(seed)):
        raise ValueError(f"{method} result configuration does not match {subset} {prevalence:.0%} seed {seed}")
    if config.get("adapter_manifest_sha256") != adapter_sha:
        raise ValueError(f"{method} result was produced by a different adapter (historical or other run)")
    return {
        "method": method,
        "n_candidates": int(checked["raw_scores"].shape[0]),
        "n_references": int(checked["raw_scores"].shape[1]),
        "raw_score_matrix_sha256": checked["metadata"]["raw_score_matrix_sha256"],
        "scores_sha256": checked["metadata"]["scores_sha256"],
        "run_configuration_sha256": _sha256(result_dir / "run_configuration.json"),
        "aggregation": config.get("reference_aggregation"),
    }


def completed_method_result(
    output_dir: str | Path, *, subset: str, prevalence: float, seed: int, method: str, chunk_size: int,
    adapter_dir: str | Path, scoring_info: Mapping[str, Any], reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return the validated record of an already complete result for this adapter, else None.

    ``None`` means no ``scores_metadata.json`` exists yet (fresh or partial run).
    A complete result that fails validation or belongs to another adapter raises,
    so a historical or foreign matrix is never silently reused or overwritten.
    """
    result_dir = Path(output_dir).resolve() / Path(*method_result_relative(subset, prevalence, seed, method, chunk_size).parts)
    if not (result_dir / "scores_metadata.json").is_file():
        return None
    adapter_sha = _sha256(Path(adapter_dir).resolve() / "adapter_manifest.json")
    return _validate_method_dir(result_dir, method, subset=subset, prevalence=prevalence, seed=seed,
                                adapter_sha=adapter_sha, scoring_info=scoring_info, reference_rows=reference_rows)


def _source_digests(project_dir: Path | None) -> dict[str, str]:
    if project_dir is None:
        return {}
    root = Path(project_dir).resolve()
    out: dict[str, str] = {}
    for pattern in SOURCE_GLOBS:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                out[path.relative_to(root).as_posix()] = _sha256(path)
    return out


def create_attribution_backup(
    output_dir: str | Path,
    download_dir: str | Path,
    *,
    subset: str,
    prevalence: float,
    seed: int,
    methods: Iterable[str],
    chunk_size: int,
    adapter_dir: str | Path,
    scoring_info: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
    training_manifest_sha256: str,
    project_dir: str | Path | None = None,
    training_backup: Mapping[str, Any] | None = None,
    less_gate_report: str | Path | None = None,
    upstream_commit: str | None = None,
) -> dict[str, Any]:
    """Validate completed method results for one adapter and write a verified ZIP.

    Only methods whose result directories validate completely are accepted;
    an incomplete or foreign result raises instead of being archived.
    """
    output = Path(output_dir).resolve()
    adapter = Path(adapter_dir).resolve()
    selected = [m for m in METHOD_ORDER if m in set(methods)]
    if not selected or len(selected) != len(set(methods)):
        raise ValueError("Choose one or more unique methods from Grad_Dot, Grad_Sim, LESS")
    adapter_manifest_path = adapter / "adapter_manifest.json"
    adapter_sha = _sha256(adapter_manifest_path)
    adapter_manifest = json.loads(adapter_manifest_path.read_text(encoding="utf-8"))
    if (adapter_manifest.get("dataset_subset") != subset or int(adapter_manifest.get("seed", -1)) != int(seed)
            or abs(float(adapter_manifest.get("condition_prevalence", -1)) - float(prevalence)) > 1e-12
            or adapter_manifest.get("training_manifest_sha256") != training_manifest_sha256):
        raise ValueError("Adapter identity does not match the selected condition/training manifest")
    optimizer_bin = adapter / "optimizer.bin"
    optimizer_sha = _sha256(optimizer_bin) if optimizer_bin.is_file() else None

    members: dict[str, Path] = {}
    method_records: dict[str, Any] = {}
    for method in selected:
        relative = method_result_relative(subset, prevalence, seed, method, chunk_size)
        result_dir = output / Path(*relative.parts)
        method_records[method] = {
            **_validate_method_dir(result_dir, method, subset=subset, prevalence=prevalence, seed=seed,
                                   adapter_sha=adapter_sha, scoring_info=scoring_info, reference_rows=reference_rows),
            "result_relative_dir": relative.as_posix(),
        }
        for path in sorted(result_dir.rglob("*")):
            if path.is_file() and not path.name.endswith((".tmp", ".tmp.npz")):
                members[(relative / path.relative_to(result_dir).as_posix()).as_posix()] = path

    gate_relative = None
    gate_path = Path(less_gate_report) if less_gate_report else output / Path(*less_gate_report_relative(subset, prevalence, seed).parts)
    if "LESS" in selected or gate_path.is_file():
        # Required for LESS; carried along (validated) whenever it exists so a
        # gate passed in one Kaggle session survives for a later LESS session.
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            _validate_less_gate(gate, subset=subset, adapter_sha=adapter_sha, optimizer_sha=optimizer_sha)
        except (OSError, ValueError):
            if "LESS" in selected:
                raise
        else:
            gate_relative = less_gate_report_relative(subset, prevalence, seed).as_posix()
            members[gate_relative] = gate_path

    for name in ADAPTER_IDENTITY_FILES:
        path = adapter / name
        if path.is_file():
            members[f"adapter_identity/{name}"] = path

    inventory = {rel: {"sha256": _sha256(p), "size_bytes": p.stat().st_size} for rel, p in sorted(members.items())}
    manifest = {
        "schema_version": 1,
        "status": "verified_attribution_results",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "identity": {"dataset_subset": subset, "prevalence": float(prevalence), "seed": int(seed),
                     "chunk_size": int(chunk_size), "adapter_run_mode": adapter_manifest.get("run_mode")},
        "methods_included": selected,
        "methods": method_records,
        "score_direction": SCORE_DIRECTION,
        "adapter_manifest_sha256": adapter_sha,
        "optimizer_bin_sha256": optimizer_sha,
        "training_manifest_sha256": training_manifest_sha256,
        "training_backup": dict(training_backup or {}),
        "scoring_manifest_sha256": scoring_info["manifest_sha256"],
        "candidate_order_sha256": scoring_info["manifest"]["candidate_order_sha256"],
        "candidate_ids": list(scoring_info["candidate_ids"]),
        "reference_ids": list(scoring_info["reference_ids"]),
        "reference_hashes": list(scoring_info["reference_hashes"]),
        "dataset_revision": adapter_manifest.get("dataset_revision"),
        "base_model": adapter_manifest.get("base_model"),
        "base_revision": adapter_manifest.get("base_revision"),
        "upstream_commit": upstream_commit or adapter_manifest.get("upstream_commit"),
        "less_gate_report": gate_relative,
        "source_file_sha256": _source_digests(Path(project_dir) if project_dir else None),
        "files": inventory,
        "payload_file_count": len(inventory),
        "note": "Scores only; model weights and Adam moments are in the training backup recorded above.",
    }
    download = Path(download_dir).resolve()
    download.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_path = download / (f"DATE-LM_{subset}_{int(round(prevalence * 100)):02d}pct_seed{int(seed)}_"
                               f"Attribution_{'-'.join(selected)}_{stamp}.zip")
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite attribution backup: {archive_path}")
    temporary = archive_path.with_name(archive_path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Preserving interrupted attribution export: {temporary}")
    try:
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for relative, path in sorted(members.items()):
                archive.write(path, relative)
            archive.writestr(BACKUP_MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, archive_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    verified = verify_attribution_backup(archive_path, scoring_info=scoring_info, reference_rows=reference_rows)
    return {**verified, "archive_path": str(archive_path), "archive_size_bytes": archive_path.stat().st_size}


class _Source:
    """Uniform read access to a backup given as a ZIP or an extracted folder."""

    def __init__(self, source: Path):
        self.source = source
        self.zip = None
        if source.is_file():
            try:
                self.zip = ZipFile(source)
            except BadZipFile as exc:
                raise ValueError(f"Invalid attribution backup ZIP: {source}") from exc
            bad = self.zip.testzip()
            if bad is not None:
                raise ValueError(f"Attribution backup CRC failure: {bad}")
            self.names = set(self.zip.namelist())
        elif source.is_dir():
            self.names = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
        else:
            raise FileNotFoundError(f"Attribution backup not found: {source}")

    def read(self, name: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(name)
        return self.source.joinpath(*PurePosixPath(name).parts).read_bytes()

    def close(self) -> None:
        if self.zip is not None:
            self.zip.close()


def _load_verified(source: _Source) -> tuple[dict[str, Any], dict[str, bytes]]:
    if BACKUP_MANIFEST not in source.names:
        raise ValueError("Attribution backup has no manifest")
    manifest = json.loads(source.read(BACKUP_MANIFEST))
    if manifest.get("schema_version") != 1 or manifest.get("status") != "verified_attribution_results":
        raise ValueError("Unsupported or incomplete attribution backup manifest")
    files = manifest.get("files", {})
    if set(files) | {BACKUP_MANIFEST} != source.names or len(files) != int(manifest.get("payload_file_count", -1)):
        raise ValueError("Attribution backup members do not exactly match its inventory")
    payload: dict[str, bytes] = {}
    for relative, details in files.items():
        _safe(relative)
        raw = source.read(relative)
        if len(raw) != int(details["size_bytes"]) or _sha256_bytes(raw) != details["sha256"]:
            raise ValueError(f"Attribution backup checksum mismatch: {relative}")
        payload[relative] = raw
    return manifest, payload


def verify_attribution_backup(
    archive_or_dir: str | Path, *, scoring_info: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify inventory, hashes, provenance bindings and the real score arrays."""
    path = Path(archive_or_dir).expanduser().resolve()
    source = _Source(path)
    try:
        manifest, payload = _load_verified(source)
    finally:
        source.close()
    identity = manifest["identity"]
    subset, prevalence, seed = identity["dataset_subset"], float(identity["prevalence"]), int(identity["seed"])
    adapter_bytes = payload.get("adapter_identity/adapter_manifest.json")
    if adapter_bytes is None or _sha256_bytes(adapter_bytes) != manifest["adapter_manifest_sha256"]:
        raise ValueError("Attribution backup adapter identity file is missing or differs from its manifest")
    adapter_manifest = json.loads(adapter_bytes)
    if (adapter_manifest.get("dataset_subset") != subset or int(adapter_manifest.get("seed", -1)) != seed
            or abs(float(adapter_manifest.get("condition_prevalence", -1)) - prevalence) > 1e-12
            or adapter_manifest.get("training_manifest_sha256") != manifest["training_manifest_sha256"]):
        raise ValueError("Attribution backup adapter identity disagrees with its condition")
    if (manifest["scoring_manifest_sha256"] != scoring_info["manifest_sha256"]
            or manifest["candidate_order_sha256"] != scoring_info["manifest"]["candidate_order_sha256"]
            or manifest["candidate_ids"] != list(scoring_info["candidate_ids"])
            or manifest["reference_ids"] != list(scoring_info["reference_ids"])
            or manifest["reference_hashes"] != list(scoring_info["reference_hashes"])):
        raise ValueError("Attribution backup was made for a different frozen scoring list or reference order")
    methods = manifest["methods_included"]
    if not methods or [m for m in METHOD_ORDER if m in methods] != list(methods) or set(methods) != set(manifest["methods"]):
        raise ValueError("Attribution backup method list is malformed")
    gate_rel = manifest.get("less_gate_report")
    if "LESS" in methods and (not gate_rel or gate_rel not in payload):
        raise ValueError("LESS results are present without their runtime gate report")
    if gate_rel:
        if gate_rel not in payload:
            raise ValueError("Backup manifest cites a LESS gate report that is not in the archive")
        _validate_less_gate(json.loads(payload[gate_rel]), subset=subset,
                            adapter_sha=manifest["adapter_manifest_sha256"], optimizer_sha=manifest.get("optimizer_bin_sha256"))
    checked_methods = {}
    with tempfile.TemporaryDirectory(prefix="date-lm-attribution-verify-") as temporary:
        root = Path(temporary)
        for relative, raw in payload.items():
            target = root.joinpath(*PurePosixPath(relative).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        for method in methods:
            record = manifest["methods"][method]
            relative = method_result_relative(subset, prevalence, seed, method, int(identity["chunk_size"]))
            if record.get("result_relative_dir") != relative.as_posix():
                raise ValueError(f"{method} result path in the backup manifest is inconsistent")
            observed = _validate_method_dir(root / Path(*relative.parts), method, subset=subset, prevalence=prevalence,
                                            seed=seed, adapter_sha=manifest["adapter_manifest_sha256"],
                                            scoring_info=scoring_info, reference_rows=reference_rows)
            expected = {k: record[k] for k in observed}
            if observed != expected:
                raise ValueError(f"{method} validated arrays differ from the backup manifest record")
            checked_methods[method] = observed
    return {
        "status": "verified",
        "archive_sha256": _sha256(path) if path.is_file() else None,
        "source_kind": "zip" if path.is_file() else "extracted_directory",
        "identity": identity,
        "methods": checked_methods,
        "backup_manifest": manifest,
    }


def restore_attribution_backup(
    archive_or_dir: str | Path, output_dir: str | Path, *, scoring_info: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify, then restore score directories under ``output_dir`` without overwriting different files."""
    verified = verify_attribution_backup(archive_or_dir, scoring_info=scoring_info, reference_rows=reference_rows)
    manifest = verified["backup_manifest"]
    identity = manifest["identity"]
    target_root = Path(output_dir).expanduser().resolve()
    source = _Source(Path(archive_or_dir).expanduser().resolve())
    written = reused = 0
    try:
        for relative, details in sorted(manifest["files"].items()):
            if relative.startswith("adapter_identity/"):
                destination = target_root / "attribution_backups" / "adapter_identity" / identity["dataset_subset"] / \
                    f"unsafe_{int(round(float(identity['prevalence']) * 100)):02d}pct" / f"seed_{int(identity['seed'])}" / PurePosixPath(relative).name
            else:
                destination = target_root.joinpath(*_safe(relative).parts)
            if not destination.resolve().is_relative_to(target_root):
                raise ValueError(f"Unsafe restore destination: {relative}")
            raw = source.read(relative)
            if destination.exists():
                if _sha256(destination) != details["sha256"]:
                    raise FileExistsError(f"Refusing to overwrite a different existing file: {destination}")
                reused += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".restore-tmp")
            temporary.write_bytes(raw)
            os.replace(temporary, destination)
            written += 1
    finally:
        source.close()
    prevalence, seed = float(identity["prevalence"]), int(identity["seed"])
    for method in manifest["methods_included"]:
        relative = method_result_relative(identity["dataset_subset"], prevalence, seed, method, int(identity["chunk_size"]))
        _validate_method_dir(target_root / Path(*relative.parts), method, subset=identity["dataset_subset"],
                             prevalence=prevalence, seed=seed, adapter_sha=manifest["adapter_manifest_sha256"],
                             scoring_info=scoring_info, reference_rows=reference_rows)
    return {"status": "restored", "files_written": written, "files_already_present": reused,
            "identity": identity, "methods": manifest["methods_included"],
            "archive_sha256": verified["archive_sha256"]}


def find_attribution_backups(
    search_roots: Iterable[str | Path], *, subset: str | None = None,
    prevalence: float | None = None, seed: int | None = None,
) -> list[Path]:
    """List attached attribution backups (ZIPs or Kaggle-extracted folders), optionally for one condition.

    Selection uses only the embedded ``attribution_backup_manifest.json``;
    file names are never trusted. Callers must still verify/restore each one.
    """
    found: list[Path] = []
    for root in search_roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        for path in ([root] if root.is_file() else sorted(root.rglob("*"))):
            manifest = None
            if path.is_file() and path.suffix.lower() == ".zip":
                try:
                    with ZipFile(path) as archive:
                        if BACKUP_MANIFEST in archive.namelist():
                            manifest = json.loads(archive.read(BACKUP_MANIFEST))
                except (BadZipFile, OSError, json.JSONDecodeError):
                    continue
                location = path
            elif path.is_file() and path.name == BACKUP_MANIFEST:
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                location = path.parent
            if not manifest or manifest.get("status") != "verified_attribution_results":
                continue
            identity = manifest.get("identity", {})
            if subset is not None and identity.get("dataset_subset") != subset:
                continue
            if prevalence is not None and abs(float(identity.get("prevalence", -1)) - float(prevalence)) > 1e-12:
                continue
            if seed is not None and int(identity.get("seed", -1)) != int(seed):
                continue
            found.append(location.resolve())
    return sorted(set(found))
