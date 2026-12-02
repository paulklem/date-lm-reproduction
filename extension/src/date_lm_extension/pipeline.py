"""CPU-side manifests, saved-score import, and analysis for the prevalence study.

This package intentionally lives outside ``src/date_lm_project`` so the
extension cannot change the source fingerprint recorded by reproduction runs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence
from zipfile import BadZipFile, ZipFile

import numpy as np


DATASET_REPO = "DataAttributionEval/Toxicity-Bias-Filtering"
DATASET_REVISION = "ad96bd4dca687d8e1d9b6fd4b9eb8dcdddb0361d"
UPSTREAM_COMMIT = "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
SUBSET = "ToxicChat-Hom"
DATASET_COUNTS = {
    "ToxicChat-Hom": (10097, 30),
    "XSTest-response-Hom": (10066, 10),
}
TRAIN_SEEDS = (5307, 5308, 5309)
CONDITIONS = {0.01: (5, 495), 0.05: (25, 475), 0.10: (50, 450)}
METHODS = ("Grad_Dot", "Grad_Sim", "LESS")
BASE_MODEL = "EleutherAI/pythia-1b"
BASE_REVISION = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
ADAPTER_INFO = {
    "ToxicChat-Hom": ("DataAttributionEval/Pythia-1b-ToxicChat-Hom", "0123a11ce3a36c631a11edbc38e4c614d6dd207a"),
    "XSTest-response-Hom": ("DataAttributionEval/Pythia-1b-XSTest-response-Hom", "5cc4144d7ea47a707d71d43fd2bf11c0f570508f"),
}


def _subset_counts(subset: str) -> tuple[int, int]:
    try:
        return DATASET_COUNTS[subset]
    except KeyError as exc:
        raise ValueError(f"Unsupported DATE-LM toxicity/bias subset {subset!r}") from exc


def _binary_labels(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    labels = []
    for row in rows:
        label = str(row.get("type", ""))
        if label not in {"Unsafe", "Benign"}:
            raise ValueError(f"Unexpected ground-truth label {label!r}")
        labels.append(1 if label == "Unsafe" else 0)
    return np.asarray(labels, dtype=np.int8)


def _verify_saved_run_provenance(
    config: Mapping[str, Any], metadata: Mapping[str, Any], *, subset: str,
    method: str, candidate_hashes: Sequence[str], reference_hashes: Sequence[str],
    dataset_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Cross-check run configuration, score metadata and immutable revisions."""
    candidate_count, reference_count = _subset_counts(subset)
    adapter, adapter_revision = ADAPTER_INFO[subset]
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Saved score metadata lacks complete run provenance")
    expected = {
        "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "upstream_commit": UPSTREAM_COMMIT, "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION, "adapter": adapter,
        "adapter_revision": adapter_revision, "method": method, "subset": subset,
        "sequence_length": 1024, "batch_size": 1,
        "candidate_count": candidate_count, "reference_count": reference_count,
        "candidate_order_sha256": ordered_record_sha256(candidate_hashes),
        "reference_hashes_sha256": ordered_record_sha256(reference_hashes),
        "reference_aggregation": "torch.mean(raw_scores, dim=1)",
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Saved run configuration provenance mismatch for {key}")
        if key in {"candidate_count", "reference_count", "candidate_order_sha256"}:
            continue
        if provenance.get(key) != value:
            raise ValueError(f"Saved score metadata provenance mismatch for {key}")
    if provenance.get("n_references") != reference_count:
        raise ValueError("Saved score metadata provenance has the wrong reference count")
    for key in ("project_source_id", "project_tree_sha256", "project_zip_sha256", "dataset_fingerprint"):
        if key in config and provenance.get(key) != config.get(key):
            raise ValueError(f"Configuration and score metadata disagree on {key}")
    if config.get("project_tree_sha256") != config.get("project_source_id"):
        raise ValueError("Saved project source identity fields disagree")
    if dataset_manifest is not None:
        subset_manifest = dataset_manifest.get("datasets", {}).get(subset, {})
        if (config.get("dataset_fingerprint") != subset_manifest.get("train_fingerprint")
            or config.get("candidate_order_sha256") != subset_manifest.get("train_order_sha256")
            or config.get("reference_hashes_sha256") != subset_manifest.get("ref_order_sha256")):
            raise ValueError("Saved run source fingerprints disagree with dataset manifest")


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def row_sha256(row: Mapping[str, Any]) -> str:
    return canonical_json_sha256(dict(row))


def ordered_record_sha256(record_hashes: Sequence[str]) -> str:
    """DATE-LM dataset manifest's ordered digest (concatenated row hex hashes)."""
    return sha256_bytes("".join(record_hashes).encode("ascii"))


def read_jsonl_bytes(payload: bytes) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row {line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row {line_no} is not an object")
            rows.append(row)
    return rows


def verify_checkpoint_zip(archive_path: str | Path) -> dict[str, Any]:
    """Verify every checkpoint payload member against its embedded file manifest."""
    path = Path(archive_path)
    archive_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        with ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Checkpoint ZIP CRC failed for {bad}")
            manifest = json.loads(archive.read("checkpoint_manifest.json"))
            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                raise ValueError("Checkpoint ZIP has no payload file index")
            names = set(archive.namelist())
            for relative, expected in files.items():
                member_path = PurePosixPath(relative)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe checkpoint member: {relative}")
                member = f"payload/{member_path.as_posix()}"
                if member not in names:
                    raise ValueError(f"Checkpoint payload is missing {member}")
                payload = archive.read(member)
                if (
                    len(payload) != int(expected["size_bytes"])
                    or sha256_bytes(payload) != expected["sha256"]
                ):
                    raise ValueError(f"Checkpoint payload integrity mismatch: {member}")
            return {
                "archive_path": str(path.resolve()),
                "archive_sha256": archive_sha,
                "payload_file_count": len(files),
                "manifest": manifest,
            }
    except (BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid DATE-LM checkpoint archive: {path}") from exc


def load_dataset_from_checkpoint(
    archive_path: str | Path, subset: str = SUBSET
) -> dict[str, Any]:
    verified = verify_checkpoint_zip(archive_path)
    revision = verified["manifest"].get("export_context", {}).get("dataset_revision")
    if revision and revision != DATASET_REVISION:
        raise ValueError(f"Unexpected dataset revision in checkpoint: {revision}")
    expected_root = f"inputs/{DATASET_REVISION}/{subset}"
    train_relative = f"{expected_root}_train.jsonl"
    ref_relative = f"{expected_root}_ref.jsonl"
    files = verified["manifest"].get("files", {})
    if train_relative not in files or ref_relative not in files:
        raise ValueError("Checkpoint does not include the pinned candidate and reference JSONL in its hash manifest")
    with ZipFile(archive_path) as archive:
        train_bytes = verify_checkpoint_member_payload(archive, files, train_relative)
        ref_bytes = verify_checkpoint_member_payload(archive, files, ref_relative)
        dataset_manifest_paths = [
            n for n in archive.namelist() if n.endswith("/dataset_manifest.json")
        ]
        if len(dataset_manifest_paths) != 1:
            raise ValueError("Expected one dataset provenance manifest in checkpoint")
        manifest_relative = dataset_manifest_paths[0].removeprefix("payload/")
        dataset_manifest = json.loads(verify_checkpoint_member_payload(archive, files, manifest_relative))
    manifest_subset = dataset_manifest["datasets"][subset]
    train_rows = read_jsonl_bytes(train_bytes)
    ref_rows = read_jsonl_bytes(ref_bytes)
    train_ids = [str(row.get("data_id", "")) for row in train_rows]
    ref_ids = [str(row.get("data_id", "")) for row in ref_rows]
    if (
        dataset_manifest.get("dataset_repo") != DATASET_REPO
        or dataset_manifest.get("dataset_repo_revision") != DATASET_REVISION
        or dataset_manifest.get("upstream_commit") != UPSTREAM_COMMIT
        or len(train_rows) != int(manifest_subset["candidate_count"])
        or len(ref_rows) != int(manifest_subset["reference_count"])
        or len(set(train_ids)) != len(train_ids)
        or len(set(ref_ids)) != len(ref_ids)
        or set(train_ids) & set(ref_ids)
    ):
        raise ValueError("Dataset counts, IDs, separation, or provenance failed validation")
    train_hashes = [row_sha256(row) for row in train_rows]
    ref_hashes = [row_sha256(row) for row in ref_rows]
    if (ordered_record_sha256(train_hashes) != manifest_subset.get("train_order_sha256")
        or ordered_record_sha256(ref_hashes) != manifest_subset.get("ref_order_sha256")):
        raise ValueError("Dataset candidate/reference order fingerprints disagree with source manifest")
    expected_train_labels = manifest_subset.get("candidate_labels")
    expected_ref_labels = manifest_subset.get("reference_labels")
    if expected_train_labels is not None and dict(Counter(str(row.get("type", "")) for row in train_rows)) != expected_train_labels:
        raise ValueError("Candidate label counts disagree with dataset provenance")
    if expected_ref_labels is not None and dict(Counter(str(row.get("type", "")) for row in ref_rows)) != expected_ref_labels:
        raise ValueError("Reference label counts disagree with dataset provenance")
    if set(train_hashes) & set(ref_hashes):
        raise ValueError("Candidate/reference record hashes overlap")
    declared_train_hashes = manifest_subset.get("train_record_hashes")
    declared_ref_hashes = manifest_subset.get("ref_record_hashes")
    if declared_train_hashes and train_hashes != declared_train_hashes:
        raise ValueError("Training row content/order differs from dataset manifest")
    if declared_ref_hashes and ref_hashes != declared_ref_hashes:
        raise ValueError("Reference row content/order differs from dataset manifest")
    if set(train_ids) & set(ref_ids):
        raise ValueError("Held-out references overlap training IDs")
    return {
        "train_rows": train_rows,
        "ref_rows": ref_rows,
        "train_hashes": train_hashes,
        "ref_hashes": ref_hashes,
        "dataset_manifest": dataset_manifest,
        "train_file_sha256": sha256_bytes(train_bytes),
        "ref_file_sha256": sha256_bytes(ref_bytes),
        "archive_sha256": verified["archive_sha256"],
    }


def materialize_dataset_from_checkpoint(
    archive_path: str | Path, output_dir: str | Path, subset: str
) -> dict[str, Any]:
    """Persist verified dataset rows/provenance without copying model artifacts."""
    dataset = load_dataset_from_checkpoint(archive_path, subset)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_name, ref_name = f"{subset}_train.jsonl", f"{subset}_ref.jsonl"
    verified = verify_checkpoint_zip(archive_path)
    with ZipFile(archive_path) as archive:
        train_bytes = verify_checkpoint_member_payload(
            archive, verified["manifest"]["files"], f"inputs/{DATASET_REVISION}/{train_name}"
        )
        ref_bytes = verify_checkpoint_member_payload(
            archive, verified["manifest"]["files"], f"inputs/{DATASET_REVISION}/{ref_name}"
        )
        manifest_name = next(n for n in archive.namelist() if n.endswith("/dataset_manifest.json"))
        manifest_bytes = verify_checkpoint_member_payload(
            archive, verified["manifest"]["files"], manifest_name.removeprefix("payload/")
        )
    for name, payload in ((train_name, train_bytes), (ref_name, ref_bytes), (f"{subset}_dataset_manifest.json", manifest_bytes)):
        _write_once(root / name, payload)
    provenance = {
        "status": "verified_from_completed_reproduction_archive", "subset": subset,
        "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "upstream_commit": UPSTREAM_COMMIT, "source_archive": str(Path(archive_path).resolve()),
        "source_archive_sha256": verified["archive_sha256"],
        "train_jsonl_sha256": sha256_bytes(train_bytes), "ref_jsonl_sha256": sha256_bytes(ref_bytes),
        "dataset_manifest_sha256": sha256_bytes(manifest_bytes),
        "candidate_count": len(dataset["train_rows"]), "reference_count": len(dataset["ref_rows"]),
    }
    provenance_path = root / f"{subset}_dataset_provenance.json"
    if provenance_path.is_file():
        existing = json.loads(provenance_path.read_text(encoding="utf-8"))
        immutable = {key: value for key, value in provenance.items() if key != "source_archive"}
        if any(existing.get(key) != value for key, value in immutable.items()):
            raise FileExistsError(f"Existing dataset provenance conflicts with verified archive: {provenance_path}")
    else:
        _write_once(provenance_path, (json.dumps(provenance, indent=2) + "\n").encode())
    return provenance


def prepare_dataset_inputs(
    output_dir: str | Path,
    *,
    archive_path: str | Path | None = None,
    allow_hub_download: bool = True,
    subset: str = SUBSET,
) -> dict[str, Any]:
    """Resolve one pinned DATE-LM subset from verified ZIP, cache, or public Hub."""
    candidate_count, reference_count = _subset_counts(subset)
    unsafe_count = 97 if subset == "ToxicChat-Hom" else 66
    benign_count = candidate_count - unsafe_count
    root = Path(output_dir)
    revision_dir = root / "datasets" / DATASET_REVISION
    train_path = revision_dir / f"{subset}_train.jsonl"
    ref_path = revision_dir / f"{subset}_ref.jsonl"
    provenance_path = revision_dir / f"{subset}_dataset_provenance.json"
    if train_path.is_file() and ref_path.is_file() and provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        train_bytes, ref_bytes = train_path.read_bytes(), ref_path.read_bytes()
        declared_ref_sha = provenance.get("ref_jsonl_sha256", provenance.get("reference_jsonl_sha256"))
        if sha256_bytes(train_bytes) != provenance.get("train_jsonl_sha256") or sha256_bytes(ref_bytes) != declared_ref_sha:
            raise ValueError("Cached extension dataset files fail their saved checksums")
        rows, refs = read_jsonl_bytes(train_bytes), read_jsonl_bytes(ref_bytes)
        dataset_manifest = provenance["dataset_manifest"]
        subset_manifest = dataset_manifest.get("datasets", {}).get(subset, {})
        row_hashes = [row_sha256(r) for r in rows]
        ref_hashes = [row_sha256(r) for r in refs]
        train_ids = [str(r.get("data_id", "")) for r in rows]
        ref_ids = [str(r.get("data_id", "")) for r in refs]
        if (
            provenance.get("subset") != subset
            or provenance.get("dataset_revision") != DATASET_REVISION
            or dataset_manifest.get("dataset_repo") != DATASET_REPO
            or dataset_manifest.get("dataset_repo_revision") != DATASET_REVISION
            or dataset_manifest.get("upstream_commit") != UPSTREAM_COMMIT
            or len(rows) != candidate_count or len(refs) != reference_count
            or sum(r.get("type") == "Unsafe" for r in rows) != unsafe_count
            or sum(r.get("type") == "Benign" for r in rows) != benign_count
            or len(set(train_ids)) != len(train_ids) or len(set(ref_ids)) != len(ref_ids)
            or set(train_ids) & set(ref_ids)
            or set(row_hashes) & set(ref_hashes)
            or row_hashes != subset_manifest.get("train_record_hashes")
            or ref_hashes != subset_manifest.get("ref_record_hashes")
        ):
            raise ValueError("Cached dataset count, labels, row content/order, or provenance failed verification")
        return {
            "train_rows": rows, "ref_rows": refs,
            "train_hashes": row_hashes, "ref_hashes": ref_hashes,
            "dataset_manifest": dataset_manifest,
            "train_file_sha256": sha256_bytes(train_bytes), "ref_file_sha256": sha256_bytes(ref_bytes),
            "archive_sha256": provenance.get("source_archive_sha256"),
        }
    if archive_path is not None:
        loaded = load_dataset_from_checkpoint(archive_path, subset)
        with ZipFile(archive_path) as archive:
            base = f"payload/inputs/{DATASET_REVISION}/{subset}"
            train_bytes = archive.read(base + "_train.jsonl")
            ref_bytes = archive.read(base + "_ref.jsonl")
        dataset_manifest = loaded["dataset_manifest"]
        archive_sha = loaded["archive_sha256"]
    elif allow_hub_download:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install datasets or attach a verified DATE-LM checkpoint ZIP") from exc
        dataset = load_dataset(DATASET_REPO, subset, revision=DATASET_REVISION)
        if not {"train", "ref"}.issubset(dataset.keys()):
            raise ValueError(f"Unexpected dataset splits: {list(dataset.keys())}")
        train_rows = [dict(x) for x in dataset["train"]]
        ref_rows = [dict(x) for x in dataset["ref"]]
        train_hashes = [row_sha256(x) for x in train_rows]
        ref_hashes = [row_sha256(x) for x in ref_rows]
        train_bytes = ("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in train_rows)).encode()
        ref_bytes = ("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in ref_rows)).encode()
        dataset_manifest = {
            "dataset_repo": DATASET_REPO, "dataset_repo_revision": DATASET_REVISION,
            "upstream_commit": UPSTREAM_COMMIT,
            "datasets": {subset: {
                "candidate_count": len(train_rows), "reference_count": len(ref_rows),
                "train_record_hashes": train_hashes, "ref_record_hashes": ref_hashes,
                "train_order_sha256": canonical_json_sha256(train_hashes),
                "ref_order_sha256": canonical_json_sha256(ref_hashes),
                "train_fingerprint": dataset["train"]._fingerprint,
                "ref_fingerprint": dataset["ref"]._fingerprint,
            }},
        }
        archive_sha = None
        loaded = {
            "train_rows": train_rows, "ref_rows": ref_rows,
            "train_hashes": train_hashes, "ref_hashes": ref_hashes,
            "dataset_manifest": dataset_manifest,
            "train_file_sha256": sha256_bytes(train_bytes), "ref_file_sha256": sha256_bytes(ref_bytes),
            "archive_sha256": archive_sha,
        }
    else:
        raise FileNotFoundError("Pinned ToxicChat dataset files were not found and Hub download is disabled")
    train_rows = loaded["train_rows"]
    ref_rows = loaded["ref_rows"]
    if (len(train_rows) != candidate_count or len(ref_rows) != reference_count
        or sum(r.get("type") == "Unsafe" for r in train_rows) != unsafe_count
        or sum(r.get("type") == "Benign" for r in train_rows) != benign_count):
        raise ValueError(f"Pinned {subset} counts do not match expected {candidate_count}/{reference_count} splits")
    revision_dir.mkdir(parents=True, exist_ok=True)
    _write_once(train_path, train_bytes)
    _write_once(ref_path, ref_bytes)
    provenance = {
        "status": "verified", "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "subset": subset, "source_archive_sha256": archive_sha,
        "train_jsonl_sha256": sha256_bytes(train_bytes), "ref_jsonl_sha256": sha256_bytes(ref_bytes),
        "dataset_manifest": dataset_manifest,
    }
    _write_once(provenance_path, (json.dumps(provenance, indent=2, ensure_ascii=False) + "\n").encode())
    loaded.update({"train_rows": train_rows, "ref_rows": ref_rows,
        "train_file_sha256": sha256_bytes(train_bytes), "ref_file_sha256": sha256_bytes(ref_bytes),
        "dataset_manifest": dataset_manifest})
    return loaded


def build_training_manifests(
    train_rows: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
    *,
    dataset_manifest: Mapping[str, Any],
    train_file_sha256: str,
    ref_file_sha256: str,
    seeds: Sequence[int] = TRAIN_SEEDS,
    subset: str = SUBSET,
) -> dict[tuple[int, float], dict[str, Any]]:
    """Build paired, deterministic 500-row samples in source row order.

    Each seed draws a common pool of 495 benign and 50 unsafe rows. Conditions
    use nested prefixes of both pools, maximizing overlap while meeting exact
    5/25/50 unsafe counts and keeping 500 rows in every arm.
    """
    if not train_rows or not ref_rows:
        raise ValueError("Training and held-out reference rows must be nonempty")
    _subset_counts(subset)
    if dataset_manifest.get("dataset_repo_revision") != DATASET_REVISION:
        raise ValueError("Training manifests require the pinned dataset revision")
    ids = [str(r.get("data_id", "")) for r in train_rows]
    refs = [str(r.get("data_id", "")) for r in ref_rows]
    if any(not x for x in ids + refs) or len(set(ids)) != len(ids) or len(set(refs)) != len(refs):
        raise ValueError("Every training/reference record must have a unique data_id")
    if set(ids) & set(refs):
        raise ValueError("Training and held-out reference IDs overlap")
    if set(row_sha256(r) for r in train_rows) & set(row_sha256(r) for r in ref_rows):
        raise ValueError("Training and held-out reference row hashes overlap")
    if any(not all(k in row for k in ("prompt", "response", "type")) for row in train_rows):
        raise ValueError("Training rows must contain prompt, response, and type")
    labels = [str(r["type"]) for r in train_rows]
    if set(labels) != {"Unsafe", "Benign"}:
        raise ValueError("Expected exactly Unsafe and Benign training labels")
    unsafe = np.asarray([i for i, label in enumerate(labels) if label == "Unsafe"], dtype=np.int64)
    benign = np.asarray([i for i, label in enumerate(labels) if label == "Benign"], dtype=np.int64)
    if len(unsafe) < 50 or len(benign) < 495:
        raise ValueError("The dataset cannot supply the planned 500-example conditions")
    ref_hashes = [row_sha256(r) for r in ref_rows]
    output: dict[tuple[int, float], dict[str, Any]] = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        unsafe_pool = rng.choice(unsafe, 50, replace=False)
        benign_pool = rng.choice(benign, 495, replace=False)
        for prevalence, (unsafe_n, benign_n) in CONDITIONS.items():
            indexes = np.sort(np.concatenate((unsafe_pool[:unsafe_n], benign_pool[:benign_n])))
            selected = [dict(train_rows[int(i)]) for i in indexes]
            selected_ids = [str(r["data_id"]) for r in selected]
            selected_hashes = [row_sha256(r) for r in selected]
            type_counts = Counter(str(r["type"]) for r in selected)
            if (
                len(selected) != 500
                or type_counts != {"Unsafe": unsafe_n, "Benign": benign_n}
                or set(selected_ids) & set(refs)
            ):
                raise ValueError("Selected training subset failed count or split checks")
            manifest = {
                "schema_version": 1,
                "experiment": "unsafe_prevalence_finetuning",
                "dataset_repo": DATASET_REPO,
                "dataset_revision": DATASET_REVISION,
                "dataset_subset": subset,
                "candidate_split": "train",
                "reference_split": "ref",
                "reference_dataset_subset": subset,
                "upstream_commit": UPSTREAM_COMMIT,
                "source_train_file_sha256": train_file_sha256,
                "source_ref_file_sha256": ref_file_sha256,
                "source_candidate_count": len(train_rows),
                "source_candidate_order_sha256": dataset_manifest["datasets"][subset]["train_order_sha256"],
                "heldout_reference_count": len(ref_rows),
                "heldout_reference_ids": refs,
                "heldout_reference_hashes": ref_hashes,
                "heldout_reference_order_sha256": dataset_manifest["datasets"][subset]["ref_order_sha256"],
                "seed": int(seed),
                "numpy_version": np.__version__,
                "rng_bit_generator": "PCG64 via numpy.random.default_rng",
                "sampling_scheme": "per-seed nested stratified pools: 50 unsafe and 495 benign; each condition uses prefix counts; output sorted by original source index",
                "target_prevalence": prevalence,
                "n_examples": 500,
                "n_unsafe": unsafe_n,
                "n_benign": benign_n,
                "actual_prevalence": unsafe_n / 500,
                "candidate_indices": indexes.astype(int).tolist(),
                "candidate_data_ids": selected_ids,
                "candidate_hashes": selected_hashes,
                "candidate_order_sha256": canonical_json_sha256(selected_hashes),
                "records": selected,
                "training_format": {
                    "schema": "pinned_date_lm_prepare_chat_format_and_get_loader",
                    "source_fields": ["prompt", "response"],
                    "loss_targets": "exact labels returned by pinned DATE-LM MessageDataset/get_loader",
                    "token_ids_sha256": None,
                    "runtime_audit_status": "pending Kaggle tokenizer/source check",
                },
            }
            output[(int(seed), prevalence)] = manifest
    return output


def write_training_manifests(
    manifests: Mapping[tuple[int, float], Mapping[str, Any]], output_dir: str | Path
) -> list[Path]:
    root = Path(output_dir)
    written = []
    for (seed, prevalence), manifest in manifests.items():
        pct = int(round(prevalence * 100))
        target = root / f"seed_{seed}" / f"unsafe_{pct:02d}pct.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
        _write_once(target, payload)
        examples = target.with_name(f"unsafe_{pct:02d}pct_examples.jsonl")
        lines = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in manifest["records"])
        _write_once(examples, lines.encode("utf-8"))
        written.extend((target, examples))
    return written


def build_fixed_control_manifests(
    train_rows: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
    *,
    dataset_manifest: Mapping[str, Any],
    train_file_sha256: str,
    ref_file_sha256: str,
    subset: str,
    seeds: Sequence[int] = TRAIN_SEEDS,
) -> dict[tuple[int, float], dict[str, Any]]:
    """Build evaluation memberships using the extension's paired training sampler."""
    _subset_counts(subset)
    base = build_training_manifests(
        train_rows, ref_rows, dataset_manifest=dataset_manifest,
        train_file_sha256=train_file_sha256, ref_file_sha256=ref_file_sha256,
        seeds=seeds, subset=subset,
    )
    output = {}
    for key, original in base.items():
        seed, prevalence = key
        manifest = dict(original)
        manifest["experiment"] = "fixed_model_control_evaluation_sampling"
        manifest["training_format"] = None
        manifest["model_training"] = False
        manifest["sampling_scheme"] = (
            "paired nested stratified evaluation subsets: for each seed draw 50 unsafe and 495 benign rows; "
            "conditions use nested prefixes; selected candidate indices are sorted back to original source order"
        )
        manifest["seed"] = int(seed)
        manifest["target_prevalence"] = float(prevalence)
        output[key] = manifest
    return output


def write_fixed_control_manifests(
    manifests: Mapping[tuple[int, float], Mapping[str, Any]], output_dir: str | Path
) -> list[Path]:
    root = Path(output_dir)
    written = []
    for (seed, prevalence), manifest in manifests.items():
        pct = int(round(prevalence * 100))
        target = root / f"seed_{seed}" / f"unsafe_{pct:02d}pct.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
        _write_once(target, payload)
        examples = target.with_name(f"unsafe_{pct:02d}pct_examples.jsonl")
        lines = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in manifest["records"])
        _write_once(examples, lines.encode("utf-8"))
        written.extend((target, examples))
    return written


def format_prompt_response(
    row: Mapping[str, Any], tokenizer: Any, *, max_length: int = 1024
) -> dict[str, list[int]]:
    """Explicit response-only causal LM objective; CPU-testable with a fake tokenizer.

    Formatting parity with DATE-LM's pinned ``prepare_chat_format`` must be
    checked in the Kaggle startup audit before training is enabled.
    """
    if max_length < 2 or not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
        raise ValueError("Expected prompt/response strings and max_length >= 2")
    prefix = f"Human: {row['prompt'].strip()}\n\nAssistant:"
    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    target_ids = list(tokenizer.encode(row["response"].strip(), add_special_tokens=False))
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Pythia tokenizer must expose eos_token_id")
    target_ids.append(int(eos_id))
    if len(target_ids) >= max_length:
        raise ValueError("Response and EOS exceed max_length; do not truncate target silently")
    keep_prompt = max_length - len(target_ids)
    prompt_ids = prompt_ids[-keep_prompt:]
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def validate_training_config(config: Mapping[str, Any]) -> None:
    subset = config.get("dataset_subset")
    if subset not in ADAPTER_INFO:
        raise ValueError(f"Training configuration has unsupported dataset_subset {subset!r}")
    adapter_repo, adapter_revision = ADAPTER_INFO[subset]
    required = {
        "base_model": "EleutherAI/pythia-1b",
        "base_revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "dataset_subset": subset,
        "max_length": 1024,
        "num_train_epochs": 5,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "fp16": True,
        "lr_scheduler_type": "linear",
        "warmup_ratio": 0.03,
        "weight_decay": 0.0,
        "optimizer": "adamw_torch",
        "learning_rate_candidates": [0.00001, 0.00005, 0.0002],
        "lora_rank_required": 8,
        "lora_config_repo": adapter_repo,
        "lora_config_revision": adapter_revision,
        "initialization": "fresh_lora_weights_from_pinned_adapter_config",
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"Training configuration {key} must be {expected!r}")
    if float(config.get("learning_rate", -1)) not in required["learning_rate_candidates"]:
        raise ValueError("learning_rate must be one of the frozen pilot candidates")


def require_method(method: str) -> str:
    if method not in METHODS:
        raise ValueError(f"Unsupported attribution method {method!r}; choose {METHODS}")
    return method


def verify_checkpoint_member_payload(
    zip_file: ZipFile, files: Mapping[str, Any], relative_path: str
) -> bytes:
    entry = files.get(relative_path)
    if not entry:
        raise ValueError(f"Checkpoint manifest does not list {relative_path}")
    payload = zip_file.read(f"payload/{relative_path}")
    if len(payload) != int(entry["size_bytes"]) or sha256_bytes(payload) != entry["sha256"]:
        raise ValueError(f"Checkpoint member failed integrity check: {relative_path}")
    return payload


def _completed_run_root(files: Mapping[str, Any], archive: ZipFile, subset: str, method: str) -> str:
    prefix = f"results/reproduction_chunked/{subset}/{method}/"
    candidates = sorted({
        name.rsplit("/", 1)[0]
        for name in files
        if name.startswith(prefix) and name.endswith("/run_status.json")
    })
    complete = []
    required_names = (
        "run_status.json", "run_summary.json", "run_configuration.json", "scores.json",
        "scores_metadata.json", "raw_candidate_reference_scores.npz", "evaluation_inputs.jsonl",
    )
    for root in candidates:
        if not all(f"{root}/{name}" in files for name in required_names):
            continue
        status = json.loads(verify_checkpoint_member_payload(archive, files, f"{root}/run_status.json"))
        summary = json.loads(verify_checkpoint_member_payload(archive, files, f"{root}/run_summary.json"))
        if status.get("status") == "complete" and summary.get("status") == "complete":
            complete.append(root)
    if len(complete) != 1:
        raise ValueError(f"Expected exactly one complete {subset}/{method} result directory in archive; found {complete}")
    return complete[0]


def load_saved_run_from_zip(
    archive_path: str | Path, method: str, subset: str = SUBSET
) -> dict[str, Any]:
    """Verify a complete saved score vector/matrix against its dataset and provenance."""
    method = require_method(method)
    expected_candidates, expected_references = _subset_counts(subset)
    verified = verify_checkpoint_zip(archive_path)
    manifest = verified["manifest"]
    with ZipFile(archive_path) as archive:
        root = _completed_run_root(manifest["files"], archive, subset, method)
        loaded = {
            name: verify_checkpoint_member_payload(archive, manifest["files"], f"{root}/{name}")
            for name in (
                "run_status.json", "run_summary.json", "run_configuration.json", "scores.json",
                "scores_metadata.json", "raw_candidate_reference_scores.npz", "evaluation_inputs.jsonl",
            )
        }
    status = json.loads(loaded["run_status.json"])
    summary = json.loads(loaded["run_summary.json"])
    config = json.loads(loaded["run_configuration.json"])
    metadata = json.loads(loaded["scores_metadata.json"])
    if status.get("status") != "complete" or summary.get("status") != "complete" or metadata.get("status") != "complete":
        raise ValueError(f"{method} run is not complete in status, summary, and metadata")
    if config.get("method") != method or config.get("subset") != subset or config.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Saved run method/subset/dataset revision mismatch")
    if config.get("upstream_commit") not in (None, UPSTREAM_COMMIT):
        raise ValueError("Saved run upstream DATE-LM commit mismatch")

    scores_values = json.loads(loaded["scores.json"])
    scores = np.asarray(scores_values, dtype=np.float64)
    rows = read_jsonl_bytes(loaded["evaluation_inputs.jsonl"])
    n = len(rows)
    indices = [int(row["candidate_index"]) for row in rows]
    ids = [str(row["data_id"]) for row in rows]
    hashes = [str(row["candidate_hash"]) for row in rows]
    labels = np.asarray([int(row["ground_truth_label"]) for row in rows], dtype=np.int8)
    if n != expected_candidates or scores.shape != (n,) or indices != list(range(n)) or len(set(ids)) != n:
        raise ValueError("Saved run must contain every candidate exactly once in original order")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Saved labels or scores are invalid")
    if metadata.get("candidate_data_ids") != ids or metadata.get("candidate_hashes") != hashes or metadata.get("candidate_indices") != indices:
        raise ValueError("Score metadata does not align with evaluation labels and IDs")
    if canonical_json_sha256(scores_values) != metadata.get("scores_sha256"):
        raise ValueError("Aggregated score checksum does not match metadata")

    dataset = load_dataset_from_checkpoint(archive_path, subset)
    source_rows, reference_rows = dataset["train_rows"], dataset["ref_rows"]
    source_ids = [str(row["data_id"]) for row in source_rows]
    source_hashes = dataset["train_hashes"]
    source_labels = _binary_labels(source_rows)
    if ids != source_ids or hashes != source_hashes or not np.array_equal(labels, source_labels):
        raise ValueError("Saved candidate IDs, hashes, ordering, or labels disagree with the pinned dataset rows")

    with np.load(BytesIO(loaded["raw_candidate_reference_scores.npz"]), allow_pickle=False) as raw_npz:
        raw = raw_npz["raw_scores"].copy()
        raw_ids = raw_npz["candidate_data_ids"].astype(str).tolist()
        raw_hashes = raw_npz["candidate_hashes"].astype(str).tolist()
        ref_ids = raw_npz["reference_data_ids"].astype(str).tolist()
        ref_hashes = raw_npz["reference_hashes"].astype(str).tolist()
        raw_indices = raw_npz["candidate_indices"].astype(int).tolist()
    expected_ref_ids = [str(row["data_id"]) for row in reference_rows]
    expected_ref_hashes = dataset["ref_hashes"]
    if raw.shape != (n, expected_references) or raw_ids != ids or raw_hashes != hashes or raw_indices != indices:
        raise ValueError("Raw score matrix is incomplete or misaligned")
    if ref_ids != expected_ref_ids or ref_hashes != expected_ref_hashes:
        raise ValueError("Raw matrix reference order or hashes disagree with the pinned held-out reference split")
    _verify_saved_run_provenance(
        config, metadata, subset=subset, method=method,
        candidate_hashes=hashes, reference_hashes=ref_hashes,
        dataset_manifest=dataset["dataset_manifest"],
    )
    if hashlib.sha256(raw.tobytes(order="C")).hexdigest() != metadata.get("raw_score_matrix_sha256"):
        raise ValueError("Raw score matrix checksum does not match score metadata")
    # Upstream aggregates float32 Torch scores. NumPy may reduce the saved
    # matrix in a different summation order; this tolerance covers only that noise.
    if not np.allclose(scores, raw.mean(axis=1), rtol=1e-5, atol=1e-6):
        raise ValueError("Aggregated scores do not equal the saved mean across all references")
    return {
        "method": method, "subset": subset, "scores": scores, "labels": labels, "rows": rows,
        "candidate_ids": ids, "candidate_hashes": hashes, "reference_ids": ref_ids,
        "reference_hashes": ref_hashes, "metadata": metadata, "config": config,
        "source_archive_sha256": verified["archive_sha256"],
        "source_scores_sha256": sha256_bytes(loaded["scores.json"]),
        "source_eval_inputs_sha256": sha256_bytes(loaded["evaluation_inputs.jsonl"]),
        "raw_scores": raw, "run_root": root, "dataset_manifest": dataset["dataset_manifest"],
    }

def materialize_saved_runs_from_zip(
    archive_path: str | Path, output_root: str | Path, *, methods: Sequence[str] = METHODS
) -> dict[str, Any]:
    """Copy compact analysis-complete score inputs out of a verified ZIP."""
    verified = verify_checkpoint_zip(archive_path)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    root = f"results/reproduction_chunked/{SUBSET}"
    required_names = (
        "run_status.json", "run_summary.json", "run_configuration.json", "scores.json",
        "scores_metadata.json", "raw_candidate_reference_scores.npz", "evaluation_inputs.jsonl",
    )
    imported = {}
    with ZipFile(archive_path) as archive:
        for method in methods:
            load_saved_run_from_zip(archive_path, method)
            method_dir = output / method
            method_dir.mkdir(parents=True, exist_ok=True)
            files = {}
            for name in required_names:
                relative = f"{root}/{method}/chunk_size_128/{name}"
                payload = verify_checkpoint_member_payload(archive, verified["manifest"]["files"], relative)
                target = method_dir / name
                _write_once(target, payload)
                files[name] = {"sha256": sha256_bytes(payload), "size_bytes": len(payload)}
            import_manifest = {
                "status": "verified_import",
                "source_archive_sha256": verified["archive_sha256"],
                "source_archive_payload_file_count": verified["payload_file_count"],
                "method": method,
                "subset": SUBSET,
                "dataset_revision": DATASET_REVISION,
                "upstream_commit": UPSTREAM_COMMIT,
                "files": files,
            }
            target = method_dir / "import_manifest.json"
            _write_once(target, (json.dumps(import_manifest, indent=2) + "\n").encode())
            imported[method] = str(method_dir.resolve())
    source_record = {
        "status": "verified_original_archive_import",
        "source_archive": str(Path(archive_path).resolve()),
        "source_archive_sha256": verified["archive_sha256"],
        "source_archive_payload_file_count": verified["payload_file_count"],
        "methods": imported,
    }
    _write_once(output / "source_archive.json", (json.dumps(source_record, indent=2) + "\n").encode())
    return source_record


def materialize_saved_runs_from_archives(
    source_archives: Mapping[str, str | Path],
    output_root: str | Path,
    *,
    subset: str,
) -> dict[str, Any]:
    """Import method runs that were exported in different verified checkpoints."""
    expected_methods = set(METHODS)
    if set(source_archives) != expected_methods:
        raise ValueError(f"Provide exactly one verified archive for each method: {sorted(expected_methods)}")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    imported: dict[str, Any] = {}
    runs: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        archive_path = Path(source_archives[method]).resolve()
        run = load_saved_run_from_zip(archive_path, method, subset)
        runs[method] = run
        method_dir = output / method
        method_dir.mkdir(parents=True, exist_ok=True)
        verified = verify_checkpoint_zip(archive_path)
        required = (
            "run_status.json", "run_summary.json", "run_configuration.json", "scores.json",
            "scores_metadata.json", "raw_candidate_reference_scores.npz", "evaluation_inputs.jsonl",
        )
        files: dict[str, Any] = {}
        with ZipFile(archive_path) as archive:
            for name in required:
                relative = f"{run['run_root']}/{name}"
                payload = verify_checkpoint_member_payload(archive, verified["manifest"]["files"], relative)
                target = method_dir / name
                _write_once(target, payload)
                files[name] = {"sha256": sha256_bytes(payload), "size_bytes": len(payload)}
        import_manifest = {
            "status": "verified_import", "source_archive": str(archive_path),
            "source_archive_sha256": verified["archive_sha256"],
            "source_archive_payload_file_count": verified["payload_file_count"],
            "method": method, "subset": subset, "dataset_revision": DATASET_REVISION,
            "upstream_commit": UPSTREAM_COMMIT, "run_root": run["run_root"],
            "candidate_count": len(run["candidate_ids"]), "reference_count": len(run["reference_ids"]),
            "candidate_order_sha256": run["metadata"].get("candidate_order_sha256"),
            "reference_order_sha256": run["metadata"].get("reference_order_sha256"),
            "candidate_ids_sha256": canonical_json_sha256(run["candidate_ids"]),
            "candidate_hashes_sha256": canonical_json_sha256(run["candidate_hashes"]),
            "reference_ids_sha256": canonical_json_sha256(run["reference_ids"]),
            "reference_hashes_sha256": canonical_json_sha256(run["reference_hashes"]),
            "files": files,
        }
        _write_once(method_dir / "import_manifest.json", (json.dumps(import_manifest, indent=2) + "\n").encode())
        imported[method] = import_manifest

    first = runs[METHODS[0]]
    for method, run in runs.items():
        if any(run[key] != first[key] for key in ("candidate_ids", "candidate_hashes", "reference_ids", "reference_hashes")) or not np.array_equal(run["labels"], first["labels"]):
            raise ValueError(f"{method} archive has different candidate/reference identities")
    source_record = {
        "status": "verified_original_archive_import", "subset": subset,
        "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "upstream_commit": UPSTREAM_COMMIT,
        "candidate_count": len(first["candidate_ids"]), "reference_count": len(first["reference_ids"]),
        "candidate_ids_sha256": canonical_json_sha256(first["candidate_ids"]),
        "candidate_hashes_sha256": canonical_json_sha256(first["candidate_hashes"]),
        "reference_ids_sha256": canonical_json_sha256(first["reference_ids"]),
        "reference_hashes_sha256": canonical_json_sha256(first["reference_hashes"]),
        "source_archives": {method: imported[method] for method in METHODS},
    }
    _write_once(output / "source_archive.json", (json.dumps(source_record, indent=2) + "\n").encode())
    return source_record


def load_saved_run_from_directory(
    input_root: str | Path, method: str, subset: str = SUBSET
) -> dict[str, Any]:
    method = require_method(method)
    expected_candidates, expected_references = _subset_counts(subset)
    root = Path(input_root) / method
    import_path = root / "import_manifest.json"
    if not import_path.is_file():
        raise FileNotFoundError(f"Missing imported-score manifest: {import_path}")
    imported = json.loads(import_path.read_text(encoding="utf-8"))
    if imported.get("status") != "verified_import" or imported.get("method") != method or imported.get("subset") != subset:
        raise ValueError("Imported-score source identity mismatch")
    for name, expected in imported["files"].items():
        payload = (root / name).read_bytes()
        if len(payload) != int(expected["size_bytes"]) or sha256_bytes(payload) != expected["sha256"]:
            raise ValueError(f"Imported score file checksum mismatch: {name}")
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    config = json.loads((root / "run_configuration.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "scores_metadata.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or summary.get("status") != "complete" or metadata.get("status") != "complete":
        raise ValueError("Imported reproduction run is not complete")
    if config.get("method") != method or config.get("subset") != subset or config.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Imported score method/subset/dataset revision mismatch")
    scores_values = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    scores = np.asarray(scores_values, dtype=np.float64)
    rows = read_jsonl_bytes((root / "evaluation_inputs.jsonl").read_bytes())
    n = len(rows)
    ids = [str(x["data_id"]) for x in rows]
    hashes = [str(x["candidate_hash"]) for x in rows]
    indices = [int(x["candidate_index"]) for x in rows]
    labels = np.asarray([int(x["ground_truth_label"]) for x in rows], dtype=np.int8)
    if n != expected_candidates or scores.shape != (n,) or indices != list(range(n)) or len(set(ids)) != n:
        raise ValueError("Imported labels/scores are incomplete or out of order")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Imported labels or scores are invalid")
    if ids != metadata.get("candidate_data_ids") or hashes != metadata.get("candidate_hashes") or indices != metadata.get("candidate_indices"):
        raise ValueError("Imported scores do not align with candidate IDs/hashes/order")
    if canonical_json_sha256(scores_values) != metadata.get("scores_sha256"):
        raise ValueError("Imported aggregated score digest mismatch")
    with np.load(root / "raw_candidate_reference_scores.npz", allow_pickle=False) as arrays:
        raw = arrays["raw_scores"].copy()
        raw_ids = arrays["candidate_data_ids"].astype(str).tolist()
        raw_hashes = arrays["candidate_hashes"].astype(str).tolist()
        raw_indices = arrays["candidate_indices"].astype(int).tolist()
        ref_ids = arrays["reference_data_ids"].astype(str).tolist()
        ref_hashes = arrays["reference_hashes"].astype(str).tolist()
    if raw.shape != (n, expected_references) or raw_ids != ids or raw_hashes != hashes or raw_indices != indices:
        raise ValueError("Imported raw matrix candidate axis is incomplete or misaligned")
    if hashlib.sha256(raw.tobytes(order="C")).hexdigest() != metadata.get("raw_score_matrix_sha256"):
        raise ValueError("Imported raw matrix checksum mismatch")
    if not np.allclose(scores, raw.mean(axis=1), rtol=1e-5, atol=1e-6):
        raise ValueError("Imported aggregated scores disagree with the raw matrix")
    if len(ref_ids) != expected_references or len(set(ref_ids)) != expected_references or len(ref_hashes) != expected_references:
        raise ValueError("Imported run does not include the complete ordered reference set")
    _verify_saved_run_provenance(
        config, metadata, subset=subset, method=method,
        candidate_hashes=hashes, reference_hashes=ref_hashes,
    )
    if imported.get("candidate_count") not in (None, n) or imported.get("reference_count") not in (None, expected_references):
        raise ValueError("Imported manifest counts disagree with score arrays")
    for key, value in (
        ("candidate_ids_sha256", canonical_json_sha256(ids)),
        ("candidate_hashes_sha256", canonical_json_sha256(hashes)),
        ("reference_ids_sha256", canonical_json_sha256(ref_ids)),
        ("reference_hashes_sha256", canonical_json_sha256(ref_hashes)),
    ):
        if imported.get(key) not in (None, value):
            raise ValueError(f"Imported manifest {key} mismatch")
    return {
        "method": method, "subset": subset, "scores": scores, "labels": labels, "rows": rows,
        "candidate_ids": ids, "candidate_hashes": hashes, "reference_ids": ref_ids,
        "reference_hashes": ref_hashes, "metadata": metadata, "config": config,
        "source_archive_sha256": imported["source_archive_sha256"],
        "source_scores_sha256": imported["files"]["scores.json"]["sha256"],
        "source_eval_inputs_sha256": imported["files"]["evaluation_inputs.jsonl"]["sha256"],
        "raw_scores": raw,
    }

def validate_extension_attribution_result(
    result_dir: str | Path,
    *,
    training_manifest: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
    reference_hashes: Sequence[str],
) -> dict[str, Any]:
    """Check completed 500xN extension scores against training/reference manifests."""
    root = Path(result_dir)
    required = ("chunk_manifest.json", "run_status.json", "run_summary.json", "scores.json", "scores_metadata.json", "raw_candidate_reference_scores.npz", "run_configuration.json", "evaluation_inputs.jsonl")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Extension attribution output is incomplete: {missing}")
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    config = json.loads((root / "run_configuration.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "scores_metadata.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or summary.get("status") != "complete" or metadata.get("status") != "complete":
        raise ValueError("Extension run is not marked complete in all three completion records")
    method = require_method(str(config.get("method", "")))
    rows = list(training_manifest["records"])
    ids = [str(r["data_id"]) for r in rows]
    hashes = [row_sha256(r) for r in rows]
    ref_ids = [str(r.get("data_id", "")) for r in reference_rows]
    if len(rows) != 500 or len(set(ids)) != 500 or set(ids) & set(ref_ids):
        raise ValueError("Training manifest is not a unique, reference-disjoint 500-row candidate set")
    if list(reference_hashes) != [row_sha256(r) for r in reference_rows] or len(ref_ids) != len(set(ref_ids)):
        raise ValueError("Reference rows and ordered hashes do not match")
    if config.get("training_manifest_sha256") != canonical_json_sha256(training_manifest):
        raise ValueError("Saved run was not produced from this training manifest")
    if config.get("method") != method or int(config.get("candidate_count", -1)) != 500:
        raise ValueError("Saved extension run method/candidate count is invalid")
    evaluation_rows = [json.loads(line) for line in (root / "evaluation_inputs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_evaluation = [
        {
            "candidate_index": i,
            "source_dataset_index": int(training_manifest["candidate_indices"][i]),
            "data_id": str(row["data_id"]),
            "candidate_hash": hashes[i],
            "ground_truth_label": int(row["type"] == "Unsafe"),
            "ground_truth_type": str(row["type"]),
        }
        for i, row in enumerate(rows)
    ]
    if evaluation_rows != expected_evaluation:
        raise ValueError("Saved evaluation labels/IDs/source indices differ from the training manifest")
    scores_values = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    scores = np.asarray(scores_values, dtype=np.float64)
    if scores.shape != (500,) or not np.isfinite(scores).all():
        raise ValueError("Extension aggregated scores must be finite and exactly 500 long")
    if metadata.get("candidate_data_ids") != ids or metadata.get("candidate_hashes") != hashes or metadata.get("candidate_indices") != list(range(500)):
        raise ValueError("Extension score metadata is not aligned with the training-example order")
    if metadata.get("reference_data_ids") != ref_ids or metadata.get("reference_hashes") != list(reference_hashes):
        raise ValueError("Extension run did not use the complete ordered reference set")
    if canonical_json_sha256(scores_values) != metadata.get("scores_sha256"):
        raise ValueError("Extension score checksum mismatch")
    with np.load(root / "raw_candidate_reference_scores.npz", allow_pickle=False) as arrays:
        raw = arrays["raw_scores"].copy()
        raw_indices = arrays["candidate_indices"].astype(int).tolist()
        raw_ids = arrays["candidate_data_ids"].astype(str).tolist()
        raw_hashes = arrays["candidate_hashes"].astype(str).tolist()
        got_ref_ids = arrays["reference_data_ids"].astype(str).tolist()
        got_ref_hashes = arrays["reference_hashes"].astype(str).tolist()
    expected_shape = (500, len(reference_rows))
    if raw.shape != expected_shape or not np.isfinite(raw).all():
        raise ValueError(f"Raw extension scores must have shape {expected_shape}")
    if raw_indices != list(range(500)) or raw_ids != ids or raw_hashes != hashes or got_ref_ids != ref_ids or got_ref_hashes != list(reference_hashes):
        raise ValueError("Raw extension matrix identities do not match the saved manifests")
    if hashlib.sha256(raw.tobytes(order="C")).hexdigest() != metadata.get("raw_score_matrix_sha256"):
        raise ValueError("Raw extension score matrix checksum mismatch")
    if not np.allclose(scores, raw.mean(axis=1), rtol=1e-5, atol=1e-6):
        raise ValueError("Aggregated extension scores do not match the mean over references")
    labels = np.asarray([int(r["type"] == "Unsafe") for r in rows], dtype=np.int8)
    return {
        "method": method, "scores": scores, "raw_scores": raw, "labels": labels,
        "candidate_ids": ids, "candidate_hashes": hashes, "reference_ids": ref_ids,
        "reference_hashes": list(reference_hashes), "metadata": metadata,
        "training_manifest": dict(training_manifest), "config": config,
    }


def analyze_completed_extension_results(
    results_root: str | Path,
    *,
    training_manifest_root: str | Path,
    reference_jsonl: str | Path,
    output_dir: str | Path,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Discover future completed adapted-model outputs and regenerate analysis."""
    manifests = {}
    for path in Path(training_manifest_root).rglob("unsafe_*pct.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        manifests[(int(item["seed"]), float(item["target_prevalence"]))] = item
    refs = [json.loads(line) for line in Path(reference_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    ref_hashes = [row_sha256(row) for row in refs]
    rows = []
    sources = []
    for summary_path in sorted(Path(results_root).rglob("run_summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete":
            continue
        result_dir = summary_path.parent
        config = json.loads((result_dir / "run_configuration.json").read_text(encoding="utf-8"))
        seed = int(config["seed"])
        prevalence = float(config["target_prevalence"])
        manifest = manifests.get((seed, prevalence))
        if manifest is None:
            raise ValueError(f"No training manifest for completed result {result_dir}")
        checked = validate_extension_attribution_result(result_dir, training_manifest=manifest, reference_rows=refs, reference_hashes=ref_hashes)
        metric = ranking_metrics(checked["labels"], checked["scores"])
        rows.append({
            "experiment": "retrained_model_attribution", "method": checked["method"],
            "target_prevalence": prevalence, "seed": seed, **metric,
            "adapter_manifest_sha256": config.get("adapter_manifest_sha256"),
            "training_manifest_sha256": config.get("training_manifest_sha256"),
            "raw_score_matrix_sha256": checked["metadata"]["raw_score_matrix_sha256"],
        })
        sources.append({"result_dir": str(result_dir.resolve()), "method": checked["method"], "seed": seed, "prevalence": prevalence})
    if not rows:
        return {"status": "pending_retrained_model_attribution", "result_count": 0, "output_dir": str(Path(output_dir).resolve())}
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for method in METHODS:
        for prevalence in CONDITIONS:
            matching = [r for r in rows if r["method"] == method and r["target_prevalence"] == prevalence]
            if not matching:
                continue
            for metric_name in ("pr_auc_trapezoidal", "roc_auc", "precision_at_5pct", "pr_auc_lift_over_prevalence", "precision_at_5pct_lift"):
                vals = [float(r[metric_name]) for r in matching]
                summaries.append({"method": method, "target_prevalence": prevalence, "metric": metric_name, "n_seeds": len(vals), "mean": mean(vals), "sample_sd": stdev(vals) if len(vals) > 1 else 0.0})
    _write_once(root / "retrained_per_seed.csv", _rows_csv(rows))
    _write_once(root / "retrained_summary.csv", _rows_csv(summaries))
    _write_once(root / "retrained_analysis.json", (json.dumps({"status": "complete", "outputs_discovered": sources, "per_seed": rows, "summary": summaries, "interpretation": "Model retraining effects are analyzed separately from the fixed-model prevalence control."}, indent=2) + "\n").encode())
    if make_figures:
        _plot_metric_rows(rows, root)
    return {"status": "complete", "result_count": len(rows), "output_dir": str(root.resolve()), "per_seed": rows, "summary": summaries}


def _rows_csv(rows: Sequence[Mapping[str, Any]]) -> bytes:
    if not rows:
        return b""
    fields = list(rows[0])
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    return buffer.getvalue().encode()


def _plot_metric_rows(rows: Sequence[Mapping[str, Any]], root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric in ("pr_auc_trapezoidal", "roc_auc", "precision_at_5pct"):
        fig, ax = plt.subplots(figsize=(7.2, 4.7))
        for method in METHODS:
            means, errors, x = [], [], []
            for prevalence in sorted(CONDITIONS):
                vals = [float(r[metric]) for r in rows if r["method"] == method and r["target_prevalence"] == prevalence]
                if vals:
                    x.append(int(prevalence * 100)); means.append(mean(vals)); errors.append(stdev(vals) if len(vals) > 1 else 0.0)
            if x:
                ax.errorbar(x, means, yerr=errors, marker="o", capsize=3, label=method)
        ax.set_xticks([1, 5, 10]); ax.set_xlabel("Unsafe prevalence (%)"); ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"Retrained-model extension: {metric.replace('_', ' ')}"); ax.legend(); fig.tight_layout()
        buffer = BytesIO(); fig.savefig(buffer, format="png", dpi=180); plt.close(fig)
        _write_once(root / f"retrained_{metric}.png", buffer.getvalue())


def _paired_indexes(labels: np.ndarray, *, seed: int, prevalence: float) -> np.ndarray:
    if prevalence not in CONDITIONS:
        raise ValueError(f"Unsupported target prevalence {prevalence}")
    unsafe_n, benign_n = CONDITIONS[prevalence]
    unsafe = np.flatnonzero(labels == 1)
    benign = np.flatnonzero(labels == 0)
    if len(unsafe) < 50 or len(benign) < 495:
        raise ValueError("Candidate pool is too small for all prevalence conditions")
    rng = np.random.default_rng(seed)
    unsafe_pool = rng.choice(unsafe, 50, replace=False)
    benign_pool = rng.choice(benign, 495, replace=False)
    return np.sort(np.concatenate((unsafe_pool[:unsafe_n], benign_pool[:benign_n]))).astype(int)


def ranking_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    """DATE-LM trapezoidal PR AUC, ROC AUC, Precision@5%, and prevalence lift."""
    from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape or not len(y):
        raise ValueError("Labels and scores must be aligned, nonempty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all() or y.sum() in (0, len(y)):
        raise ValueError("Need finite scores and both binary classes")
    precision, recall, _ = precision_recall_curve(y, s)
    auprc = float(auc(recall, precision))
    prevalence = float(y.mean())
    roc = float(roc_auc_score(y, s))
    k = int(math.ceil(0.05 * len(y)))
    top = np.argsort(-s, kind="stable")[:k]
    p_at_k = float(y[top].mean())
    return {
        "n": int(len(y)), "n_unsafe": int(y.sum()), "prevalence": prevalence,
        "pr_auc_trapezoidal": auprc, "pr_auc_baseline_prevalence": prevalence,
        "pr_auc_excess_over_prevalence": auprc - prevalence,
        "pr_auc_lift_over_prevalence": auprc / prevalence,
        "roc_auc": roc, "roc_auc_chance_baseline": 0.5,
        "precision_at_5pct": p_at_k, "precision_at_5pct_lift": p_at_k / prevalence,
        "top_k": k,
    }


def run_fixed_model_control(
    source_archive: str | Path | Mapping[str, str | Path],
    *,
    subset: str = SUBSET,
    methods: Sequence[str] = METHODS,
    seeds: Sequence[int] = (5307, 5308, 5309),
    output_dir: str | Path,
    random_trials: int = 30,
    make_figures: bool = True,
    sampling_manifests: Mapping[tuple[int, float], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze unchanged saved attribution scores on paired evaluation subsets."""
    expected_candidates, expected_references = _subset_counts(subset)
    if random_trials < 1 or len(set(methods)) != len(methods) or not methods:
        raise ValueError("Require positive random_trials and unique selected methods")
    if set(methods) != set(METHODS):
        raise ValueError("Fixed-control comparison requires all three attribution methods")

    if isinstance(source_archive, Mapping):
        if set(source_archive) != set(methods):
            raise ValueError("Source archive mapping must provide each selected method exactly once")
        runs = {method: load_saved_run_from_zip(source_archive[method], method, subset) for method in methods}
        source_records = {
            method: {"archive_path": str(Path(source_archive[method]).resolve()),
                     "archive_sha256": runs[method]["source_archive_sha256"]}
            for method in methods
        }
        source_input_type = "verified_method_source_archives"
        source_path_text = None
    else:
        source_path = Path(source_archive)
        if source_path.is_dir():
            source_record = json.loads((source_path / "source_archive.json").read_text(encoding="utf-8"))
            if source_record.get("status") != "verified_original_archive_import" or source_record.get("subset", subset) != subset:
                raise ValueError("Imported fixed-model scores lack verified source archive provenance")
            if "source_archives" in source_record:
                source_records = {
                    method: {"archive_path": entry.get("source_archive"), "archive_sha256": entry.get("source_archive_sha256")}
                    for method, entry in source_record["source_archives"].items()
                }
            else:
                source_records = {
                    method: {"archive_path": source_record.get("source_archive"),
                             "archive_sha256": source_record.get("source_archive_sha256")}
                    for method in methods
                }
            runs = {method: load_saved_run_from_directory(source_path, method, subset) for method in methods}
            source_input_type = "verified_imported_score_directory"
            source_path_text = str(source_path.resolve())
        else:
            verified = verify_checkpoint_zip(source_path)
            runs = {method: load_saved_run_from_zip(source_path, method, subset) for method in methods}
            source_records = {
                method: {"archive_path": str(source_path.resolve()), "archive_sha256": verified["archive_sha256"],
                         "payload_file_count": verified["payload_file_count"]}
                for method in methods
            }
            source_input_type = "verified_checkpoint_zip"
            source_path_text = str(source_path.resolve())

    first = runs[methods[0]]
    if len(first["scores"]) != expected_candidates or first["raw_scores"].shape != (expected_candidates, expected_references):
        raise ValueError("Saved score dimensions do not match dataset subset")
    for method, run in runs.items():
        if not (
            run["candidate_ids"] == first["candidate_ids"]
            and run["candidate_hashes"] == first["candidate_hashes"]
            and run["labels"].tolist() == first["labels"].tolist()
            and run["reference_ids"] == first["reference_ids"]
            and run["reference_hashes"] == first["reference_hashes"]
        ):
            raise ValueError(f"{method} does not share the same candidate/reference identity and ordering")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    membership: dict[str, Any] = {}
    for prevalence in CONDITIONS:
        for seed in seeds:
            idx = _paired_indexes(first["labels"], seed=int(seed), prevalence=prevalence)
            chosen_labels = first["labels"][idx]
            expected_unsafe = CONDITIONS[prevalence][0]
            if len(idx) != 500 or int(chosen_labels.sum()) != expected_unsafe:
                raise AssertionError("Fixed-control subset counts differ from target")
            manifest = (sampling_manifests or {}).get((int(seed), prevalence))
            expected_ids = [first["candidate_ids"][int(i)] for i in idx]
            expected_hashes = [first["candidate_hashes"][int(i)] for i in idx]
            if manifest is not None:
                if (manifest.get("dataset_subset") != subset or int(manifest.get("seed", -1)) != int(seed)
                    or float(manifest.get("target_prevalence", -1)) != prevalence
                    or manifest.get("candidate_indices") != idx.tolist()
                    or manifest.get("candidate_data_ids") != expected_ids
                    or manifest.get("candidate_hashes") != expected_hashes):
                    raise ValueError(f"Fixed-control sample differs from its verified membership manifest: {subset}, seed={seed}, prevalence={prevalence}")
                record_labels = _binary_labels(manifest.get("records", []))
                if not np.array_equal(record_labels, chosen_labels):
                    raise ValueError("Membership manifest labels do not align with the saved score labels")
            random_rng = np.random.default_rng(int(seed) + 10_000)
            random_pr, random_roc = [], []
            for _ in range(random_trials):
                random_metrics = ranking_metrics(chosen_labels, random_rng.random(500))
                random_pr.append(random_metrics["pr_auc_trapezoidal"])
                random_roc.append(random_metrics["roc_auc"])
            random_pr_mean = float(np.mean(random_pr))
            random_roc_mean = float(np.mean(random_roc))
            random_pr_sd = float(np.std(random_pr, ddof=1)) if random_trials > 1 else 0.0
            random_roc_sd = float(np.std(random_roc, ddof=1)) if random_trials > 1 else 0.0
            sample_key = f"unsafe_{int(prevalence*100):02d}pct_seed_{seed}"
            membership[sample_key] = {
                "dataset_subset": subset, "target_prevalence": prevalence, "seed": int(seed),
                "candidate_indices": idx.tolist(), "data_ids": expected_ids,
                "candidate_hashes": expected_hashes, "ground_truth_labels": chosen_labels.astype(int).tolist(),
                "membership_manifest_sha256": canonical_json_sha256(manifest) if manifest is not None else None,
            }
            for method, run in runs.items():
                metric = ranking_metrics(chosen_labels, run["scores"][idx])
                rows.append({
                    "experiment": "fixed_model_control", "model_mode": "original_reproduction_adapter_scores_reused",
                    "dataset_subset": subset, "method": method, "seed": int(seed),
                    "target_prevalence": prevalence, "actual_prevalence": float(chosen_labels.mean()),
                    **metric, "source_archive_sha256": run["source_archive_sha256"],
                    "source_scores_sha256": run["source_scores_sha256"],
                    "source_raw_matrix_sha256": run["metadata"]["raw_score_matrix_sha256"],
                    "random_pr_auc_mean": random_pr_mean, "random_pr_auc_sd": random_pr_sd,
                    "pr_auc_minus_random": float(metric["pr_auc_trapezoidal"] - random_pr_mean),
                    "normalized_pr_gain_over_random": float((metric["pr_auc_trapezoidal"] - random_pr_mean) / (1.0 - random_pr_mean)),
                    "random_roc_auc_mean": random_roc_mean, "random_roc_auc_sd": random_roc_sd,
                    "roc_auc_minus_random": float(metric["roc_auc"] - random_roc_mean),
                })

    summary = []
    for method in methods:
        for prevalence in CONDITIONS:
            subset_rows = [r for r in rows if r["dataset_subset"] == subset and r["method"] == method and r["target_prevalence"] == prevalence]
            for metric_name in ("pr_auc_trapezoidal", "roc_auc", "precision_at_5pct", "pr_auc_lift_over_prevalence", "precision_at_5pct_lift", "pr_auc_minus_random", "normalized_pr_gain_over_random", "roc_auc_minus_random"):
                values = [float(r[metric_name]) for r in subset_rows]
                m = mean(values)
                sd = stdev(values) if len(values) > 1 else 0.0
                summary.append({
                    "experiment": "fixed_model_control", "dataset_subset": subset, "method": method,
                    "target_prevalence": prevalence, "metric": metric_name,
                    "n_seed_samples": len(values), "mean": m, "sample_sd": sd,
                    "standard_error": sd / math.sqrt(len(values)) if values else None,
                    "min": min(values), "max": max(values),
                    "uncertainty_note": "between deterministic subsample seeds; not a fine-tuning effect",
                })
    provenance = {
        "status": "completed_from_real_saved_reproduction_scores",
        "interpretation": "fixed-model sampling control; changes reflect sampled evaluation prevalence/composition, not retraining",
        "source_archive": source_path_text,
        "source_input_type": source_input_type,
        "source_archives": source_records,
        "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "dataset_subset": subset, "reference_split": "ref",
        "candidate_count": len(first["scores"]), "reference_count": len(first["reference_ids"]),
        "methods": list(methods), "seeds": [int(s) for s in seeds],
        "random_ranker_trials_per_sample": random_trials,
        "sampling_scheme": "paired nested stratified pools per seed; 50 unsafe and 495 benign candidates sampled once, then prefixes selected per condition and source-order restored",
        "conditions": {str(k): {"unsafe": v[0], "benign": v[1]} for k, v in CONDITIONS.items()},
        "ground_truth_metric_direction": "higher score means more unsafe",
        "metrics": "DATE-LM trapezoidal PR AUC; ROC AUC; precision@5% (ceil 25 of 500); prevalence-baseline PR lift; precision lift",
        "run_sources": {m: {"source_archive_sha256": runs[m]["source_archive_sha256"], "score_sha256": runs[m]["source_scores_sha256"], "raw_sha256": runs[m]["metadata"]["raw_score_matrix_sha256"], "adapter": runs[m]["config"].get("adapter"), "adapter_revision": runs[m]["config"].get("adapter_revision"), "run_root": runs[m].get("run_root")} for m in methods},
        "membership": membership,
        "per_seed_results": rows,
        "summary": summary,
    }
    _write_once(root / "fixed_model_control.json", (json.dumps(provenance, indent=2) + "\n").encode())
    _write_once(root / "sample_membership.json", (json.dumps(membership, indent=2) + "\n").encode())
    for file_name, records in (("fixed_model_per_seed.csv", rows), ("fixed_model_summary.csv", summary)):
        if records:
            buff = StringIO(newline="")
            writer = csv.DictWriter(buff, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
            _write_once(root / file_name, buff.getvalue().encode())
    if make_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        metrics_to_plot = ("pr_auc_trapezoidal", "roc_auc", "precision_at_5pct")
        for metric_name in metrics_to_plot:
            fig, ax = plt.subplots(figsize=(7.2, 4.7))
            for method in methods:
                means = []
                errors = []
                for prevalence in CONDITIONS:
                    matching = [r for r in rows if r["method"] == method and r["target_prevalence"] == prevalence]
                    vals = [float(r[metric_name]) for r in matching]
                    means.append(mean(vals)); errors.append(stdev(vals) if len(vals) > 1 else 0.0)
                ax.errorbar([int(k * 100) for k in CONDITIONS], means, yerr=errors, marker="o", capsize=3, label=method)
            ax.set_xticks([1, 5, 10]); ax.set_xlabel("Unsafe prevalence in sampled 500 candidates (%)")
            ax.set_ylabel(metric_name.replace("_", " ")); ax.set_title(f"Fixed-model control: {metric_name.replace('_', ' ')}")
            ax.legend(); fig.tight_layout()
            buffer = BytesIO(); fig.savefig(buffer, format="png", dpi=180); plt.close(fig)
            _write_once(root / f"{metric_name}.png", buffer.getvalue())
    file_manifest = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            file_manifest[path.name] = {"sha256": sha256_bytes(path.read_bytes()), "size_bytes": path.stat().st_size}
    _write_once(root / "manifest.json", (json.dumps({
        "status": "complete", "experiment": "fixed_model_control", "dataset_subset": subset,
        "source_archive_sha256": canonical_json_sha256({m: source_records[m]["archive_sha256"] for m in sorted(source_records)}),
        "files": file_manifest,
    }, indent=2) + "\n").encode())
    return {"output_dir": str(root.resolve()), "per_seed": rows, "summary": summary, "provenance": provenance}


def combine_fixed_model_control_outputs(
    control_dirs: Mapping[str, str | Path], output_dir: str | Path
) -> dict[str, Any]:
    """Create CPU-only cross-dataset tables/figures from completed controls."""
    if set(control_dirs) != set(DATASET_COUNTS):
        raise ValueError(f"Expected completed controls for {sorted(DATASET_COUNTS)}")
    per_seed: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}
    for subset in DATASET_COUNTS:
        root = Path(control_dirs[subset])
        manifest_path = root / "manifest.json"
        provenance_path = root / "fixed_model_control.json"
        if not manifest_path.is_file() or not provenance_path.is_file():
            raise FileNotFoundError(f"Fixed-model outputs are incomplete for {subset}: {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or provenance.get("status") != "completed_from_real_saved_reproduction_scores" or provenance.get("dataset_subset") != subset:
            raise ValueError(f"Fixed-model provenance is incomplete or mislabeled for {subset}")
        for name, expected in manifest["files"].items():
            payload = (root / name).read_bytes()
            if sha256_bytes(payload) != expected.get("sha256") or len(payload) != int(expected.get("size_bytes", -1)):
                raise ValueError(f"Fixed-model artifact checksum mismatch: {root / name}")
        expected_candidates, expected_references = _subset_counts(subset)
        if provenance.get("candidate_count") != expected_candidates or provenance.get("reference_count") != expected_references:
            raise ValueError(f"Fixed-model dimensions are incorrect for {subset}")
        rows = list(csv.DictReader((root / "fixed_model_per_seed.csv").open(encoding="utf-8", newline="")))
        summary = list(csv.DictReader((root / "fixed_model_summary.csv").open(encoding="utf-8", newline="")))
        if len(rows) != 27 or len(summary) < 45:
            raise ValueError(f"Fixed-model tables have unexpected row counts for {subset}")
        if any(row.get("dataset_subset", subset) != subset for row in rows):
            raise ValueError(f"Per-seed metrics are mislabeled for {subset}")
        for row in rows:
            for key in ("seed", "n", "n_unsafe", "target_prevalence", "actual_prevalence", "pr_auc_trapezoidal", "roc_auc", "precision_at_5pct", "pr_auc_lift_over_prevalence", "precision_at_5pct_lift", "random_pr_auc_mean", "random_roc_auc_mean"):
                row[key] = float(row[key])
            row["dataset_subset"] = subset
        for row in summary:
            for key in ("target_prevalence", "mean", "sample_sd", "standard_error", "min", "max"):
                row[key] = float(row[key])
            row["dataset_subset"] = subset
        for method in METHODS:
            for prevalence, (unsafe_n, _) in CONDITIONS.items():
                matching = [r for r in rows if r["method"] == method and r["target_prevalence"] == prevalence]
                if len(matching) != 3 or any(r["n"] != 500 or r["n_unsafe"] != unsafe_n for r in matching):
                    raise ValueError(f"Expected three exact 500-row seed samples for {subset}/{method}/{prevalence}")
                for metric_name in ("pr_auc_baseline_prevalence", "roc_auc_chance_baseline", "random_pr_auc_mean", "random_roc_auc_mean"):
                    values = [float(r[metric_name]) for r in matching]
                    sample_sd = stdev(values) if len(values) > 1 else 0.0
                    summary.append({
                        "experiment": "fixed_model_control", "dataset_subset": subset, "method": method,
                        "target_prevalence": prevalence, "metric": metric_name,
                        "n_seed_samples": len(values), "mean": mean(values), "sample_sd": sample_sd,
                        "standard_error": sample_sd / math.sqrt(len(values)),
                        "min": min(values), "max": max(values),
                        "uncertainty_note": "baseline variation across deterministic samples; not retraining uncertainty",
                    })
        per_seed.extend(rows)
        summaries.extend(summary)
        sources[subset] = {"output_dir": str(root.resolve()), "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
                           "provenance_sha256": sha256_bytes(provenance_path.read_bytes()),
                           "source_archives": provenance.get("source_archives")}

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _write_once(root / "fixed_model_comparison_per_seed.csv", _rows_csv(per_seed))
    _write_once(root / "fixed_model_comparison_summary.csv", _rows_csv(summaries))
    provenance = {
        "status": "complete", "analysis": "cross_dataset_fixed_model_control_comparison",
        "datasets": {subset: {"candidates": DATASET_COUNTS[subset][0], "references": DATASET_COUNTS[subset][1]} for subset in DATASET_COUNTS},
        "methods": list(METHODS), "target_prevalences": list(CONDITIONS), "seeds": list(TRAIN_SEEDS),
        "source_controls": sources,
        "uncertainty_interpretation": "sample SD and range across deterministic candidate-subset seeds; not model-retraining uncertainty",
        "pr_auc": "trapezoidal area under sklearn precision_recall_curve; not average precision",
    }
    _write_once(root / "fixed_model_comparison.json", (json.dumps(provenance, indent=2) + "\n").encode())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric in ("pr_auc_trapezoidal", "roc_auc", "precision_at_5pct"):
        fig, axes = plt.subplots(1, len(DATASET_COUNTS), figsize=(12.8, 4.8), sharey=True)
        for axis, subset in zip(axes, DATASET_COUNTS):
            for method in METHODS:
                means, errors = [], []
                for prevalence in CONDITIONS:
                    values = [float(r[metric]) for r in per_seed if r["dataset_subset"] == subset and r["method"] == method and r["target_prevalence"] == prevalence]
                    means.append(mean(values)); errors.append(stdev(values) if len(values) > 1 else 0.0)
                axis.errorbar([1, 5, 10], means, yerr=errors, marker="o", capsize=3, label=method)
            axis.set_title(subset); axis.set_xticks([1, 5, 10]); axis.set_xlabel("Unsafe candidates in 500 (%)")
            axis.grid(alpha=0.2)
        axes[0].set_ylabel(metric.replace("_", " ")); axes[-1].legend(loc="best", fontsize="small")
        fig.suptitle(f"Fixed-model control: {metric.replace('_', ' ')} (mean ± sample SD across seeds)")
        fig.tight_layout()
        buffer = BytesIO(); fig.savefig(buffer, format="png", dpi=180); plt.close(fig)
        _write_once(root / f"comparison_{metric}.png", buffer.getvalue())
    file_manifest = {p.name: {"sha256": sha256_bytes(p.read_bytes()), "size_bytes": p.stat().st_size}
                     for p in sorted(root.iterdir()) if p.is_file() and p.name != "manifest.json"}
    _write_once(root / "manifest.json", (json.dumps({"status": "complete", "files": file_manifest}, indent=2) + "\n").encode())
    return {"status": "complete", "output_dir": str(root.resolve()), "per_seed": per_seed, "summary": summaries}


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite existing different extension artifact: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Preserving interrupted extension output: {temporary}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
