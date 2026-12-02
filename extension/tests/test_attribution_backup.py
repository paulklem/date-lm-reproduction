from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction" / "src"))

from date_lm_extension.paths import default_extension_data_dir  # noqa: E402
from date_lm_extension.attribution_backup import (
    BACKUP_MANIFEST,
    create_attribution_backup,
    less_gate_report_relative,
    method_result_relative,
    restore_attribution_backup,
    verify_attribution_backup,
)

PROJECT_DATA = default_extension_data_dir(ROOT)
SUBSET, SEED, PREV, CHUNK = "ToxicChat-Hom", 5307, 0.05, 128
pytestmark = pytest.mark.skipif(
    not (PROJECT_DATA / "manifests/training_v2/INDEX.json").is_file(),
    reason="external frozen extension_data is not attached",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def frozen():
    from date_lm_extension.pipeline import prepare_dataset_inputs
    from date_lm_extension.scoring import verify_scoring_manifest, verify_v2_training_manifest

    source = prepare_dataset_inputs(PROJECT_DATA, allow_hub_download=False, subset=SUBSET)
    paths = {p / 100: PROJECT_DATA / "manifests/training_v2" / SUBSET / f"seed_{SEED}" / f"unsafe_{p:02d}pct.json" for p in (1, 5, 10)}
    manifests = {p: verify_v2_training_manifest(path) for p, path in paths.items()}
    scoring = verify_scoring_manifest(
        PROJECT_DATA / "manifests/attribution_scoring_v1" / SUBSET / f"seed_{SEED}" / "scoring_candidates.json",
        training_manifests=manifests, train_rows=source["train_rows"], reference_rows=source["ref_rows"])
    return {"scoring": scoring, "refs": source["ref_rows"], "training_manifest_sha256": _sha(paths[PREV])}


def _fake_adapter(root: Path, training_manifest_sha256: str, *, tag: str = "replacement") -> Path:
    adapter = root / f"adapter_{tag}"
    adapter.mkdir(parents=True)
    manifest = {"dataset_subset": SUBSET, "condition_prevalence": PREV, "seed": SEED, "run_mode": "full",
                "training_manifest_sha256": training_manifest_sha256, "tag": tag,
                "dataset_revision": "rev", "base_model": "EleutherAI/pythia-1b", "base_revision": "f73d", "upstream_commit": "95c9"}
    (adapter / "adapter_manifest.json").write_text(json.dumps(manifest))
    (adapter / "training_check.json").write_text(json.dumps({"passed": True}))
    (adapter / "optimizer.bin").write_bytes(b"moments-" + tag.encode())
    return adapter


def _write_method_result(output: Path, method: str, adapter: Path, frozen, *, offset: float = 0.0) -> Path:
    from date_lm_project.chunking import run_candidate_chunks
    from date_lm_extension.scoring import build_evaluation_views, scoring_evaluation_inputs

    scoring, refs = frozen["scoring"], frozen["refs"]
    result_dir = output / Path(*method_result_relative(SUBSET, PREV, SEED, method, CHUNK).parts)
    result_dir.mkdir(parents=True)
    config = {"method": method, "subset": SUBSET, "seed": SEED, "target_prevalence": PREV,
              "scoring_manifest_sha256": scoring["manifest_sha256"],
              "candidate_order_sha256": scoring["manifest"]["candidate_order_sha256"],
              "adapter_manifest_sha256": _sha(adapter / "adapter_manifest.json"),
              "training_manifest_sha256": frozen["training_manifest_sha256"],
              "reference_aggregation": "torch.mean(raw_scores, dim=1)"}
    (result_dir / "run_configuration.json").write_text(json.dumps(config))
    (result_dir / "evaluation_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scoring_evaluation_inputs(scoring)))
    (result_dir / "evaluation_views.json").write_text(json.dumps(build_evaluation_views(scoring)))
    candidates = scoring["rows"]

    def fake_score(chunk, references):
        start = candidates.index(chunk[0])
        return (np.arange(start, start + len(chunk), dtype=np.float32)[:, None] * 0.01 + offset
                + np.arange(len(references), dtype=np.float32)[None, :] * 0.001)

    run_candidate_chunks(candidates=candidates, references=refs, candidate_hashes=scoring["candidate_hashes"],
                         reference_hashes=scoring["reference_hashes"], score_chunk=fake_score, output_dir=result_dir,
                         provenance={"method": method, "subset": SUBSET}, chunk_size=CHUNK,
                         aggregate_scores=lambda raw: raw.mean(axis=1), approved_methods=("Grad_Dot", "Grad_Sim", "LESS"))
    return result_dir


def _gate(output: Path, adapter: Path) -> Path:
    path = output / Path(*less_gate_report_relative(SUBSET, PREV, SEED).parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "passed", "subset": SUBSET,
                                "adapter_manifest_sha256": _sha(adapter / "adapter_manifest.json"),
                                "optimizer_bin_sha256": _sha(adapter / "optimizer.bin")}))
    return path


def test_backup_roundtrip_verifies_real_arrays_and_restores_idempotently(tmp_path, frozen):
    output = tmp_path / "out"
    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    for method in ("Grad_Dot", "Grad_Sim", "LESS"):
        _write_method_result(output, method, adapter, frozen)
    _gate(output, adapter)
    made = create_attribution_backup(output, tmp_path / "download", subset=SUBSET, prevalence=PREV, seed=SEED,
                                     methods=["LESS", "Grad_Dot", "Grad_Sim"], chunk_size=CHUNK, adapter_dir=adapter,
                                     scoring_info=frozen["scoring"], reference_rows=frozen["refs"],
                                     training_manifest_sha256=frozen["training_manifest_sha256"], project_dir=ROOT,
                                     training_backup={"archive_sha256": "abc"})
    archive = Path(made["archive_path"])
    assert made["status"] == "verified" and archive.name.startswith("DATE-LM_ToxicChat-Hom_05pct_seed5307_Attribution_Grad_Dot-Grad_Sim-LESS_")
    manifest = made["backup_manifest"]
    assert manifest["methods_included"] == ["Grad_Dot", "Grad_Sim", "LESS"]
    assert "Higher = " in manifest["score_direction"] and manifest["source_file_sha256"]
    assert all(rec["n_candidates"] == 566 and rec["n_references"] == 30 for rec in manifest["methods"].values())
    with ZipFile(archive) as z:
        assert BACKUP_MANIFEST in z.namelist() and any(n.endswith("raw_candidate_reference_scores.npz") for n in z.namelist())
    fresh = tmp_path / "fresh"
    restored = restore_attribution_backup(archive, fresh, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])
    assert restored["status"] == "restored" and restored["files_written"] > 0
    again = restore_attribution_backup(archive, fresh, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])
    assert again["files_written"] == 0 and again["files_already_present"] == restored["files_written"]
    # Kaggle-style extracted folder verifies identically.
    extracted = tmp_path / "extracted"
    with ZipFile(archive) as z:
        z.extractall(extracted)
    assert verify_attribution_backup(extracted, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])["source_kind"] == "extracted_directory"


def test_backup_rejects_foreign_adapter_results_missing_gate_and_tampered_arrays(tmp_path, frozen):
    output = tmp_path / "out"
    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    historical = _fake_adapter(tmp_path, frozen["training_manifest_sha256"], tag="historical")
    _write_method_result(output, "Grad_Dot", historical, frozen)
    kwargs = dict(subset=SUBSET, prevalence=PREV, seed=SEED, chunk_size=CHUNK, scoring_info=frozen["scoring"],
                  reference_rows=frozen["refs"], training_manifest_sha256=frozen["training_manifest_sha256"])
    with pytest.raises(ValueError, match="different adapter"):
        create_attribution_backup(output, tmp_path / "d", methods=["Grad_Dot"], adapter_dir=adapter, **kwargs)
    output2 = tmp_path / "out2"
    _write_method_result(output2, "LESS", adapter, frozen)
    with pytest.raises(FileNotFoundError):
        create_attribution_backup(output2, tmp_path / "d", methods=["LESS"], adapter_dir=adapter, **kwargs)
    output3 = tmp_path / "out3"
    _write_method_result(output3, "Grad_Sim", adapter, frozen)
    made = create_attribution_backup(output3, tmp_path / "d3", methods=["Grad_Sim"], adapter_dir=adapter, **kwargs)
    extracted = tmp_path / "x"
    with ZipFile(made["archive_path"]) as z:
        z.extractall(extracted)
    scores_path = next(extracted.rglob("scores.json"))
    values = json.loads(scores_path.read_text()); values[0] += 1.0
    scores_path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="checksum"):
        verify_attribution_backup(extracted, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])
    incomplete = tmp_path / "out4"
    rd = _write_method_result(incomplete, "Grad_Dot", adapter, frozen)
    (rd / "scores.json").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        create_attribution_backup(incomplete, tmp_path / "d4", methods=["Grad_Dot"], adapter_dir=adapter, **kwargs)


def test_restore_refuses_to_overwrite_different_existing_scores(tmp_path, frozen):
    output = tmp_path / "out"
    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    _write_method_result(output, "Grad_Dot", adapter, frozen)
    made = create_attribution_backup(output, tmp_path / "d", subset=SUBSET, prevalence=PREV, seed=SEED,
                                     methods=["Grad_Dot"], chunk_size=CHUNK, adapter_dir=adapter,
                                     scoring_info=frozen["scoring"], reference_rows=frozen["refs"],
                                     training_manifest_sha256=frozen["training_manifest_sha256"])
    other = tmp_path / "other"
    _write_method_result(other, "Grad_Dot", adapter, frozen, offset=5.0)
    with pytest.raises(FileExistsError):
        restore_attribution_backup(made["archive_path"], other, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])


def test_completed_method_result_skips_only_complete_results_of_the_same_adapter(tmp_path, frozen):
    from date_lm_extension.attribution_backup import completed_method_result

    output = tmp_path / "out"
    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    other = _fake_adapter(tmp_path, frozen["training_manifest_sha256"], tag="historical")
    kw = dict(subset=SUBSET, prevalence=PREV, seed=SEED, chunk_size=CHUNK, scoring_info=frozen["scoring"], reference_rows=frozen["refs"])
    assert completed_method_result(output, method="Grad_Dot", adapter_dir=adapter, **kw) is None
    _write_method_result(output, "Grad_Dot", adapter, frozen)
    assert completed_method_result(output, method="Grad_Dot", adapter_dir=adapter, **kw)["n_candidates"] == 566
    with pytest.raises(ValueError, match="different adapter"):
        completed_method_result(output, method="Grad_Dot", adapter_dir=other, **kw)


def test_passing_gate_travels_with_grad_only_export_and_failed_gate_is_left_out(tmp_path, frozen):
    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    kw = dict(subset=SUBSET, prevalence=PREV, seed=SEED, methods=["Grad_Dot"], chunk_size=CHUNK, adapter_dir=adapter,
              scoring_info=frozen["scoring"], reference_rows=frozen["refs"], training_manifest_sha256=frozen["training_manifest_sha256"])
    out = tmp_path / "out"
    _write_method_result(out, "Grad_Dot", adapter, frozen)
    _gate(out, adapter)
    made = create_attribution_backup(out, tmp_path / "d", **kw)
    assert made["backup_manifest"]["less_gate_report"]
    out2 = tmp_path / "out2"
    _write_method_result(out2, "Grad_Dot", adapter, frozen)
    gate = _gate(out2, adapter)
    gate.write_text(json.dumps({**json.loads(gate.read_text()), "status": "blocked"}))
    made2 = create_attribution_backup(out2, tmp_path / "d2", **kw)
    assert made2["backup_manifest"]["less_gate_report"] is None


def test_find_attribution_backups_reads_identity_from_zip_and_extracted_folder(tmp_path, frozen):
    from date_lm_extension.attribution_backup import find_attribution_backups

    adapter = _fake_adapter(tmp_path, frozen["training_manifest_sha256"])
    out = tmp_path / "out"
    _write_method_result(out, "Grad_Dot", adapter, frozen)
    made = create_attribution_backup(out, tmp_path / "inputs", subset=SUBSET, prevalence=PREV, seed=SEED, methods=["Grad_Dot"],
                                     chunk_size=CHUNK, adapter_dir=adapter, scoring_info=frozen["scoring"],
                                     reference_rows=frozen["refs"], training_manifest_sha256=frozen["training_manifest_sha256"])
    with ZipFile(made["archive_path"]) as z:
        z.extractall(tmp_path / "inputs" / "extracted")
    (tmp_path / "inputs" / "unrelated.zip").write_bytes(b"not a zip")
    assert len(find_attribution_backups([tmp_path / "inputs"], subset=SUBSET, prevalence=PREV, seed=SEED)) == 2
    assert find_attribution_backups([tmp_path / "inputs"], prevalence=0.10) == []
