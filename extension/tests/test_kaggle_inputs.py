from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from date_lm_extension.kaggle_inputs import (
    BACKUP_MANIFEST,
    find_training_backup,
    materialize_training_backup_archive,
)


def _manifest(prev=0.10, seed=5307, mode="selected_lr_replacement", digest="a" * 64, status="verified_training_artifacts"):
    return {"schema_version": 1, "status": status, "adapter_manifest_sha256": digest,
            "adapter_identity": {"dataset_subset": "ToxicChat-Hom", "prevalence": prev, "seed": seed,
                                 "candidate_count": 500, "run_mode": mode}}


def _zip(path: Path, manifest: dict | None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as z:
        z.writestr("adapter/adapter_model.safetensors", b"x")
        if manifest is not None:
            z.writestr(BACKUP_MANIFEST, json.dumps(manifest))
    return path


def test_find_matches_identity_not_file_name_and_ignores_historical_zips(tmp_path):
    _zip(tmp_path / "in/misleading_05pct_seed5307.zip", _manifest(prev=0.10))
    _zip(tmp_path / "in/historical_adapter_10pct.zip", None)
    _zip(tmp_path / "in/other_seed.zip", _manifest(seed=5308, digest="b" * 64))
    _zip(tmp_path / "in/smoke.zip", _manifest(mode="smoke", digest="c" * 64))
    found = find_training_backup([tmp_path / "in", tmp_path / "absent"], "ToxicChat-Hom", 0.10, 5307)
    assert found["kind"] == "zip" and found["path"].name == "misleading_05pct_seed5307.zip"
    with pytest.raises(FileNotFoundError):
        find_training_backup([tmp_path / "in"], "ToxicChat-Hom", 0.05, 5307)


def test_find_prefers_zip_over_same_extracted_folder_and_rejects_two_different_backups(tmp_path):
    _zip(tmp_path / "in/a.zip", _manifest())
    extracted = tmp_path / "in/a_extracted"
    extracted.mkdir(parents=True)
    (extracted / BACKUP_MANIFEST).write_text(json.dumps(_manifest()))
    found = find_training_backup([tmp_path / "in"], "ToxicChat-Hom", 0.10, 5307)
    assert found["kind"] == "zip" and found["alternatives"] == [str(extracted.resolve())]
    only_folder = find_training_backup([extracted], "ToxicChat-Hom", 0.10, 5307)
    assert only_folder["kind"] == "extracted_directory"
    _zip(tmp_path / "in/old_selected_lr.zip", _manifest(digest="d" * 64))
    with pytest.raises(RuntimeError, match="Multiple different"):
        find_training_backup([tmp_path / "in"], "ToxicChat-Hom", 0.10, 5307)


REAL_DIR = os.environ.get("DATE_LM_TEST_TRAINING_BACKUP_DIR")


@pytest.mark.skipif(not REAL_DIR, reason="set DATE_LM_TEST_TRAINING_BACKUP_DIR to a folder of real training backup ZIPs")
def test_real_backup_extracted_folder_is_checked_and_rebuilt_write_once(tmp_path):
    zips = sorted(Path(REAL_DIR).glob("*_10pct_seed5307_*.zip"))
    assert zips, REAL_DIR
    extracted = tmp_path / "kaggle_input/toxicchat_10"
    with ZipFile(zips[0]) as z:
        z.extractall(extracted)
    found = find_training_backup([tmp_path / "kaggle_input"], "ToxicChat-Hom", 0.10, 5307)
    assert found["kind"] == "extracted_directory"
    made = materialize_training_backup_archive(found["path"], tmp_path / "work")
    assert made["source_kind"] == "extracted_directory"
    assert made["verified"]["backup_manifest"]["adapter_identity"]["run_mode"] == "selected_lr_replacement"
    again = materialize_training_backup_archive(found["path"], tmp_path / "work")
    assert again["archive_path"] == made["archive_path"]
    assert materialize_training_backup_archive(zips[0], tmp_path / "work2")["source_kind"] == "zip"
    victim = next(p for p in extracted.rglob("*") if p.is_file() and p.name == "adapter_config.json")
    victim.write_text(victim.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        materialize_training_backup_archive(extracted, tmp_path / "work3")
    (extracted / "adapter" / "stray.txt").write_text("x")
    with pytest.raises(ValueError, match="inventory"):
        materialize_training_backup_archive(extracted, tmp_path / "work4")
