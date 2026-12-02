from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from date_lm_extension.lr_selection import resolve_frozen_learning_rate_selection  # noqa: E402

from date_lm_extension.paths import default_extension_data_dir, learning_rate_evidence_path  # noqa: E402

DATA = default_extension_data_dir(ROOT)
EVIDENCE = learning_rate_evidence_path(DATA, ROOT)
MANIFEST = DATA / "manifests" / "training_v2" / "ToxicChat-Hom" / "seed_5307" / "unsafe_10pct.json"


@pytest.mark.skipif(not (EVIDENCE.is_file() and MANIFEST.is_file()), reason="frozen LR evidence not attached")
def test_fresh_session_reverifies_frozen_lr_without_pointer_and_writes_nothing(tmp_path):
    pointer = tmp_path / "adapters/ToxicChat-Hom/unsafe_10pct/seed_5307/lr_selection.json"
    sel = resolve_frozen_learning_rate_selection(pointer, lr_evidence_zip=EVIDENCE, lr_training_manifest_path=MANIFEST)
    assert sel["selected_learning_rate"] == 2e-4 and sel["selection_source"] == "frozen_evidence_reverified"
    assert sel["source_frozen_lr_evidence"]["status"] == "verified_frozen_selection"
    assert not pointer.exists() and not any(tmp_path.rglob("*"))


def test_session_pointer_is_used_and_must_hold_verified_2e4(tmp_path):
    pointer = tmp_path / "lr_selection.json"
    pointer.write_text(json.dumps({"status": "selected", "selected_learning_rate": 2e-4,
                                   "source_frozen_lr_evidence": {"status": "verified_frozen_selection"}}))
    assert resolve_frozen_learning_rate_selection(pointer, lr_evidence_zip=tmp_path / "absent.zip",
                                                  lr_training_manifest_path=tmp_path / "absent.json")["selection_source"] == "session_pointer"
    pointer.write_text(json.dumps({"status": "selected", "selected_learning_rate": 1e-4,
                                   "source_frozen_lr_evidence": {"status": "verified_frozen_selection"}}))
    with pytest.raises(ValueError):
        resolve_frozen_learning_rate_selection(pointer, lr_evidence_zip=tmp_path / "a.zip", lr_training_manifest_path=tmp_path / "a.json")
    with pytest.raises(FileNotFoundError):
        resolve_frozen_learning_rate_selection(tmp_path / "missing.json", lr_evidence_zip=tmp_path / "a.zip",
                                               lr_training_manifest_path=tmp_path / "a.json")


def test_training_notebook_uses_resolver_and_never_trains_seed5307_replacement_for_other_seeds():
    cells = json.loads((ROOT / "extension" / "notebooks" / "training.ipynb").read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if "its verified pointer gates other conditions" in "".join(c["source"])
               or "resolve_frozen_learning_rate_selection" in "".join(c["source"]))
    assert "resolve_frozen_learning_rate_selection(selection_path" in src
    assert 'if SELECTED_SUBSET=="ToxicChat-Hom" and SELECTED_PREVALENCE==0.10 and SELECTED_SEED==5307:' in src
    assert "Run the ToxicChat-Hom 10% selected-LR replacement first" not in src


@pytest.mark.skipif(not (EVIDENCE.is_file() and MANIFEST.is_file()), reason="frozen LR evidence not attached")
@pytest.mark.parametrize("folder_name", ["learning_rate_evidence.zip", "learning_rate_evidence"])
def test_kaggle_extracted_lr_evidence_is_verified_like_the_zip(tmp_path, folder_name):
    import hashlib
    from zipfile import ZipFile

    from date_lm_extension.lr_selection import locate_learning_rate_evidence, verify_frozen_learning_rate_evidence

    manifest_bytes = MANIFEST.read_bytes()
    kw = dict(training_manifest=json.loads(manifest_bytes), training_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    from_zip = verify_frozen_learning_rate_evidence(EVIDENCE, **kw)
    # Kaggle unpacks an attached ZIP into a folder that may keep the .zip name.
    lr_dir = tmp_path / "results" / "training" / "learning rate"
    extracted = lr_dir / folder_name
    with ZipFile(EVIDENCE) as z:
        z.extractall(extracted)
    found = locate_learning_rate_evidence(lr_dir / "learning_rate_evidence.zip")
    assert found == extracted
    from_dir = verify_frozen_learning_rate_evidence(found, **kw)
    assert from_dir["source_kind"] == "extracted_directory" and from_zip["source_kind"] == "zip"
    assert from_dir["selected_original_adapter_manifest_sha256"] == from_zip["selected_original_adapter_manifest_sha256"]
    assert [t["adapter_manifest_sha256"] for t in from_dir["trials"]] == [t["adapter_manifest_sha256"] for t in from_zip["trials"]]
    sel = resolve_frozen_learning_rate_selection(tmp_path / "no_pointer.json", lr_evidence_zip=lr_dir / "learning_rate_evidence.zip",
                                                 lr_training_manifest_path=MANIFEST)
    assert sel["selection_source"] == "frozen_evidence_reverified"
    # Any altered byte in an indexed evidence file is still caught.
    victim = next(p for p in extracted.rglob("adapter_config.json"))
    victim.write_bytes(victim.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify_frozen_learning_rate_evidence(found, **kw)


def test_missing_lr_evidence_message_names_the_file(tmp_path):
    from date_lm_extension.lr_selection import locate_learning_rate_evidence

    with pytest.raises(FileNotFoundError, match="learning_rate_evidence.zip"):
        locate_learning_rate_evidence(tmp_path / "learning_rate_evidence.zip")
