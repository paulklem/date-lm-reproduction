import zipfile
import json
from pathlib import Path

import pytest

from scripts.create_submission_zip import create_submission_zip
from date_lm_project.project_setup import (
    extract_project_zip,
    find_project_root,
    source_provenance,
)


def _make_project_zip(path: Path, unsafe_name: str | None = None) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("submission/docs/PROJECT_STATE.md", "state\n")
        archive.writestr("submission/src/date_lm_project/__init__.py", "\"\"\"project\"\"\"\n")
        archive.writestr("submission/README.md", "instructions\n")
        if unsafe_name:
            archive.writestr(unsafe_name, "should not escape\n")


def test_zip_setup_extracts_single_root_and_records_content_digest(tmp_path):
    archive = tmp_path / "submission.zip"
    destination = tmp_path / "runtime" / "project"
    _make_project_zip(archive)

    extracted = extract_project_zip(archive, destination)
    assert find_project_root(extracted) == destination.resolve()
    assert (destination / "README.md").read_text(encoding="utf-8") == "instructions\n"
    record = source_provenance(destination, archive)
    assert record["project_git_commit"] is None
    assert len(record["project_tree_sha256"]) == 64
    assert len(record["project_zip_sha256"]) == 64


def test_zip_setup_rejects_path_traversal_and_preserves_existing_files(tmp_path):
    archive = tmp_path / "unsafe.zip"
    destination = tmp_path / "runtime" / "project"
    escaped = tmp_path / "runtime" / "escape.txt"
    _make_project_zip(archive, "submission/../../escape.txt")

    with pytest.raises(ValueError, match="Unsafe path"):
        extract_project_zip(archive, destination)
    assert not escaped.exists()
    assert not destination.exists()


def test_zip_setup_never_overwrites_a_project_directory(tmp_path):
    archive = tmp_path / "submission.zip"
    destination = tmp_path / "project"
    _make_project_zip(archive)
    destination.mkdir()
    (destination / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        extract_project_zip(archive, destination)
    assert (destination / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_submission_zip_contains_project_and_omits_git_and_runtime_data(tmp_path):
    project = tmp_path / "demo_project"
    (project / "docs").mkdir(parents=True)
    (project / "inputs").mkdir()
    (project / "results").mkdir()
    (project / ".git").mkdir()
    (project / "docs" / "PROJECT_STATE.md").write_text("state", encoding="utf-8")
    (project / "src" / "date_lm_project").mkdir(parents=True)
    (project / "src" / "source.py").write_text("answer = 42", encoding="utf-8")
    (project / "src" / "date_lm_project" / "__init__.py").write_text("", encoding="utf-8")
    helper_source = Path(__file__).resolve().parents[1] / "src" / "date_lm_project" / "project_setup.py"
    (project / "src" / "date_lm_project" / "project_setup.py").write_bytes(helper_source.read_bytes())
    (project / "inputs" / ".gitkeep").write_text("", encoding="utf-8")
    (project / "inputs" / "private_data.jsonl").write_text("data", encoding="utf-8")
    (project / "results" / "scores.json").write_text("[1]", encoding="utf-8")
    (project / ".git" / "config").write_text("git metadata", encoding="utf-8")
    archive_path, count, digest = create_submission_zip(project, tmp_path / "submission.zip")

    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
    assert "demo_project/docs/PROJECT_STATE.md" in names
    assert "demo_project/src/source.py" in names
    assert "demo_project/inputs/.gitkeep" in names
    assert not any(".git/" in name for name in names)
    assert "demo_project/inputs/private_data.jsonl" not in names
    assert "demo_project/results/scores.json" not in names
    assert count == len(names)
    assert len(digest) == 64
    assert "demo_project/project_source_manifest.json" in names
    packed_manifest = json.loads(zipfile.ZipFile(archive_path).read("demo_project/project_source_manifest.json"))
    assert packed_manifest["project_git_commit"] is None

    extracted = extract_project_zip(archive_path, tmp_path / "unzipped")
    provenance = source_provenance(extracted, archive_path)
    assert provenance["project_git_commit"] is None
    manifest = json.loads((extracted / "project_source_manifest.json").read_text(encoding="utf-8"))
    assert provenance["project_tree_sha256"] == manifest["project_tree_sha256"]
    assert provenance["project_zip_sha256"] == digest
