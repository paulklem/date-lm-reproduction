import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from date_lm_project import source_zip as source_zip_module
from date_lm_project.project_setup import (
    canonical_project_files,
    extract_project_zip,
    find_project_root,
    source_provenance,
)
from date_lm_project.source_zip import create_submission_zip


def _make_project_zip(path: Path, unsafe_name: str | None = None) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "submission/reproduction/src/date_lm_project/project_setup.py",
            '"""project"""\n',
        )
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
    (project / "extension" / "data").mkdir(parents=True)
    (project / "extension" / "results").mkdir(parents=True)
    (project / "docs").mkdir(parents=True)
    (project / ".git").mkdir()
    (project / "docs" / "RESULTS.md").write_text("results", encoding="utf-8")
    (project / "reproduction" / "src" / "date_lm_project").mkdir(parents=True)
    (project / "reproduction" / "src" / "source.py").write_text(
        "answer = 42", encoding="utf-8"
    )
    (project / "reproduction" / "src" / "date_lm_project" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    helper_source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "date_lm_project"
        / "project_setup.py"
    )
    (
        project / "reproduction" / "src" / "date_lm_project" / "project_setup.py"
    ).write_bytes(helper_source.read_bytes())
    (project / "extension" / "data" / "README.md").write_text(
        "where the data goes", encoding="utf-8"
    )
    (project / "extension" / "data" / "private_data.jsonl").write_text(
        "data", encoding="utf-8"
    )
    (project / "extension" / "results" / "scores.json").write_text(
        "[1]", encoding="utf-8"
    )
    (project / ".git" / "config").write_text("git metadata", encoding="utf-8")
    archive_path, count, digest = create_submission_zip(
        project, tmp_path / "submission.zip"
    )

    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
    assert "demo_project/docs/RESULTS.md" in names
    assert "demo_project/reproduction/src/source.py" in names
    assert "demo_project/extension/data/README.md" in names
    assert not any(".git/" in name for name in names)
    assert "demo_project/extension/data/private_data.jsonl" not in names
    assert "demo_project/extension/results/scores.json" not in names
    assert count == len(names)
    assert len(digest) == 64
    assert "demo_project/project_source_manifest.json" in names
    packed_manifest = json.loads(
        zipfile.ZipFile(archive_path).read("demo_project/project_source_manifest.json")
    )
    assert packed_manifest["project_git_commit"] is None
    assert packed_manifest["archive_created_utc"].endswith("+00:00")

    extracted = extract_project_zip(archive_path, tmp_path / "unzipped")
    provenance = source_provenance(extracted, archive_path)
    assert provenance["project_git_commit"] is None
    manifest = json.loads(
        (extracted / "project_source_manifest.json").read_text(encoding="utf-8")
    )
    assert provenance["project_tree_sha256"] == manifest["project_tree_sha256"]
    assert provenance["project_zip_sha256"] == digest


def test_submission_zip_dirty_override_is_opt_in_and_records_dirty_state(
    tmp_path, monkeypatch, capsys
):
    project = tmp_path / "dirty_project"
    setup_file = (
        project / "reproduction" / "src" / "date_lm_project" / "project_setup.py"
    )
    setup_file.parent.mkdir(parents=True)
    setup_file.write_bytes(
        (
            Path(__file__).resolve().parents[1]
            / "src"
            / "date_lm_project"
            / "project_setup.py"
        ).read_bytes()
    )
    (project / "README.md").write_text("committed source\n", encoding="utf-8")
    (project / "extension" / "data").mkdir(parents=True)
    (project / "extension" / "results").mkdir(parents=True)
    (project / "extension" / "data" / "dataset.jsonl").write_text(
        "large runtime input\n", encoding="utf-8"
    )
    (project / "extension" / "results" / "training.zip").write_bytes(b"training backup")
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(
        ["git", "-C", str(project), "config", "user.name", "Test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(project), "config", "user.email", "test@example.invalid"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(project), "add", "README.md", "reproduction"], check=True
    )
    subprocess.run(
        ["git", "-C", str(project), "commit", "-qm", "source snapshot"], check=True
    )
    (project / "README.md").write_text(
        "latest uncommitted notebook guidance\n", encoding="utf-8"
    )

    strict_output = tmp_path / "strict.zip"
    with pytest.raises(RuntimeError, match="Commit or stash"):
        create_submission_zip(project, strict_output)
    assert not strict_output.exists()

    dirty_output = tmp_path / "dirty.zip"
    create_submission_zip(project, dirty_output, allow_dirty=True)
    with zipfile.ZipFile(dirty_output) as archive:
        root = project.name
        names = set(archive.namelist())
        manifest = json.loads(archive.read(f"{root}/project_source_manifest.json"))
        assert archive.read(f"{root}/README.md").decode("utf-8").splitlines() == [
            "latest uncommitted notebook guidance"
        ]
    assert manifest["project_git_commit"]
    assert "README.md" in manifest["project_git_dirty"]
    assert f"{project.name}/extension/data/dataset.jsonl" not in names
    assert f"{project.name}/extension/results/training.zip" not in names
    assert not any("/.git/" in name for name in names)

    cli_output = tmp_path / "cli_dirty.zip"
    monkeypatch.setattr(source_zip_module, "ROOT", project)
    monkeypatch.setattr(
        sys,
        "argv",
        ["date_lm_project.source_zip", "--allow-dirty", "--output", str(cli_output)],
    )
    source_zip_module.main()
    output = capsys.readouterr().out
    assert cli_output.is_file()
    assert "includes uncommitted working-tree files" in output
    assert "dirty entries recorded:" in output


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _copy_actual_project_sources(destination: Path) -> Path:
    destination.mkdir(parents=True)
    for relative_name, source in canonical_project_files(PROJECT_ROOT):
        target = destination / relative_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return destination


def _build_actual_project_zip(tmp_path: Path) -> tuple[Path, Path]:
    source_snapshot = _copy_actual_project_sources(tmp_path / "DATE-LM-Final-Project")
    archive_path, _, _ = create_submission_zip(
        source_snapshot, tmp_path / "actual_project.zip"
    )
    return archive_path, source_snapshot


def test_actual_project_zip_round_trip_verifies_canonical_source_manifest(tmp_path):
    source_names = [name for name, _ in canonical_project_files(PROJECT_ROOT)]
    assert source_names == sorted(source_names, key=lambda name: name.encode("utf-8"))
    archive_path, source_snapshot = _build_actual_project_zip(tmp_path)
    destination = tmp_path / "fresh_runtime_extraction"

    extract_project_zip(archive_path, destination)
    provenance = source_provenance(destination, archive_path)
    manifest = json.loads(
        (destination / "project_source_manifest.json").read_text(encoding="utf-8")
    )
    assert provenance["project_tree_sha256"] == manifest["project_tree_sha256"]
    assert (
        provenance["project_tree_sha256"]
        == source_provenance(source_snapshot)["project_tree_sha256"]
    )
    assert provenance["project_git_commit"] is None


def test_actual_project_zip_rejects_a_modified_source_file(tmp_path):
    archive_path, _ = _build_actual_project_zip(tmp_path)
    destination = tmp_path / "tampered_runtime_extraction"
    extract_project_zip(archive_path, destination)
    with (destination / "README.md").open("a", encoding="utf-8") as stream:
        stream.write("\nsource changed after packaging\n")

    with pytest.raises(ValueError, match="manifest does not match"):
        source_provenance(destination, archive_path)


def test_canonical_source_walk_prunes_large_excluded_directories(tmp_path, monkeypatch):
    import date_lm_project.project_setup as setup

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".cache" / "nested").mkdir(parents=True)
    (tmp_path / ".cache" / "nested" / "large.bin").write_bytes(b"not source")
    (tmp_path / "extension" / "results" / "nested").mkdir(parents=True)
    (tmp_path / "extension" / "results" / "nested" / "scores.json").write_text(
        "[]", encoding="utf-8"
    )
    (tmp_path / "DATE-LM" / "methods").mkdir(parents=True)
    (tmp_path / "DATE-LM" / "methods" / "upstream.py").write_text(
        "y = 2\n", encoding="utf-8"
    )

    visited = []
    original_walk = setup.os.walk

    def track_walk(*args, **kwargs):
        for current, directories, filenames in original_walk(*args, **kwargs):
            visited.append(Path(current).relative_to(tmp_path).as_posix())
            yield current, directories, filenames

    monkeypatch.setattr(setup.os, "walk", track_walk)
    names = [name for name, _ in canonical_project_files(tmp_path)]
    assert names == ["src/keep.py"]
    assert ".cache" not in visited
    assert "extension/results/nested" not in visited
    assert "DATE-LM" not in visited
