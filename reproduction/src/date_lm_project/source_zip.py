"""Package the repository's source files into a portable ZIP (the Kaggle project dataset).

    python -m date_lm_project.source_zip --output dist/date_lm_project_<date>.zip

The ZIP contains the canonical source files (no data, results, Git metadata, DATE-LM checkout or
presentation) plus ``project_source_manifest.json`` with the Git commit and a source-tree hash that
the reproduction notebook verifies on Kaggle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[3]
)  # repository root (reproduction/src/date_lm_project/)


def create_submission_zip(
    project_root: Path = ROOT,
    output_path: Path | None = None,
    allow_dirty: bool = False,
) -> tuple[Path, int, str]:
    project_root = project_root.resolve()
    output_path = (
        output_path or (project_root / "dist" / f"{project_root.name}_current.zip")
    ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {output_path}")
    git_commit = None
    git_dirty = None
    if (project_root / ".git").exists():
        # Scope Git's safe.directory exception to this project for environments
        # where an enclosing school/workspace directory has different ownership.
        git_command = [
            "git",
            "-c",
            f"safe.directory={project_root.as_posix()}",
            "-C",
            str(project_root),
        ]
        git_head = subprocess.run(
            git_command + ["rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if git_head.returncode == 0:
            git_commit = git_head.stdout.strip()
            git_dirty = subprocess.run(
                git_command + ["status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if git_dirty and not allow_dirty:
                raise RuntimeError(
                    "Commit or stash project changes before creating the reproducible ZIP."
                )
    sys.path.insert(0, str(project_root / "reproduction" / "src"))
    from date_lm_project.project_setup import canonical_project_files, source_provenance

    source_files = canonical_project_files(project_root)
    tree_sha = source_provenance(project_root)["project_tree_sha256"]
    source_manifest = {
        "project_git_commit": git_commit,
        "project_git_dirty": git_dirty,
        "project_tree_sha256": tree_sha,
        "manifest_scope": "canonical project source files excluding runtime data and this manifest",
        "archive_created_utc": datetime.now(timezone.utc).isoformat(
            timespec="microseconds"
        ),
    }
    with zipfile.ZipFile(
        output_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for relative_name, path in source_files:
            archive.write(path, (Path(project_root.name) / relative_name).as_posix())
        archive.writestr(
            (Path(project_root.name) / "project_source_manifest.json").as_posix(),
            json.dumps(source_manifest, indent=2, sort_keys=True),
        )
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return output_path, len(source_files) + 1, digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a clean, portable project ZIP (for a Kaggle dataset)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="ZIP output path (default: dist/<project-folder>_current.zip)",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Package the current working tree; the embedded manifest records dirty Git state.",
    )
    args = parser.parse_args()
    path, file_count, digest = create_submission_zip(
        ROOT, args.output, allow_dirty=args.allow_dirty
    )
    print(f"Created {path} with {file_count} files; SHA-256 {digest}")
    manifest_name = (Path(ROOT.name) / "project_source_manifest.json").as_posix()
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read(manifest_name))
    dirty_entries = [
        line
        for line in (manifest.get("project_git_dirty") or "").splitlines()
        if line.strip()
    ]
    if dirty_entries:
        print(
            "WARNING: This archive includes uncommitted working-tree files "
            "because --allow-dirty was specified."
        )
        print(
            f"Git HEAD: {manifest.get('project_git_commit')}; dirty entries recorded: {len(dirty_entries)}"
        )
    print(
        "The ZIP omits Git metadata, downloaded data, model caches, scores, logs, and local environments."
    )


if __name__ == "__main__":
    main()
