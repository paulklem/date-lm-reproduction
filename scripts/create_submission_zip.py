from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".huggingface", "upstream", "logs", "outputs", "artifacts", "checkpoints", "models", "wandb", "tensorboard", "dist"}
DATA_DIRS = {"inputs", "results", "datasets"}


def create_submission_zip(project_root: Path = ROOT, output_path: Path | None = None) -> tuple[Path, int, str]:
    project_root = project_root.resolve()
    output_path = (output_path or (project_root / "dist" / f"{project_root.name}_current.zip")).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {output_path}")
    git_commit = None
    git_dirty = None
    if (project_root / ".git").exists():
        # Scope Git's safe.directory exception to this project for environments
        # where an enclosing school/workspace directory has different ownership.
        git_command = ["git", "-c", f"safe.directory={project_root.as_posix()}", "-C", str(project_root)]
        git_head = subprocess.run(git_command + ["rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=False)
        if git_head.returncode == 0:
            git_commit = git_head.stdout.strip()
            git_dirty = subprocess.run(git_command + ["status", "--porcelain"],
                                       capture_output=True, text=True, check=True).stdout.strip()
            if git_dirty:
                raise RuntimeError("Commit or stash project changes before creating the reproducible ZIP.")
    sys.path.insert(0, str(project_root / "src"))
    from date_lm_project.project_setup import source_provenance
    tree_sha = source_provenance(project_root)["project_tree_sha256"]
    source_manifest = {"project_git_commit": git_commit, "project_git_dirty": git_dirty,
                       "project_tree_sha256": tree_sha, "manifest_scope": "source files excluding runtime data and this manifest"}
    files = []
    for path in sorted(project_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(project_root)
        if relative.as_posix() == "project_source_manifest.json":
            continue
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if relative.parts and relative.parts[0] in DATA_DIRS and path.name != ".gitkeep":
            continue
        if path.name in {".DS_Store", "Thumbs.db"} or path.suffix.lower() in {".pyc", ".log", ".tmp", ".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".zip"}:
            continue
        files.append(path)
    with zipfile.ZipFile(output_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, (Path(project_root.name) / path.relative_to(project_root)).as_posix())
        archive.writestr((Path(project_root.name) / "project_source_manifest.json").as_posix(),
                         json.dumps(source_manifest, indent=2, sort_keys=True))
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return output_path, len(files) + 1, digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a clean, portable DATE-LM project ZIP for a Colab runtime.")
    parser.add_argument("--output", type=Path, help="ZIP output path (default: dist/<project-folder>_current.zip)")
    args = parser.parse_args()
    path, file_count, digest = create_submission_zip(ROOT, args.output)
    print(f"Created {path} with {file_count} files; SHA-256 {digest}")
    print("The ZIP omits Git metadata, downloaded data, model caches, scores, logs, and local environments.")


if __name__ == "__main__":
    main()
