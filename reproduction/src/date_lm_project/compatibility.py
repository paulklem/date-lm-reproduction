"""Exact, fail-closed DATE-LM CLI compatibility replacements."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

PINNED_DATE_LM_COMMIT = "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45"
EXPECTED_COMPATIBILITY_PATHS = {
    "methods/dattri.py",
    "evaluation/evaluate_application.py",
}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _git_source(root: Path, revision: str, relative_path: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{revision}:{relative_path}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _replace_exact_context(
    source: str, expected_block: str, replacement_block: str, label: str
) -> str:
    count = source.count(expected_block)
    if count != 1:
        raise RuntimeError(
            f"DATE-LM compatibility replacement '{label}' expected its exact original context once, found {count}. "
            "The pinned source does not match the audited version; no replacement was made."
        )
    return source.replace(expected_block, replacement_block, 1)


def _replace_dattri(source: str) -> str:
    wrong_config = "OmegaConf.load(args.config_path)"
    wrong_config_count = source.count(wrong_config)
    if wrong_config_count != 1:
        raise RuntimeError(
            "DATE-LM compatibility replacement 'dattri CLI config argument' expected "
            f"OmegaConf.load(args.config_path) exactly once, found {wrong_config_count}."
        )
    config_before = (
        '    parser.add_argument("--config", type=str, help="Path to the configuration file")\n'
        "    args = parser.parse_args()\n"
    )
    config_old = (
        config_before + "    config = OmegaConf.load(args.config_path)\n"
        "    attribute(config)"
    )
    config_new = (
        config_before + "    config = OmegaConf.load(args.config)\n"
        "    attribute(config)"
    )
    source = _replace_exact_context(
        source, config_old, config_new, "dattri CLI config argument"
    )

    path_before = "    scores = attributor.attribute(train_loader, ref_loader)\n\n"
    path_old = path_before + (
        '    save_path = Path(args.save_path) / f"{args.method}.pt"\n'
        "    save_path.parent.mkdir(parents=True, exist_ok=True)"
    )
    path_new = path_before + (
        '    save_path = Path(args.save_path) / f"{args.method}.json"\n'
        "    save_path.parent.mkdir(parents=True, exist_ok=True)"
    )
    old_path_line = '    save_path = Path(args.save_path) / f"{args.method}.pt"\n'
    old_path_count = source.count(old_path_line)
    if old_path_count != 1:
        raise RuntimeError(
            "DATE-LM compatibility replacement 'dattri JSON score filename' expected "
            f"the original .pt save path exactly once, found {old_path_count}."
        )
    source = _replace_exact_context(
        source, path_old, path_new, "dattri JSON score filename"
    )

    save_at = source.index(path_new)
    score_writer = '    with open(save_path,"w") as f:\n        json.dump(scores,f)'
    if source.count(score_writer) != 1 or source.index(score_writer) <= save_at:
        raise RuntimeError(
            "DATE-LM compatibility replacement 'dattri JSON score filename' expected exactly one later "
            "save_path/json.dump(scores,f) writer block; no replacement was made."
        )
    return source


def _replace_evaluator(source: str) -> str:
    expected = (
        '    parser.add_argument("--score_path", type=str, help="Path to the score")\n'
        "    args = parser.parse_args()\n"
        "    config = OmegaConf.load(args.config)\n"
        "    evaluate_application(config)"
    )
    replacement = (
        '    parser.add_argument("--score_path", type=str, help="Path to the score")\n'
        "    args = parser.parse_args()\n"
        "    config = OmegaConf.load(args.config)\n"
        "    config.score_path = args.score_path\n"
        "    evaluate_application(config)"
    )
    return _replace_exact_context(
        source, expected, replacement, "evaluation score_path forwarding"
    )


def apply_compatibility_replacements(
    dattri_source: str, evaluation_source: str
) -> dict[str, str]:
    """Transform exact audited upstream source text, rejecting all context drift."""
    return {
        "methods/dattri.py": _replace_dattri(dattri_source),
        "evaluation/evaluate_application.py": _replace_evaluator(evaluation_source),
    }


def _read_normalized(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _write_preserving_newlines(path: Path, source: str) -> None:
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    path.write_bytes(source.replace("\n", newline).encode("utf-8"))


def _is_generated_python_cache(path: str) -> bool:
    """Return true only for interpreter-generated Python bytecode paths."""
    normalized = path.replace("\\", "/")
    parts = normalized.split("/")
    return "__pycache__" in parts or normalized.endswith((".pyc", ".pyo"))


def meaningful_porcelain_lines(status: str) -> list[str]:
    """Drop only untracked Python caches from Git porcelain output.

    Porcelain's first two columns are significant and are intentionally kept
    byte-for-byte. Tracked cache changes and all non-cache untracked files
    remain visible to the caller and therefore fail strict identity checks.
    """
    meaningful = []
    for line in status.splitlines():
        if line.startswith("?? ") and _is_generated_python_cache(line[3:]):
            continue
        meaningful.append(line)
    return meaningful


def _changed_paths(root: Path) -> set[str]:
    changed = set(_git(root, "diff", "HEAD", "--name-only").splitlines())
    untracked = _git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    changed.update(path for path in untracked if not _is_generated_python_cache(path))
    return changed


def _expected_diff(
    repository: Path, pinned_commit: str, expected_sources: dict[str, str]
) -> str:
    """Generate reference Git diff by applying the replacements to a clean temporary worktree."""
    with tempfile.TemporaryDirectory(prefix="datelm_compat_expected_") as temporary:
        expected_root = Path(temporary) / "expected"
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "worktree",
                "add",
                "--detach",
                str(expected_root),
                pinned_commit,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        try:
            for relative_path, source in expected_sources.items():
                _write_preserving_newlines(expected_root / relative_path, source)
            result = subprocess.run(
                ["git", "-C", str(expected_root), "diff", "HEAD", "--binary"],
                check=True,
                capture_output=True,
                text=True,
            )
            # _git() strips command output. Normalize this reference diff the
            # same way so equality compares Git content, not one terminal LF.
            return result.stdout.strip()
        finally:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "worktree",
                    "remove",
                    "--force",
                    str(expected_root),
                ],
                check=False,
                capture_output=True,
                text=True,
            )


def prepare_compatibility_worktree(
    repository: str | Path,
    destination: str | Path,
    pinned_commit: str = PINNED_DATE_LM_COMMIT,
) -> dict[str, str]:
    """Create/verify an isolated worktree with exactly three source-string edits.

    Source is read from Git's pinned commit, every replacement includes its
    surrounding CLI/serialization context, and pre-existing unknown edits are
    rejected. The official checkout is never modified.
    """
    repo = Path(repository).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    if target == repo or target.is_relative_to(repo):
        raise ValueError(
            "Compatibility worktree must be outside the official DATE-LM checkout"
        )
    actual_commit = _git(repo, "rev-parse", "HEAD")
    if actual_commit != pinned_commit or pinned_commit != PINNED_DATE_LM_COMMIT:
        raise RuntimeError(
            f"Official DATE-LM checkout must be exactly at pinned commit {PINNED_DATE_LM_COMMIT}; got {actual_commit}"
        )
    if _git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError(
            "Refusing to prepare compatibility worktree from a dirty pinned DATE-LM checkout"
        )

    if not target.exists():
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "worktree",
                "add",
                "--detach",
                str(target),
                pinned_commit,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    try:
        target_commit = _git(target, "rev-parse", "HEAD")
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Destination exists but is not a valid DATE-LM Git worktree: {target}"
        ) from error
    if target_commit != pinned_commit:
        raise RuntimeError(
            "Existing compatibility worktree has the wrong HEAD; preserve it and choose another path"
        )

    base_sources = {
        path: _git_source(repo, pinned_commit, path)
        for path in sorted(EXPECTED_COMPATIBILITY_PATHS)
    }
    expected_sources = apply_compatibility_replacements(
        base_sources["methods/dattri.py"],
        base_sources["evaluation/evaluate_application.py"],
    )
    changed = _changed_paths(target)
    if not changed:
        for relative_path, base in base_sources.items():
            actual = _read_normalized(target / relative_path)
            if actual != base.replace("\r\n", "\n"):
                raise RuntimeError(
                    f"Unexpected source drift in clean compatibility worktree: {relative_path}"
                )
        for relative_path, source in expected_sources.items():
            _write_preserving_newlines(target / relative_path, source)
    else:
        if changed != EXPECTED_COMPATIBILITY_PATHS:
            raise RuntimeError(
                f"Unexpected compatibility worktree changes: {sorted(changed)}"
            )
        for relative_path, source in expected_sources.items():
            if _read_normalized(target / relative_path) != source.replace("\r\n", "\n"):
                raise RuntimeError(
                    f"Unexpected modification in {relative_path}; refusing to overwrite it"
                )

    for relative_path in sorted(EXPECTED_COMPATIBILITY_PATHS):
        source_path = target / relative_path
        compile(_read_normalized(source_path), str(source_path), "exec")
    whitespace = subprocess.run(
        ["git", "-C", str(target), "diff", "HEAD", "--check"],
        capture_output=True,
        text=True,
    )
    if whitespace.returncode:
        raise RuntimeError(
            "Compatibility worktree failed git diff --check: "
            + whitespace.stderr.strip()
        )
    if _changed_paths(target) != EXPECTED_COMPATIBILITY_PATHS:
        raise RuntimeError(
            "Compatibility worktree contains changes outside the three intended replacements"
        )

    actual_diff = _git(target, "diff", "HEAD", "--binary")
    expected_diff = _expected_diff(repo, pinned_commit, expected_sources)
    if actual_diff != expected_diff:
        raise RuntimeError(
            "Compatibility worktree diff differs from the exact expected three replacements"
        )
    numstat = _git(target, "diff", "HEAD", "--numstat").splitlines()
    expected_numstat = {
        "2\t2\tmethods/dattri.py",
        "1\t0\tevaluation/evaluate_application.py",
    }
    if set(numstat) != expected_numstat:
        raise RuntimeError(
            f"Expected exactly three compatibility edits; got Git numstat {numstat}"
        )
    diff_sha = hashlib.sha256(actual_diff.encode("utf-8")).hexdigest()
    return {
        "upstream_commit": pinned_commit,
        "compatibility_diff_sha256": diff_sha,
        "compatibility_id": diff_sha,
        "worktree": str(target),
        "changed_paths": ";".join(sorted(EXPECTED_COMPATIBILITY_PATHS)),
        "edit_count": "3",
    }
