import os
import subprocess
from pathlib import Path

import pytest

from date_lm_project.compatibility import (
    PINNED_DATE_LM_COMMIT,
    _expected_diff,
    _replace_dattri,
    _replace_evaluator,
    prepare_compatibility_worktree,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures/date_lm_pinned_95c9a6d"


def _source(relative):
    return (FIXTURE / relative).read_text(encoding="utf-8")


def test_pinned_source_contexts_receive_exact_three_replacements():
    original_dattri = _source("methods/dattri.py")
    original_evaluator = _source("evaluation/evaluate_application.py")
    patched_dattri = _replace_dattri(original_dattri)
    patched_evaluator = _replace_evaluator(original_evaluator)

    assert "OmegaConf.load(args.config)" in patched_dattri
    assert "OmegaConf.load(args.config_path)" not in patched_dattri
    assert 'f"{args.method}.json"' in patched_dattri
    assert 'f"{args.method}.pt"' not in patched_dattri
    assert patched_dattri.count("json.dump(scores,f)") == 1
    assert (
        "config.score_path = args.score_path\n    evaluate_application(config)"
        in patched_evaluator
    )
    compile(patched_dattri, "methods/dattri.py", "exec")
    compile(patched_evaluator, "evaluation/evaluate_application.py", "exec")


def test_replacements_reject_missing_or_ambiguous_original_context():
    original = _source("methods/dattri.py")
    duplicate_config = (
        original
        + "\n"
        + original[original.index('    parser.add_argument("--config"') :]
    )
    with pytest.raises(RuntimeError, match="found 2"):
        _replace_dattri(duplicate_config)
    with pytest.raises(RuntimeError, match="found 0"):
        _replace_dattri(original.replace("args.config_path", "args.config_file", 1))
    with pytest.raises(RuntimeError, match="json.dump"):
        _replace_dattri(
            original.replace("json.dump(scores,f)", "torch.save(scores,f)", 1)
        )


def test_evaluator_forwarding_rejects_context_drift_and_duplicates():
    original = _source("evaluation/evaluate_application.py")
    with pytest.raises(
        RuntimeError, match="expected its exact original context once, found 0"
    ):
        _replace_evaluator(original.replace('"--score_path"', '"--scores"', 1))
    with pytest.raises(
        RuntimeError, match="expected its exact original context once, found 2"
    ):
        _replace_evaluator(
            original
            + "\n"
            + original[original.index('    parser.add_argument("--score_path"') :]
        )


def test_expected_diff_uses_same_terminal_newline_normalization_as_git_wrapper(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", str(repo)], check=True, capture_output=True, text=True
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "source.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "source.py"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "baseline"],
        check=True,
        capture_output=True,
        text=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    expected = _expected_diff(repo, revision, {"source.py": "value = 2\n"})
    (repo / "source.py").write_text("value = 2\n", encoding="utf-8")
    actual = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "HEAD", "--binary"], text=True
    ).strip()

    assert expected == actual
    assert not expected.endswith("\n")


def test_real_pinned_checkout_is_patched_once_and_unknown_edits_are_rejected(tmp_path):
    """Uses DATE_LM_PINNED_CHECKOUT, or the DATE-LM/ submodule when it is checked out."""
    submodule = Path(__file__).resolve().parents[2] / "DATE-LM"
    repo_value = os.environ.get("DATE_LM_PINNED_CHECKOUT") or (
        str(submodule) if (submodule / ".git").exists() and (submodule / "methods" / "dattri.py").is_file() else None)
    if not repo_value:
        pytest.skip("requires a clean DATE-LM checkout at the pinned commit")
    repo = Path(repo_value).resolve()
    target = tmp_path / "compatibility-worktree"
    first = prepare_compatibility_worktree(repo, target)
    second = prepare_compatibility_worktree(repo, target)
    assert first == second
    assert first["upstream_commit"] == PINNED_DATE_LM_COMMIT
    assert first["edit_count"] == "3"
    assert (
        first["changed_paths"] == "evaluation/evaluate_application.py;methods/dattri.py"
    )

    with (target / "methods/dattri.py").open("a", encoding="utf-8") as stream:
        stream.write("\n# unexpected change\n")
    with pytest.raises(RuntimeError, match="Unexpected modification"):
        prepare_compatibility_worktree(repo, target)
