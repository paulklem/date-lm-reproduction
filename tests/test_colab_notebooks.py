import ast
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _notebook_sources(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_colab_notebooks_have_valid_python_and_private_repo_secret_flow():
    for path in sorted((REPO_ROOT / "colab").glob("*.ipynb")):
        sources = _notebook_sources(path)
        for index, source in enumerate(sources):
            ast.parse(source, filename=f"{path.name}:cell-{index}")
        code = "\n".join(sources)
        assert "userdata.get(\"GITHUB_TOKEN\")" in code
        assert "http.https://github.com/.extraheader" in code
        assert "Path(\"/content/date-lm-reproduction\")" in code
        assert "Path(\"/content/drive/MyDrive/DATE_LM_Reproduction\")" in code
        assert "PROJECT_COMMIT" in code
        assert "print(token)" not in code and "print(env)" not in code
        assert "ghp_" not in code and "github_pat_" not in code


def test_reproduction_notebook_persists_commit_scoped_outputs_and_keeps_full_runs_disabled():
    path = REPO_ROOT / "colab" / "DATE_LM_Reproduction.ipynb"
    code = "\n".join(_notebook_sources(path))
    assert 'RESULT_ROOT = PERSIST_ROOT / "results" / PROJECT_COMMIT' in code
    assert 'RUN_ROOT = PERSIST_ROOT / "logs" / "reproduction_runs" / PROJECT_COMMIT' in code
    assert '"project_commit":PROJECT_COMMIT' in code
    assert 'RUN_FULL_EXPERIMENTS=False' in code
    assert 'RUN_SCALING_PILOT=True' in code
    assert 'dataset_info(repo_id=DATASET_ID)' in code
    assert 'input_dir = INPUT_ROOT / DATASET_REVISION' in code
