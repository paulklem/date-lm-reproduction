import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _notebook_sources(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_colab_notebooks_use_project_files_without_private_github_auth():
    for path in sorted((REPO_ROOT / "colab").glob("*.ipynb")):
        sources = _notebook_sources(path)
        for index, source in enumerate(sources):
            ast.parse(source, filename=f"{path.name}:cell-{index}")
        code = "\n".join(sources)
        assert "PROJECT_SOURCE_MODE = \"zip\" if IN_COLAB else \"folder\"" in code
        assert "OUTPUT_MODE = \"local\"" in code
        assert "GITHUB_TOKEN" not in code
        assert "paulklem/date-lm-reproduction" not in code
        assert "http.https://github.com/.extraheader" not in code
        assert "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45" in code
        assert "DataAttributionEval/DATE-LM" in code
        assert "source_provenance" in code
        assert "date_lm_reproduction_starter_current.zip" in code
        assert "dataset_info(repo_id=DATASET_ID)" in code
        assert all(cell.get("execution_count") is None and not cell.get("outputs")
                   for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]
                   if cell["cell_type"] == "code")


def test_reproduction_notebook_persists_source_provenance_and_leaves_full_runs_disabled():
    path = REPO_ROOT / "colab" / "DATE_LM_Reproduction.ipynb"
    code = "\n".join(_notebook_sources(path))
    assert 'RUN_ROOT = OUTPUT_DIR / "logs" / "reproduction_runs" / RUN_ID' in code
    assert 'RESULT_ROOT = OUTPUT_DIR / "results"' in code
    assert 'INPUT_ROOT = OUTPUT_DIR / "inputs"' in code
    assert '"project_source_id":PROJECT_SOURCE_ID' in code
    assert '"project_tree_sha256":SOURCE_PROVENANCE["project_tree_sha256"]' in code
    assert 'RUN_FULL_EXPERIMENTS=False' in code
    assert 'RUN_SCALING_PILOT=True' in code
    assert 'SCALE_TRAIN_N=8' in code and 'SCALE_SEED=5307' in code
    assert 'len(ref_rows)==expected[subset]["refs"]' in code
