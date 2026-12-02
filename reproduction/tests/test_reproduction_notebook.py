import ast
import hashlib
import json
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _notebook_sources(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


        # Keep existing Colab execution evidence; validate the code independently of outputs.


def test_notebook_bootstrap_tree_hash_matches_project_manifest_algorithm():
    """The Kaggle notebook re-implements the source-tree hash inline; it must equal project_setup's."""
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    startup = "".join(notebook["cells"][1]["source"])
    body = ast.parse(startup).body
    wanted = [node for node in body
              if (isinstance(node, ast.FunctionDef) and node.name == "canonical_tree_sha256")
              or (isinstance(node, ast.Assign) and any(getattr(t, "id", "") in {"SKIP_DIRS", "SKIP_NAMES", "SKIP_SUFFIXES", "DATA_DIRS", "DATA_KEEP"} for t in node.targets))]
    import os
    namespace = {"Path": Path, "hashlib": hashlib, "os": os}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), namespace)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "reproduction/src/date_lm_project").mkdir(parents=True)
        (root / "reproduction/src/date_lm_project/project_setup.py").write_text("x = 1\n", encoding="utf-8")
        for data_dir in ("extension/data", "extension/results/training", "reproduction/results"):
            (root / data_dir).mkdir(parents=True, exist_ok=True)
            (root / data_dir / "scores.json").write_text("[]", encoding="utf-8")
        (root / "extension/data/README.md").write_text("data", encoding="utf-8")
        (root / "demo.egg-info").mkdir()
        (root / "demo.egg-info/PKG-INFO").write_text("metadata", encoding="utf-8")
        (root / "DATE-LM").mkdir()
        (root / "DATE-LM/upstream.py").write_text("y = 2\n", encoding="utf-8")
        from date_lm_project.project_setup import _tree_sha256, canonical_project_files

        assert namespace["canonical_tree_sha256"](root) == _tree_sha256(root)
        names = [name for name, _ in canonical_project_files(root)]
        assert names == ["extension/data/README.md", "reproduction/src/date_lm_project/project_setup.py"]


def test_reproduction_report_paths_are_separate_and_create_missing_directories():
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "def equivalence_report_path(" in "".join(cell["source"])
    )
    tree = ast.parse(source)
    wanted = {"equivalence_report_path", "resource_pilot_report_path", "write_json_report"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    namespace = {"EQUIVALENCE_ROOT": Path("validation/chunk_equivalence"),
                 "RESOURCE_ROOT": Path("validation/chunk_resource"), "Path": Path,
                 "json": json}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        namespace["EQUIVALENCE_ROOT"] = root / "validation/chunk_equivalence"
        namespace["RESOURCE_ROOT"] = root / "validation/chunk_resource"
        eq_path = namespace["equivalence_report_path"]("ToxicChat-Hom", "Grad_Sim")
        pilot_path = namespace["resource_pilot_report_path"]("ToxicChat-Hom", "Grad_Sim", 3)
        assert eq_path == root / "validation/chunk_equivalence/ToxicChat-Hom/Grad_Sim/equivalence.json"
        assert pilot_path == root / "validation/chunk_resource/ToxicChat-Hom/Grad_Sim/chunk_size_3/resource_pilot.json"
        assert not eq_path.parent.exists() and not pilot_path.parent.exists()
        namespace["write_json_report"](eq_path, {"status": "passed"})
        namespace["write_json_report"](pilot_path, {"status": "passed"})
        assert json.loads(eq_path.read_text(encoding="utf-8"))["status"] == "passed"
        assert json.loads(pilot_path.read_text(encoding="utf-8"))["status"] == "passed"


def test_kaggle_notebook_is_standalone_and_keeps_gpu_runs_disabled():
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    sources = _notebook_sources(path)
    for index, source in enumerate(sources):
        ast.parse(source, filename=f"{path.name}:cell-{index}")
    code = "\n".join(sources)
    assert "/kaggle/input" in code and "/kaggle/working" in code
    assert "google.colab" not in code and "GITHUB_TOKEN" not in code
    assert "95c9a6db8edd4e450b3e9fe018413bbc4f50bb45" in code
    assert 'RUN_CHUNK_EQUIVALENCE = False' in code
    assert 'RUN_RESOURCE_PILOT = False' in code
    assert 'RUN_FULL_CHUNKED = False' in code
    assert "export_checkpoint" in code and "restore_checkpoint" in code
    assert "equivalence_report_path" in code and "resource_pilot_report_path" in code
    assert all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")


def test_all_runtime_notebooks_preflight_torchao_before_attribution_imports():
    paths = [
        REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb",
    ]
    for path in paths:
        code = "\n".join(_notebook_sources(path))
        preflight = code.index("prepare_optional_torchao(")
        pip_install = code.index("pip\", \"install\"") if '"pip", "install"' in code else code.index('"-m", "pip", "install"')
        peft_import = code.index("import transformers, peft, accelerate")
        assert preflight < pip_install < peft_import
        assert "torchao_module_loaded=torchao_loaded" in code
        assert "removed_incompatible_torchao_in_current_process" in code
        assert "Version(post_torchao) >= Version(\"0.4.0\")" in code
        assert "torchao must remain absent" not in code
        assert "restart the Colab Python kernel" not in code


def test_kaggle_checkpoint_export_restore_and_cpu_analysis_are_self_contained(tmp_path, capsys):
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code" and "def export_checkpoint(" in "".join(cell["source"]))
    tree = ast.parse(source)
    names = {"_checkpoint_file_list", "_artifact_record", "_require_successful_stage",
             "_verify_checkpoint_archive", "export_checkpoint", "restore_checkpoint"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    output = tmp_path / "outputs"
    result_dir = output / "results/reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_2"
    result_dir.mkdir(parents=True)

    import numpy as np
    from date_lm_project.chunking import run_candidate_chunks
    rows = [{"data_id": f"candidate-{i}", "type": "Unsafe" if i in {0, 3, 5} else "Benign"} for i in range(6)]
    references = [{"data_id": "reference-0"}, {"data_id": "reference-1"}]
    hashes = [f"candidate-hash-{i}" for i in range(6)]
    run_candidate_chunks(candidates=rows, references=references, candidate_hashes=hashes,
        reference_hashes=["ref-hash-0", "ref-hash-1"],
        score_chunk=lambda candidates, refs: np.asarray([[i + 1., 7. - i] for i, _ in enumerate(candidates)]),
        output_dir=result_dir, provenance={"method": "Grad_Sim", "subset": "ToxicChat-Hom", "reference_aggregation": "torch.mean(raw_scores, dim=1)"}, chunk_size=2)
    eval_rows = [{"candidate_index": i, "data_id": row["data_id"], "candidate_hash": hashes[i],
                  "ground_truth_label": int(row["type"] == "Unsafe"), "ground_truth_type": row["type"]}
                 for i, row in enumerate(rows)]
    (result_dir / "evaluation_inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in eval_rows), encoding="utf-8")
    (output / "provenance").mkdir()
    (output / "provenance/project_source.json").write_text('{"tree":"tree"}', encoding="utf-8")
    # Prior ZIPs can sit within OUTPUT_DIR on older workflows; they must not
    # be recursively embedded in any subsequent archive.
    previous_zip = result_dir / "previous_checkpoint.zip"
    previous_zip.write_bytes(b"previous archive payload")

    project_dir = REPO_ROOT
    bundle = {
        "scripts/analyze_saved_run.py": project_dir / "reproduction/scripts/analyze_saved_run.py",
        "analysis-requirements.txt": project_dir / "reproduction/analysis-requirements.txt",
        "src/date_lm_project/__init__.py": project_dir / "reproduction/src/date_lm_project/__init__.py",
        "src/date_lm_project/metrics.py": project_dir / "reproduction/src/date_lm_project/metrics.py",
        "src/date_lm_project/extension.py": project_dir / "reproduction/src/date_lm_project/extension.py",
        "src/date_lm_project/postprocess.py": project_dir / "reproduction/src/date_lm_project/postprocess.py",
    }
    namespace = {"Path": Path, "PurePosixPath": __import__("pathlib").PurePosixPath,
        "hashlib": hashlib, "json": json, "os": __import__("os"), "re": __import__("re"), "zipfile": __import__("zipfile"),
        "tempfile": __import__("tempfile"), "datetime": __import__("datetime"),
        "OUTPUT_DIR": output, "PROJECT_DIR": project_dir,
        "KAGGLE_WORKING": tmp_path, "CHECKPOINT_EXPORT_DIR": tmp_path,
        "SELECTED_SUBSET": "ToxicChat-Hom", "SELECTED_METHOD": "Grad_Sim", "CHUNK_SIZE": 2,
        "PROJECT_TREE_SHA256": "tree", "PROJECT_ZIP_SHA256": "zip",
        "CHECKPOINT_TARGETS": [output / name for name in ("inputs", "logs", "results", "validation", "provenance")],
        "ANALYSIS_BUNDLE": bundle, "CHECKPOINT_INPUT": None,
        "CHECKPOINT_EXPORT": tmp_path / "checkpoint.zip"}
    displayed_links = []
    namespace["_display_checkpoint_download"] = lambda destination: displayed_links.append(Path(destination))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    checkpoint = namespace["export_checkpoint"](dataset="ToxicChat-Hom", method="Grad_Sim", stage="manual_snapshot")
    assert checkpoint.parent == tmp_path
    assert __import__("re").fullmatch(r"date_lm_ToxicChat-Hom_Grad_Sim_manual_snapshot_\d{8}T\d{12}Z\.zip", checkpoint.name)
    assert len(displayed_links) == 1 and displayed_links[0] == checkpoint
    assert not previous_zip.name in str(checkpoint)
    first_output = capsys.readouterr().out
    assert str(checkpoint) in first_output and "Size:" in first_output and "SHA-256:" in first_output and "payload files:" in first_output
    second_checkpoint = namespace["export_checkpoint"](dataset="ToxicChat-Hom", method="Grad_Sim", stage="manual_snapshot")
    assert second_checkpoint != checkpoint and second_checkpoint.parent == tmp_path
    assert second_checkpoint.is_file()
    assert len(displayed_links) == 2 and displayed_links[-1] == second_checkpoint
    archive_module = __import__("zipfile")
    with archive_module.ZipFile(checkpoint) as archive:
        manifest = json.loads(archive.read("checkpoint_manifest.json"))
        assert manifest["schema_version"] == 3
        records = manifest["files"]
        assert manifest["export_context"]["stage"] == "manual_snapshot"
        assert manifest["export_context"]["experiment_complete"] is None
        assert not any("previous_checkpoint.zip" in rel for rel in records)
        verified_hash, verified_count = namespace["_verify_checkpoint_archive"](checkpoint, manifest)
        assert verified_hash == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert verified_count == len(records)
        raw_rel = "results/reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_2/raw_candidate_reference_scores.npz"
        assert records[raw_rel]["required_for_analysis"] is True
        assert records[raw_rel]["experiment_id"] == "reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_2"
        assert records["analysis_code/scripts/analyze_saved_run.py"]["role"] == "cpu_analysis_source"
        assert records["results/reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_2/evaluation_inputs.jsonl"]["required_for_analysis"] is True

    corrupted = tmp_path / "corrupted_checkpoint.zip"
    with archive_module.ZipFile(checkpoint) as source_zip, archive_module.ZipFile(corrupted, "w") as target_zip:
        for name in source_zip.namelist():
            payload = source_zip.read(name)
            if name.endswith("chunk_00000.json"):
                payload += b"tampered"
            target_zip.writestr(name, payload)
    with pytest.raises(ValueError, match="contents do not match|hash/size mismatch"):
        namespace["restore_checkpoint"](corrupted)

    original = (result_dir / "chunk_00000.json").read_bytes()
    (result_dir / "chunk_00000.json").unlink()
    assert namespace["restore_checkpoint"](checkpoint) > 0
    assert (result_dir / "chunk_00000.json").read_bytes() == original
    (result_dir / "chunk_00000.json").write_text("different", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        namespace["restore_checkpoint"](checkpoint)
    (result_dir / "chunk_00000.json").unlink()
    extracted = tmp_path / "checkpoint_dataset"
    extracted.mkdir()
    with archive_module.ZipFile(checkpoint) as archive:
        archive.extractall(extracted)
    restored_root = tmp_path / "restored_outputs"
    namespace["OUTPUT_DIR"] = restored_root
    namespace["restore_checkpoint"](extracted)
    restored_run = restored_root / "results/reproduction_chunked/ToxicChat-Hom/Grad_Sim/chunk_size_2"
    scoring_calls = []
    run_candidate_chunks(candidates=rows, references=references, candidate_hashes=hashes,
        reference_hashes=["ref-hash-0", "ref-hash-1"],
        score_chunk=lambda candidates, refs: scoring_calls.append(1) or np.ones((len(candidates), len(refs))),
        output_dir=restored_run, provenance={"method": "Grad_Sim", "subset": "ToxicChat-Hom", "reference_aggregation": "torch.mean(raw_scores, dim=1)"}, chunk_size=2)
    assert not scoring_calls

    import subprocess, sys
    analysis_output = tmp_path / "cpu_analysis"
    script = restored_root / "analysis_code/scripts/analyze_saved_run.py"
    clean_env = __import__("os").environ.copy()
    clean_env.pop("PYTHONPATH", None)
    completed = subprocess.run([sys.executable, str(script), "--run-dir", str(restored_run),
        "--output-dir", str(analysis_output), "--extension-size", "4", "--extension-fractions", "0.5",
        "--extension-seeds", "2", "4", "--random-trials", "2"], check=True, capture_output=True, text=True,
        cwd=tmp_path, env=clean_env)
    assert "Saved CPU analysis outputs" in completed.stdout
    assert json.loads((analysis_output / "analysis_results.json").read_text())["original_protocol_metrics"]["n"] == 6
    assert (analysis_output / "precision_recall.png").is_file()
    assert (analysis_output / "analysis_manifest.json").is_file()

def test_kaggle_checkpoint_export_includes_inputs_and_run_logs_and_restores_before_scoring():
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    code_cells = _notebook_sources(path)
    code = "\n".join(code_cells)
    checkpoint_cell = next(i for i, source in enumerate(code_cells) if "def restore_checkpoint(" in source)
    data_cell = next(i for i, source in enumerate(code_cells) if "DATASET_ID =" in source)
    scoring_cell = next(i for i, source in enumerate(code_cells) if "def run_full_chunked(" in source)
    assert checkpoint_cell < data_cell < scoring_cell
    assert '("inputs", "logs", "results", "validation", "provenance")' in code
    assert '"evaluation_inputs.jsonl"' in code
    assert '"original_protocol_metrics"' in code
    assert '"extension_comparison_metrics"' in code
    assert '"candidate_index": i' in code
    assert '"ground_truth_label": int(labels[i])' in code
    assert '"candidate_hash": hashes[i]' in code
    assert "run_status.json" in code and "run_summary.json" in code


def test_kaggle_source_bootstrap_accepts_zip_or_extracted_folder_and_rejects_ambiguity(tmp_path):
    from date_lm_project.source_zip import create_submission_zip
    from date_lm_project.project_setup import canonical_project_files, extract_project_zip

    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][1]["source"])
    tree = ast.parse(source)
    names = {"canonical_tree_sha256", "is_project_dir", "discover_project_dirs",
             "verify_project_dir", "choose_project_source", "zip_looks_like_project"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"Path": Path, "PurePosixPath": __import__("pathlib").PurePosixPath,
                 "hashlib": hashlib, "json": json, "os": __import__("os"),
                 "zipfile": __import__("zipfile"), "SKIP_DIRS": {".git", "__pycache__"},
                 "SKIP_NAMES": {"project_source_manifest.json", ".DS_Store", "Thumbs.db"},
                 "SKIP_SUFFIXES": {".zip", ".pyc"}, "DATA_DIRS": {"inputs", "results", "datasets"}}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)

    source_copy = tmp_path / "source"
    source_copy.mkdir()
    for relative, original in canonical_project_files(REPO_ROOT):
        target = source_copy / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original.read_bytes())
    zip_path, _, _ = create_submission_zip(source_copy, tmp_path / "source.zip")
    extracted = extract_project_zip(zip_path, tmp_path / "mounted" / "project")
    manifest, tree_hash = namespace["verify_project_dir"](extracted)
    assert tree_hash == manifest["project_tree_sha256"]
    assert namespace["zip_looks_like_project"](zip_path)
    assert namespace["choose_project_source"]([], [extracted]) == ("directory", extracted.resolve())
    assert namespace["choose_project_source"]([zip_path], []) == ("zip", zip_path.resolve())
    with pytest.raises(RuntimeError, match="unambiguous"):
        namespace["choose_project_source"]([zip_path], [extracted])

    second = tmp_path / "mounted" / "second"
    import shutil
    shutil.copytree(extracted, second)
    assert len(namespace["discover_project_dirs"](tmp_path / "mounted")) == 2
    (extracted / "README.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        namespace["verify_project_dir"](extracted)


def test_kaggle_auto_exports_only_completed_stages_and_gates_incomplete_full_runs(tmp_path):
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(_notebook_sources(path))
    tree = ast.parse(code)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    expected_stages = {
        "run_chunk_equivalence": "chunk_equivalence",
        "run_chunk_resource_pilot": "resource_pilot",
        "run_full_chunked": "full_attribution",
    }
    for name, stage in expected_stages.items():
        node = functions[name]
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "export_checkpoint"]
        assert calls, f"{name} must create a checkpoint after success"
        assert any(any(k.arg == "stage" and isinstance(k.value, ast.Constant) and k.value.value == stage
                       for k in call.keywords) for call in calls)
    assert "RUN_FULL_CHUNKED = False" in code
    assert "FileLink(str(path))" in code and "_verify_checkpoint_archive(destination, manifest)" in code
    assert 'p.suffix.lower() != ".zip"' in code
    helper = functions["_require_successful_stage"]
    ns = {"Path": Path, "json": json, "zipfile": __import__("zipfile"),
          "OUTPUT_DIR": tmp_path, "CHUNK_SIZE": 2}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), ns)
    with pytest.raises(RuntimeError, match="incomplete"):
        ns["_require_successful_stage"]("ToxicChat-Hom", "Grad_Sim", "full_attribution")
    with pytest.raises(RuntimeError, match="missing"):
        ns["_require_successful_stage"]("ToxicChat-Hom", "Grad_Sim", "chunk_equivalence")
    with pytest.raises(RuntimeError, match="missing"):
        ns["_require_successful_stage"]("ToxicChat-Hom", "Grad_Sim", "resource_pilot")


def test_kaggle_notebook_two_gpu_less_path_is_opt_in_and_keeps_full_references():
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(_notebook_sources(path))
    controls = "".join(notebook["cells"][3]["source"])
    assert "RUN_TWO_GPU_LESS_EQUIVALENCE = False" in controls
    assert "RUN_TWO_GPU_LESS_RESOURCE_PILOT = False" in controls
    assert "USE_TWO_GPU_LESS = False" in controls
    assert "references=refs, reference_hashes=ref_hashes" in code
    assert "Two-GPU LESS was requested but Kaggle exposes fewer than two CUDA devices" in code
    assert "Pass two-GPU LESS equivalence before enabling the full two-GPU run" in code
    assert "Pass the matching two-GPU LESS resource pilot" in code
    assert "chunk_size_{chunk_size}_two_gpu" in code


def test_kaggle_dependency_preflight_precedes_torch_and_protected_imports():
    path = REPO_ROOT / "reproduction" / "notebooks" / "reproduction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    preflight_indexes = [i for i, source in enumerate(code_cells) if "prepare_optional_torchao(" in source]
    assert len(preflight_indexes) == 1
    preflight_index = preflight_indexes[0]
    protected_roots = {"transformers", "peft", "accelerate", "dattri", "litgpt"}

    def imported_roots(source):
        tree = ast.parse(source)
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".", 1)[0])
        return found

    for index, source in enumerate(code_cells):
        roots = imported_roots(source)
        if index < preflight_index:
            assert not roots.intersection(protected_roots), (index, roots)
        if roots.intersection(protected_roots):
            assert index > preflight_index, (index, roots)
    assert preflight_index < next(i for i, source in enumerate(code_cells) if "import torch" in source)
    assert "dependent_modules_preloaded=bool(preloaded_modules)" in code_cells[preflight_index]
    assert '"methods.dattri"' in code_cells[preflight_index]
