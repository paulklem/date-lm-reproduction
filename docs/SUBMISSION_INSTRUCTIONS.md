# DATE-LM reproduction submission instructions

## What to submit

Send the professor `dist/date_lm_reproduction_starter_current.zip` generated from the final committed project:

```powershell
python scripts/create_submission_zip.py
```

The builder refuses to package a dirty Git checkout, embeds `project_source_manifest.json` (source commit and source-tree SHA-256), and excludes `.git`, downloaded datasets, model caches, local environments, logs and scores. Include this Markdown file or the README in the submission. Do not share private GitHub credentials or require access to the private repository.

## Run from VS Code with a Colab T4 kernel

1. Open the project in VS Code and create the ZIP with the command above.
2. Connect a notebook to the Google Colab T4 runtime: open the notebook, choose **Select Kernel ? Colab**, then select/launch the T4 server. Google sign-in here is only for the Colab runtime.
3. In VS Code Explorer, right-click `dist/date_lm_reproduction_starter_current.zip` and select **Upload to Colab**. Select the active server. The extension copies the file to `/content/date_lm_reproduction_starter_current.zip`; it does not synchronize the project automatically.
4. Open `colab/DATE_LM_Setup.ipynb`, choose the connected T4 kernel, and run from the first cell onward. That notebook extracts the project ZIP safely and prepares the pinned public DATE-LM checkout, compatibility worktree and dependencies. It verifies public datasets and the Pythia-1B ToxicChat adapter and runs only the tiny setup smoke test.
5. Open `colab/DATE_LM_Reproduction.ipynb` and select the same T4 kernel. Run cells in order. The project ZIP is revalidated/reused. The immediate pilot is configured for 8 ToxicChat-Hom candidates ? all 30 references using Grad-Sim. Full attribution stays disabled.
6. Default `OUTPUT_MODE="local"` writes to `/content/date_lm_outputs/<source-id>/`; this is temporary. To retain logs/results after the Colab runtime ends, set `OUTPUT_MODE="drive"` before the first cell. The notebook mounts Drive only in that mode. Download local outputs before the runtime ends if Drive is not used.
7. Inspect `provenance/`, `logs/`, `inputs/<dataset-revision>/`, and `results/`. Preserve the dataset manifest with any score file. Run the `datelm-eval` commands in the README only after a full score file exists.

## Run in browser Colab or another remote kernel

Upload the ZIP to the runtime's `/content` directory using the Colab Files pane, or set `PROJECT_ZIP_PATH` in the first code cell to its uploaded filename. Run the same notebooks. No private GitHub access is needed. Drive is optional for execution and only used when selected for persistent outputs.

## If using a folder instead of a ZIP

Set `PROJECT_SOURCE_MODE="folder"` and `PROJECT_FOLDER_PATH` to the **remote runtime path**. In VS Code, right-click the project folder and use **Upload to Colab** first. The Windows path is not accessible from a hosted Colab kernel. For Drive, set `PROJECT_SOURCE_MODE="drive_folder"` and configure the remote Drive folder path; this explicitly mounts Google Drive.

## Research guardrails

- The official repository is downloaded publicly at `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`; the project patch fixes the documented CLI argument, JSON suffix, and evaluator score-path wiring without changing attribution calculations.
- The setup notebook and 8-candidate pilot are not the six full reproduction experiments. Do not enable `RUN_FULL_EXPERIMENTS` until the staged memory/runtime checks are reviewed.
- A ZIP has no `.git` history unless the builder's source manifest is present. Preserve both project commit and tree/archive digest in the output provenance. Dataset/model revisions and environment are recorded by the notebook.
- No primary Pythia asset requires authentication. Optional gated model experiments may require an approved Hugging Face account/token; never place a token in code or logs.
