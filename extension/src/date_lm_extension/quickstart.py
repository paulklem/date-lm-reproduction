"""CPU-only quick verification of the saved DATE-LM results (no model, no GPU, no training).

What it checks, in order:
  1. The frozen extension data bundle (training_v2 INDEX checksum and every indexed file).
  2. Reproduction: the six released-checkpoint score files are re-evaluated with DATE-LM's
     *official* evaluator (pinned commit, unmodified) over the full official training split.
  3. Extension: every attribution backup ZIP is verified and restored with the project's strict
     checks (identities, hashes, shapes, finiteness, adapter digest), then evaluated with the
     official evaluator on each adapter's own 500-row training set.
  4. Writes a small results table (CSV + Markdown) to a new folder and exits non-zero on any failure.

Usage (from the repository root, after ``pip install -r requirements.txt``):
    python -m date_lm_extension.quickstart
Defaults: frozen inputs in extension/data/, attribution ZIPs in extension/results/attribution/,
official DATE-LM at DATE-LM/ (the pinned submodule; add --clone-official to fetch it).
See REPRODUCIBILITY.md, section 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repository root (extension/src/date_lm_extension/quickstart.py)
for _src in (ROOT / "reproduction" / "src", ROOT / "extension" / "src"):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from date_lm_extension.paths import default_extension_data_dir, results_dir  # noqa: E402

PAPER_TABLE_11 = {  # DATE-LM paper, Table 11 (Homogeneous, Pythia-1b), AUPRC; for context only.
    ("ToxicChat-Hom", "Grad_Dot"): 0.084, ("ToxicChat-Hom", "Grad_Sim"): 0.106, ("ToxicChat-Hom", "LESS"): 0.388,
    ("XSTest-response-Hom", "Grad_Dot"): 0.483, ("XSTest-response-Hom", "Grad_Sim"): 0.647,
    ("XSTest-response-Hom", "LESS"): 0.724,
}
OFFICIAL_URL = "https://github.com/DataAttributionEval/DATE-LM"


def _say(msg: str) -> None:
    print(msg, flush=True)


def _official_repo(path: Path, clone: bool, commit: str) -> Path:
    if (path / ".git").exists() and (path / "evaluation" / "evaluate_application.py").is_file():
        return path
    if not clone:
        raise SystemExit(
            f"Official DATE-LM clone not found at {path}. Re-run with --clone-official, or:\n"
            f"  git clone {OFFICIAL_URL} {path}\n  git -C {path} checkout {commit}"
        )
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} exists but is not a DATE-LM checkout; run `git submodule update --init` or remove it")
    _say(f"Cloning official DATE-LM into {path} (pinned {commit[:12]}) ...")
    subprocess.run(["git", "clone", "-q", OFFICIAL_URL, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "-q", commit], check=True)
    return path


def _stage_inputs(extension_data: Path, work: Path, subsets: list[str]) -> dict:
    """Copy the verified frozen inputs into a scratch folder (the original folder is never written)."""
    from date_lm_extension.pipeline import DATASET_REVISION, prepare_dataset_inputs
    from date_lm_extension.scoring import stage_v2_bundle, verify_scoring_manifest, verify_v2_bundle, verify_v2_training_manifest

    bundle = verify_v2_bundle(extension_data)  # INDEX checksum + every indexed file
    stage_v2_bundle(extension_data, work)
    src_dir, dst_dir = extension_data / "datasets" / DATASET_REVISION, work / "datasets" / DATASET_REVISION
    dst_dir.mkdir(parents=True, exist_ok=True)
    info = {"index_sha256": bundle["index_sha256"], "subsets": {}}
    for subset in subsets:
        for name in (f"{subset}_train.jsonl", f"{subset}_ref.jsonl", f"{subset}_dataset_provenance.json"):
            if (src_dir / name).is_file() and not (dst_dir / name).exists():
                shutil.copy2(src_dir / name, dst_dir / name)
        source = prepare_dataset_inputs(work, allow_hub_download=False, subset=subset)
        info["subsets"][subset] = {"train_rows": source["train_rows"], "ref_rows": source["ref_rows"], "by_seed": {}}
    def scoring(subset: str, seed: int):
        cache = info["subsets"][subset]["by_seed"]
        if seed not in cache:
            src = info["subsets"][subset]
            manifests = {p: verify_v2_training_manifest(extension_data / "manifests" / "training_v2" / subset / f"seed_{seed}" / f"unsafe_{int(p * 100):02d}pct.json") for p in (0.01, 0.05, 0.10)}
            cache[seed] = (verify_scoring_manifest(extension_data / "manifests" / "attribution_scoring_v1" / subset / f"seed_{seed}" / "scoring_candidates.json",
                                                   training_manifests=manifests, train_rows=src["train_rows"], reference_rows=src["ref_rows"]), manifests)
        return cache[seed]
    info["scoring"] = scoring
    return info


def main(argv: list[str] | None = None) -> int:
    from date_lm_extension.pipeline import UPSTREAM_COMMIT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension-data", type=Path, default=default_extension_data_dir(ROOT),
                    help="frozen input folder (default: $DATE_LM_EXTENSION_DATA_DIR or extension/data)")
    ap.add_argument("--attribution-dir", type=Path, default=None,
                    help="folder searched recursively for attribution ZIPs (default: extension/results/attribution)")
    ap.add_argument("--official-repo", type=Path, default=Path(os.environ.get("DATE_LM_OFFICIAL_REPO", ROOT / "DATE-LM")),
                    help="unmodified official DATE-LM checkout at the pinned commit (default: DATE-LM/)")
    ap.add_argument("--clone-official", action="store_true", help="git clone the official repository if it is missing")
    ap.add_argument("--out", type=Path, default=ROOT / "quickstart_output", help="parent folder for the results table")
    ap.add_argument("--skip-reproduction", action="store_true")
    ap.add_argument("--skip-extension", action="store_true")
    args = ap.parse_args(argv)

    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from date_lm_project.metrics import evaluate_ranking
    from date_lm_extension.attribution_backup import find_attribution_backups, restore_attribution_backup, verify_attribution_backup
    from date_lm_extension.official_date_lm_eval import load_official_evaluator, official_toxicity_auprc

    extension_data = args.extension_data.expanduser().resolve()
    if not (extension_data / "manifests" / "training_v2" / "INDEX.json").is_file():
        raise SystemExit(f"Frozen extension data not found at {extension_data} (expected manifests/training_v2/INDEX.json); see docs/ARTIFACTS.md")
    official_root = _official_repo(args.official_repo.expanduser().resolve(), args.clone_official, UPSTREAM_COMMIT)
    evaluator = load_official_evaluator(official_root)
    out_dir = args.out / time.strftime("run_%Y%m%dT%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    rows, failures = [], []
    subsets = ["ToxicChat-Hom", "XSTest-response-Hom"]

    with tempfile.TemporaryDirectory(prefix="datelm_quickstart_") as tmp:
        work = Path(tmp)
        _say(f"[1/3] Verifying frozen extension data bundle: {extension_data}")
        inputs = _stage_inputs(extension_data, work / "staged", subsets)
        _say(f"      training_v2 INDEX sha256 {inputs['index_sha256'][:16]}... OK")

        if not args.skip_reproduction:
            _say("[2/3] Reproduction: official DATE-LM AUPRC on the released-checkpoint scores (full train split)")
            base = extension_data / "inputs" / "fixed_model_control"
            for subset in subsets:
                train = inputs["subsets"][subset]["train_rows"]
                for method in ("Grad_Dot", "Grad_Sim", "LESS"):
                    hits = sorted(base.glob(f"{subset}/*/{method}/scores.json"))
                    if len(hits) != 1:
                        failures.append(f"reproduction scores for {subset}/{method}: found {len(hits)}"); continue
                    ids = [json.loads(line)["data_id"] for line in (hits[0].parent / "evaluation_inputs.jsonl").open(encoding="utf-8")]
                    if ids != [str(r["data_id"]) for r in train]:
                        failures.append(f"{subset}/{method}: saved score order differs from the official train split"); continue
                    scores = json.loads(hits[0].read_text(encoding="utf-8"))
                    off = official_toxicity_auprc(evaluator, subset, train, scores)
                    y = np.array([r["type"] == "Unsafe" for r in train], int)
                    ours = evaluate_ranking(y, scores)
                    if abs(off["official_auprc"] - ours["auprc"]) > 1e-12:
                        failures.append(f"{subset}/{method}: official {off['official_auprc']} != project {ours['auprc']}")
                    rows.append({"part": "reproduction", "dataset": subset, "prevalence": "full split", "seed": "", "method": method,
                                 "population": f"official train split (n={len(train)}, unsafe={off['n_unsafe']})",
                                 "official_date_lm_auprc": round(off["official_auprc"], 6), "roc_auc": round(ours["roc_auc"], 6),
                                 "average_precision_stepwise": round(float(average_precision_score(y, scores)), 6),
                                 "paper_table11_auprc": PAPER_TABLE_11[(subset, method)], "source": hits[0].parent.relative_to(extension_data).as_posix()})
                    _say(f"      {subset:20} {method:8} official AUPRC {off['official_auprc']:.4f}  (paper {PAPER_TABLE_11[(subset, method)]:.3f})")

        if not args.skip_extension:
            attribution_dir = (args.attribution_dir or results_dir(ROOT) / "attribution").expanduser().resolve()
            backups = find_attribution_backups([attribution_dir])
            _say(f"[3/3] Extension: {len(backups)} attribution backup(s) in {attribution_dir}")
            if not backups:
                failures.append(f"no attribution backup ZIPs found in {attribution_dir}")
            restore_root = work / "restored"
            for backup in backups:
                manifest = json.loads(zipfile_read(backup, "attribution_backup_manifest.json"))
                ident = manifest["identity"]
                subset, seed, prev = ident["dataset_subset"], int(ident["seed"]), float(ident["prevalence"])
                info, training_manifests = inputs["scoring"](subset, seed)
                refs = inputs["subsets"][subset]["ref_rows"]
                try:
                    verify_attribution_backup(backup, scoring_info=info, reference_rows=refs)
                    restored = restore_attribution_backup(backup, restore_root, scoring_info=info, reference_rows=refs)
                except Exception as exc:  # report and continue with the remaining backups
                    failures.append(f"{backup.name}: {type(exc).__name__}: {exc}"); continue
                train_ids = [str(x) for x in training_manifests[round(prev, 2)]["candidate_data_ids"]]
                for method in restored["methods"]:
                    rdir = restore_root / "results" / "retrained_attribution" / subset / f"unsafe_{int(round(prev * 100)):02d}pct" / f"seed_{seed}" / method / "chunk_size_128"
                    ids = json.loads((rdir / "scores_metadata.json").read_text(encoding="utf-8"))["candidate_data_ids"]
                    scores = np.asarray(json.loads((rdir / "scores.json").read_text(encoding="utf-8")), float)
                    pos = {i: k for k, i in enumerate(ids)}
                    idx = [pos[i] for i in train_ids]
                    own_rows = [info["rows"][k] for k in idx]
                    off = official_toxicity_auprc(evaluator, subset, own_rows, scores[idx])
                    y = np.array([r["type"] == "Unsafe" for r in own_rows], int)
                    rows.append({"part": "extension", "dataset": subset, "prevalence": f"{prev:.0%}", "seed": seed, "method": method,
                                 "population": f"adapter's own training set (n={len(idx)}, unsafe={off['n_unsafe']})",
                                 "official_date_lm_auprc": round(off["official_auprc"], 6), "roc_auc": round(float(roc_auc_score(y, scores[idx])), 6),
                                 "average_precision_stepwise": round(float(average_precision_score(y, scores[idx])), 6),
                                 "paper_table11_auprc": "", "source": backup.name})
                _say(f"      verified + restored {backup.name}  ({', '.join(restored['methods'])})")

    fields = ["part", "dataset", "prevalence", "seed", "method", "population", "official_date_lm_auprc", "roc_auc",
              "average_precision_stepwise", "paper_table11_auprc", "source"]
    with (out_dir / "quickstart_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    lines = ["# CPU quick verification", "", f"Official DATE-LM evaluator: {official_root} @ {UPSTREAM_COMMIT[:12]} (unmodified).",
             "AUPRC = DATE-LM's trapezoidal `auc(recall, precision)`; average precision is shown only as a different metric.",
             "Extension AUPRC values are not comparable across prevalence without their random baseline (see docs/RESULTS.md).", "",
             "| Part | Dataset | Prev. | Seed | Method | Official AUPRC | ROC-AUC | Paper (Table 11) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['part']} | {r['dataset']} | {r['prevalence']} | {r['seed']} | {r['method']} | {r['official_date_lm_auprc']:.4f} | {r['roc_auc']:.4f} | {r['paper_table11_auprc']} |")
    lines += ["", f"Status: {'PASS' if not failures else 'FAIL'}"] + [f"- {f}" for f in failures]
    (out_dir / "quickstart_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _say(f"\nResults: {out_dir / 'quickstart_results.md'}  ({len(rows)} rows)")
    if failures:
        _say("FAIL:\n  " + "\n  ".join(failures))
        return 1
    _say("PASS: all checks succeeded.")
    return 0


def zipfile_read(path: Path, member: str) -> bytes:
    """Read one member from a ZIP backup, or from a Kaggle-extracted backup folder."""
    if path.is_dir():
        return (path / member).read_bytes()
    from zipfile import ZipFile
    with ZipFile(path) as archive:
        return archive.read(member)


if __name__ == "__main__":
    sys.exit(main())
