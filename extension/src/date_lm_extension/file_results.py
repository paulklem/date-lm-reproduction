"""File downloaded training or attribution ZIPs into their canonical place in ``extension/results/``.

    python -m date_lm_extension.file_results ~/Downloads/DATE-LM_*.zip            # copy (default)
    python -m date_lm_extension.file_results --move ~/Downloads/DATE-LM_*.zip

The destination comes from the identity *inside* the ZIP (never from its file name)::

    extension/results/training/<subset>/seed_<seed>/unsafe_<NN>pct/<zip>
    extension/results/attribution/<subset>/seed_<seed>/unsafe_<NN>pct/<zip>

A ZIP is never overwritten: an identical file already in place is skipped, and a different file
with the same name is refused. ZIP contents are not changed. The notebooks and the quick check find
ZIPs by their embedded identity, so this layout is for people, not for the code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

from .paths import find_project_root, results_dir

TRAINING_MANIFEST = "training_backup_manifest.json"
ATTRIBUTION_MANIFEST = "attribution_backup_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_destination(archive: str | Path, results: str | Path) -> Path:
    """Where ``archive`` belongs, from its embedded manifest."""
    archive = Path(archive)
    with ZipFile(archive) as zf:
        names = set(zf.namelist())
        if ATTRIBUTION_MANIFEST in names:
            kind, identity = "attribution", json.loads(zf.read(ATTRIBUTION_MANIFEST))["identity"]
        elif TRAINING_MANIFEST in names:
            kind, identity = "training", json.loads(zf.read(TRAINING_MANIFEST))["adapter_identity"]
        else:
            raise ValueError(f"{archive.name}: not a training or attribution backup (no embedded manifest)")
    subset, seed = str(identity["dataset_subset"]), int(identity["seed"])
    percent = int(round(float(identity["prevalence"]) * 100))
    return Path(results) / kind / subset / f"seed_{seed}" / f"unsafe_{percent:02d}pct" / archive.name


def file_archive(archive: str | Path, results: str | Path, *, move: bool = False) -> tuple[Path, str]:
    """Copy (or move) one ZIP into place. Returns the destination and what happened."""
    source = Path(archive).expanduser().resolve()
    target = canonical_destination(source, results)
    digest = _sha256(source)
    if target.exists():
        if _sha256(target) == digest:
            return target, "already in place"
        raise FileExistsError(f"Refusing to overwrite a different file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    (shutil.move if move else shutil.copy2)(str(source), str(target))
    if _sha256(target) != digest:
        raise RuntimeError(f"Copied file does not match its source: {target}")
    return target, "moved" if move else "copied"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--move", action="store_true", help="move instead of copy")
    parser.add_argument("--results", type=Path, default=None, help="default: extension/results in this repository")
    args = parser.parse_args(argv)
    results = (args.results or results_dir(find_project_root(Path(__file__).resolve().parent))).resolve()
    failed = 0
    for archive in args.archives:
        try:
            target, status = file_archive(archive, results, move=args.move)
            print(f"{status:>16}: {target.relative_to(results)}")
        except (OSError, ValueError, KeyError) as exc:
            failed += 1
            print(f"{'FAILED':>16}: {archive}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
