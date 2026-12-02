from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
for source_root in (HERE.parents[1] / "src", HERE.parents[1] / "analysis_code" / "src"):
    if source_root.is_dir():
        sys.path.insert(0, str(source_root))
        break

from date_lm_project.postprocess import analyze_saved_run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze saved DATE-LM scores on CPU; no model downloads or GPU required.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed chunk_size_<N> result directory")
    parser.add_argument("--output-dir", type=Path, help="Output directory (defaults to RUN_DIR/posthoc_analysis)")
    parser.add_argument("--extension-size", type=int, default=500)
    parser.add_argument("--extension-fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    parser.add_argument("--extension-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--random-trials", type=int, default=30)
    parser.add_argument("--no-figures", action="store_true", help="Write metrics/tables only; matplotlib is optional")
    args = parser.parse_args(argv)
    outcome = analyze_saved_run(args.run_dir, output_dir=args.output_dir,
        extension_size=args.extension_size, extension_fractions=args.extension_fractions,
        extension_seeds=args.extension_seeds, random_trials=args.random_trials,
        make_figures=not args.no_figures)
    print(f"Saved CPU analysis outputs to {outcome['output_dir']}")


if __name__ == "__main__":
    main()
