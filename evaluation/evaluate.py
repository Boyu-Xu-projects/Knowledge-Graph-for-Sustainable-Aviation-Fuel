"""Reproduce SAF-KG evaluation tables and diagnostics from the repository inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

# Use one numerical thread per fold worker. Set before importing NumPy.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import pandas as pd
from openpyxl import load_workbook

if __package__:
    from .baselines import run_baselines
    from .dataset import load_dataset, reported_bounds
    from .dnn_kg import DEFAULT_VECTORS, load_embeddings, run_dnn
    from .metrics import aggregate, summarise, training_mean
    from .tsa_coverage import run_coverage
else:
    from baselines import run_baselines
    from dataset import load_dataset, reported_bounds
    from dnn_kg import DEFAULT_VECTORS, load_embeddings, run_dnn
    from metrics import aggregate, summarise, training_mean
    from tsa_coverage import run_coverage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORKBOOK = REPO / "SAF-prediction-trend surface analysis" / "SAF-Hydrogenation reaction.xlsx"


def extraction(output):
    """Reuse the repository's original matching rules and public workbooks."""
    source = REPO / "evaluate extraction"
    paths = [source / name for name in ("evaluate_deepseek_extraction.py",
             "gold_standard.xlsx", "deepseek_extraction.xlsx")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing extraction input: {path}. Check repository layout.")
    script, gold, extracted = paths
    destination = output / "Table_S10.xlsx"
    subprocess.run([sys.executable, str(script), "--gold", str(gold), "--deepseek",
                    str(extracted), "--output", str(destination)], check=True)
    # Apply revised SI numbering to the new output, preserving the matching logic.
    workbook = load_workbook(destination)
    workbook.worksheets[0].title = "Table S10"
    workbook.save(destination)
    workbook.close()


def models(args, output):
    if __package__:
        from .figure_s2 import plot_validation
    else:
        from figure_s2 import plot_validation

    frame, folds = load_dataset(args.data)
    vectors = load_embeddings(frame, args.vectors, args.encoder)
    print(f"Evaluating {len(frame)} records in {folds.publication_group.nunique()} publications.",
          flush=True)
    dnn, choices, inner = run_dnn(frame, folds, vectors, args.jobs, args.fixed)
    print("Fitting conventional regressors and training-fold means.", flush=True)
    predicted = pd.concat([dnn, run_baselines(frame, folds), training_mean(frame, folds)],
                          ignore_index=True)
    oof, averages = aggregate(frame, folds, predicted)
    averages = averages.merge(reported_bounds(frame), on=["row_id", "target"],
                              how="left", validate="many_to_one")
    folds.to_csv(output / "outer_folds.csv", index=False)
    if not args.fixed:
        choices.to_csv(output / "inner_scores.csv", index=False)
        inner.to_csv(output / "inner_folds.csv", index=False)
    oof.to_csv(output / "held_out_predictions.csv", index=False)
    averages.to_csv(output / "averaged_predictions.csv", index=False)
    scores = summarise(averages, output)
    plot_validation(averages, scores, output)
    print("Errors in percentage points")
    print(scores[["records", "MAE", "RMSE"]].round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "models", "coverage", "extraction"), default="all")
    parser.add_argument("--data", type=Path, default=WORKBOOK, help="Hydrogenation workbook.")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel outer folds (default 2).")
    parser.add_argument("--fixed", action="store_true",
                        help="Run fixed 384-D, 80 + 50 epoch fits under results/fixed/.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS,
                        help="Frozen MiniLM text vectors (.npz).")
    inputs.add_argument("--encoder", help="Optional SentenceTransformer model name or local path.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.only in ("all", "models", "coverage") and not args.data.is_file():
        parser.error(f"Missing {args.data}. Place evaluation/ at the repository root or use --data.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "extraction"):
        extraction(output)
    if args.only in ("all", "coverage"):
        print(pd.Series(run_coverage(args.data, output)).to_string())
    if args.only in ("all", "models"):
        if args.fixed:
            output = output / "fixed"
        if args.encoder or args.vectors != DEFAULT_VECTORS:
            output = output / "alternate_vectors"
        output.mkdir(parents=True, exist_ok=True)
        models(args, output)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
