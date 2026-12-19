"""Check Figure 5 condition coverage and the time-axis spacing in Figure 5b.

The pooled hull describes numerical support in temperature, pressure and time.
It cannot establish chemical feasibility or validate the model's predictions.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

if __package__:
    from .dataset import parse_conditions
else:
    from dataset import parse_conditions


CATEGORIES = ("Fatty Acids & Esters", "Phenols")
CONDITIONS = {"temp": "temperature_C", "pres": "pressure_bar", "time": "time_h"}


def _inside_hull(points, queries):
    """Test all hull half-spaces, including points on the boundary."""
    # An affine rescaling improves numerical conditioning and preserves membership.
    origin = points.min(axis=0)
    scale = np.ptp(points, axis=0)
    if np.any(scale == 0) or np.linalg.matrix_rank(points - points[0]) < 3:
        raise ValueError("The training conditions do not span a 3D convex hull.")
    hull = ConvexHull((points - origin) / scale)
    query = (queries - origin) / scale
    distances = query @ hull.equations[:, :-1].T + hull.equations[:, -1]
    return (distances <= 1e-9).all(axis=1)


def _time_spacing(times):
    """Compare the 1–6 h interval with the span between 1 and 200 h."""
    start, end, limit = 1, 6, 200
    ordered = np.sort(times.dropna().to_numpy())
    if not np.isin([start, end, limit], ordered).all():
        raise ValueError("Figure 5b requires reported times of 1, 6 and 200 h.")
    # Use rightmost ranks for ties. The ECDF denominator cancels in this ratio.
    a, b, c = np.searchsorted(ordered, [start, end, limit], side="right")
    return {
        "linear_span_pct": 100 * (end - start) / (limit - start),
        "ecdf_span_pct": float(100 * (b - a) / (c - a)),
    }


def run_coverage(book: Path, output_dir: Path) -> dict:
    """Reconstruct the TSA inputs and count each worksheet record only once."""
    raw = pd.read_excel(book)
    raw = raw.loc[raw["Reaction mode"].eq("Hydrogenation reaction")]
    conditions = parse_conditions(raw)[list(CONDITIONS)]

    # The TSA training pool includes all feedstock categories. Both outcomes
    # and all three reaction conditions must be present before imputation.
    outcomes = raw[["Conversion rate", "Product selectivity"]]
    reported = outcomes.apply(lambda col: col.astype(str).str.contains(r"\d"))
    train = conditions.loc[reported.all(axis=1)].dropna()
    if train.empty:
        raise ValueError("No complete TSA training records were found.")
    unique = train.drop_duplicates()
    means = train[["pres", "time"]].mean()  # Weight records, not distinct tuples.

    # The union of the panels contains rows with at least one reported axis.
    scope = raw["Feedstock category"].isin(CATEGORIES)
    observed = conditions.loc[scope].dropna(how="all")
    if observed["temp"].isna().any():
        raise ValueError("A Figure 5 record has no temperature. Check the input data.")
    filled = observed.fillna(means)
    inside = _inside_hull(unique.to_numpy(), filled.to_numpy())
    metadata = ["DOI", "Feedstock category", "Feedstock", "Catalyst", "Product"]
    records = raw.loc[observed.index, metadata].join(filled.rename(columns=CONDITIONS))
    records.insert(0, "xlsx_row", records.index + 2)
    records["pressure_imputed"] = observed["pres"].isna()
    records["time_imputed"] = observed["time"].isna()
    records["in_tsa_training"] = records.index.isin(train.index)
    records["inside_or_on_hull"] = inside
    records["extrapolation"] = ~inside

    # Evaluate visual spacing on reported times only, after computing the hull.
    fatty = records["Feedstock category"].eq(CATEGORIES[0])
    summary = {
        "training_records": len(train),
        "training_tuples": len(unique),
        "records": len(records),
        "inside_or_on_hull": int(inside.sum()),
        "outside_hull": int((~inside).sum()),
        "mean_pressure_bar": float(means["pres"]),
        "mean_time_h": float(means["time"]),
        **_time_spacing(observed.loc[fatty, "time"]),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_dir / "tsa_records.csv", index_label="row_id")
    unique.rename(columns=CONDITIONS).to_csv(
        output_dir / "tsa_training_conditions.csv", index=False
    )
    pd.DataFrame([summary]).to_csv(output_dir / "tsa_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    workbook = (here.parent / "SAF-prediction-trend surface analysis"
                / "SAF-Hydrogenation reaction.xlsx")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=workbook)
    parser.add_argument("--output-dir", type=Path, default=here / "results")
    args = parser.parse_args()
    print(pd.Series(run_coverage(args.data, args.output_dir)).to_string())
