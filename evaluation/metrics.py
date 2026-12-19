"""Out-of-fold aggregation and publication-level bootstrap uncertainty."""
from hashlib import sha256

import numpy as np
import pandas as pd

MODELS = {
    "with_product": "DNN-KG with product information",
    "without_product": "DNN-KG without product information",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "training_mean": "Training-fold mean",
}
TARGETS = ("conversion", "selectivity")


def training_mean(frame, folds):
    rows = []
    for (repeat, fold), test in folds.groupby(["repeat", "fold"]):
        held = frame.index.isin(test.row_id)
        for target in TARGETS:
            mean = frame.loc[~held, target].mean()
            for row_id, value in frame.loc[held, target].dropna().items():
                rows.append(("training_mean", repeat, fold, row_id, target, value, mean))
    return pd.DataFrame(rows, columns=[
        "model", "repeat", "fold", "row_id", "target", "actual", "predicted"
    ])


def aggregate(frame, folds, predictions):
    """Check the denominator and partition for every prediction before averaging."""
    observed = frame[list(TARGETS)].rename_axis("row_id").reset_index().melt(
        id_vars="row_id", var_name="target", value_name="actual"
    ).dropna()
    keys = ["repeat", "fold", "row_id", "target"]
    if folds.duplicated(["repeat", "row_id"]).any() or (
        folds.groupby(["repeat", "publication_group"]).fold.nunique() != 1
    ).any():
        raise ValueError("Unreliable fold assignments.")
    expected = folds[keys[:3] + ["publication_group"]].merge(observed, on="row_id")
    if len(expected) != 5 * len(observed) or set(predictions.model) != set(MODELS):
        raise ValueError("Unexpected folds or missing model.")
    for name, group in predictions.groupby("model"):
        checked = expected.merge(group, on=keys, how="outer", validate="one_to_one", indicator=True)
        if (not checked._merge.eq("both").all()
                or not np.isfinite(checked.predicted).all()
                or not np.allclose(checked.actual_x, checked.actual_y, rtol=0, atol=1e-5)):
            raise ValueError(f"Missing, misassigned or invalid prediction for {name}.")
    oof = predictions.merge(folds[keys[:3] + ["publication_group"]], on=keys[:3],
                            validate="many_to_one")
    by = ["model", "target", "row_id", "publication_group"]
    grouped = oof.groupby(by)
    if not grouped.repeat.nunique().eq(5).all() or not grouped.size().eq(5).all():
        raise ValueError("Each observed endpoint requires a held-out prediction in each repeat.")
    avg = grouped.agg(actual=("actual", "first"), predicted=("predicted", "mean")).reset_index()
    avg["residual"] = avg.actual - avg.predicted
    avg["absolute_error"] = avg.residual.abs()
    return oof, avg


def error_metrics(group):
    """Draw publications with replacement, carrying all their records together."""
    errors = group.absolute_error.to_numpy()
    papers, index = np.unique(group.publication_group, return_inverse=True)
    n = len(papers)
    # A stable seed gives paired resamples across models for the same endpoint.
    key = "|".join(papers) + "|20261207"
    seed = int.from_bytes(sha256(key.encode()).digest()[:8], "little")
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=5000)
    weights = counts[:, index]
    result = {"records": len(errors), "publications": n}
    for metric, power in [("MAE", 1), ("RMSE", 2)]:
        values = errors ** power
        samples = (weights @ values / weights.sum(axis=1)) ** (1 / power)
        result[metric] = np.mean(values) ** (1 / power)
        result[metric + "_low"], result[metric + "_high"] = np.quantile(samples, [0.025, 0.975])
    result["median_AE"] = np.median(errors)
    result["within_10_pp"] = int(np.count_nonzero(errors <= 10))
    return result


def summarise(averages, output):
    rows = []
    for model in MODELS:
        for target in TARGETS:
            group = averages[(averages.model == model) & (averages.target == target)]
            rows.append({"model": model, "target": target, **error_metrics(group)})
    summary = pd.DataFrame(rows).set_index(["model", "target"])
    summary.to_csv(output / "metrics.csv")

    def comparison(models):
        return pd.DataFrame([
            {"model": MODELS[name], **{
                f"{target}_{metric}": summary.at[(name, target), metric]
                for target in TARGETS for metric in ("MAE", "RMSE")
            }}
            for name in models
        ])

    comparison(["with_product", "without_product"]).to_csv(
        output / "Table_S4.csv", index=False, float_format="%.2f"
    )
    comparison(["with_product", "ridge", "random_forest", "gradient_boosting"]).to_csv(
        output / "Table_S5.csv", index=False, float_format="%.2f"
    )
    s6 = summary.loc[[(name, target) for target in TARGETS
                      for name in ("with_product", "training_mean")]].reset_index()
    s6["model"] = s6.model.map(MODELS)
    s6.to_csv(output / "Table_S6.csv", index=False, float_format="%.2f")
    return summary
