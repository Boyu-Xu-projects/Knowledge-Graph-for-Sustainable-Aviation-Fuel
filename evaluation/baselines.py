"""Conventional regression models for the publication-grouped Table S5 comparison."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _features():
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    fields = [
        "Feedstock category", "Feedstock", "Catalyst category", "Catalyst",
        "Product category", "Product",
    ]
    return ColumnTransformer([
        ("numeric", numeric, ["temp", "pres", "time"]),
        ("categorical", categorical, fields),
    ])


def _models(seed):
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=96, min_samples_leaf=2, max_features=1.0, random_state=seed,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=60, learning_rate=0.05, max_depth=2, min_samples_leaf=2,
            random_state=seed,
        ),
    }


def run_baselines(frame: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Refit the three fixed models separately for each observed outcome.

    The frame index holds the original row IDs. The folds table assigns each
    row to one test fold per repeat, with both repeat and fold numbered from 1.
    """
    if "scheme" in folds and not folds["scheme"].eq("publication").all():
        raise ValueError("Only publication-grouped folds are supported.")
    if not frame.index.is_unique or folds.empty or folds[
        ["repeat", "fold", "row_id", "publication_group"]
    ].isna().any().any():
        raise ValueError("Expected unique frame IDs and complete fold assignments.")
    if folds.groupby("row_id")["publication_group"].nunique().gt(1).any():
        raise ValueError("A record has multiple publication identifiers.")

    records = []
    for repeat, split in folds.groupby("repeat"):
        if split["row_id"].duplicated().any() or set(split["row_id"]) != set(frame.index):
            raise ValueError(f"Repeat {repeat} must assign every record exactly once.")
        if split.groupby("publication_group")["fold"].nunique().gt(1).any():
            raise ValueError(f"Publication shared across folds in repeat {repeat}.")
        for fold, held_out in split.groupby("fold"):
            seed = 42 + 1000 * int(repeat) + int(fold)
            is_test = frame.index.isin(held_out["row_id"])
            for target in ("conversion", "selectivity"):
                # Fit preprocessing only on training rows labelled for this target.
                train = frame.loc[~is_test].dropna(subset=[target])
                test = frame.loc[is_test].dropna(subset=[target])
                if test.empty:
                    continue
                encoder = _features()
                x_train = encoder.fit_transform(train)
                x_test = encoder.transform(test)
                for name, model in _models(seed).items():
                    model.fit(x_train, train[target])
                    records.extend(
                        (name, repeat, fold, row_id, target, actual, predicted)
                        for row_id, actual, predicted in zip(
                            test.index, test[target], model.predict(x_test)
                        )
                    )
    return pd.DataFrame(records, columns=[
        "model", "repeat", "fold", "row_id", "target", "actual", "predicted",
    ])
