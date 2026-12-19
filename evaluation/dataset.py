"""Read the repository hydrogenation workbook and reconstruct the grouped test folds."""

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TARGETS = {"conversion": "Conversion rate", "selectivity": "Product selectivity"}
NUMBER = r"\d+(?:\.\d+)?"
PERCENT = re.compile(
    rf"(?<![\w.])(?P<bound>[<>≤≥])?\s*(?P<first>{NUMBER})"
    rf"(?:\s*[-–−]\s*(?P<last>{NUMBER}))?\s*(?:mol|wt|vol)?\s*%",
    re.IGNORECASE,
)


def _condition(raw, variable):
    """Average reported condition values after unit conversion."""
    text = str(raw).strip().lower()
    if pd.isna(raw) or text in {"", "not reported"}:
        return np.nan
    if variable == "pres" and ("ambient" in text or "atmospher" in text):
        return 1.0
    values = np.array(re.findall(NUMBER, text), dtype=float)
    if not values.size:
        raise ValueError(f"Missing numeric value for {variable}: {raw!r}")
    if variable == "temp":
        if text.endswith("k"):
            values -= 273.15
        elif text.endswith("f"):
            values = (values - 32) * 5 / 9
        elif not text.endswith("c"):
            raise ValueError(f"Unknown temperature unit: {raw!r}")
    else:
        # Preserve the worksheet convention for psi and psig, without an offset.
        factors = (
            {"mpa": 10, "kpa": 0.01, "bar": 1, "atm": 1.01325,
             "psi": 0.0689476, "psig": 0.0689476}
            if variable == "pres" else {"h": 1, "min": 1 / 60, "s": 1 / 3600}
        )
        unit = next((u for u in factors if text.endswith(u)), None)
        if unit is None:
            raise ValueError(f"Unknown unit for {variable}: {raw!r}")
        values *= factors[unit]
    return float(values.mean())


def parse_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return temp (°C), pres (bar), and time (h), retaining missing conditions."""
    return pd.DataFrame({
        "temp": frame["Reaction temperature"].map(lambda x: _condition(x, "temp")),
        "pres": frame["Reaction pressure"].map(lambda x: _condition(x, "pres")),
        "time": frame["Reaction time"].map(lambda x: _condition(x, "time")),
    })


def reported_bounds(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per observed target, preserving intervals for Figure S2.

    An explicit percentage avoids mistaking the carbon numbers in 'C8-C16:
    80.42 mol%' for a selectivity. Scalars have equal low and high bounds.
    """
    rows = []
    for target, column in TARGETS.items():
        for row_id, value in frame[column].items():
            if pd.isna(value) or str(value).strip().lower() in {"", "not reported"}:
                continue
            matches = list(PERCENT.finditer(str(value)))
            if len(matches) != 1:
                raise ValueError(f"Check {column} at Excel row {row_id + 2}: {value!r}")
            bound, first, last = matches[0].groups()
            low, high = float(first), float(last or first)
            if not 0 <= low <= high <= 100 or bound in {">", "≥"} or (bound and last):
                raise ValueError(f"Unsupported {column} at Excel row {row_id + 2}: {value!r}")
            kind = "upper" if bound else "range" if last else "single"
            rows.append((row_id, target, kind, np.nan if bound else low, high))
    return pd.DataFrame(rows, columns=["row_id", "target", "kind", "low", "high"])


def _normalize(value):
    if pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _publications(frame):
    """Use DOI, resolve missing DOIs from titles, then fall back to title or file."""
    doi = frame["DOI"].map(_normalize).str.replace(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", regex=True
    )
    title = frame["Title"].map(_normalize)
    valid = doi.str.match(r"^10\.\d{4,9}/.+")
    known = valid & title.ne("")
    if doi[known].groupby(title[known]).nunique().gt(1).any():
        raise ValueError("A normalized publication title maps to multiple DOIs")
    lookup = dict(zip(title[known], doi[known]))
    groups = []
    for i in frame.index:
        if valid[i]:
            groups.append(("doi:" + doi[i], "doi"))
        elif title[i] in lookup:
            groups.append(("doi:" + lookup[title[i]], "matched_title_to_doi"))
        elif title[i]:
            groups.append(("title:" + title[i], "title_fallback"))
        elif file := _normalize(frame.at[i, "File"]):
            groups.append(("file:" + file, "source_file_fallback"))
        else:
            raise ValueError(f"No publication identifier at Excel row {i + 2}")
    return pd.DataFrame(groups, index=frame.index,
                        columns=["publication_group", "publication_id_method"])


def _folds(frame, publications):
    meta = publications.loc[frame.index].copy()
    pattern = np.select(
        [frame.conversion.isna(), frame.selectivity.isna()],
        ["selectivity_only", "conversion_only"], default="both"
    )
    meta["label_availability"] = pattern
    parts = []
    groups = meta.publication_group
    for repeat in range(1, 6):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + 1000 * repeat)
        for fold, (train, test) in enumerate(cv.split(frame, pattern, groups), start=1):
            if not set(groups.iloc[train]).isdisjoint(groups.iloc[test]):
                raise ValueError("A publication occurs in both training and test sets")
            parts.append(meta.iloc[test].reset_index().assign(
                repeat=repeat, fold=fold, scheme="publication"
            ))
    folds = pd.concat(parts, ignore_index=True)
    columns = ["row_id", "repeat", "fold", "scheme", *meta.columns]
    return folds[columns]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the paper's fatty acid and ester cohort and its five repeated splits.

    row_id is the original zero-based data row. Add two for Excel row numbers.
    Only the availability of the two labels is used to stratify publication groups.
    """
    raw = pd.read_excel(path)
    raw.index.name = "row_id"
    required = {"File", "DOI", "Title", "Reaction mode", "Feedstock category", "Feedstock",
                "Catalyst category", "Catalyst", "Product category", "Product",
                "Reaction temperature", "Reaction pressure", "Reaction time", *TARGETS.values()}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing workbook columns: {sorted(missing)}")
    if not raw["Reaction mode"].eq("Hydrogenation reaction").all():
        raise ValueError("Expected the hydrogenation workbook, not the full knowledge graph.")
    frame = raw.loc[raw["Feedstock category"].str.strip().eq("Fatty Acids & Esters")].copy()
    bounds = reported_bounds(frame)
    # Evaluate ranges at their lower endpoint and '<0.6%' at its stated upper bound.
    bounds["point"] = bounds.low.fillna(bounds.high)
    labels = bounds.pivot(index="row_id", columns="target", values="point")
    frame = frame.join(labels.reindex(columns=list(TARGETS))).join(parse_conditions(frame))
    observed = frame.dropna(subset=list(TARGETS), how="all")
    publications = _publications(raw).loc[observed.index]
    counts = (len(raw), len(frame), len(observed), publications.publication_group.nunique(),
              observed.conversion.count(), observed.selectivity.count())
    if counts != (161, 55, 50, 49, 41, 39):
        raise ValueError("Unexpected counts for workbook, cohort, labelled rows, publications, "
                         f"conversion and selectivity: {counts}. Check the workbook revision.")
    return observed, _folds(observed, publications)
