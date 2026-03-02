"""
build_labels.py — Build label sets for general disease, lifestyle focus, and outbreak.
"""

import re
import pandas as pd
import numpy as np


DEFAULT_LIFESTYLE_KEYWORDS = [
    "hypertension", "obesity", "nephrolithiasis", "urolithiasis",
    "kidney stone", "renal calculus",
]

MOCK_REGIONS = [
    "North India", "South India", "East India", "West India",
    "Central India", "North-East India",
]


def build_lifestyle_labels(
    df: pd.DataFrame,
    target_col: str,
    keywords: list[str] | None = None,
) -> pd.DataFrame:
    """
    Filter/flag rows whose disease label matches lifestyle keywords.
    Returns a copy with added 'lifestyle_label' column.
    If >=3 lifestyle classes have >=30 samples → multiclass.
    Else → binary (lifestyle vs other).
    """
    kw = keywords or DEFAULT_LIFESTYLE_KEYWORDS
    pattern = "|".join(re.escape(k) for k in kw)

    df = df.copy()
    mask = df[target_col].astype(str).str.contains(pattern, case=False, na=False)

    matched = df.loc[mask, target_col].value_counts()
    viable = matched[matched >= 30]

    if len(viable) >= 3:
        # Multiclass among lifestyle diseases
        df["lifestyle_label"] = np.where(mask, df[target_col].astype(str), "__other__")
        mode = "multiclass"
    elif mask.sum() >= 30:
        # Binary: lifestyle vs other
        df["lifestyle_label"] = np.where(mask, "lifestyle", "other")
        mode = "binary"
    else:
        # Not enough lifestyle rows — use binary with whatever we have
        df["lifestyle_label"] = np.where(mask, "lifestyle", "other")
        mode = "binary-sparse"

    print(f"[LABELS] Lifestyle mode: {mode}")
    print(f"[LABELS] Lifestyle keyword matches: {mask.sum()}/{len(df)}")
    if len(viable) > 0:
        print(f"[LABELS] Viable lifestyle classes: {viable.to_dict()}")
    return df, mode


def build_outbreak_timeseries(
    df: pd.DataFrame,
    target_col: str,
    k: float = 2.0,
    window: int = 4,
) -> pd.DataFrame:
    """
    Create a synthetic surveillance time-series:
    - Assign mock regions
    - Assign synthetic week numbers
    - Aggregate by (region, week, disease) → count
    - Define spike_next_week using rolling mean + k*std
    """
    df = df.copy()
    n = len(df)

    # Assign mock regions
    np.random.seed(42)
    df["region"] = np.random.choice(MOCK_REGIONS, size=n)

    # Assign synthetic week numbers (spread across ~52 weeks)
    df["week"] = np.random.randint(1, 53, size=n)

    # Aggregate
    agg = (
        df.groupby(["region", "week"])
        .size()
        .reset_index(name="case_count")
        .sort_values(["region", "week"])
    )

    # Rolling stats per region
    spike_records = []
    for region in agg["region"].unique():
        rdf = agg[agg["region"] == region].copy().sort_values("week")
        rdf["rolling_mean"] = rdf["case_count"].rolling(window, min_periods=1).mean()
        rdf["rolling_std"] = rdf["case_count"].rolling(window, min_periods=1).std().fillna(0)
        rdf["threshold"] = rdf["rolling_mean"] + k * rdf["rolling_std"]

        # Spike label: next week's count exceeds current threshold
        rdf["next_count"] = rdf["case_count"].shift(-1)
        rdf["spike_next_week"] = (rdf["next_count"] > rdf["threshold"]).astype(int)
        rdf = rdf.dropna(subset=["next_count"])
        spike_records.append(rdf)

    ts = pd.concat(spike_records, ignore_index=True)

    print(f"[LABELS] Outbreak time-series: {len(ts)} rows")
    print(f"[LABELS] Spike distribution:\n{ts['spike_next_week'].value_counts().to_dict()}")
    return ts


if __name__ == "__main__":
    from load_data_kaggle import load_dataset
    from schema_detect import detect_schema

    df = load_dataset()
    schema = detect_schema(df)
    df_ls, mode = build_lifestyle_labels(df, schema["target_col"])
    ts = build_outbreak_timeseries(df, schema["target_col"])
    print(ts.head(10))
