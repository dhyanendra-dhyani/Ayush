"""
preprocess.py — Data cleaning, missing-value handling, and train-test split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def remove_id_cols(df: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    """Drop ID / leakage columns."""
    drop = [c for c in id_cols if c in df.columns]
    if drop:
        print(f"[PREP] Dropping ID columns: {drop}")
        df = df.drop(columns=drop)
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values: median for numeric, 'Unknown' for categorical, '' for text."""
    for col in df.columns:
        n_miss = df[col].isnull().sum()
        if n_miss == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            fill = df[col].median()
            df[col] = df[col].fillna(fill)
            print(f"[PREP] {col}: filled {n_miss} nulls with median={fill:.2f}")
        else:
            avg_len = df[col].dropna().astype(str).str.len().mean() if df[col].notna().any() else 0
            if avg_len > 30:
                df[col] = df[col].fillna("")
                print(f"[PREP] {col}: filled {n_miss} nulls with empty string (text col)")
            else:
                df[col] = df[col].fillna("Unknown")
                print(f"[PREP] {col}: filled {n_miss} nulls with 'Unknown'")
    return df


def prepare_splits(
    df: pd.DataFrame,
    target_col: str,
    top_n: int = 25,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Prepare stratified train-test split.
    Keeps only top_n most frequent classes.
    Returns: X_train, X_test, y_train, y_test, label_map
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in DataFrame.")

    # Keep top_n classes
    counts = df[target_col].value_counts()
    top_classes = counts.head(top_n).index.tolist()
    df_filtered = df[df[target_col].isin(top_classes)].copy()
    print(f"[PREP] Keeping top {top_n} classes: {len(df_filtered)} rows "
          f"(dropped {len(df) - len(df_filtered)} from rare classes)")

    # Remove classes with < 2 samples (can't stratify)
    class_counts = df_filtered[target_col].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    df_filtered = df_filtered[df_filtered[target_col].isin(valid_classes)]

    y = df_filtered[target_col].astype(str)
    X = df_filtered.drop(columns=[target_col])

    # Label map
    label_map = {name: idx for idx, name in enumerate(sorted(y.unique()))}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[PREP] Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test, label_map


if __name__ == "__main__":
    from load_data_kaggle import load_dataset
    from schema_detect import detect_schema

    df = load_dataset()
    schema = detect_schema(df)
    df = remove_id_cols(df, schema["id_cols"])
    df = handle_missing(df)
    X_train, X_test, y_train, y_test, lmap = prepare_splits(df, schema["target_col"])
    print(f"Label map size: {len(lmap)}")
