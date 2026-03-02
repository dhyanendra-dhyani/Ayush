"""
schema_detect.py — Automatic column-role detection for the AyurGenixAI dataset.
Identifies target (disease), symptom, and treatment columns heuristically.
"""

import re
import pandas as pd
import numpy as np


# Regex patterns for column role detection
DISEASE_PATTERNS = re.compile(
    r"disease|diagnosis|roga|nidana|condition|prognosis|disorder|ailment|pathology",
    re.IGNORECASE,
)
SYMPTOM_PATTERNS = re.compile(
    r"symptom|lakshana|sign|complaint|presentation|feature|manifestation",
    re.IGNORECASE,
)
TREATMENT_PATTERNS = re.compile(
    r"medicine|drug|formulation|yogya|treatment|therapy|dosage|dose|duration|remedy|herb|prescription|chikitsa",
    re.IGNORECASE,
)
ID_PATTERNS = re.compile(
    r"^(id|index|serial|sr|sno|s\.no|row|unnamed|patient_id|record_id)$",
    re.IGNORECASE,
)


def _score_column_as_text(series: pd.Series) -> float:
    """Score how 'text-like' a column is (avg string length, comma presence)."""
    if series.dtype != object:
        return 0.0
    sample = series.dropna().head(200)
    if len(sample) == 0:
        return 0.0
    avg_len = sample.astype(str).str.len().mean()
    comma_frac = sample.astype(str).str.contains(",").mean()
    return avg_len + comma_frac * 50  # bonus for comma-separated


def detect_schema(df: pd.DataFrame) -> dict:
    """
    Returns a dict:
        {
            "target_col": str,          # disease / label column
            "symptom_cols": list[str],   # symptom text columns
            "treatment_cols": list[str], # treatment / medicine columns
            "id_cols": list[str],        # columns to drop
            "numeric_cols": list[str],
            "categorical_cols": list[str],
        }
    """
    target_col = None
    symptom_cols = []
    treatment_cols = []
    id_cols = []
    numeric_cols = []
    categorical_cols = []

    # --- Detect column roles ---
    target_candidates = []
    for col in df.columns:
        # ID columns
        if ID_PATTERNS.match(col.strip()):
            id_cols.append(col)
            continue

        # Disease / target
        if DISEASE_PATTERNS.search(col):
            n_unique = df[col].nunique()
            n_null = df[col].isnull().sum()
            target_candidates.append((col, n_unique, n_null))

        # Symptoms
        if SYMPTOM_PATTERNS.search(col):
            symptom_cols.append(col)

        # Treatment
        if TREATMENT_PATTERNS.search(col):
            treatment_cols.append(col)

    # Select best target: fewest nulls, then reasonable class count
    if target_candidates:
        target_candidates.sort(key=lambda x: (x[2], -x[1]))  # low nulls first
        target_col = target_candidates[0][0]
    else:
        # Fallback: pick object column with moderate unique count (5–500)
        for col in df.select_dtypes(include="object").columns:
            nu = df[col].nunique()
            if 3 <= nu <= 500 and col not in id_cols:
                target_col = col
                break

    # If no symptom col found by name, pick the column with highest text score
    if not symptom_cols:
        best_score, best_col = 0.0, None
        for col in df.select_dtypes(include="object").columns:
            if col == target_col or col in id_cols or col in treatment_cols:
                continue
            s = _score_column_as_text(df[col])
            if s > best_score:
                best_score, best_col = s, col
        if best_col:
            symptom_cols.append(best_col)

    # Classify remaining columns
    used = set(id_cols + symptom_cols + treatment_cols + ([target_col] if target_col else []))
    for col in df.columns:
        if col in used:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        elif df[col].dtype == object:
            categorical_cols.append(col)

    schema = {
        "target_col": target_col,
        "symptom_cols": symptom_cols,
        "treatment_cols": treatment_cols,
        "id_cols": id_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }

    print(f"\n[SCHEMA] Detected schema:")
    for k, v in schema.items():
        print(f"  {k}: {v}")
    print()

    return schema


if __name__ == "__main__":
    from load_data_kaggle import load_dataset
    df = load_dataset()
    schema = detect_schema(df)
