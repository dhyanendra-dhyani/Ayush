"""
leakage_guard.py — 3-layer leakage detection and prevention.
A) Name-based blocker
B) Text leakage scan
C) Mutual information screening
Saves artifacts/leakage_report.md
"""

import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")

# Column name patterns that indicate leakage
LEAKAGE_NAME_PATTERNS = [
    "disease", "diagnosis", "roga", "nidana",
    "medicine", "drug", "formulation",
    "dosage", "dose", "duration",
    "treatment", "prescription",
    "remarks", "advice", "remedy", "chikitsa",
    "therapy", "herb",
]

ID_PATTERNS = re.compile(
    r"^(id|index|serial|sr|sno|s\.no|row|unnamed|patient_id|record_id|sl|sr_no)$",
    re.IGNORECASE,
)


def _name_based_blocker(df: pd.DataFrame, target_col: str) -> list[dict]:
    """Detector A: Drop columns whose name matches leakage patterns."""
    blocked = []
    for col in df.columns:
        if col == target_col:
            continue
        col_lower = col.lower().replace("_", " ").replace("-", " ")
        for pattern in LEAKAGE_NAME_PATTERNS:
            if pattern in col_lower:
                blocked.append({
                    "column": col,
                    "detector": "A: Name-based blocker",
                    "reason": f"Column name contains '{pattern}' — likely encodes target or future info",
                    "unique_values": int(df[col].nunique()),
                })
                break
    return blocked


def _text_leakage_scan(df: pd.DataFrame, target_col: str, threshold: float = 0.3) -> list[dict]:
    """Detector B: Check if feature text contains the target label string too often."""
    blocked = []
    target_values = df[target_col].dropna().unique()

    for col in df.columns:
        if col == target_col or df[col].dtype != object:
            continue

        # Check what fraction of rows have the target label appearing in this column's text
        hit_count = 0
        sample = df[[col, target_col]].dropna().head(500)
        if len(sample) == 0:
            continue

        for _, row in sample.iterrows():
            val = str(row[col]).lower()
            target = str(row[target_col]).lower()
            # Check if any substantial part of the target label appears in this feature
            target_words = [w for w in target.split() if len(w) > 3]
            if target_words:
                matches = sum(1 for w in target_words if w in val)
                if matches / len(target_words) > 0.5:
                    hit_count += 1

        hit_rate = hit_count / len(sample)
        if hit_rate > threshold:
            blocked.append({
                "column": col,
                "detector": "B: Text leakage scan",
                "reason": f"Target label found in {hit_rate:.0%} of rows — text leaks target",
                "hit_rate": round(hit_rate, 3),
            })
    return blocked


def _mutual_info_screening(
    df: pd.DataFrame,
    target_col: str,
    mi_threshold: float = 0.95,
    max_features: int = 50,
) -> list[dict]:
    """Detector C: Mutual information screening for extremely high association."""
    blocked = []

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str).fillna("Unknown"))

    # Check categorical/text features
    obj_cols = [c for c in df.select_dtypes(include="object").columns if c != target_col]
    num_cols = [c for c in df.select_dtypes(include="number").columns if c != target_col]

    # Encode categoricals for MI computation
    features_for_mi = []
    col_names = []

    for col in obj_cols[:max_features]:
        try:
            encoded = LabelEncoder().fit_transform(df[col].astype(str).fillna("Unknown"))
            features_for_mi.append(encoded)
            col_names.append(col)
        except Exception:
            continue

    for col in num_cols[:max_features]:
        try:
            vals = df[col].fillna(df[col].median() if df[col].notna().any() else 0).values
            features_for_mi.append(vals)
            col_names.append(col)
        except Exception:
            continue

    if not features_for_mi:
        return blocked

    X = np.column_stack(features_for_mi)

    try:
        mi_scores = mutual_info_classif(X, y, discrete_features="auto", random_state=42)

        # Normalize MI to [0, 1] range
        max_mi = mi_scores.max() if mi_scores.max() > 0 else 1.0
        mi_normalized = mi_scores / max_mi

        for i, (col, mi_norm, mi_raw) in enumerate(zip(col_names, mi_normalized, mi_scores)):
            if mi_norm >= mi_threshold:
                blocked.append({
                    "column": col,
                    "detector": "C: Mutual information screening",
                    "reason": f"Normalized MI={mi_norm:.3f} (raw={mi_raw:.3f}) — extremely high association with target",
                    "mi_score": round(float(mi_raw), 4),
                    "mi_normalized": round(float(mi_norm), 4),
                })
    except Exception as e:
        print(f"[LEAKAGE] MI screening error: {e}")

    return blocked


def detect_id_columns(df: pd.DataFrame) -> list[str]:
    """Detect ID/index columns to drop."""
    id_cols = []
    for col in df.columns:
        if ID_PATTERNS.match(col.strip()):
            id_cols.append(col)
        elif df[col].dtype != object and df[col].nunique() == len(df):
            # Unique per row = likely an ID
            if "id" in col.lower() or "index" in col.lower():
                id_cols.append(col)
    return id_cols


def run_leakage_guard(
    df: pd.DataFrame,
    target_col: str,
    mi_threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Run all 3 leakage detectors. Returns cleaned DataFrame and full report.
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[LEAKAGE GUARD] Running 3 detectors against target='{target_col}'")
    print(f"{'='*60}")

    all_blocked = []

    # Detector A
    blocked_a = _name_based_blocker(df, target_col)
    all_blocked.extend(blocked_a)
    print(f"  A) Name-based blocker: {len(blocked_a)} columns flagged")

    # Detector B
    blocked_b = _text_leakage_scan(df, target_col)
    all_blocked.extend(blocked_b)
    print(f"  B) Text leakage scan: {len(blocked_b)} columns flagged")

    # Detector C
    blocked_c = _mutual_info_screening(df, target_col, mi_threshold=mi_threshold)
    all_blocked.extend(blocked_c)
    print(f"  C) MI screening: {len(blocked_c)} columns flagged")

    # Deduplicate by column name (a column may be flagged by multiple detectors)
    cols_to_drop = list(set(b["column"] for b in all_blocked))

    # Also drop ID columns
    id_cols = detect_id_columns(df)
    for col in id_cols:
        if col not in cols_to_drop:
            cols_to_drop.append(col)
            all_blocked.append({
                "column": col,
                "detector": "ID detector",
                "reason": "Identified as ID/index column",
            })

    print(f"\n  TOTAL columns to drop: {len(cols_to_drop)}")
    for col in cols_to_drop:
        print(f"    ✗ {col}")

    # Drop
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    remaining = [c for c in df_clean.columns if c != target_col]
    print(f"  Remaining features: {len(remaining)}")
    print(f"    {remaining}")

    # Save report
    _save_report(all_blocked, cols_to_drop, remaining, target_col)

    return df_clean, all_blocked


def _save_report(all_blocked, cols_dropped, remaining, target_col):
    """Save leakage_report.md."""
    lines = [
        "# Leakage Guard Report\n",
        f"**Target column**: `{target_col}`\n",
        f"**Columns dropped**: {len(cols_dropped)}\n",
        f"**Remaining features**: {len(remaining)}\n",
        "",
        "## Dropped Columns\n",
        "| Column | Detector | Reason |",
        "|--------|----------|--------|",
    ]
    for b in all_blocked:
        lines.append(f"| `{b['column']}` | {b['detector']} | {b['reason']} |")

    lines.extend([
        "",
        "## Remaining Features\n",
    ])
    for f in remaining:
        lines.append(f"- `{f}`")

    path = os.path.join(ARTIFACTS_DIR, "leakage_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[LEAKAGE] Report → {path}")
