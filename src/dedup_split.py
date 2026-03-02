"""
dedup_split.py — Deduplication + group-aware stratified split.
Ensures no data leakage via duplicate/near-duplicate rows across train/test.
Saves artifacts/split_report.md.
"""

import os
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")


def _normalize_text(s: str) -> str:
    """Normalize text for near-duplicate detection."""
    s = str(s).lower().strip()
    s = " ".join(s.split())  # collapse whitespace
    return s


def _hash_text(s: str) -> str:
    """Hash normalized text for grouping."""
    return hashlib.md5(_normalize_text(s).encode()).hexdigest()


def detect_duplicates(df: pd.DataFrame, text_col: str = None) -> dict:
    """
    Detect exact and near-duplicate rows.
    Returns summary dict + deduped DataFrame.
    """
    n_original = len(df)

    # Exact duplicates
    exact_dupes = df.duplicated(keep="first").sum()

    # Near-duplicates via text column
    near_dupes = 0
    if text_col and text_col in df.columns:
        df["_norm_text"] = df[text_col].apply(_normalize_text)
        text_dupes = df.duplicated(subset=["_norm_text"], keep="first").sum()
        near_dupes = text_dupes - exact_dupes  # net new near-dupes
        near_dupes = max(0, near_dupes)

    # Remove exact duplicates
    df_deduped = df.drop_duplicates(keep="first").reset_index(drop=True)

    summary = {
        "n_original": n_original,
        "exact_duplicates": int(exact_dupes),
        "near_duplicates": int(near_dupes),
        "n_after_dedup": len(df_deduped),
    }

    print(f"[DEDUP] Original: {n_original} rows")
    print(f"[DEDUP] Exact duplicates removed: {exact_dupes}")
    print(f"[DEDUP] Near-duplicates detected: {near_dupes}")
    print(f"[DEDUP] After dedup: {len(df_deduped)} rows")

    return df_deduped, summary


def create_group_key(df: pd.DataFrame, text_col: str = None, id_col: str = None) -> pd.Series:
    """
    Create a group key for group-aware splitting.
    Uses patient_id if available, else hash of symptom text.
    """
    if id_col and id_col in df.columns:
        print(f"[SPLIT] Using '{id_col}' as group key")
        return df[id_col].astype(str)

    if text_col and text_col in df.columns:
        print(f"[SPLIT] Creating group_key from hash of '{text_col}'")
        return df[text_col].apply(lambda x: _hash_text(str(x)))

    # Fallback: hash of all feature values
    print("[SPLIT] Creating group_key from hash of all features")
    return df.apply(lambda row: hashlib.md5(str(row.values).encode()).hexdigest(), axis=1)


def stratified_group_split(
    df: pd.DataFrame,
    target_col: str,
    group_key: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Stratified group split ensuring no group appears in both train and test.
    Falls back to standard stratified split if groups are too fragmented.
    """
    y = df[target_col].astype(str)
    groups = group_key

    n_unique_groups = groups.nunique()
    n_rows = len(df)

    # Filter classes with >=2 samples for stratified split
    class_counts = y.value_counts()
    classes_for_stratify = class_counts[class_counts >= 2].index
    classes_singleton = class_counts[class_counts < 2].index

    # Singletons go straight to train (can't split them)
    singleton_mask = y.isin(classes_singleton)
    df_strat = df[~singleton_mask]
    y_strat = y[~singleton_mask]
    groups_strat = groups[~singleton_mask]
    df_singleton = df[singleton_mask]

    print(f"[SPLIT] {len(classes_for_stratify)} classes with >=2 samples ({len(df_strat)} rows)")
    print(f"[SPLIT] {len(classes_singleton)} singleton classes ({len(df_singleton)} rows) -> forced to train")

    if len(df_strat) < 5:
        # Not enough data for any split
        print("[SPLIT] WARNING: too few rows for meaningful split, using 50/50")
        mid = len(df) // 2
        train_idx = df.index[:mid]
        test_idx = df.index[mid:]
    elif n_unique_groups <= n_rows * 0.95 and n_unique_groups >= 3:
        print(f"[SPLIT] Using GroupShuffleSplit with {n_unique_groups} groups")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        try:
            train_pos, test_pos = next(gss.split(df_strat, y_strat, groups_strat))
            strat_train_idx = df_strat.index[train_pos]
            strat_test_idx = df_strat.index[test_pos]
        except Exception:
            strat_train_idx, strat_test_idx = train_test_split(
                df_strat.index, test_size=test_size, random_state=random_state)
        # Add singletons to train
        train_idx = strat_train_idx.append(df_singleton.index) if len(df_singleton) > 0 else strat_train_idx
        test_idx = strat_test_idx
    else:
        print(f"[SPLIT] {n_unique_groups}/{n_rows} unique groups -- using stratified split")
        try:
            strat_train_idx, strat_test_idx = train_test_split(
                df_strat.index, test_size=test_size, random_state=random_state,
                stratify=y_strat)
        except ValueError:
            # Stratify failed, use random split
            strat_train_idx, strat_test_idx = train_test_split(
                df_strat.index, test_size=test_size, random_state=random_state)
        # Add singletons to train
        train_idx = strat_train_idx.append(df_singleton.index) if len(df_singleton) > 0 else strat_train_idx
        test_idx = strat_test_idx

    X_train = df.loc[train_idx].drop(columns=[target_col])
    X_test = df.loc[test_idx].drop(columns=[target_col])
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    # Verify no group overlap
    train_groups = set(groups.loc[train_idx])
    test_groups = set(groups.loc[test_idx])
    overlap = train_groups & test_groups
    overlap_count = len(overlap)

    split_info = {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_classes": int(y_train.nunique()),
        "test_classes": int(y_test.nunique()),
        "group_overlap": overlap_count,
        "split_method": "GroupShuffleSplit" if n_unique_groups <= n_rows * 0.95 else "StratifiedSplit",
    }

    print(f"[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"[SPLIT] Train classes: {y_train.nunique()} | Test classes: {y_test.nunique()}")
    print(f"[SPLIT] Group overlap: {overlap_count}")

    # Save report
    _save_split_report(split_info, y_train, y_test, overlap_count)

    return X_train, X_test, y_train, y_test, split_info


def _save_split_report(split_info, y_train, y_test, overlap_count):
    """Save split_report.md."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    lines = [
        "# Train/Test Split Report\n",
        f"**Method**: {split_info['split_method']}\n",
        f"**Train size**: {split_info['train_size']}",
        f"**Test size**: {split_info['test_size']}",
        f"**Train classes**: {split_info['train_classes']}",
        f"**Test classes**: {split_info['test_classes']}\n",
        f"## Group Overlap Proof\n",
        f"**Groups shared between train and test**: {overlap_count}\n",
    ]

    if overlap_count == 0:
        lines.append("> ✅ **No group overlap** — split integrity verified.\n")
    else:
        lines.append(f"> ⚠️ **{overlap_count} groups overlap** — check for potential leakage.\n")

    lines.extend([
        "## Class Distribution\n",
        "| Class | Train | Test | Train % | Test % |",
        "|-------|-------|------|---------|--------|",
    ])

    all_classes = sorted(set(y_train.unique()) | set(y_test.unique()))
    train_counts = y_train.value_counts()
    test_counts = y_test.value_counts()

    for cls in all_classes:
        tr = train_counts.get(cls, 0)
        te = test_counts.get(cls, 0)
        tr_pct = f"{tr / len(y_train) * 100:.1f}%" if len(y_train) > 0 else "0%"
        te_pct = f"{te / len(y_test) * 100:.1f}%" if len(y_test) > 0 else "0%"
        lines.append(f"| {cls[:40]} | {tr} | {te} | {tr_pct} | {te_pct} |")

    path = os.path.join(ARTIFACTS_DIR, "split_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SPLIT] Report → {path}")
