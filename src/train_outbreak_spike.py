"""
train_outbreak_spike.py — Outbreak spike predictor with threshold tuning.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve

warnings.filterwarnings("ignore")

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")

MOCK_REGIONS = ["North India", "South India", "East India", "West India", "Central India", "North-East India"]


def build_outbreak_timeseries(df, target_col, k=2.0, window=4):
    """Create synthetic surveillance time-series with spike labels."""
    df = df.copy()
    n = len(df)
    np.random.seed(42)
    df["region"] = np.random.choice(MOCK_REGIONS, size=n)
    df["week"] = np.random.randint(1, 53, size=n)

    agg = df.groupby(["region", "week"]).size().reset_index(name="case_count").sort_values(["region", "week"])

    spike_records = []
    for region in agg["region"].unique():
        rdf = agg[agg["region"] == region].copy().sort_values("week")
        rdf["rolling_mean"] = rdf["case_count"].rolling(window, min_periods=1).mean()
        rdf["rolling_std"] = rdf["case_count"].rolling(window, min_periods=1).std().fillna(0)
        rdf["threshold"] = rdf["rolling_mean"] + k * rdf["rolling_std"]
        rdf["next_count"] = rdf["case_count"].shift(-1)
        rdf["spike_next_week"] = (rdf["next_count"] > rdf["threshold"]).astype(int)
        rdf = rdf.dropna(subset=["next_count"])
        spike_records.append(rdf)

    ts = pd.concat(spike_records, ignore_index=True)
    print(f"[OUTBREAK] Time-series: {len(ts)} rows, spike rate: {ts['spike_next_week'].mean():.2%}")
    return ts


def _build_features(ts):
    """Engineer features for spike prediction."""
    ts = ts.copy()
    dfs = []
    for region in ts["region"].unique():
        rdf = ts[ts["region"] == region].sort_values("week").copy()
        rdf["lag_1"] = rdf["case_count"].shift(1).fillna(0)
        rdf["lag_2"] = rdf["case_count"].shift(2).fillna(0)
        rdf["lag_3"] = rdf["case_count"].shift(3).fillna(0)
        rdf["rolling_mean_3"] = rdf["case_count"].rolling(3, min_periods=1).mean()
        rdf["rolling_std_3"] = rdf["case_count"].rolling(3, min_periods=1).std().fillna(0)
        rdf["week_sin"] = np.sin(2 * np.pi * rdf["week"] / 52)
        rdf["week_cos"] = np.cos(2 * np.pi * rdf["week"] / 52)
        dfs.append(rdf)
    ts = pd.concat(dfs, ignore_index=True)
    region_dummies = pd.get_dummies(ts["region"], prefix="region", drop_first=True)
    ts = pd.concat([ts, region_dummies], axis=1)
    return ts


def _tune_threshold(model, X_val, y_val, feature_cols):
    """Find optimal threshold for F1 and for high-recall."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    try:
        y_proba = model.predict_proba(X_val[feature_cols].values)[:, 1]
    except Exception:
        return 0.5, {}

    prec_arr, rec_arr, thresholds = precision_recall_curve(y_val, y_proba)

    # Find threshold that maximizes F1
    f1_scores = []
    for t in np.arange(0.1, 0.9, 0.01):
        y_pred_t = (y_proba >= t).astype(int)
        f1 = f1_score(y_val, y_pred_t, zero_division=0)
        prec = precision_score(y_val, y_pred_t, zero_division=0)
        rec = recall_score(y_val, y_pred_t, zero_division=0)
        f1_scores.append({"threshold": round(t, 2), "f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)})

    f1_df = pd.DataFrame(f1_scores)
    if len(f1_df) == 0:
        return 0.5, {}

    best_f1_row = f1_df.loc[f1_df["f1"].idxmax()]
    best_threshold = best_f1_row["threshold"]

    # Also find high-recall threshold (recall >= 0.7, max precision)
    high_recall = f1_df[f1_df["recall"] >= 0.7]
    if len(high_recall) > 0:
        high_recall_row = high_recall.loc[high_recall["precision"].idxmax()]
    else:
        high_recall_row = best_f1_row

    report = {
        "best_f1_threshold": float(best_threshold),
        "best_f1": float(best_f1_row["f1"]),
        "best_f1_precision": float(best_f1_row["precision"]),
        "best_f1_recall": float(best_f1_row["recall"]),
        "high_recall_threshold": float(high_recall_row["threshold"]),
        "high_recall_f1": float(high_recall_row["f1"]),
        "high_recall_precision": float(high_recall_row["precision"]),
        "high_recall_recall": float(high_recall_row["recall"]),
    }

    # Save threshold report
    lines = [
        "# Outbreak Threshold Tuning Report\n",
        "## Best F1 Threshold\n",
        f"- **Threshold**: {best_threshold}",
        f"- **F1**: {best_f1_row['f1']}",
        f"- **Precision**: {best_f1_row['precision']}",
        f"- **Recall**: {best_f1_row['recall']}\n",
        "## High-Recall Threshold (Recall ≥ 0.7)\n",
        f"- **Threshold**: {high_recall_row['threshold']}",
        f"- **F1**: {high_recall_row['f1']}",
        f"- **Precision**: {high_recall_row['precision']}",
        f"- **Recall**: {high_recall_row['recall']}\n",
        "## Rationale\n",
        "For an early warning system, we prefer **high recall** to avoid missing spikes,",
        "accepting lower precision (more false alarms). The selected threshold balances",
        "detectability with actionable precision for district health officers.\n",
        "## All Thresholds\n",
        "| Threshold | F1 | Precision | Recall |",
        "|-----------|----|-----------| -------|",
    ]
    for _, row in f1_df.iterrows():
        lines.append(f"| {row['threshold']} | {row['f1']} | {row['precision']} | {row['recall']} |")

    with open(os.path.join(ARTIFACTS_DIR, "outbreak_threshold_report.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"[OUTBREAK] Threshold report saved.")

    return best_threshold, report


def train_outbreak_spike(ts, n_folds=5):
    """Train outbreak spike predictor with threshold tuning."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    ts_feat = _build_features(ts)

    feature_cols = ["case_count", "lag_1", "lag_2", "lag_3", "rolling_mean_3", "rolling_std_3", "week_sin", "week_cos"]
    region_cols = [c for c in ts_feat.columns if c.startswith("region_")]
    feature_cols += region_cols

    X = ts_feat[feature_cols].values
    y = ts_feat["spike_next_week"].values.astype(int)

    # Auto-adjust if severe imbalance
    if y.sum() < 5 or (y == 0).sum() < 5:
        print("[OUTBREAK] Adjusting spike threshold due to severe imbalance...")
        median_count = ts_feat["case_count"].median()
        y = (ts_feat["next_count"] > median_count * 1.2).astype(int).values

    # Train/val split
    try:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    except ValueError:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42)

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        "GBM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=5, random_state=42)),
        ]),
    }

    try:
        from xgboost import XGBClassifier
        spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        models["XGBoost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(n_estimators=150, max_depth=5, scale_pos_weight=spw,
                                  use_label_encoder=False, eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0)),
        ])
    except ImportError:
        pass

    min_class = min(pd.Series(y_train).value_counts())
    actual_folds = max(2, min(n_folds, min_class))
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)

    cv_results = {}
    fitted_models = {}

    print(f"\n{'='*60}")
    print(f"[OUTBREAK] Training ({len(y_train)} train, spike rate={y_train.mean():.2%}, {actual_folds}-fold CV)")
    print(f"{'='*60}")

    for name, pipe in models.items():
        print(f"  → {name}...", end=" ", flush=True)
        try:
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "f1", "accuracy"], n_jobs=1)
            auc = res["test_roc_auc"].mean()
            auc_s = res["test_roc_auc"].std()
            f1 = res["test_f1"].mean()
            cv_results[name] = {
                "roc_auc_mean": round(auc, 4), "roc_auc_std": round(auc_s, 4),
                "f1_mean": round(f1, 4), "f1_std": round(res["test_f1"].std(), 4),
                "accuracy_mean": round(res["test_accuracy"].mean(), 4),
            }
            print(f"AUC={auc:.4f}±{auc_s:.4f}  F1={f1:.4f}")
            pipe.fit(X_train, y_train)
            fitted_models[name] = pipe
        except Exception as e:
            print(f"FAILED: {e}")
            cv_results[name] = {"roc_auc_mean": 0.0, "error": str(e)}

    best_name = max([k for k in cv_results if "error" not in cv_results[k]],
                    key=lambda k: cv_results[k]["roc_auc_mean"], default="LogisticRegression")
    best_model = fitted_models.get(best_name)

    # Threshold tuning on validation set
    threshold_report = {}
    best_threshold = 0.5
    if best_model:
        joblib.dump(best_model, os.path.join(MODEL_DIR, "best_outbreak.pkl"))
        print(f"[OUTBREAK] Best: {best_name}")

        # Tune threshold
        val_df = pd.DataFrame(X_val, columns=feature_cols)
        best_threshold, threshold_report = _tune_threshold(best_model, val_df, y_val, feature_cols)
        print(f"[OUTBREAK] Best threshold: {best_threshold}")

    return best_name, best_model, cv_results, feature_cols, ts_feat, best_threshold, threshold_report
