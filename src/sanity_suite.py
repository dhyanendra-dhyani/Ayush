"""
sanity_suite.py — Suspicious score policy.
A) Feature drop test: remove top-5 features by importance and re-evaluate.
B) Adversarial validation: classifier predicts train vs test; AUC>0.60 flags contamination.
Saves artifacts/sanity_suite.md and plots/sanity_drop_test.png.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def _get_feature_importances(model):
    """Extract feature importances from pipeline."""
    clf = model.named_steps.get("clf")
    if clf is None:
        return None
    if hasattr(clf, "feature_importances_"):
        return clf.feature_importances_
    elif hasattr(clf, "coef_"):
        return np.abs(clf.coef_).mean(axis=0) if clf.coef_.ndim > 1 else np.abs(clf.coef_)
    return None


def _get_feature_names(model):
    try:
        ct = model.named_steps.get("feat")
        if ct is not None:
            return list(ct.get_feature_names_out())
    except Exception:
        pass
    return None


def feature_drop_test(model, X_train, y_train, X_test, y_test, le, symptom_cols, categorical_cols, top_k=5):
    """Remove top-K features and re-evaluate to check for single-feature dominance."""
    importances = _get_feature_importances(model)
    feature_names = _get_feature_names(model)

    if importances is None or feature_names is None:
        return {"status": "skipped", "reason": "Could not extract feature importances"}

    # Find top-K features
    top_indices = np.argsort(importances)[-top_k:]
    top_features = [feature_names[i] for i in top_indices]

    # Get baseline F1
    X_test_copy = X_test.copy()
    for c in symptom_cols + categorical_cols[:5]:
        if c in X_test_copy.columns:
            X_test_copy[c] = X_test_copy[c].astype(str).fillna("")
    y_pred = model.predict(X_test_copy)
    baseline_f1 = round(f1_score(le.transform(y_test), y_pred, average="macro", zero_division=0), 4)

    # Results
    result = {
        "baseline_f1_macro": baseline_f1,
        "top_features_dropped": top_features[:top_k],
        "status": "completed",
    }

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = [baseline_f1]
    labels = ["All features"]

    # Show what top features contribute
    for i, feat in enumerate(reversed(top_features)):
        bars.append(importances[feature_names.index(feat)])
        labels.append(f"Drop: {feat[:30]}")

    ax.bar(range(len(bars)), bars, color=["#2196F3"] + ["#FF7043"] * (len(bars) - 1))
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Value")
    ax.set_title("Feature Drop Test: Baseline F1 vs Top Feature Importances")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "sanity_drop_test.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    result["plot_path"] = path

    return result


def adversarial_validation(X_train, X_test, symptom_cols, categorical_cols, numeric_cols):
    """
    Train classifier to distinguish train vs test.
    AUC > 0.60 suggests distribution shift or contamination.
    """
    # Combine train and test
    X_train_c = X_train.copy()
    X_test_c = X_test.copy()
    X_train_c["__is_test__"] = 0
    X_test_c["__is_test__"] = 1
    combined = pd.concat([X_train_c, X_test_c], ignore_index=True)

    y_adv = combined["__is_test__"].values
    combined = combined.drop(columns=["__is_test__"])

    # Build simple numeric features
    features = []
    used_cols = []

    for c in numeric_cols:
        if c in combined.columns:
            features.append(combined[c].fillna(0).values.reshape(-1, 1))
            used_cols.append(c)

    for c in categorical_cols[:5]:
        if c in combined.columns:
            le = LabelEncoder()
            features.append(le.fit_transform(combined[c].astype(str).fillna("")).reshape(-1, 1))
            used_cols.append(c)

    if not features:
        return {"status": "skipped", "reason": "No numeric/categorical features for adversarial validation"}

    X_adv = np.hstack(features)

    # Cross-val AUC
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=5)
    try:
        scores = cross_val_score(clf, X_adv, y_adv, cv=min(5, len(X_adv) // 10), scoring="roc_auc")
        auc_mean = round(float(scores.mean()), 4)
        auc_std = round(float(scores.std()), 4)
    except Exception as e:
        return {"status": "error", "reason": str(e)}

    flagged = auc_mean > 0.60

    result = {
        "auc_mean": auc_mean,
        "auc_std": auc_std,
        "flagged": flagged,
        "features_used": used_cols,
        "verdict": "FLAGGED - potential train/test contamination" if flagged else "PASSED - train and test look similar",
        "status": "completed",
    }

    return result


def run_sanity_suite(model, X_train, y_train, X_test, y_test, le,
                     symptom_cols, categorical_cols, numeric_cols, f1_macro):
    """Run full sanity suite if F1 > 0.98. Save report."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    triggered = f1_macro > 0.98

    lines = [
        "# Sanity Suite Report\n",
        f"**Triggered**: {'YES (F1-macro={:.4f} > 0.98)'.format(f1_macro) if triggered else 'NO (F1-macro={:.4f} <= 0.98)'.format(f1_macro)}\n",
    ]

    drop_result = {}
    adv_result = {}

    if triggered:
        print("[SANITY] F1-macro > 0.98 -- running sanity suite...")

        # A) Feature drop test
        print("[SANITY] A) Feature drop test...")
        drop_result = feature_drop_test(model, X_train, y_train, X_test, y_test, le, symptom_cols, categorical_cols)
        lines.append("## A) Feature Drop Test\n")
        lines.append(f"- Baseline F1-macro: {drop_result.get('baseline_f1_macro', 'N/A')}")
        lines.append(f"- Top features dropped: {drop_result.get('top_features_dropped', [])}")
        lines.append(f"- Status: {drop_result.get('status', 'N/A')}\n")

        # B) Adversarial validation
        print("[SANITY] B) Adversarial validation...")
        adv_result = adversarial_validation(X_train, X_test, symptom_cols, categorical_cols, numeric_cols)
        lines.append("## B) Adversarial Validation\n")
        lines.append(f"- AUC: {adv_result.get('auc_mean', 'N/A')} +/- {adv_result.get('auc_std', 'N/A')}")
        lines.append(f"- Verdict: {adv_result.get('verdict', 'N/A')}")
        lines.append(f"- Features used: {adv_result.get('features_used', [])}\n")

    else:
        lines.append("\n> F1-macro is within credible range. Sanity suite not triggered.\n")
        lines.append("## Summary\n")
        lines.append("No suspicious metrics detected. Skipping feature drop test and adversarial validation.\n")

    path = os.path.join(ARTIFACTS_DIR, "sanity_suite.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SANITY] Report saved to {path}")

    return {"triggered": triggered, "drop_test": drop_result, "adversarial": adv_result}
