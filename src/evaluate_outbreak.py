"""
evaluate_outbreak.py — Evaluation suite for the outbreak spike predictor.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, RocCurveDisplay,
    precision_score, recall_score, balanced_accuracy_score,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def evaluate_outbreak(
    model,
    ts: pd.DataFrame,
    feature_cols: list[str],
):
    """
    Evaluate outbreak spike predictor on the full dataset (small synthetic data).
    Returns metrics dict and saves plots.
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    X = ts[feature_cols].values
    y = ts["spike_next_week"].values.astype(int)

    y_pred = model.predict(X)
    try:
        y_proba = model.predict_proba(X)[:, 1]
    except Exception:
        y_proba = None

    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, zero_division=0)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y, y_pred)

    metrics = {
        "track": "outbreak",
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
    }

    if y_proba is not None:
        try:
            auc = roc_auc_score(y, y_proba)
            metrics["auc_roc"] = round(auc, 4)
        except Exception:
            metrics["auc_roc"] = "N/A"

    # Save metrics
    pd.DataFrame([metrics]).to_csv(
        os.path.join(ARTIFACTS_DIR, "metrics_outbreak.csv"), index=False
    )

    # Confusion Matrix
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", ax=ax,
                xticklabels=["No Spike", "Spike"],
                yticklabels=["No Spike", "Spike"])
    ax.set_title("Confusion Matrix — Outbreak Spike Predictor")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_outbreak.png"), dpi=150)
    plt.close(fig)

    # ROC Curve
    if y_proba is not None:
        try:
            fig, ax = plt.subplots(figsize=(7, 5))
            RocCurveDisplay.from_predictions(y, y_proba, ax=ax)
            ax.set_title("ROC Curve — Outbreak Spike Predictor")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
            plt.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "roc_outbreak.png"), dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[EVAL-OUTBREAK] ROC skipped: {e}")

    print(f"\n[EVAL-OUTBREAK] Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics
