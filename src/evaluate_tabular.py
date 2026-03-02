"""
evaluate_tabular.py — v3: Full evaluation with Top-1/Top-3, PR-AUC for outbreak, PR curve plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, log_loss,
    confusion_matrix, RocCurveDisplay, average_precision_score,
    precision_recall_curve, PrecisionRecallDisplay,
)
from sklearn.preprocessing import label_binarize

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def evaluate_model(
    model, X_test, y_test, label_encoder,
    track_name="general", cv_results=None, nested_results=None,
    symptom_cols=None, categorical_cols=None,
):
    """Full holdout evaluation. Returns metrics dict."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    X_test = X_test.copy()
    for c in (symptom_cols or []) + (categorical_cols or [])[:5]:
        if c in X_test.columns:
            X_test[c] = X_test[c].astype(str).fillna("")

    # Filter out test samples with unseen labels
    known_classes = set(label_encoder.classes_)
    seen_mask = y_test.isin(known_classes) if hasattr(y_test, 'isin') else pd.Series(y_test).isin(known_classes)
    n_dropped = (~seen_mask).sum()
    if n_dropped > 0:
        print(f"  [EVAL] Dropping {n_dropped} test samples with labels unseen in training")
        X_test = X_test.loc[seen_mask] if hasattr(X_test, 'loc') else X_test[seen_mask.values]
        y_test = y_test[seen_mask] if hasattr(y_test, 'loc') else y_test[seen_mask.values]

    if len(y_test) == 0:
        print(f"  [EVAL] WARNING: No test samples remain after filtering. Skipping evaluation.")
        return {"track": track_name, "error": "no_valid_test_samples"}

    y_true_enc = label_encoder.transform(y_test)
    y_pred_enc = model.predict(X_test)
    classes = label_encoder.classes_
    n_classes = len(classes)

    try:
        y_proba = model.predict_proba(X_test)
    except Exception:
        y_proba = None

    metrics = {
        "track": track_name,
        "accuracy": round(accuracy_score(y_true_enc, y_pred_enc), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true_enc, y_pred_enc), 4),
        "precision_macro": round(precision_score(y_true_enc, y_pred_enc, average="macro", zero_division=0), 4),
        "precision_weighted": round(precision_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true_enc, y_pred_enc, average="macro", zero_division=0), 4),
        "recall_weighted": round(recall_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true_enc, y_pred_enc, average="macro", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0), 4),
    }

    if y_proba is not None:
        try:
            if n_classes == 2:
                metrics["auc_roc"] = round(roc_auc_score(y_true_enc, y_proba[:, 1]), 4)
            else:
                y_bin = label_binarize(y_true_enc, classes=range(n_classes))
                if y_bin.shape[1] > 1:
                    metrics["auc_roc_macro"] = round(roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro"), 4)
        except Exception:
            pass
        try:
            metrics["log_loss"] = round(log_loss(y_true_enc, y_proba), 4)
        except Exception:
            pass

    # Top-1 and Top-3 accuracy
    if y_proba is not None and n_classes >= 3:
        top3_preds = np.argsort(y_proba, axis=1)[:, -3:]
        top3_correct = sum(1 for i, y in enumerate(y_true_enc) if y in top3_preds[i])
        metrics["top1_accuracy"] = metrics["accuracy"]
        metrics["top3_accuracy"] = round(top3_correct / len(y_true_enc), 4)

    # Append CV/nested results
    if cv_results:
        for k, v in cv_results.items():
            metrics[f"cv_{k}"] = v
    if nested_results:
        for k, v in nested_results.items():
            if not isinstance(v, list):
                metrics[f"nested_{k}"] = v

    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(ARTIFACTS_DIR, "metrics_tabular.csv")
    if os.path.exists(metrics_path):
        existing = pd.read_csv(metrics_path)
        existing = existing[existing.get("track", "") != track_name]
        metrics_df = pd.concat([existing, metrics_df], ignore_index=True)
    metrics_df.to_csv(metrics_path, index=False)

    # Confusion Matrix
    cm = confusion_matrix(y_true_enc, y_pred_enc)
    fig, ax = plt.subplots(figsize=(max(8, n_classes * 0.5), max(6, n_classes * 0.4)))
    show_annot = n_classes <= 20
    tick_labels = [str(c)[:25] for c in classes] if n_classes <= 25 else [str(i) for i in range(n_classes)]
    sns.heatmap(cm, annot=show_annot, fmt="d", cmap="Blues", ax=ax,
                xticklabels=tick_labels, yticklabels=tick_labels)
    ax.set_title(f"Confusion Matrix -- {track_name.title()} (Holdout)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(fontsize=6, rotation=90)
    plt.yticks(fontsize=6)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"confusion_{track_name}.png"), dpi=150)
    plt.close(fig)

    # ROC Curve
    if y_proba is not None and n_classes <= 30:
        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            if n_classes == 2:
                RocCurveDisplay.from_predictions(y_true_enc, y_proba[:, 1], ax=ax)
            else:
                y_bin = label_binarize(y_true_enc, classes=range(n_classes))
                support = np.bincount(y_true_enc, minlength=n_classes)
                top_idxs = np.argsort(support)[-5:]
                for idx in top_idxs:
                    if y_bin[:, idx].sum() > 0:
                        RocCurveDisplay.from_predictions(y_bin[:, idx], y_proba[:, idx],
                                                          name=str(classes[idx])[:20], ax=ax)
            ax.set_title(f"ROC Curve -- {track_name.title()}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
            plt.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, f"roc_{track_name}.png"), dpi=150)
            plt.close(fig)
        except Exception:
            pass

    print(f"\n[EVAL] {track_name.upper()} holdout metrics:")
    for k, v in metrics.items():
        if not k.startswith("cv_") and not k.startswith("nested_"):
            print(f"  {k}: {v}")

    return metrics


def evaluate_outbreak(model, ts_feat, feature_cols, threshold=0.5):
    """Evaluate outbreak model with PR-AUC and PR curve."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    X = ts_feat[feature_cols].values
    y = ts_feat["spike_next_week"].values.astype(int)

    try:
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    except Exception:
        y_pred = model.predict(X)
        y_proba = None

    metrics = {
        "track": "outbreak",
        "threshold": threshold,
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
    }

    if y_proba is not None:
        try:
            metrics["auc_roc"] = round(roc_auc_score(y, y_proba), 4)
        except Exception:
            pass
        try:
            metrics["pr_auc"] = round(average_precision_score(y, y_proba), 4)
        except Exception:
            pass

    pd.DataFrame([metrics]).to_csv(os.path.join(ARTIFACTS_DIR, "metrics_outbreak.csv"), index=False)

    # Confusion Matrix
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", ax=ax,
                xticklabels=["No Spike", "Spike"], yticklabels=["No Spike", "Spike"])
    ax.set_title(f"Confusion Matrix -- Outbreak (threshold={threshold})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_outbreak.png"), dpi=150)
    plt.close(fig)

    # ROC
    if y_proba is not None:
        try:
            fig, ax = plt.subplots(figsize=(7, 5))
            RocCurveDisplay.from_predictions(y, y_proba, ax=ax)
            ax.set_title("ROC Curve -- Outbreak Spike")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
            plt.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "roc_outbreak.png"), dpi=150)
            plt.close(fig)
        except Exception:
            pass

    # PR Curve
    if y_proba is not None:
        try:
            fig, ax = plt.subplots(figsize=(7, 5))
            prec, rec, _ = precision_recall_curve(y, y_proba)
            ax.plot(rec, prec, color="#E65100", linewidth=2)
            ax.fill_between(rec, prec, alpha=0.2, color="#FFB74D")
            ax.axhline(y=y.mean(), color="gray", linestyle="--", alpha=0.5,
                       label=f"Baseline (prevalence={y.mean():.2f})")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"PR Curve -- Outbreak (PR-AUC={metrics.get('pr_auc', 'N/A')})")
            ax.legend()
            plt.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "pr_curve_outbreak.png"), dpi=150)
            plt.close(fig)
            print(f"[EVAL] PR curve saved to plots/pr_curve_outbreak.png")
        except Exception:
            pass

    print(f"\n[EVAL-OUTBREAK] Metrics (threshold={threshold}):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics
