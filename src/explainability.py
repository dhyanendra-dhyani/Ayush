"""
explainability.py — Feature importance + SHAP summary.
"""

import os
import time
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def _get_feature_names(pipeline):
    try:
        ct = pipeline.named_steps.get("feat")
        if ct is not None:
            return ct.get_feature_names_out()
    except Exception:
        pass
    return None


def plot_feature_importance(model, track_name="general", top_n=25):
    """Plot feature importance. Saves to plots/feature_importance.png."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    clf = model.named_steps.get("clf")
    if clf is None:
        print("[EXPLAIN] No 'clf' step found.")
        return None

    importances = None
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_).mean(axis=0) if clf.coef_.ndim > 1 else np.abs(clf.coef_)
    else:
        print("[EXPLAIN] Model has no feature_importances_ or coef_.")
        return None

    feature_names = _get_feature_names(model)
    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"f_{i}" for i in range(len(importances))]

    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    ax.barh(range(len(idx)), importances[idx], color="#2196F3", edgecolor="#1565C0")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([str(feature_names[i])[:40] for i in idx], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance — {track_name.title()} (Top {top_n})")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[EXPLAIN] Feature importance → {path}")
    return path


def plot_shap_summary(model, X_sample, track_name="general", timeout=300):
    """SHAP summary on 300-500 rows. Saves to plots/shap_summary.png."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    try:
        import shap
    except ImportError:
        print("[EXPLAIN] SHAP not installed. Skipping.")
        return None

    clf = model.named_steps.get("clf")
    if clf is None:
        return None

    print("[EXPLAIN] Computing SHAP values (may take a few minutes)...")
    start = time.time()

    try:
        feat = model.named_steps.get("feat")
        X_t = feat.transform(X_sample) if feat else X_sample

        from scipy.sparse import issparse
        if issparse(X_t):
            X_t = X_t.toarray()

        X_t = X_t[:500]

        if hasattr(clf, "feature_importances_"):
            explainer = shap.TreeExplainer(clf)
        else:
            bg = X_t[:50]
            explainer = shap.KernelExplainer(
                clf.predict_proba if hasattr(clf, "predict_proba") else clf.predict, bg
            )

        shap_values = explainer.shap_values(X_t[:300])

        if time.time() - start > timeout:
            print(f"[EXPLAIN] SHAP timed out after {time.time()-start:.0f}s.")
            return None

        fig = plt.figure(figsize=(12, 8))
        feature_names = _get_feature_names(model)

        if isinstance(shap_values, list):
            shap_mean = np.mean([np.abs(sv) for sv in shap_values], axis=0)
            if feature_names is None or len(feature_names) != shap_mean.shape[1]:
                feature_names = [f"f_{i}" for i in range(shap_mean.shape[1])]
            mean_abs = shap_mean.mean(axis=0)
            top_idx = np.argsort(mean_abs)[-20:]
            plt.barh(range(len(top_idx)), mean_abs[top_idx], color="#FF7043")
            plt.yticks(range(len(top_idx)), [str(feature_names[i])[:35] for i in top_idx], fontsize=8)
            plt.xlabel("Mean |SHAP value|")
            plt.title(f"SHAP Feature Importance — {track_name.title()}")
        else:
            shap.summary_plot(shap_values, X_t[:300], show=False, max_display=20)

        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, "shap_summary.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[EXPLAIN] SHAP summary → {path} ({time.time()-start:.1f}s)")
        return path

    except Exception as e:
        print(f"[EXPLAIN] SHAP failed: {e}")
        return None
