"""
train_general_disease.py — v3: Nested CV + GroupKFold + Top-1/Top-3 accuracy.

For real Kaggle data (446 rows, 367 diseases), we adapt:
- Top-N limited to classes with >= min_samples_per_class
- GroupKFold using symptom text hash to prevent near-duplicate leakage
- Nested CV for unbiased generalization estimate
- Top-1 and Top-3 accuracy for doctor-relevant metrics
"""

import os
import hashlib
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, accuracy_score

warnings.filterwarnings("ignore")

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def _build_feature_transformer(symptom_cols, numeric_cols, categorical_cols):
    transformers = []
    if symptom_cols:
        transformers.append(
            ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True), symptom_cols[0])
        )
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    for i, col in enumerate(categorical_cols[:5]):
        transformers.append(
            (f"cat_{i}", TfidfVectorizer(max_features=200, analyzer="word"), col)
        )
    if not transformers:
        raise ValueError("No usable features found after leakage guard.")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.5)


def _compute_group_keys(X, symptom_cols):
    """Hash normalized symptom text for GroupKFold."""
    if symptom_cols and symptom_cols[0] in X.columns:
        col = symptom_cols[0]
        return X[col].astype(str).str.lower().str.strip().apply(
            lambda s: hashlib.md5(s.encode()).hexdigest()[:12]
        )
    return pd.Series(range(len(X)), index=X.index).astype(str)


def _top_k_accuracy(model, X, y_enc, k=3):
    """Compute Top-K accuracy using predict_proba."""
    try:
        proba = model.predict_proba(X)
        top_k_preds = np.argsort(proba, axis=1)[:, -k:]
        correct = sum(1 for i, y in enumerate(y_enc) if y in top_k_preds[i])
        return round(correct / len(y_enc), 4)
    except Exception:
        return None


def _plot_top_k_accuracy(top1, top3, n_classes, track_name="general"):
    """Bar chart of Top-1 vs Top-3 accuracy."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = [top1, top3]
    bar_labels = ["Top-1", "Top-3"]
    colors = ["#1976D2", "#43A047"]
    ax.bar(bar_labels, bars, color=colors, edgecolor="#333", width=0.5)
    for i, v in enumerate(bars):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Top-1 vs Top-3 Accuracy -- {track_name.title()} ({n_classes} classes)")
    ax.axhline(y=1.0/n_classes, color="red", linestyle="--", alpha=0.5, label=f"Random guess ({1.0/n_classes:.1%})")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "top3_accuracy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[TOP-K] Plot saved to {path}")


def nested_cv(X, y_enc, groups, symptom_cols, numeric_cols, categorical_cols,
              outer_folds=5, inner_folds=3, use_groups=False):
    """
    Nested CV: outer loop = unbiased estimate, inner loop = model selection.
    Returns outer-CV F1-macro mean+/-std.
    """
    from sklearn.model_selection import KFold
    outer_scores = []

    # Determine CV strategy — be conservative with sparse data
    min_class = pd.Series(y_enc).value_counts().min()
    actual_outer = min(outer_folds, min_class)
    actual_outer = max(2, actual_outer)

    n_unique_groups = groups.nunique() if isinstance(groups, pd.Series) else len(set(groups))
    use_group_cv = use_groups and n_unique_groups < len(X) * 0.95 and n_unique_groups >= actual_outer

    try:
        if use_group_cv:
            outer_cv = GroupKFold(n_splits=min(actual_outer, n_unique_groups))
            split_iter = list(outer_cv.split(X, y_enc, groups))
            print(f"[NESTED-CV] Using GroupKFold (outer={len(split_iter)})")
        else:
            outer_cv = StratifiedKFold(n_splits=actual_outer, shuffle=True, random_state=42)
            split_iter = list(outer_cv.split(X, y_enc))
            print(f"[NESTED-CV] Using StratifiedKFold (outer={actual_outer})")
    except ValueError:
        # Fallback to simple KFold if stratified fails
        outer_cv = KFold(n_splits=min(actual_outer, len(X) // 5), shuffle=True, random_state=42)
        split_iter = list(outer_cv.split(X))
        print(f"[NESTED-CV] Fallback to KFold (outer={len(split_iter)})")

    for fold_i, (train_idx, test_idx) in enumerate(split_iter):
        if isinstance(X, pd.DataFrame):
            X_outer_train = X.iloc[train_idx].copy()
            X_outer_test = X.iloc[test_idx].copy()
        else:
            X_outer_train = X[train_idx]
            X_outer_test = X[test_idx]
        y_outer_train = y_enc[train_idx] if isinstance(y_enc, np.ndarray) else np.array(y_enc)[train_idx]
        y_outer_test = y_enc[test_idx] if isinstance(y_enc, np.ndarray) else np.array(y_enc)[test_idx]

        # Filter test labels to only those seen in training
        train_classes = set(y_outer_train)
        test_mask = np.array([y in train_classes for y in y_outer_test])
        if test_mask.sum() == 0:
            print(f"  Fold {fold_i+1}: no overlapping classes, skipping")
            continue
        if isinstance(X_outer_test, pd.DataFrame):
            X_outer_test = X_outer_test.iloc[test_mask]
        else:
            X_outer_test = X_outer_test[test_mask]
        y_outer_test = y_outer_test[test_mask]

        # Ensure text columns are string
        for c in symptom_cols + categorical_cols[:5]:
            if isinstance(X_outer_train, pd.DataFrame) and c in X_outer_train.columns:
                X_outer_train[c] = X_outer_train[c].astype(str).fillna("")
                X_outer_test[c] = X_outer_test[c].astype(str).fillna("")

        # Inner: just try 2-3 models and pick best (no inner CV for small data)
        feat = _build_feature_transformer(symptom_cols, numeric_cols, categorical_cols)

        candidates = {
            "LogReg": Pipeline([("feat", feat), ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced", solver="saga", C=1.0, random_state=42, n_jobs=-1))]),
            "RF": Pipeline([("feat", feat), ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1, max_depth=20))]),
        }

        try:
            from xgboost import XGBClassifier
            candidates["XGB"] = Pipeline([("feat", feat), ("clf", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1, use_label_encoder=False,
                eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0))])
        except ImportError:
            pass

        # Inner CV only if enough samples
        inner_folds_actual = max(2, min(inner_folds, pd.Series(y_outer_train).value_counts().min()))
        best_inner_name = "LogReg"
        best_inner_score = -1

        for name, pipe in candidates.items():
            try:
                inner_cv_obj = StratifiedKFold(n_splits=inner_folds_actual, shuffle=True, random_state=42)
                inner_scores = cross_validate(pipe, X_outer_train, y_outer_train,
                                              cv=inner_cv_obj, scoring="f1_macro", n_jobs=1)
                mean_f1 = inner_scores["test_score"].mean()
                if mean_f1 > best_inner_score:
                    best_inner_score = mean_f1
                    best_inner_name = name
            except Exception:
                # If inner CV fails, just fit and evaluate directly
                pass

        # Train best on outer train, evaluate on outer test
        best_pipe = candidates[best_inner_name]
        try:
            best_pipe.fit(X_outer_train, y_outer_train)
            y_pred = best_pipe.predict(X_outer_test)
            f1 = f1_score(y_outer_test, y_pred, average="macro", zero_division=0)
            outer_scores.append(f1)
            print(f"  Fold {fold_i+1}/{len(split_iter)}: best={best_inner_name}, outer-F1={f1:.4f}")
        except Exception as e:
            print(f"  Fold {fold_i+1} failed: {e}")

    mean_f1 = round(float(np.mean(outer_scores)), 4) if outer_scores else 0.0
    std_f1 = round(float(np.std(outer_scores)), 4) if outer_scores else 0.0
    print(f"\n[NESTED-CV] Outer-CV F1-macro: {mean_f1} +/- {std_f1}")
    return mean_f1, std_f1, outer_scores


def train_general_disease(
    X_train, y_train, symptom_cols, numeric_cols, categorical_cols,
    n_folds=5, run_nested=True,
):
    """
    Train general disease classifier. With nested CV for unbiased estimate and
    standard CV for final model selection.
    Returns (best_name, best_model, cv_results, le, nested_results).
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train = X_train.copy()
    for c in symptom_cols + categorical_cols[:5]:
        if c in X_train.columns:
            X_train[c] = X_train[c].astype(str).fillna("")

    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)

    groups = _compute_group_keys(X_train, symptom_cols)

    # --- Nested CV (unbiased estimate) ---
    nested_results = {}
    if run_nested:
        print(f"\n{'='*60}")
        print(f"[GENERAL] Nested CV (unbiased generalization estimate)")
        print(f"[GENERAL] Classes: {len(le.classes_)}, Train size: {len(X_train)}")
        print(f"{'='*60}")

        n_mean, n_std, n_scores = nested_cv(
            X_train, y_enc, groups, symptom_cols, numeric_cols, categorical_cols,
            outer_folds=5, inner_folds=3, use_groups=True,
        )
        nested_results = {
            "outer_cv_f1_macro_mean": n_mean,
            "outer_cv_f1_macro_std": n_std,
            "outer_fold_scores": [round(s, 4) for s in n_scores],
        }

    # --- Standard CV for model selection ---
    feat_transformer = _build_feature_transformer(symptom_cols, numeric_cols, categorical_cols)

    models = {
        "DummyBaseline": Pipeline([
            ("feat", feat_transformer),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "LogisticRegression": Pipeline([
            ("feat", feat_transformer),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced", solver="saga",
                C=1.0, random_state=42, n_jobs=-1,
            )),
        ]),
        "RandomForest": Pipeline([
            ("feat", feat_transformer),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=42, n_jobs=-1, max_depth=20,
            )),
        ]),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("feat", feat_transformer),
            ("clf", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                use_label_encoder=False, eval_metric="mlogloss",
                random_state=42, n_jobs=-1, verbosity=0,
            )),
        ])
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = Pipeline([
            ("feat", feat_transformer),
            ("clf", LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
            )),
        ])
    except ImportError:
        pass

    # Adaptive fold count
    min_class_count = pd.Series(y_enc).value_counts().min()
    actual_folds = min(n_folds, min_class_count)
    actual_folds = max(2, actual_folds)

    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)
    scoring = ["f1_macro", "f1_weighted", "accuracy", "balanced_accuracy"]

    cv_results = {}
    fitted_models = {}

    print(f"\n{'='*60}")
    print(f"[GENERAL] {len(models)} models, {actual_folds}-fold Stratified CV (model selection)")
    print(f"{'='*60}")

    for name, pipe in models.items():
        print(f"\n  > {name}...", end=" ", flush=True)
        try:
            res = cross_validate(pipe, X_train, y_enc, cv=cv, scoring=scoring,
                                 return_train_score=False, n_jobs=1)
            cv_results[name] = {
                "f1_macro_mean": round(res["test_f1_macro"].mean(), 4),
                "f1_macro_std": round(res["test_f1_macro"].std(), 4),
                "f1_weighted_mean": round(res["test_f1_weighted"].mean(), 4),
                "f1_weighted_std": round(res["test_f1_weighted"].std(), 4),
                "accuracy_mean": round(res["test_accuracy"].mean(), 4),
                "accuracy_std": round(res["test_accuracy"].std(), 4),
                "balanced_accuracy_mean": round(res["test_balanced_accuracy"].mean(), 4),
                "balanced_accuracy_std": round(res["test_balanced_accuracy"].std(), 4),
            }
            f1m = cv_results[name]["f1_macro_mean"]
            f1s = cv_results[name]["f1_macro_std"]
            print(f"F1-macro={f1m:.4f}+/-{f1s:.4f}")

            pipe.fit(X_train, y_enc)
            fitted_models[name] = pipe
        except Exception as e:
            print(f"FAILED: {e}")
            cv_results[name] = {"f1_macro_mean": 0.0, "f1_macro_std": 0.0, "error": str(e)}

    # Select best
    valid = [k for k in cv_results if "error" not in cv_results[k]]
    best_name = max(valid, key=lambda k: cv_results[k]["f1_macro_mean"], default="DummyBaseline")
    best_model = fitted_models.get(best_name)

    if best_model:
        joblib.dump(best_model, os.path.join(MODEL_DIR, "best_general_disease.pkl"))
        joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder_general.pkl"))
        print(f"\n[GENERAL] Selected: {best_name} (CV F1={cv_results[best_name]['f1_macro_mean']:.4f})")

    return best_name, best_model, cv_results, le, fitted_models, nested_results


def compute_topk_metrics(model, X_test, y_test, le, symptom_cols, categorical_cols, n_classes):
    """Compute Top-1 and Top-3 accuracy on holdout."""
    X_test = X_test.copy()
    for c in symptom_cols + categorical_cols[:5]:
        if c in X_test.columns:
            X_test[c] = X_test[c].astype(str).fillna("")

    # Filter unseen labels
    known = set(le.classes_)
    mask = y_test.isin(known) if hasattr(y_test, 'isin') else pd.Series(y_test).isin(known)
    if (~mask).sum() > 0:
        X_test = X_test.loc[mask] if hasattr(X_test, 'loc') else X_test[mask.values]
        y_test = y_test[mask] if hasattr(y_test, 'loc') else y_test[mask.values]

    if len(y_test) == 0:
        return {"top1_accuracy": None, "top3_accuracy": None}

    y_test_enc = le.transform(y_test)
    top1 = _top_k_accuracy(model, X_test, y_test_enc, k=1)
    top3 = _top_k_accuracy(model, X_test, y_test_enc, k=min(3, n_classes))

    if top1 is not None and top3 is not None:
        _plot_top_k_accuracy(top1, top3, n_classes)

    return {"top1_accuracy": top1, "top3_accuracy": top3}
