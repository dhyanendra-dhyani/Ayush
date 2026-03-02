"""
train_lifestyle.py — Lifestyle-focus classifier with leakage-aware training.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

DEFAULT_LIFESTYLE_KEYWORDS = [
    "hypertension", "obesity", "nephrolithiasis", "urolithiasis",
    "kidney stone", "renal calculus",
]


def _build_feature_transformer(symptom_cols, numeric_cols, categorical_cols):
    transformers = []
    if symptom_cols:
        transformers.append(
            ("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True), symptom_cols[0])
        )
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    for i, col in enumerate(categorical_cols[:5]):
        transformers.append(
            (f"cat_{i}", TfidfVectorizer(max_features=100, analyzer="word"), col)
        )
    if not transformers:
        raise ValueError("No usable features for lifestyle model.")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.5)


def build_lifestyle_labels(
    df: pd.DataFrame,
    target_col: str,
    keywords: list[str] = None,
) -> tuple:
    """Build lifestyle labels: multiclass if viable, else binary."""
    kw = keywords or DEFAULT_LIFESTYLE_KEYWORDS
    pattern = "|".join(re.escape(k) for k in kw)

    df = df.copy()
    mask = df[target_col].astype(str).str.contains(pattern, case=False, na=False)

    matched = df.loc[mask, target_col].value_counts()
    viable = matched[matched >= 50]

    if len(viable) >= 3:
        df["lifestyle_label"] = np.where(mask, df[target_col].astype(str), "__other__")
        mode = "multiclass"
    elif mask.sum() >= 30:
        df["lifestyle_label"] = np.where(mask, "lifestyle", "other")
        mode = "binary"
    else:
        df["lifestyle_label"] = np.where(mask, "lifestyle", "other")
        mode = "binary-sparse"

    print(f"[LIFESTYLE] Mode: {mode}, keyword matches: {mask.sum()}/{len(df)}")
    if len(viable) > 0:
        print(f"[LIFESTYLE] Viable classes: {viable.to_dict()}")
    return df, mode


def train_lifestyle(
    df: pd.DataFrame,
    target_col: str,
    lifestyle_label_col: str,
    symptom_cols: list,
    numeric_cols: list,
    categorical_cols: list,
    lifestyle_mode: str,
    n_folds: int = 5,
):
    """Train lifestyle classifier with proper CV. Returns (best_name, best_model, cv_results, le, X_test, y_test)."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    if lifestyle_mode == "multiclass":
        df_ls = df[df[lifestyle_label_col] != "__other__"].copy()
    else:
        df_ls = df.copy()

    y = df_ls[lifestyle_label_col].astype(str)
    feature_cols = [c for c in df_ls.columns if c not in [target_col, lifestyle_label_col, "_norm_text"]]
    X = df_ls[feature_cols]

    # Ensure min 2 per class
    vc = y.value_counts()
    valid_classes = vc[vc >= 2].index
    mask = y.isin(valid_classes)
    X, y = X[mask], y[mask]

    if len(y) < 20:
        print("[LIFESTYLE] Too few samples. Skipping.")
        return None, None, {}, None, None, None

    # Stratified train/test split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    for c in symptom_cols + categorical_cols[:5]:
        if c in X_train.columns:
            X_train[c] = X_train[c].astype(str).fillna("")
            X_test[c] = X_test[c].astype(str).fillna("")

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)

    s_cols = [c for c in symptom_cols if c in X_train.columns]
    n_cols = [c for c in numeric_cols if c in X_train.columns]
    c_cols = [c for c in categorical_cols if c in X_train.columns]

    feat_transformer = _build_feature_transformer(s_cols, n_cols, c_cols)

    models = {
        "DummyBaseline": Pipeline([("feat", feat_transformer), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "LogisticRegression": Pipeline([
            ("feat", feat_transformer),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="saga", random_state=42, n_jobs=-1)),
        ]),
        "RandomForest": Pipeline([
            ("feat", feat_transformer),
            ("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("feat", feat_transformer),
            ("clf", XGBClassifier(n_estimators=150, max_depth=6, use_label_encoder=False, eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0)),
        ])
    except ImportError:
        pass

    min_class = pd.Series(y_train_enc).value_counts().min()
    actual_folds = max(2, min(n_folds, min_class))
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)

    cv_results = {}
    fitted_models = {}

    print(f"\n{'='*60}")
    print(f"[LIFESTYLE] Training ({lifestyle_mode}, {len(y_train)} train rows, {actual_folds}-fold CV)")
    print(f"{'='*60}")

    for name, pipe in models.items():
        print(f"  → {name}...", end=" ", flush=True)
        try:
            res = cross_validate(pipe, X_train, y_train_enc, cv=cv,
                                 scoring=["f1_macro", "f1_weighted", "accuracy"], n_jobs=1)
            f1m = res["test_f1_macro"].mean()
            f1s = res["test_f1_macro"].std()
            cv_results[name] = {
                "f1_macro_mean": round(f1m, 4), "f1_macro_std": round(f1s, 4),
                "f1_weighted_mean": round(res["test_f1_weighted"].mean(), 4),
                "accuracy_mean": round(res["test_accuracy"].mean(), 4),
            }
            print(f"F1-macro={f1m:.4f}±{f1s:.4f}")
            pipe.fit(X_train, y_train_enc)
            fitted_models[name] = pipe
        except Exception as e:
            print(f"FAILED: {e}")
            cv_results[name] = {"f1_macro_mean": 0.0, "error": str(e)}

    best_name = max([k for k in cv_results if "error" not in cv_results[k]],
                    key=lambda k: cv_results[k]["f1_macro_mean"], default="DummyBaseline")
    best_model = fitted_models.get(best_name)

    if best_model:
        joblib.dump(best_model, os.path.join(MODEL_DIR, "best_lifestyle.pkl"))
        joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder_lifestyle.pkl"))
        print(f"[LIFESTYLE] Best: {best_name}")

    return best_name, best_model, cv_results, le, X_test, y_test
