"""
run_all.py — AI WIN PACK v3: Jury-proof pipeline with real Kaggle data.

Features:
- 3-layer leakage guard
- Deduplication + group-aware split + duplicate audit
- Nested CV for unbiased generalization estimate
- GroupKFold via symptom hash
- Top-1 / Top-3 accuracy
- Sanity suite: feature drop test + adversarial validation
- Outbreak threshold tuning with PR-AUC + PR curve
- PPT-safe reporting

Usage:
    $env:PYTHONUTF8="1"
    python run_all.py --csv_path "archive/AyurGenixAI_Dataset.csv" --top_n 35
"""

import os
import sys

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import time
import hashlib
import argparse
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
PLOTS_DIR = os.path.join(ROOT, "plots")
MODELS_DIR = os.path.join(ROOT, "models")


def _save_duplicate_audit(df, dedup_summary, text_col, group_counts, split_info):
    """Save artifacts/duplicate_audit.md."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    lines = [
        "# Duplicate Audit Report\n",
        "## Deduplication Summary\n",
        f"- **Original rows**: {dedup_summary.get('n_original', 'N/A')}",
        f"- **Exact duplicates removed**: {dedup_summary.get('exact_duplicates', 0)}",
        f"- **Near-duplicates detected**: {dedup_summary.get('near_duplicates', 0)}",
        f"- **Rows after dedup**: {dedup_summary.get('n_after_dedup', 'N/A')}\n",
        "## Group Key Analysis\n",
        f"- **Group key column**: hash(normalized `{text_col}`)" if text_col else "- **Group key column**: row index hash",
        f"- **Unique groups**: {group_counts.get('n_unique_groups', 'N/A')}",
        f"- **Rows per group (mean)**: {group_counts.get('mean_per_group', 'N/A')}",
        f"- **Duplicate groups (>1 row)**: {group_counts.get('dup_groups', 'N/A')}\n",
        "## Split Integrity\n",
        f"- **Split method**: {split_info.get('split_method', 'N/A')}",
        f"- **Train size**: {split_info.get('train_size', 'N/A')}",
        f"- **Test size**: {split_info.get('test_size', 'N/A')}",
        f"- **Group overlap**: {split_info.get('group_overlap', 'N/A')}\n",
    ]
    if split_info.get("group_overlap", 0) == 0:
        lines.append("> PASSED: No group overlap between train and test.\n")
    else:
        lines.append(f"> WARNING: {split_info['group_overlap']} groups overlap.\n")

    path = os.path.join(ARTIFACTS_DIR, "duplicate_audit.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[AUDIT] Duplicate audit saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="AI WIN PACK v3 -- Jury-Proof")
    parser.add_argument("--top_n", type=int, default=35,
                        help="Top-N disease classes (default 35; uses max viable if fewer)")
    parser.add_argument("--lifestyle_keywords", type=str,
                        default="hypertension,obesity,nephrolithiasis,urolithiasis,kidney stone,renal calculus")
    parser.add_argument("--csv_path", type=str, default=None)
    parser.add_argument("--skip_bhashabench", action="store_true")
    parser.add_argument("--mi_threshold", type=float, default=0.90)
    parser.add_argument("--min_samples_per_class", type=int, default=3,
                        help="Minimum samples per class to include in training")
    args = parser.parse_args()

    lifestyle_kw = [k.strip() for k in args.lifestyle_keywords.split(",")]
    for d in [ARTIFACTS_DIR, PLOTS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)

    # Clean old metrics
    for f in ["metrics_tabular.csv", "metrics_outbreak.csv"]:
        p = os.path.join(ARTIFACTS_DIR, f)
        if os.path.exists(p):
            os.remove(p)

    total_start = time.time()
    results = {}

    # ============================================================
    # STEP 1: Load Real Kaggle Data
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 1/10: Loading Real Kaggle AyurGenixAI Dataset")
    print("=" * 70)
    from load_data_kaggle import load_dataset
    df = load_dataset(args.csv_path)
    print(f"  Real data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Disease unique: {df.iloc[:, 0].nunique() if len(df.columns) > 0 else 'N/A'}")

    # ============================================================
    # STEP 2: Schema Detection
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 2/10: Schema Detection")
    print("=" * 70)
    from schema_detect import detect_schema
    schema = detect_schema(df)

    if not schema["target_col"]:
        print("[FATAL] Could not detect target column.")
        sys.exit(1)

    target_col = schema["target_col"]
    print(f"  Target: {target_col}")

    # ============================================================
    # STEP 3: Leakage Guard
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 3/10: Leakage Guard (3 Detectors)")
    print("=" * 70)
    from leakage_guard import run_leakage_guard
    df_clean, leakage_report = run_leakage_guard(df, target_col, mi_threshold=args.mi_threshold)

    remaining_cols = [c for c in df_clean.columns if c != target_col]
    symptom_cols = [c for c in schema["symptom_cols"] if c in remaining_cols]
    numeric_cols = [c for c in schema["numeric_cols"] if c in remaining_cols]
    categorical_cols = [c for c in schema["categorical_cols"] if c in remaining_cols]

    # Add remaining object columns as categoricals
    for c in remaining_cols:
        if df_clean[c].dtype == object and c not in symptom_cols and c not in categorical_cols:
            categorical_cols.append(c)

    print(f"\n[FEATURES] Symptom text: {symptom_cols}")
    print(f"[FEATURES] Numeric: {numeric_cols}")
    print(f"[FEATURES] Categorical: {categorical_cols}")

    # ============================================================
    # STEP 4: Deduplication + Group-Aware Split + Audit
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 4/10: Deduplication + Split + Audit")
    print("=" * 70)
    from dedup_split import detect_duplicates, create_group_key, stratified_group_split
    from preprocess import handle_missing
    import pandas as pd

    text_col = symptom_cols[0] if symptom_cols else None
    df_clean, dedup_summary = detect_duplicates(df_clean, text_col=text_col)
    df_clean = handle_missing(df_clean)

    # Determine viable Top-N
    counts = df_clean[target_col].value_counts()
    viable = counts[counts >= args.min_samples_per_class]
    actual_top_n = min(args.top_n, len(viable))

    if actual_top_n < args.top_n:
        print(f"[PREP] Only {len(viable)} classes have >= {args.min_samples_per_class} samples")
        print(f"[PREP] Using Top-{actual_top_n} instead of requested Top-{args.top_n}")
    else:
        print(f"[PREP] Using Top-{actual_top_n} classes")

    top_classes = viable.head(actual_top_n).index.tolist()
    df_filtered = df_clean[df_clean[target_col].isin(top_classes)].copy()
    print(f"[PREP] Filtered: {len(df_filtered)} rows, {df_filtered[target_col].nunique()} classes")

    # Group key
    group_key = create_group_key(df_filtered, text_col=text_col)

    # Group stats for audit
    g_counts = group_key.value_counts()
    group_counts = {
        "n_unique_groups": int(group_key.nunique()),
        "mean_per_group": round(float(g_counts.mean()), 2),
        "dup_groups": int((g_counts > 1).sum()),
    }

    # Split
    X_train, X_test, y_train, y_test, split_info = stratified_group_split(
        df_filtered, target_col, group_key, test_size=0.2
    )

    # Save audit
    _save_duplicate_audit(df, dedup_summary, text_col, group_counts, split_info)

    # ============================================================
    # STEP 5: Track A — General Disease (Nested CV + Model Selection)
    # ============================================================
    print("\n" + "=" * 70)
    print(f"  STEP 5/10: Track A -- General Disease (Nested CV, Top-{actual_top_n})")
    print("=" * 70)
    from train_general_disease import train_general_disease, compute_topk_metrics

    s_cols = [c for c in symptom_cols if c in X_train.columns]
    n_cols = [c for c in numeric_cols if c in X_train.columns]
    c_cols = [c for c in categorical_cols if c in X_train.columns]

    best_gen_name, best_gen_model, gen_cv, gen_le, gen_all, nested_results = \
        train_general_disease(X_train.copy(), y_train.copy(), s_cols, n_cols, c_cols,
                              n_folds=5, run_nested=True)

    results["general"] = {
        "best_model": best_gen_name,
        "cv_results": gen_cv,
        "nested_results": nested_results,
        "n_classes": actual_top_n,
    }

    # Holdout evaluation
    from evaluate_tabular import evaluate_model
    if best_gen_model:
        gen_metrics = evaluate_model(
            best_gen_model, X_test.copy(), y_test.copy(), gen_le,
            track_name="general",
            cv_results=gen_cv.get(best_gen_name, {}),
            nested_results=nested_results,
            symptom_cols=s_cols, categorical_cols=c_cols,
        )
        results["general"]["holdout_metrics"] = gen_metrics

        # Top-1/Top-3 accuracy
        topk = compute_topk_metrics(best_gen_model, X_test.copy(), y_test.copy(),
                                    gen_le, s_cols, c_cols, actual_top_n)
        results["general"]["topk"] = topk

    # ============================================================
    # STEP 6: Sanity Suite
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 6/10: Sanity Suite")
    print("=" * 70)
    from sanity_suite import run_sanity_suite

    primary_f1 = nested_results.get("outer_cv_f1_macro_mean", gen_metrics.get("f1_macro", 0))
    sanity_result = run_sanity_suite(
        best_gen_model, X_train.copy(), y_train.copy(), X_test.copy(), y_test.copy(),
        gen_le, s_cols, c_cols, n_cols, primary_f1,
    )
    results["sanity"] = sanity_result

    # ============================================================
    # STEP 7: Track A — Lifestyle Classifier
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 7/10: Track A -- Lifestyle Classifier")
    print("=" * 70)
    from train_lifestyle import build_lifestyle_labels, train_lifestyle

    df_ls, ls_mode = build_lifestyle_labels(df_clean, target_col, lifestyle_kw)

    best_ls_name, best_ls_model, ls_cv, ls_le, X_ls_test, y_ls_test = train_lifestyle(
        df_ls.copy(), target_col, "lifestyle_label",
        symptom_cols=[c for c in symptom_cols if c in df_ls.columns],
        numeric_cols=[c for c in numeric_cols if c in df_ls.columns],
        categorical_cols=[c for c in categorical_cols if c in df_ls.columns],
        lifestyle_mode=ls_mode,
    )
    results["lifestyle"] = {"best_model": best_ls_name, "cv_results": ls_cv, "mode": ls_mode}

    if best_ls_model and ls_le and X_ls_test is not None:
        ls_metrics = evaluate_model(
            best_ls_model, X_ls_test, y_ls_test, ls_le,
            track_name="lifestyle",
            cv_results=ls_cv.get(best_ls_name, {}),
            symptom_cols=[c for c in symptom_cols if c in X_ls_test.columns],
            categorical_cols=[c for c in categorical_cols if c in X_ls_test.columns],
        )
        results["lifestyle"]["holdout_metrics"] = ls_metrics

    # ============================================================
    # STEP 8: Outbreak Spike + Threshold Tuning + PR-AUC
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 8/10: Outbreak Spike Predictor + Threshold Tuning")
    print("=" * 70)
    from train_outbreak_spike import build_outbreak_timeseries, train_outbreak_spike
    from evaluate_tabular import evaluate_outbreak

    outbreak_ts = build_outbreak_timeseries(df_clean, target_col)
    best_ob_name, best_ob_model, ob_cv, ob_fcols, ob_ts_feat, ob_threshold, ob_thresh_report = \
        train_outbreak_spike(outbreak_ts)

    results["outbreak"] = {
        "best_model": best_ob_name, "cv_results": ob_cv,
        "threshold": ob_threshold, "threshold_report": ob_thresh_report,
    }

    if best_ob_model:
        ob_metrics = evaluate_outbreak(best_ob_model, ob_ts_feat, ob_fcols, threshold=ob_threshold)
        results["outbreak"]["holdout_metrics"] = ob_metrics

    # ============================================================
    # STEP 9: Explainability + Latency
    # ============================================================
    print("\n" + "=" * 70)
    print("  STEP 9/10: Explainability & Latency")
    print("=" * 70)
    from explainability import plot_feature_importance, plot_shap_summary
    from latency import measure_latency, save_latency_results

    if best_gen_model:
        plot_feature_importance(best_gen_model, track_name="general")
        X_shap = X_train.head(500).copy()
        for c in s_cols + c_cols:
            if c in X_shap.columns:
                X_shap[c] = X_shap[c].astype(str).fillna("")
        plot_shap_summary(best_gen_model, X_shap, track_name="general", timeout=180)

    latency_results = []
    if best_gen_model:
        x_copy = X_test.copy()
        for c in x_copy.columns:
            if x_copy[c].dtype == object:
                x_copy[c] = x_copy[c].astype(str).fillna("")
        lat = measure_latency(best_gen_model, x_copy, "general_disease", n_rows=min(1000, len(x_copy)))
        latency_results.append(lat)
    if best_ob_model and ob_fcols:
        ob_X = ob_ts_feat[ob_fcols]
        lat = measure_latency(best_ob_model, ob_X, "outbreak_spike", n_rows=min(1000, len(ob_X)))
        latency_results.append(lat)
    if latency_results:
        save_latency_results(latency_results)

    # RAG groundwork
    print("\n  --- RAG Groundwork ---")
    from rag_build_index import build_index
    from rag_retrieve import load_index, generate_demo_examples
    rag_index, _ = build_index()
    if rag_index:
        generate_demo_examples(rag_index)

    # ============================================================
    # STEP 10: BhashaBench
    # ============================================================
    if not args.skip_bhashabench:
        print("\n" + "=" * 70)
        print("  STEP 10/10: BhashaBench-Ayur QA")
        print("=" * 70)
        from eval_bhashabench import evaluate_bhashabench
        bb_metrics = evaluate_bhashabench(max_rows=2000)
        results["bhashabench"] = bb_metrics
    else:
        print("\n[SKIP] BhashaBench.")
        results["bhashabench"] = {"skipped": True}

    # ============================================================
    # Save best_models.json
    # ============================================================
    gen_h = results.get("general", {}).get("holdout_metrics", {})
    ls_h = results.get("lifestyle", {}).get("holdout_metrics", {})
    ob_h = results.get("outbreak", {}).get("holdout_metrics", {})

    best_models_info = {
        "output_a_general": {
            "model": results.get("general", {}).get("best_model", "N/A"),
            "n_classes": results.get("general", {}).get("n_classes", "N/A"),
            "nested_cv": nested_results,
            "cv_best": gen_cv.get(results.get("general", {}).get("best_model", ""), {}),
            "holdout": gen_h,
            "topk": results.get("general", {}).get("topk", {}),
        },
        "output_a_lifestyle": {
            "model": results.get("lifestyle", {}).get("best_model", "N/A"),
            "mode": results.get("lifestyle", {}).get("mode", "N/A"),
            "cv_best": ls_cv.get(results.get("lifestyle", {}).get("best_model", ""), {}) if ls_cv else {},
            "holdout": ls_h,
        },
        "output_b_outbreak": {
            "model": results.get("outbreak", {}).get("best_model", "N/A"),
            "threshold": results.get("outbreak", {}).get("threshold", 0.5),
            "threshold_report": results.get("outbreak", {}).get("threshold_report", {}),
            "holdout": ob_h,
        },
        "output_c_bhashabench": results.get("bhashabench", {}),
        "sanity_suite": sanity_result,
    }
    with open(os.path.join(ARTIFACTS_DIR, "best_models.json"), "w", encoding="utf-8") as f:
        json.dump(best_models_info, f, indent=2, default=str)

    total_elapsed = time.time() - total_start

    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("  AI WIN PACK v3 -- JURY-PROOF PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  Total time: {total_elapsed:.1f}s")

    gen_nested = nested_results
    ob_t = results.get("outbreak", {}).get("threshold", 0.5)
    ob_tr = results.get("outbreak", {}).get("threshold_report", {})

    print(f"\n  1) BEST MODEL PER TRACK + METRICS:")
    print(f"     General ({results.get('general',{}).get('n_classes','?')} classes): {results.get('general',{}).get('best_model','N/A')}")
    print(f"       Nested-CV F1-macro: {gen_nested.get('outer_cv_f1_macro_mean','N/A')} +/- {gen_nested.get('outer_cv_f1_macro_std','N/A')}")
    print(f"       Holdout  F1-macro: {gen_h.get('f1_macro','N/A')}")
    topk = results.get("general",{}).get("topk",{})
    print(f"       Top-1 acc: {topk.get('top1_accuracy','N/A')}  Top-3 acc: {topk.get('top3_accuracy','N/A')}")
    print(f"     Lifestyle: {results.get('lifestyle',{}).get('best_model','N/A')} ({results.get('lifestyle',{}).get('mode','')})")
    print(f"       Holdout F1-macro: {ls_h.get('f1_macro','N/A')}")
    print(f"     Outbreak: {results.get('outbreak',{}).get('best_model','N/A')}")
    print(f"       Holdout AUC: {ob_h.get('auc_roc','N/A')}, PR-AUC: {ob_h.get('pr_auc','N/A')}")

    print(f"\n  2) OUTBREAK THRESHOLD (chosen for max F1):")
    print(f"     Threshold={ob_t}, F1={ob_tr.get('best_f1','N/A')}, "
          f"P={ob_tr.get('best_f1_precision','N/A')}, R={ob_tr.get('best_f1_recall','N/A')}")

    print(f"\n  3) SANITY SUITE:")
    print(f"     Triggered: {sanity_result.get('triggered', False)}")
    if sanity_result.get("triggered"):
        adv = sanity_result.get("adversarial", {})
        print(f"     Adversarial AUC: {adv.get('auc_mean','N/A')} -- {adv.get('verdict','N/A')}")

    print(f"\n  4) GENERATED FILES:")
    for folder in [ARTIFACTS_DIR, PLOTS_DIR]:
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                sz = os.path.getsize(os.path.join(folder, fname))
                print(f"     {os.path.basename(folder)}/{fname}  ({sz:,} bytes)")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
