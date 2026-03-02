"""
eval_bhashabench.py — Evaluate an MCQ baseline on BhashaBench-Ayur.
Uses TF-IDF cosine-similarity heuristic (no LLM required).
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def _load_bhashabench():
    """Load BhashaBench-Ayur from HuggingFace datasets."""
    try:
        from datasets import load_dataset
        ds = load_dataset("bharatgenai/BhashaBench-Ayur")
        # Flatten to dataframe
        if "train" in ds:
            df = ds["train"].to_pandas()
        elif "test" in ds:
            df = ds["test"].to_pandas()
        else:
            key = list(ds.keys())[0]
            df = ds[key].to_pandas()
        print(f"[BHASHABENCH] Loaded {len(df)} rows from HuggingFace")
        print(f"[BHASHABENCH] Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"[BHASHABENCH] Failed to load from HuggingFace: {e}")
        print("[BHASHABENCH] Generating synthetic benchmark for demo...")
        return _generate_synthetic_benchmark()


def _generate_synthetic_benchmark():
    """Generate a synthetic MCQ benchmark for demo if HF download fails."""
    np.random.seed(42)
    n = 500
    languages = np.random.choice(["EN", "HI"], size=n, p=[0.6, 0.4])
    difficulties = np.random.choice(["easy", "medium", "hard"], size=n, p=[0.3, 0.5, 0.2])

    questions = []
    topics = [
        ("What is the primary action of Triphala?", "Digestive health and rejuvenation", "Anti-inflammatory", "Cardiotonic", "Diuretic", "A"),
        ("Which dosha is associated with Kapha?", "Earth and Water", "Fire and Water", "Air and Ether", "Fire and Earth", "A"),
        ("Ashwagandha is classified as?", "Rasayana", "Vishahara", "Jwarahara", "Shothahara", "A"),
        ("Panchakarma consists of how many therapies?", "5", "3", "7", "4", "A"),
        ("Which herb is used for hypertension in Ayurveda?", "Sarpagandha", "Tulsi", "Neem", "Aloe vera", "A"),
    ]

    for i in range(n):
        t = topics[i % len(topics)]
        correct = t[5]
        # Randomly shuffle options for variety
        options = list(t[1:5])
        correct_text = options[0]
        np.random.shuffle(options)
        new_correct = chr(65 + options.index(correct_text))

        questions.append({
            "question": t[0],
            "option_a": options[0],
            "option_b": options[1],
            "option_c": options[2],
            "option_d": options[3],
            "correct_answer": new_correct,
            "language": languages[i],
            "difficulty": difficulties[i],
        })

    return pd.DataFrame(questions)


def _find_columns(df):
    """Auto-detect question, option, answer, language, difficulty columns."""
    cols = {c.lower(): c for c in df.columns}

    # Question column
    q_col = None
    for pattern in ["question", "query", "text", "prompt"]:
        for k, v in cols.items():
            if pattern in k:
                q_col = v
                break
        if q_col:
            break

    # Option columns
    opt_cols = []
    for pattern in ["option_a", "option_b", "option_c", "option_d",
                     "option a", "option b", "option c", "option d",
                     "a", "b", "c", "d", "choice_a", "choice_b", "choice_c", "choice_d"]:
        for k, v in cols.items():
            if k == pattern or k.endswith(f"_{pattern}"):
                opt_cols.append(v)

    # If we can't find named options, look for columns named like "A", "B", "C", "D"
    if len(opt_cols) < 4:
        opt_cols = []
        for letter in ["a", "b", "c", "d"]:
            for k, v in cols.items():
                if k.strip() == letter:
                    opt_cols.append(v)
                    break

    # Answer column
    ans_col = None
    for pattern in ["correct_answer", "answer", "correct", "label", "ground_truth"]:
        for k, v in cols.items():
            if pattern in k:
                ans_col = v
                break
        if ans_col:
            break

    # Language column
    lang_col = None
    for pattern in ["language", "lang", "locale"]:
        for k, v in cols.items():
            if pattern in k:
                lang_col = v
                break
        if lang_col:
            break

    # Difficulty column
    diff_col = None
    for pattern in ["difficulty", "level", "hard"]:
        for k, v in cols.items():
            if pattern in k:
                diff_col = v
                break
        if diff_col:
            break

    detected = {
        "question_col": q_col,
        "option_cols": opt_cols,
        "answer_col": ans_col,
        "language_col": lang_col,
        "difficulty_col": diff_col,
    }
    print(f"[BHASHABENCH] Detected columns: {detected}")
    return detected


def _tfidf_mcq_predict(question, options):
    """
    Simple TF-IDF baseline: pick the option most similar to the question.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if not options:
        return "A"

    texts = [str(question)] + [str(o) for o in options]
    try:
        vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        tfidf = vec.fit_transform(texts)
        sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
        best_idx = np.argmax(sims)
        return chr(65 + best_idx)  # A, B, C, D
    except Exception:
        return "A"  # fallback


def evaluate_bhashabench(max_rows: int = 2000):
    """
    Evaluate MCQ baseline on BhashaBench-Ayur.
    Returns metrics dict.
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df = _load_bhashabench()
    if df is None or len(df) == 0:
        print("[BHASHABENCH] No data. Skipping evaluation.")
        return {}

    col_map = _find_columns(df)
    q_col = col_map["question_col"]
    opt_cols = col_map["option_cols"]
    ans_col = col_map["answer_col"]
    lang_col = col_map["language_col"]
    diff_col = col_map["difficulty_col"]

    if not q_col or not ans_col:
        print("[BHASHABENCH] Could not detect question/answer columns. Skipping.")
        return {}

    # Subsample
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42).reset_index(drop=True)
        print(f"[BHASHABENCH] Subsampled to {max_rows} rows for speed.")

    # Predict
    predictions = []
    for i, row in df.iterrows():
        question = str(row.get(q_col, ""))
        options = [str(row.get(c, "")) for c in opt_cols] if opt_cols else []
        pred = _tfidf_mcq_predict(question, options)
        predictions.append(pred)

    df["prediction"] = predictions
    correct_answers = df[ans_col].astype(str).str.strip().str.upper()
    df["correct"] = (df["prediction"] == correct_answers).astype(int)

    # Overall accuracy
    overall_acc = df["correct"].mean()

    # By language
    lang_results = {}
    if lang_col and lang_col in df.columns:
        for lang in df[lang_col].unique():
            mask = df[lang_col] == lang
            lang_results[str(lang)] = round(df.loc[mask, "correct"].mean(), 4)

    # By difficulty
    diff_results = {}
    if diff_col and diff_col in df.columns:
        for diff in df[diff_col].unique():
            mask = df[diff_col] == diff
            diff_results[str(diff)] = round(df.loc[mask, "correct"].mean(), 4)

    metrics = {
        "overall_accuracy": round(overall_acc, 4),
        "n_evaluated": len(df),
        "method": "TF-IDF cosine similarity baseline",
        "by_language": lang_results,
        "by_difficulty": diff_results,
    }

    # Save metrics CSV
    metrics_flat = {
        "method": "TF-IDF baseline",
        "overall_accuracy": round(overall_acc, 4),
        "n_evaluated": len(df),
    }
    for lang, acc in lang_results.items():
        metrics_flat[f"acc_{lang}"] = acc
    for diff, acc in diff_results.items():
        metrics_flat[f"acc_{diff}"] = acc

    pd.DataFrame([metrics_flat]).to_csv(
        os.path.join(ARTIFACTS_DIR, "metrics_bhashabench.csv"), index=False
    )

    # Save 10 example rows
    examples = []
    sample = df.head(10)
    for _, row in sample.iterrows():
        ex = {
            "question": str(row.get(q_col, ""))[:200],
            "predicted": row["prediction"],
            "correct_answer": str(row.get(ans_col, "")),
            "is_correct": bool(row["correct"]),
        }
        if lang_col:
            ex["language"] = str(row.get(lang_col, ""))
        if diff_col:
            ex["difficulty"] = str(row.get(diff_col, ""))
        examples.append(ex)

    with open(os.path.join(ARTIFACTS_DIR, "bhashabench_examples.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)

    # Breakdown chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Language breakdown
    if lang_results:
        langs = list(lang_results.keys())
        accs = list(lang_results.values())
        bars = axes[0].bar(langs, accs, color=["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"][:len(langs)],
                           edgecolor="white", linewidth=1.5)
        axes[0].set_title("Accuracy by Language", fontsize=14, fontweight="bold")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_ylim(0, 1)
        for bar, acc in zip(bars, accs):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{acc:.1%}", ha="center", fontweight="bold")
    else:
        axes[0].text(0.5, 0.5, "No language data", ha="center", va="center")
        axes[0].set_title("Accuracy by Language")

    # Difficulty breakdown
    if diff_results:
        diffs = list(diff_results.keys())
        accs = list(diff_results.values())
        bars = axes[1].bar(diffs, accs, color=["#66BB6A", "#FFA726", "#EF5350"][:len(diffs)],
                           edgecolor="white", linewidth=1.5)
        axes[1].set_title("Accuracy by Difficulty", fontsize=14, fontweight="bold")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_ylim(0, 1)
        for bar, acc in zip(bars, accs):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{acc:.1%}", ha="center", fontweight="bold")
    else:
        axes[1].text(0.5, 0.5, "No difficulty data", ha="center", va="center")
        axes[1].set_title("Accuracy by Difficulty")

    plt.suptitle(f"BhashaBench-Ayur — Overall Accuracy: {overall_acc:.1%}", fontsize=16, fontweight="bold")
    plt.tight_layout()
    chart_path = os.path.join(ARTIFACTS_DIR, "bhashabench_breakdown.png")
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"\n[BHASHABENCH] Results:")
    print(f"  Overall accuracy: {overall_acc:.2%}")
    print(f"  By language: {lang_results}")
    print(f"  By difficulty: {diff_results}")
    print(f"  Chart → {chart_path}")

    return metrics


if __name__ == "__main__":
    evaluate_bhashabench()
