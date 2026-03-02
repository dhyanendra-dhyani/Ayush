"""
rag_retrieve.py — Retrieve top-K evidence chunks from the RAG index.
"""

import os
import json
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")


def load_index():
    """Load saved RAG index."""
    index_path = os.path.join(MODEL_DIR, "rag_index.pkl")
    if not os.path.exists(index_path):
        print("[RAG] No index found. Run rag_build_index.py first.")
        return None
    with open(index_path, "rb") as f:
        return pickle.load(f)


def retrieve(query: str, index: dict, top_k: int = 5) -> list[dict]:
    """
    Retrieve top-K most relevant documents for a query.
    Returns list of dicts with score, text, and metadata.
    """
    vectorizer = index["vectorizer"]
    tfidf_matrix = index["tfidf_matrix"]
    docs = index["documents"]

    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        doc = docs[idx]
        results.append({
            "rank": len(results) + 1,
            "score": round(float(scores[idx]), 4),
            "text": doc.get("text", "")[:500],
            "source_name": doc.get("source_name", "unknown"),
            "chapter": doc.get("chapter", ""),
            "year": doc.get("year", ""),
        })
    return results


def generate_demo_examples(index: dict):
    """Generate 3 sample queries with retrieved evidence. Save to artifacts."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    sample_queries = [
        "What is the Ayurvedic treatment for hypertension?",
        "How are kidney stones managed in Ayurveda?",
        "What are the Panchakarma therapies used for detoxification?",
    ]

    examples = []
    for query in sample_queries:
        results = retrieve(query, index, top_k=5)
        examples.append({
            "query": query,
            "retrieved_evidence": results,
        })

    path = os.path.join(ARTIFACTS_DIR, "rag_demo_examples.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    print(f"[RAG] Demo examples → {path}")

    # Print summary
    for ex in examples:
        print(f"\n  Q: {ex['query']}")
        for r in ex["retrieved_evidence"][:2]:
            print(f"    [{r['rank']}] score={r['score']:.3f} | {r['source_name']} — {r['text'][:80]}...")

    return examples


if __name__ == "__main__":
    index = load_index()
    if index:
        generate_demo_examples(index)
