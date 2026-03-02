"""
rag_build_index.py — Build a TF-IDF based retrieval index over ./rag_corpus.
"""

import os
import json
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

RAG_CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rag_corpus")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _load_corpus() -> list[dict]:
    """Load all JSON files from rag_corpus/. Each file should contain a list of documents."""
    docs = []
    if not os.path.isdir(RAG_CORPUS_DIR):
        return docs

    for fname in sorted(os.listdir(RAG_CORPUS_DIR)):
        fpath = os.path.join(RAG_CORPUS_DIR, fname)
        if fname.endswith(".json"):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        item.setdefault("source_file", fname)
                        docs.append(item)
                elif isinstance(data, dict):
                    data.setdefault("source_file", fname)
                    docs.append(data)
            except Exception as e:
                print(f"[RAG] Error loading {fname}: {e}")
        elif fname.endswith(".txt"):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()
                docs.append({
                    "text": text,
                    "source_file": fname,
                    "source_name": fname.replace(".txt", ""),
                })
            except Exception as e:
                print(f"[RAG] Error loading {fname}: {e}")
    return docs


def build_index():
    """
    Build TF-IDF vectorizer index over the corpus.
    Saves index + metadata to models/rag_index.pkl
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    docs = _load_corpus()
    if not docs:
        print("[RAG] No documents found in rag_corpus/. Creating placeholder index.")
        # Create sample corpus for demo
        docs = [
            {
                "text": "Charaka Samhita describes Triphala as a Rasayana for rejuvenation and digestive health. It is composed of Amalaki, Bibhitaki, and Haritaki.",
                "source_name": "Charaka Samhita",
                "chapter": "Rasayana Adhyaya",
                "year": "~200 BCE",
                "source_file": "placeholder",
            },
            {
                "text": "Ashwagandha (Withania somnifera) is classified as Balya and Rasayana in Ayurveda. Used for stress, anxiety, and immune modulation.",
                "source_name": "AYUSH Protocol Summary",
                "chapter": "Adaptogenic Herbs",
                "year": "2020",
                "source_file": "placeholder",
            },
            {
                "text": "Panchakarma includes five detoxification therapies: Vamana, Virechana, Basti, Nasya, and Raktamokshana. These are used for chronic disease management.",
                "source_name": "Charaka Samhita",
                "chapter": "Siddhi Sthana",
                "year": "~200 BCE",
                "source_file": "placeholder",
            },
            {
                "text": "For hypertension in Ayurveda, Sarpagandha (Rauwolfia serpentina) is commonly recommended along with lifestyle modifications including diet, yoga, and stress management.",
                "source_name": "AYUSH Clinical Guidelines",
                "chapter": "Cardiovascular Disorders",
                "year": "2021",
                "source_file": "placeholder",
            },
            {
                "text": "Kidney stones (Ashmari) management in Ayurveda involves Pashanabheda, Gokshura, and Punarnava along with adequate hydration and dietary modifications.",
                "source_name": "Sushruta Samhita",
                "chapter": "Ashmari Chikitsa",
                "year": "~600 BCE",
                "source_file": "placeholder",
            },
            {
                "text": "Obesity (Sthaulya) treatment in Ayurveda emphasizes Langhana therapy, Guggulu formulations, regular exercise, and Kapha-pacifying diet.",
                "source_name": "Charaka Samhita",
                "chapter": "Sthaulya Chikitsa",
                "year": "~200 BCE",
                "source_file": "placeholder",
            },
        ]

    texts = [d.get("text", "") for d in docs]
    if not any(texts):
        print("[RAG] No text content found. Index not built.")
        return None, None

    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2), sublinear_tf=True,
        stop_words="english",
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    index = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "documents": docs,
    }

    index_path = os.path.join(MODEL_DIR, "rag_index.pkl")
    with open(index_path, "wb") as f:
        pickle.dump(index, f)
    print(f"[RAG] Index built: {len(docs)} documents → {index_path}")
    return index, index_path


if __name__ == "__main__":
    build_index()
