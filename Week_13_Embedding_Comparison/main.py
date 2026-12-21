from pathlib import Path
import os
import re
import uuid
import time
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DATABASE = "course_rag_lab"
MONGO_COLLECTION = "course_chunks"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_documents():
    """Read every .txt file in the data folder."""
    documents = []
    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({"source": file_path.name, "text": text})
    return documents

def clean_text(text):
    """Remove extra spaces and unwanted line breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def experiment_1_compare_search():
    """Compare Sentence Transformers, TF-IDF and BM25."""
    documents = load_documents()
    texts = [clean_text(d["text"]) for d in documents]
    names = [d["source"] for d in documents]

    if not texts:
        print("No .txt files found in the data folder.")
        return

    query = input("Enter a course-material query: ").strip()
    if not query:
        print("Please enter a query.")
        return

    # Sentence Transformers
    doc_vectors = embedding_model.encode(texts, normalize_embeddings=True)
    query_vector = embedding_model.encode([query], normalize_embeddings=True)
    embedding_scores = np.dot(doc_vectors, query_vector[0])

    # TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    tfidf_query = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(tfidf_query, tfidf_matrix)[0]

    # BM25
    tokenized_docs = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(query.lower().split())

    results = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    for method, scores in results:
        print(f"\n{method} results:")
        for index in np.argsort(scores)[::-1][:3]:
            print(f"  {names[index]} | score = {scores[index]:.4f}")


if __name__ == "__main__":
    experiment_1_compare_search()
