"""
RAG WITH REAL EMBEDDINGS  (optional, the "from toy to real" bridge)
==================================================================

This is the SAME pipeline as rag_from_scratch.py, with ONE thing swapped:
instead of TF-IDF vectors that only match exact words, we use a neural network
that turns text into "dense embeddings" — vectors where words and sentences that
*mean* similar things end up close together.

Notice what does NOT change:
  * cosine similarity   -> identical math
  * retrieval / top-k   -> identical
  * augment + generate  -> identical

Only the vectors get smarter. That is the whole point.

Setup (downloads a small model the first time, needs internet):
    pip install sentence-transformers
    python rag_with_real_embeddings.py
    python rag_with_real_embeddings.py --ollama
    python rag_with_real_embeddings.py --ollama --model llama3.2:latest
"""

import sys
import json
import math
import urllib.request
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise SystemExit(
        "This optional demo needs sentence-transformers.\n"
        "Install it with:  pip install sentence-transformers\n"
        "(The from-scratch version, rag_from_scratch.py, needs no extra installs.)"
    )


def build_prompt(query, context_doc):
    return (
        "Answer the question using only the context below.\n\n"
        f"Context:\n- {context_doc}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


def ollama_generate(prompt, model="llama3.2:latest"):
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())["response"].strip()


def cosine_similarity(a, b):
    denom = math.sqrt(np.dot(a, a)) * math.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    use_ollama = "--ollama" in sys.argv

    ollama_model = "llama3.2:latest"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            ollama_model = sys.argv[idx + 1]

    documents = load_chunks("knowledge_base.txt")

    # 'all-MiniLM-L6-v2' maps any text to a 384-dimensional dense vector.
    print("Loading embedding model (first run downloads ~90 MB) ...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_vectors = embed_model.encode(documents)

    if use_ollama:
        print(f"LLM: Ollama / {ollama_model}")

    # These questions deliberately share NO keywords with their answer documents,
    # so plain TF-IDF would score them 0. Dense embeddings still find them.
    questions = [
        "What moves blood around the body?",      # doc says "pump", "heart"
        "Why does the sea level go up and down?",  # doc says "tides", "moon"
    ]

    for q in questions:
        q_vec = embed_model.encode(q)
        scores = [cosine_similarity(q_vec, d) for d in doc_vectors]
        best = int(np.argmax(scores))
        print("\n" + "-" * 70)
        print(f"QUESTION: {q}")
        print(f"  TOP MATCH (cosine {scores[best]:.3f}):")
        print(f"  {documents[best]}")
        print("  ^ note: this matched by MEANING, not by shared keywords.")
        if use_ollama:
            prompt = build_prompt(q, documents[best])
            print("\n  ANSWER (Ollama):")
            print(f"  {ollama_generate(prompt, model=ollama_model)}")


if __name__ == "__main__":
    main()
