"""
RAG FROM SCRATCH  -  a teaching implementation
================================================

This file builds a *complete* Retrieval-Augmented Generation pipeline using
nothing but Python + numpy, so every number is something you could compute by
hand. The goal is to *see the mathematics*, not to hide it behind a library.

The pipeline has 5 stages:

    1. CHUNK     split the knowledge base into small documents
    2. EMBED     turn each document into a vector of numbers (TF-IDF)
    3. RETRIEVE  measure similarity between the question and every document
                 (cosine similarity) and keep the top-k closest ones
    4. AUGMENT   paste the retrieved text into a prompt
    5. GENERATE  produce an answer from that prompt

Run it with:   python rag_from_scratch.py
Add --verbose to print all the intermediate math:
               python rag_from_scratch.py --verbose
Add --ollama   to use a local Ollama model for real answer generation:
               python rag_from_scratch.py --ollama
               python rag_from_scratch.py --ollama --model llama3.2:latest
"""

import sys
import re
import math
import json
import urllib.request
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# A handful of extremely common words carry little meaning, so we drop them.
# Removing them keeps the vocabulary small and makes similarity scores sharper.
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "its",
    "into", "from", "by", "on", "through", "between", "every", "are", "as",
    "that", "this", "when", "how", "what", "where", "which", "they", "their",
    "for", "with", "around", "roughly", "single", "main", "cause", "called",
}


# ---------------------------------------------------------------------------
# STAGE 1  -  CHUNKING
# ---------------------------------------------------------------------------
def load_chunks(path):
    """Each non-empty line of the file becomes one 'document' (chunk)."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def tokenize(text):
    """Lowercase, split on anything that is not a letter/number, drop stopwords."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# ---------------------------------------------------------------------------
# STAGE 2  -  EMBEDDING with TF-IDF
# ---------------------------------------------------------------------------
# A document becomes a vector. Each position in the vector corresponds to one
# word in the vocabulary. The value at that position is the word's TF-IDF weight.
#
#   TF(t, d)  = (count of term t in doc d) / (number of terms in doc d)
#   IDF(t)    = ln( N / df(t) )      N = number of docs, df = docs containing t
#   TFIDF     = TF * IDF
#
# TF rewards words that appear often in THIS document.
# IDF punishes words that appear in MANY documents (they are not distinctive).
# ---------------------------------------------------------------------------
class TfidfVectorizer:
    def fit(self, documents):
        tokenized = [tokenize(d) for d in documents]

        # vocabulary: every unique word, sorted so positions are stable
        vocab = sorted({w for doc in tokenized for w in doc})
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        N = len(documents)

        # document frequency df(t): in how many documents does term t appear?
        df = np.zeros(len(vocab))
        for doc in tokenized:
            for w in set(doc):
                df[self.index[w]] += 1

        # inverse document frequency
        self.idf = np.log(N / df)
        self.N = N
        self.df = df
        return self

    def transform_one(self, text):
        """Turn a single piece of text into a TF-IDF vector."""
        tokens = tokenize(text)
        vec = np.zeros(len(self.vocab))
        if not tokens:
            return vec
        for w in tokens:
            if w in self.index:          # ignore words we never saw in training
                vec[self.index[w]] += 1   # raw counts first ...
        vec = vec / len(tokens)          # ... then divide by length  -> TF
        vec = vec * self.idf             # multiply elementwise by IDF -> TF-IDF
        return vec

    def transform(self, documents):
        return np.vstack([self.transform_one(d) for d in documents])


# ---------------------------------------------------------------------------
# STAGE 3  -  SIMILARITY
# ---------------------------------------------------------------------------
# Cosine similarity measures the ANGLE between two vectors, ignoring length.
#
#                  a . b            sum_i a_i * b_i
#   cos(a, b) = ----------- = --------------------------------
#                |a| |b|       sqrt(sum a_i^2) * sqrt(sum b_i^2)
#
# Result is in [-1, 1]. For TF-IDF (no negatives) it lands in [0, 1]:
#   1.0 = same direction (very similar),  0.0 = no shared words.
# ---------------------------------------------------------------------------
def dot(a, b):
    return float(np.sum(a * b))


def norm(a):
    return float(math.sqrt(np.sum(a * a)))


def cosine_similarity(a, b):
    denom = norm(a) * norm(b)
    if denom == 0:
        return 0.0
    return dot(a, b) / denom


# ---------------------------------------------------------------------------
# STAGE 3 (cont.)  -  RETRIEVAL
# ---------------------------------------------------------------------------
def retrieve(query, documents, doc_vectors, vectorizer, k=2, verbose=False):
    q = vectorizer.transform_one(query)
    scores = np.array([cosine_similarity(q, d) for d in doc_vectors])
    ranking = np.argsort(scores)[::-1]    # indices from highest score to lowest

    if verbose:
        print("\n  cosine similarity of the query to every document:")
        for i in ranking:
            print(f"    score={scores[i]:.3f}  |  {documents[i][:60]}...")

    top = ranking[:k]
    return [(int(i), float(scores[i]), documents[i]) for i in top]


# ---------------------------------------------------------------------------
# STAGE 4 & 5  -  AUGMENT + GENERATE
# ---------------------------------------------------------------------------
# A real system pastes the retrieved chunks into a prompt and hands it to a Large
# Language Model. We have no LLM here, so we build the augmented prompt (so you
# can see exactly what an LLM would receive) and then "generate" by returning the
# best-supported sentence. This makes the retrieval visible without needing a GPU.
def build_prompt(query, retrieved):
    context = "\n".join(f"- {text}" for _, _, text in retrieved)
    return (
        "Answer the question using only the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


def generate(query, retrieved):
    """Stand-in for an LLM: returns the single most relevant retrieved chunk."""
    if not retrieved or retrieved[0][1] == 0.0:
        return "I could not find anything relevant in the knowledge base."
    return retrieved[0][2]


def ollama_generate(prompt, model="llama3.2:latest"):
    """Send the augmented prompt to a local Ollama instance and return its answer."""
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())["response"].strip()


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------
def main():
    verbose = "--verbose" in sys.argv
    use_ollama = "--ollama" in sys.argv

    # parse optional --model <name>
    model = "llama3.2:latest"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model = sys.argv[idx + 1]

    documents = load_chunks("knowledge_base.txt")
    vectorizer = TfidfVectorizer().fit(documents)
    doc_vectors = vectorizer.transform(documents)

    print("=" * 70)
    print(f"Knowledge base: {len(documents)} documents, "
          f"vocabulary of {len(vectorizer.vocab)} words")
    if use_ollama:
        print(f"LLM: Ollama / {model}")
    print("=" * 70)

    if verbose:
        print("\nVocabulary (word : IDF weight):")
        for w in vectorizer.vocab:
            print(f"  {w:>14} : {vectorizer.idf[vectorizer.index[w]]:.3f}")

    questions = [
        "Why do the tides rise and fall?",
        "How do plants make food from sunlight?",
        "How do bees tell each other where flowers are?",
    ]

    for q in questions:
        print("\n" + "-" * 70)
        print(f"QUESTION: {q}")
        retrieved = retrieve(q, documents, doc_vectors, vectorizer,
                             k=2, verbose=verbose)

        prompt = build_prompt(q, retrieved)

        if verbose:
            label = "augmented prompt sent to Ollama:" if use_ollama else "augmented prompt sent to the (imaginary) LLM:"
            print(f"\n  {label}")
            print("  " + prompt.replace("\n", "\n  "))

        if use_ollama:
            print("\n  ANSWER (Ollama):")
            answer = ollama_generate(prompt, model=model)
            print(f"  {answer}")
        else:
            print(f"\n  TOP MATCH (score {retrieved[0][1]:.3f}):")
            print(f"  {generate(q, retrieved)}")


if __name__ == "__main__":
    main()
