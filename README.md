# RAG From Scratch — A Teaching Project

A tiny, fully-readable **Retrieval-Augmented Generation (RAG)** system built with
only Python + numpy. Every number in this project is something a student can
reproduce by hand. The point is to *expose the mathematics*, not hide it behind
a library.

> **Audience:** students who know basic Python and are comfortable with (or are
> about to learn) vectors, dot products, and logarithms.

---

## 1. What problem does RAG solve?

A Large Language Model (LLM) is trained once and then frozen. That creates three
problems:

1. **Knowledge cutoff** — it doesn't know anything that happened after training.
2. **No private data** — it has never seen your company handbook or your notes.
3. **Hallucination** — when unsure, it may invent confident-sounding nonsense.

**RAG** fixes this by *retrieving* relevant text from a trusted collection of
documents and *handing it to the model as context* before it answers. The model
is no longer answering from memory — it's answering from documents you control.

> **One-line definition:** RAG = *search your documents*, then *let the LLM
> answer using what was found*.

---

## 2. The pipeline (the whole project in one picture)

```
                                    knowledge base
                                          │
                                          ▼
   user question  ──►  EMBED  ──►  RETRIEVE  ──►  AUGMENT  ──►  GENERATE  ──►  answer
                        (2)         (3)            (4)           (5)
        │                            ▲
        └────────── EMBED ───────────┘
              (turn text into vectors)
```

| Stage | Name | What happens | The math involved |
|-------|------|--------------|-------------------|
| 1 | **Chunk** | Split documents into small pieces | — |
| 2 | **Embed** | Turn each piece into a vector of numbers | TF-IDF |
| 3 | **Retrieve** | Find the pieces closest to the question | cosine similarity |
| 4 | **Augment** | Paste those pieces into a prompt | — |
| 5 | **Generate** | The LLM writes an answer from the prompt | (the neural net) |

The mathematical heart of RAG is stages **2 and 3**: *how do we turn text into
numbers, and how do we measure "closeness"?* That's what the rest of this
document explains.

---

## 3. Stage 2 — Turning text into vectors (embeddings)

To do math on words, we first turn each document into a **vector**: a list of
numbers. Each position in the vector corresponds to one word in our
**vocabulary** (the set of all words we know).

We use **TF-IDF**, the classic recipe. It has two ideas multiplied together.

### 3a. Term Frequency (TF) — "how much is this word about this document?"

$$
\text{TF}(t, d) = \frac{\text{number of times term } t \text{ appears in } d}{\text{total number of terms in } d}
$$

A word that appears a lot in a document is probably important *to that document*.

### 3b. Inverse Document Frequency (IDF) — "how rare is this word overall?"

$$
\text{IDF}(t) = \ln\!\left(\frac{N}{\text{df}(t)}\right)
$$

where $N$ is the total number of documents and $\text{df}(t)$ is how many
documents contain term $t$.

The intuition: a word like *"the"* appears everywhere, so it tells you nothing
about *which* document is relevant — IDF makes its weight small. A rare word
like *"chlorophyll"* appears in only one document, so it's highly
distinctive — IDF makes its weight large.

> Common IDF variants you'll see elsewhere add smoothing, e.g.
> $\ln\!\big(\tfrac{1+N}{1+\text{df}(t)}\big) + 1$, to avoid dividing by zero
> and to keep weights positive. We use the plain version because it's easiest to
> compute by hand.

### 3c. Putting them together

$$
\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)
$$

High when a word is **frequent in this document** but **rare across all
documents** — exactly the words that make a document distinctive.

---

## 4. Stage 3 — Measuring similarity (cosine similarity)

Now both the question and every document are vectors. To retrieve, we need a
number that says how "close" two vectors are. We use **cosine similarity**,
which measures the **angle** between two vectors and ignores their length.

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}
= \frac{\displaystyle\sum_i a_i b_i}{\sqrt{\displaystyle\sum_i a_i^2}\;\sqrt{\displaystyle\sum_i b_i^2}}
$$

Three pieces, each easy on its own:

- **Dot product** $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i$ — multiply matching
  positions and add them up. It's large when the two vectors have big values in
  the *same* positions (i.e. they share important words).
- **Norm (length)** $\|\mathbf{a}\| = \sqrt{\sum_i a_i^2}$ — how long the vector is.
- Dividing by the two norms **cancels out length**, leaving only direction.

The result lies in $[-1, 1]$. Because TF-IDF values are never negative, here it
lands in $[0, 1]$:

- **1.0** → vectors point the same way → very similar
- **0.0** → no words in common → unrelated

### Why cosine and not plain distance?

A long document and a short one can be *about the same thing*. Euclidean distance
$d(\mathbf{a},\mathbf{b}) = \sqrt{\sum_i (a_i - b_i)^2}$ would call them "far
apart" just because one has more words. Cosine looks only at **direction
(topic)**, so document length doesn't fool it. That's why it's the default in
text retrieval.

---

## 5. A fully worked example (do this by hand!)

Let's shrink the world to **3 documents** and one question. (This is exactly what
the script computes — the numbers below are real.) After removing common
stop-words (`the, on, and, are, did, where`):

| Doc | Text | Kept words |
|-----|------|-----------|
| 0 | "the cat sat on the mat" | cat, sat, mat |
| 1 | "the dog sat on the log" | dog, sat, log |
| 2 | "cats and dogs are pets" | cats, dogs, pets |

**Question:** "where did the cat sit" → kept words: `cat, sit`

**Step 1 — vocabulary** (8 words, sorted):
`cat, cats, dog, dogs, log, mat, pets, sat`

**Step 2 — document frequency** df(t) and **IDF** with $N = 3$:

| term | df | IDF $= \ln(3/\text{df})$ |
|------|----|--------------------------|
| sat  | 2  | $\ln(3/2) = 0.405$ |
| every other word | 1 | $\ln(3/1) = 1.099$ |

(`sat` appears in 2 docs, so it's less distinctive → lower IDF.)

**Step 3 — TF-IDF of document 0** ("cat sat mat", 3 words, so each TF = 1/3):

$$
\text{cat} = \tfrac13(1.099) = 0.366,\quad
\text{sat} = \tfrac13(0.405) = 0.135,\quad
\text{mat} = \tfrac13(1.099) = 0.366
$$

So doc 0's vector has length $\|\mathbf{d_0}\| = \sqrt{0.366^2 + 0.135^2 + 0.366^2} = 0.535$.

**Step 4 — TF-IDF of the query** ("cat sit", 2 words). Note `sit` is **not in
the vocabulary** (the documents say *sat*, not *sit*), so only `cat` survives:

$$
\text{query: } \text{cat} = \tfrac12(1.099) = 0.549,\qquad \|\mathbf{q}\| = 0.549
$$

**Step 5 — cosine similarity** of the query to each document. Only matching words
contribute to the dot product:

$$
\cos(\mathbf{q}, \mathbf{d_0}) = \frac{0.549 \times 0.366}{0.549 \times 0.535}
= \frac{0.201}{0.294} = \boxed{0.684}
$$

| Doc | Shared words with query | Cosine score |
|-----|------------------------|--------------|
| 0 — "the cat sat on the mat" | cat | **0.684** ✅ retrieved |
| 1 — "the dog sat on the log" | (none) | 0.000 |
| 2 — "cats and dogs are pets" | (none — `cats` ≠ `cat`) | 0.000 |

Document 0 wins. **Retrieval worked.**

### The teachable failure 👀

Look at document 2: *"cats and dogs are pets."* A human knows it's about cats,
but TF-IDF scored it **0.000**, because the string `cats` is not literally equal
to `cat`. Likewise the query word `sit` never matched `sat`.

**TF-IDF only matches exact words. It has no idea that `cat`≈`cats` or
`sit`≈`sat`, let alone that "feline"≈"cat".** This single observation is the
entire reason **dense neural embeddings** exist — see §8.

---

## 6. Stages 4 & 5 — Augment and Generate

Once we have the top-k documents, we **augment**: paste them into a prompt
template so the LLM answers from the retrieved text rather than from memory.

```
Answer the question using only the context below.

Context:
- The moon orbits the Earth ... is the main cause of the rising and falling tides.

Question: Why do the tides rise and fall?
Answer:
```

Then we **generate**: a real system sends this prompt to an LLM. This teaching
project has no LLM, so it just returns the top retrieved sentence as a stand-in —
which is enough to *see* that retrieval found the right material. Plugging in a
real model is shown in §8.

---

## 7. Running the code

```bash
cd rag_tutorial
python rag_from_scratch.py            # answers a few sample questions
python rag_from_scratch.py --verbose  # ALSO prints every intermediate number:
                                      # IDF weights, all cosine scores, the prompt
```

Files:

- `rag_from_scratch.py` — the whole pipeline in numpy (read this top to bottom)
- `knowledge_base.txt` — six short documents; edit it and ask your own questions
- `rag_with_real_embeddings.py` — optional bridge to real models (see §8)

---

## 8. From toy to real

Our two simplifications, and how production systems fix them:

| Here (teaching) | Real systems |
|-----------------|--------------|
| **TF-IDF** vectors (exact-word match only) | **Dense embeddings** from a neural network (e.g. `sentence-transformers`) that place `cat`, `cats`, and `feline` near each other because they *mean* similar things |
| Compare query to **every** document one by one | A **vector database** (FAISS, Chroma, pgvector) for fast nearest-neighbor search over millions of vectors |
| Return the top sentence as the "answer" | A real **LLM** writes a fluent answer from the retrieved context |

`rag_with_real_embeddings.py` swaps in real neural embeddings using the optional
`sentence-transformers` library — the cosine-similarity math is **identical**,
only the vectors get smarter. That's the key takeaway: *the mathematics you
learned here is exactly the mathematics the big systems use.*

---

## 9. Exercises for students

1. **By hand:** compute $\cos(\mathbf{q}, \mathbf{d_1})$ for the §5 example and
   confirm it is 0. Why is it exactly zero?
2. **Break it:** ask `rag_from_scratch.py` the question *"What pumps blood?"* It
   retrieves the heart document. Now ask *"What moves blood around the body?"* —
   does it still work? Explain using the exact-match limitation from §5.
3. **IDF intuition:** add three more documents that all contain the word "water".
   Re-run with `--verbose` and watch the IDF weight of "water" *drop*. Why?
4. **Change k:** modify `retrieve(..., k=2)` to `k=3`. When would returning more
   documents help an LLM, and when would it hurt?
5. **Cosine vs. Euclidean:** implement euclidean distance and compare the ranking
   it produces to cosine on a long vs. short document. Which feels more correct?
6. **Stretch:** install `sentence-transformers`, run the real-embeddings version,
   and find a question that the neural version answers but TF-IDF cannot.

---

*Built as a minimal, math-first introduction to RAG. Everything here runs on a
laptop with no GPU and no API key.*
