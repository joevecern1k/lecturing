# Module 05 — RAG (Retrieval-Augmented Generation)

The context window is the model's entire world — but it has a size limit, and stuffing everything in degrades accuracy. RAG is the standard solution: embed your knowledge base, retrieve only what's relevant, inject it, generate.

This module shows the difference between asking a model directly vs. grounding it in retrieved documents — side by side.

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY to .env

npm install
```

---

## Running

**Compare mode** — runs a set of preset questions with and without RAG, side by side:
```bash
npx tsx index.ts
# or: npm run compare
```

**Interactive mode** — ask your own questions, see retrieved chunks and similarity scores:
```bash
npx tsx index.ts interactive
# or: npm run interactive
```

---

## What the demo does

The knowledge base (`knowledge-base.ts`) contains 8 documents about a fictional company "Acme Corp" — facts the model has never seen and cannot know from training.

**Without RAG:** the model answers from training data. For Acme Corp questions it will either admit it doesn't know (good) or hallucinate something plausible-sounding (bad, and common).

**With RAG:**
1. The question is embedded (converted to a vector)
2. That vector is compared to all document embeddings using cosine similarity
3. The top 3 most similar chunks are retrieved
4. Those chunks are injected into the prompt with the instruction to answer *only* from them
5. The model answers from the retrieved evidence

**Each result shows:**
- The model's raw answer (no RAG)
- The RAG-grounded answer
- The top 3 retrieved chunks with their cosine similarity scores (0.0–1.0)

---

## What cosine similarity scores mean

| Score | Meaning |
|-------|---------|
| 0.85+ | Very strong match — almost certainly the right chunk |
| 0.70–0.85 | Good match |
| 0.50–0.70 | Weak match — retrieval may be off |
| < 0.50 | Likely irrelevant |

Watch the scores for the last demo question ("What is Acme Corp's revenue in 2025?") — the answer is not in the knowledge base. The scores will be lower, and the top retrieved chunks will be loosely related. With proper prompting, the model should say it doesn't have the information.

---

## The pipeline

```
[Offline — done once at startup in this demo]
DOCUMENTS → embed each → store (text, vector) pairs in memory

[At query time]
question
    → embed (1 API call to text-embedding-3-small)
    → cosine similarity against all stored vectors
    → top-3 chunks selected
    → injected into prompt as "Context: ..."
    → model generates answer (1 API call to gpt-5.4-mini)
```

In production the indexing step runs offline and vectors are stored in a proper vector database (Pinecone, Qdrant, pgvector). The query step runs in real time.

---

## Suggested experiments

**Experiment 1 — change the knowledge base**
Add a document to `knowledge-base.ts` about a topic you care about. Re-run. Ask a question about it. Notice the model answers correctly with RAG but doesn't know it without.

**Experiment 2 — remove the grounding instruction**
In `index.ts`, remove the sentence `"Answer using ONLY the context provided below."` from the system prompt. Re-run. Does the model stay grounded in the retrieved context, or does it blend in training data? This demonstrates why the system prompt matters for RAG.

**Experiment 3 — lower TOP_K to 1**
Change `TOP_K = 1` at the top of `index.ts`. For questions whose answer spans multiple documents, the model now gets only one chunk. Watch accuracy drop. This shows the tradeoff between retrieval breadth and context size.

**Experiment 4 — similarity scores**
Type `chunks` in interactive mode to see all documents. Then ask a question and note which chunks get retrieved and what scores they get. Ask a very different question and watch which chunks change.

**Experiment 5 — out-of-scope question**
Ask "What is the capital of France?" — a question completely outside the knowledge base. Watch the similarity scores (they'll all be low) and observe whether the model correctly says it can't answer from the provided context.

---

## What this is NOT

This demo has no vector database, no chunking strategy, no re-ranking, no hybrid search, no query reformulation. It is the minimum viable RAG pipeline — enough to understand the concept and see the difference.

Real RAG systems are mostly engineering work *around* this core pattern:
- How to chunk documents (size, overlap, by section, by sentence)
- Which embedding model to use
- How to handle queries that don't match document vocabulary
- How to rank candidates when you have thousands of similar chunks
- How to keep the index updated as documents change

The concept is simple. The production version is not.

---

## Lecture connection

- **Slide 14** — Context window: the problem RAG solves (too much knowledge, not enough window)
- **Slide 14b** — RAG: this entire module

## Previous module

`04-function-calling/` — tool calling for dynamic/live data

## What comes next (in the agents lecture)

Agents often combine RAG and function calling: RAG for the knowledge base, tools for live data, both feeding context to the model in the same conversation loop.
