import "dotenv/config";
import OpenAI from "openai";
import * as readline from "readline";
import { DOCUMENTS } from "./knowledge-base.js";

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });

// text-embedding-3-small: fast, cheap, 1536-dimensional vectors.
// Good enough for most RAG use cases. text-embedding-3-large is higher quality.
const EMBEDDING_MODEL = "text-embedding-3-small";
const GENERATION_MODEL = "gpt-5.4-mini";

// How many chunks to retrieve. Increase for broader coverage, decrease to stay focused.
const TOP_K = 3;

// ─────────────────────────────────────────────────────────────────────────────
// EMBEDDINGS
//
// An embedding is a list of floats that encodes the *meaning* of text.
// Similar meanings → similar vectors → small angle between them → high cosine similarity.
//
// LEARNING: OpenAI's embedding models return normalized vectors (magnitude = 1).
// For normalized vectors, cosine similarity simplifies to a plain dot product:
//   cosine_similarity(a, b) = a · b   (when |a| = |b| = 1)
// ─────────────────────────────────────────────────────────────────────────────

async function embed(text: string): Promise<number[]> {
  const response = await client.embeddings.create({
    model: EMBEDDING_MODEL,
    input: text,
  });
  return response.data[0].embedding;
}

// Dot product = cosine similarity for normalized vectors.
function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

// ─────────────────────────────────────────────────────────────────────────────
// VECTOR INDEX
//
// In production you would use a proper vector database: Pinecone, Qdrant,
// pgvector, Weaviate, Chroma, etc. They handle billions of vectors efficiently
// using approximate nearest-neighbour algorithms (HNSW, IVF, etc.).
//
// For this demo: a plain array with brute-force search. O(n) per query.
// Fine for dozens of documents. Not fine for millions.
// ─────────────────────────────────────────────────────────────────────────────

type IndexedChunk = {
  text: string;
  embedding: number[];
};

let index: IndexedChunk[] = [];

async function buildIndex(): Promise<void> {
  console.log(`\nBuilding vector index over ${DOCUMENTS.length} documents...`);

  // LEARNING: In a real system you would chunk documents into smaller pieces
  // (e.g. 500 tokens each, with 50-token overlap between chunks).
  // Here each document is already small enough to be its own chunk.

  // We embed all documents in one batch call — cheaper and faster than one-by-one.
  const response = await client.embeddings.create({
    model: EMBEDDING_MODEL,
    input: DOCUMENTS,
  });

  index = DOCUMENTS.map((text, i) => ({
    text,
    embedding: response.data[i].embedding,
  }));

  console.log(`✅ Index ready (${index.length} chunks, ${index[0].embedding.length}-dimensional vectors)\n`);
}

// ─────────────────────────────────────────────────────────────────────────────
// RETRIEVAL
//
// Given a query, find the K most semantically similar chunks.
// ─────────────────────────────────────────────────────────────────────────────

async function retrieve(query: string, k = TOP_K): Promise<{ text: string; score: number }[]> {
  const queryEmbedding = await embed(query);

  const scored = index.map((chunk) => ({
    text: chunk.text,
    score: cosineSimilarity(queryEmbedding, chunk.embedding),
  }));

  // Sort by similarity descending, take top-K.
  return scored.sort((a, b) => b.score - a.score).slice(0, k);
}

// ─────────────────────────────────────────────────────────────────────────────
// GENERATION — without RAG
//
// Just ask the model directly. No retrieved context.
// The model answers from training data only.
// ─────────────────────────────────────────────────────────────────────────────

async function askWithoutRag(question: string): Promise<string> {
  const response = await client.chat.completions.create({
    model: GENERATION_MODEL,
    messages: [
      {
        role: "system",
        content: "You are a helpful assistant. Answer questions concisely.",
      },
      { role: "user", content: question },
    ],
  });
  return response.choices[0].message.content ?? "";
}

// ─────────────────────────────────────────────────────────────────────────────
// GENERATION — with RAG
//
// Retrieve relevant chunks → inject as context → ask the model to answer from them.
//
// LEARNING: The instruction "Answer using ONLY the provided context" is critical.
// Without it, the model may blend retrieved facts with training data,
// which defeats the purpose of grounding. With it, it is forced to stay anchored.
//
// Notice what happens when the answer is NOT in the retrieved chunks —
// a well-prompted model should say "I don't have that information."
// ─────────────────────────────────────────────────────────────────────────────

async function askWithRag(question: string): Promise<{
  answer: string;
  retrieved: { text: string; score: number }[];
}> {
  const retrieved = await retrieve(question);

  const contextBlock = retrieved
    .map((chunk, i) => `[${i + 1}] ${chunk.text.trim()}`)
    .join("\n\n");

  const response = await client.chat.completions.create({
    model: GENERATION_MODEL,
    messages: [
      {
        role: "system",
        content:
          "You are a helpful assistant for Acme Corp. " +
          "Answer questions using ONLY the context provided below. " +
          "If the answer is not in the context, say so honestly — do not guess or use outside knowledge. " +
          "Be concise.",
      },
      {
        role: "user",
        content: `Context:\n${contextBlock}\n\nQuestion: ${question}`,
      },
    ],
  });

  return {
    answer: response.choices[0].message.content ?? "",
    retrieved,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// COMPARE MODE
//
// Run a set of questions with and without RAG, side by side.
// This is the core classroom demo — shows the difference clearly.
// ─────────────────────────────────────────────────────────────────────────────

const DEMO_QUESTIONS = [
  "Who founded Acme Corp, and when?",
  "What is AcmeFlow and how much does it cost?",
  "What are Acme Corp's working from home policies?",
  "Did Acme Corp raise any funding recently?",
  "What is Acme Corp's refund policy for annual plans?",
  // This one is NOT in the knowledge base — watch what happens with and without RAG.
  "What is Acme Corp's revenue in 2025?",
];

async function runCompare(): Promise<void> {
  await buildIndex();

  for (const question of DEMO_QUESTIONS) {
    console.log("═".repeat(70));
    console.log(`❓ ${question}`);
    console.log("─".repeat(70));

    // Ask without RAG
    const rawAnswer = await askWithoutRag(question);
    console.log(`\n🚫 WITHOUT RAG (model alone):\n${rawAnswer}`);

    // Ask with RAG
    const { answer, retrieved } = await askWithRag(question);

    console.log(`\n✅ WITH RAG (retrieved + grounded):\n${answer}`);

    console.log(`\n📎 Retrieved chunks (top ${TOP_K}, scored by cosine similarity):`);
    for (const chunk of retrieved) {
      const preview = chunk.text.trim().replace(/\s+/g, " ").slice(0, 80);
      console.log(`  [${chunk.score.toFixed(4)}] ${preview}...`);
    }

    console.log();
    await new Promise((r) => setTimeout(r, 500)); // small pause between questions
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// INTERACTIVE MODE
//
// Ask your own questions. Useful for exploring what the retrieval finds.
// ─────────────────────────────────────────────────────────────────────────────

async function runInteractive(): Promise<void> {
  await buildIndex();

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

  console.log("┌──────────────────────────────────────────────────────────┐");
  console.log("│  Module 05 — RAG Interactive Demo                       │");
  console.log("│  Type 'quit' to exit  |  'chunks' to see all documents  │");
  console.log("└──────────────────────────────────────────────────────────┘");
  console.log("\nAsk anything about Acme Corp.");
  console.log("Try asking something NOT in the knowledge base to see the difference.\n");

  const prompt = (): void => {
    rl.question("You: ", async (input) => {
      const trimmed = input.trim();
      if (!trimmed || trimmed.toLowerCase() === "quit") {
        console.log("Goodbye.");
        rl.close();
        return;
      }

      if (trimmed.toLowerCase() === "chunks") {
        console.log("\nAll documents in the knowledge base:");
        DOCUMENTS.forEach((doc, i) => {
          console.log(`\n[${i + 1}] ${doc.trim().replace(/\s+/g, " ").slice(0, 120)}...`);
        });
        console.log();
        prompt();
        return;
      }

      const { answer, retrieved } = await askWithRag(trimmed);

      console.log(`\n🤖  ${answer}`);
      console.log(`\n📎  Retrieved (similarity scores):`);
      for (const chunk of retrieved) {
        const preview = chunk.text.trim().replace(/\s+/g, " ").slice(0, 80);
        console.log(`  [${chunk.score.toFixed(4)}] ${preview}...`);
      }
      console.log();

      prompt();
    });
  };

  prompt();
}

// ─────────────────────────────────────────────────────────────────────────────
// ENTRY POINT
// ─────────────────────────────────────────────────────────────────────────────

const mode = process.argv[2] ?? "compare";

if (mode === "compare") {
  await runCompare();
} else if (mode === "interactive") {
  await runInteractive();
} else {
  console.error(`Unknown mode: "${mode}". Use: compare | interactive`);
  process.exit(1);
}
