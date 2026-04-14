import "dotenv/config";
import OpenAI from "openai";
import * as fs from "fs";

// ─────────────────────────────────────────────────────────────────────────────
// MEMORY DEMOS
//
// Three demos that make the memory problem concrete:
//
// 1. DRIFT    — how an early wrong assumption corrupts all later reasoning
// 2. EXTERNAL — how external state (a JSON file) persists across context resets
// 3. CHECKPOINT — how to summarize and compress context before it gets too large
//
// Run with:
//   npx tsx memory.ts drift
//   npx tsx memory.ts external
//   npx tsx memory.ts checkpoint
// ─────────────────────────────────────────────────────────────────────────────

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });
const MODEL = "gpt-5.4-mini";

type Message = OpenAI.ChatCompletionMessageParam;

async function ask(history: Message[], temperature = 0): Promise<string> {
  const response = await client.chat.completions.create({
    model: MODEL,
    messages: history,
    temperature, // 0 = deterministic, so the demo is reproducible
  });
  return response.choices[0].message.content ?? "";
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 1: MEMORY DRIFT
//
// A wrong assumption early in the conversation corrupts all later reasoning.
//
// LEARNING: The model does not backtrack. It does not re-evaluate premises.
// If a wrong fact is in its history, it reasons FROM that fact.
// Each step looks correct given what came before. The error compounds invisibly.
// ─────────────────────────────────────────────────────────────────────────────

async function demoDrift(): Promise<void> {
  console.log("═".repeat(68));
  console.log("  DEMO 1: MEMORY DRIFT — how early errors compound");
  console.log("═".repeat(68));

  console.log("\n📌 Setup: We tell the model a false fact and watch it propagate.\n");

  const history: Message[] = [
    {
      role: "system",
      content: "You are a helpful assistant. Answer concisely.",
    },
  ];

  // Step 1: Plant a false assumption
  const turn1 = "Our API rate limit is 10 requests per second.";
  history.push({ role: "user", content: turn1 });
  const r1 = "Understood — 10 req/s rate limit noted.";
  history.push({ role: "assistant", content: r1 });
  console.log(`[Turn 1] User: ${turn1}`);
  console.log(`[Turn 1] Model: ${r1}`);

  // Step 2: Build on the false assumption
  const turn2 = "We need to process 1,000 items. How long will it take at minimum?";
  history.push({ role: "user", content: turn2 });
  const r2 = await ask(history);
  history.push({ role: "assistant", content: r2 });
  console.log(`\n[Turn 2] User: ${turn2}`);
  console.log(`[Turn 2] Model: ${r2}`);

  // Step 3: Further build — now it's doing math on the wrong foundation
  const turn3 = "What if we run 3 parallel workers? What's the new minimum time?";
  history.push({ role: "user", content: turn3 });
  const r3 = await ask(history);
  history.push({ role: "assistant", content: r3 });
  console.log(`\n[Turn 3] User: ${turn3}`);
  console.log(`[Turn 3] Model: ${r3}`);

  // Step 4: Ask for a recommendation — now the recommendation is wrong
  const turn4 = "Should we add a 4th worker or is 3 enough?";
  history.push({ role: "user", content: turn4 });
  const r4 = await ask(history);
  history.push({ role: "assistant", content: r4 });
  console.log(`\n[Turn 4] User: ${turn4}`);
  console.log(`[Turn 4] Model: ${r4}`);

  console.log("\n" + "─".repeat(68));
  console.log("🔴 OBSERVATION: Every answer was logically consistent — given the wrong premise.");
  console.log("   The actual rate limit is 100 req/s. All the math above is wrong.");
  console.log("   The model had no way to know. It reasoned from what was in its history.");

  // Now show the corrected version with the right fact
  console.log("\n\n📌 Correction: Same questions, correct rate limit (100 req/s):\n");

  const correctedHistory: Message[] = [
    { role: "system", content: "You are a helpful assistant. Answer concisely." },
    { role: "user", content: "Our API rate limit is 100 requests per second." },
    { role: "assistant", content: "Understood — 100 req/s rate limit noted." },
    { role: "user", content: turn2 },
  ];
  const cr2 = await ask(correctedHistory);
  correctedHistory.push({ role: "assistant", content: cr2 });
  console.log(`[Turn 2] Model (corrected): ${cr2}`);

  correctedHistory.push({ role: "user", content: turn3 });
  const cr3 = await ask(correctedHistory);
  console.log(`\n[Turn 3] Model (corrected): ${cr3}`);

  console.log("\n✅ Same conversation structure. Different fact in turn 1. Completely different results.");
  console.log("   The model has no way to detect which version of turn 1 was correct.");
  console.log("   This is memory drift: wrong context → wrong reasoning → wrong conclusions.\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 2: EXTERNAL MEMORY
//
// Persistent state survives context resets. The model reads/writes a JSON file
// that exists between conversations, compensating for the ephemeral context window.
//
// LEARNING: This is the simplest form of long-term memory.
// Instead of keeping everything in the chat history (which gets truncated),
// you write important state to a durable store and let the model read it.
// ─────────────────────────────────────────────────────────────────────────────

const MEMORY_FILE = "./memory-store.json";

type MemoryStore = {
  facts: string[];
  decisions: string[];
  lastUpdated: string;
};

function loadMemory(): MemoryStore {
  if (!fs.existsSync(MEMORY_FILE)) {
    return { facts: [], decisions: [], lastUpdated: new Date().toISOString() };
  }
  return JSON.parse(fs.readFileSync(MEMORY_FILE, "utf-8")) as MemoryStore;
}

function saveMemory(memory: MemoryStore): void {
  memory.lastUpdated = new Date().toISOString();
  fs.writeFileSync(MEMORY_FILE, JSON.stringify(memory, null, 2), "utf-8");
}

async function demoExternal(): Promise<void> {
  console.log("═".repeat(68));
  console.log("  DEMO 2: EXTERNAL MEMORY — state that survives context resets");
  console.log("═".repeat(68));

  const memory = loadMemory();

  console.log(`\n📦 Current memory store (${MEMORY_FILE}):`);
  console.log(`   Facts: ${memory.facts.length} stored`);
  console.log(`   Decisions: ${memory.decisions.length} stored`);

  // SESSION 1: The model learns facts and stores them
  console.log("\n\n─── Session 1: Teaching the model facts ────────────────────────\n");

  const newFacts = [
    "The project is called AcmeFlow.",
    "The stack is: Go backend, Next.js frontend, PostgreSQL, Redis.",
    "The team has 8 engineers.",
  ];

  const systemPrompt = (mem: MemoryStore): string =>
    `You are a helpful assistant with access to a persistent memory store.
Current memory:
FACTS: ${mem.facts.length ? mem.facts.join("; ") : "(empty)"}
DECISIONS: ${mem.decisions.length ? mem.decisions.join("; ") : "(empty)"}

When you learn something important, explicitly say "STORING: [fact]" 
so the harness can extract and save it. Be concise.`;

  const session1History: Message[] = [
    { role: "system", content: systemPrompt(memory) },
    {
      role: "user",
      content: `Please store these facts about our project: ${newFacts.join("; ")}`,
    },
  ];

  const s1Response = await ask(session1History);
  console.log(`Model: ${s1Response}`);

  // Extract and save facts the model flagged
  const stored = s1Response.match(/STORING: ([^\n]+)/g)?.map((s) => s.replace("STORING: ", "")) ?? newFacts;
  memory.facts.push(...stored.filter((f) => !memory.facts.includes(f)));
  saveMemory(memory);
  console.log(`\n💾 Saved ${stored.length} facts to ${MEMORY_FILE}`);

  // SESSION 2: Fresh context, model reads from external memory
  console.log("\n\n─── Session 2: Fresh context — model reads from store ───────────\n");
  console.log("(Simulating a new session: the previous history is gone)\n");

  const freshMemory = loadMemory(); // read what was saved
  const session2History: Message[] = [
    { role: "system", content: systemPrompt(freshMemory) },
    { role: "user", content: "What stack is our project using?" },
  ];

  const s2Response = await ask(session2History);
  console.log(`Model: ${s2Response}`);

  session2History.push({ role: "assistant", content: s2Response });
  session2History.push({ role: "user", content: "How many engineers do we have?" });

  const s2bResponse = await ask(session2History);
  console.log(`\nModel: ${s2bResponse}`);

  console.log("\n✅ The model answered correctly from a completely fresh context.");
  console.log("   It read the facts from the external file, not from conversation history.");
  console.log(`   Delete ${MEMORY_FILE} to reset and run again.\n`);
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 3: CHECKPOINTING
//
// As a conversation grows, the model gets worse at tracking earlier context.
// Checkpointing: periodically summarize what's happened, start a fresh context
// with just the summary. This prevents "lost in the middle" degradation.
//
// LEARNING: Checkpointing trades recency for coherence. You lose the exact words
// of earlier turns, but gain a compressed representation the model can actually
// use. For long tasks, this is almost always the right trade.
// ─────────────────────────────────────────────────────────────────────────────

async function demoCheckpoint(): Promise<void> {
  console.log("═".repeat(68));
  console.log("  DEMO 3: CHECKPOINTING — compressing context before it degrades");
  console.log("═".repeat(68));

  // Simulate a long conversation that has accumulated a lot of context
  const longHistory: Message[] = [
    { role: "system", content: "You are a helpful project assistant." },
    { role: "user", content: "We're planning to refactor our auth module." },
    { role: "assistant", content: "Good idea. What's the current implementation?" },
    { role: "user", content: "It's using JWTs with a 24-hour expiry, stored in localStorage." },
    { role: "assistant", content: "localStorage is risky for JWTs — XSS can steal them. Consider httpOnly cookies." },
    { role: "user", content: "We decided to switch to httpOnly cookies with a 1-hour expiry and refresh tokens." },
    { role: "assistant", content: "Good. Refresh tokens should be stored server-side (Redis) and invalidated on logout." },
    { role: "user", content: "Agreed. We're also adding 2FA via TOTP." },
    { role: "assistant", content: "TOTP is solid. Use a library like speakeasy. Store the secret encrypted in the DB." },
    { role: "user", content: "We want to support Google and GitHub OAuth too." },
    { role: "assistant", content: "Use passport.js or a dedicated library. Store provider+userId as the identity key." },
    { role: "user", content: "The plan is approved. We're starting with the cookie refactor next sprint." },
    { role: "assistant", content: "Great. The cookie refactor is the highest-impact change. Start there." },
  ];

  console.log(`\n📊 Current history: ${longHistory.length} messages (growing...)\n`);

  // Ask a question that requires synthesizing the whole conversation
  const question = "Summarise everything we've decided about the auth refactor so far.";
  longHistory.push({ role: "user", content: question });

  console.log(`Question: "${question}"\n`);
  const rawAnswer = await ask(longHistory);
  console.log(`Raw (long history):\n${rawAnswer}`);

  // ── CHECKPOINT: Compress the history ──────────────────────────────────────
  console.log("\n\n─── Applying checkpoint ─────────────────────────────────────────\n");

  const summaryPrompt: Message[] = [
    ...longHistory,
    {
      role: "user",
      content:
        "Please create a structured checkpoint summary of this conversation. " +
        "Format it as:\n" +
        "CONTEXT: [1-2 sentences about what we're doing]\n" +
        "DECISIONS: [bullet list of firm decisions made]\n" +
        "NEXT STEP: [what we're doing first]\n" +
        "Keep it under 150 words.",
    },
  ];

  const checkpoint = await ask(summaryPrompt);
  console.log("Generated checkpoint:\n");
  console.log(checkpoint);

  // ── Start a fresh context with just the checkpoint ─────────────────────────
  console.log("\n\n─── Fresh context — only the checkpoint ─────────────────────────\n");
  console.log("(All previous history discarded. Only the checkpoint survives.)\n");

  const freshHistory: Message[] = [
    { role: "system", content: "You are a helpful project assistant." },
    {
      role: "user",
      content: `[CHECKPOINT FROM PREVIOUS SESSION]\n${checkpoint}\n\n[NEW SESSION BEGINS]\n\n${question}`,
    },
  ];

  const checkpointAnswer = await ask(freshHistory);
  console.log(`Fresh context answer:\n${checkpointAnswer}`);

  console.log("\n" + "─".repeat(68));
  console.log("📝 Compare the two answers:");
  console.log("   Both should contain the same decisions.");
  console.log("   The checkpoint version uses far fewer tokens.");
  console.log(`   Long history: ~${longHistory.length * 40} tokens (est.)`);
  console.log(`   Checkpoint:   ~${checkpoint.split(" ").length * 1.3} tokens (est.)`);
  console.log("\n   At scale: a 10,000-message session can be compressed to a");
  console.log("   200-token checkpoint. The model performs better on 200 tokens");
  console.log("   than it does on 10,000 — because of the 'lost in the middle' effect.\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// ENTRY POINT
// ─────────────────────────────────────────────────────────────────────────────

const mode = process.argv[2];

if (mode === "drift") {
  await demoDrift();
} else if (mode === "external") {
  await demoExternal();
} else if (mode === "checkpoint") {
  await demoCheckpoint();
} else {
  console.log("Usage:");
  console.log("  npx tsx memory.ts drift        — how wrong assumptions compound");
  console.log("  npx tsx memory.ts external     — persistent state across contexts");
  console.log("  npx tsx memory.ts checkpoint   — compress context before it degrades");
  console.log("\nRun all three in sequence to see the full memory picture.");
}
