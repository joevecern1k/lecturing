# Module 03 — Memory

The hardest part of building reliable agents is memory. This module makes three memory problems concrete:

1. **Drift** — a wrong assumption early in a conversation corrupts all later reasoning
2. **External state** — how to persist facts across context resets using a file
3. **Checkpointing** — how to compress a long history before it degrades accuracy

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY

npm install
```

---

## Running

```bash
npx tsx memory.ts drift         # or: npm run drift
npx tsx memory.ts external      # or: npm run external
npx tsx memory.ts checkpoint    # or: npm run checkpoint
```

Run them in this order — each builds on the previous.

---

## Demo 1: Drift

Plants a wrong fact in turn 1 (API rate limit = 10 req/s, when the real limit is 100), then asks the model to do progressively more reasoning based on it.

**What to watch:** Every individual answer looks correct and confident. The math is right. The logic is valid. But every answer is wrong, because the foundation is wrong. The model has no mechanism to question premises — it reasons from what is in context.

The second half of the demo repeats the same conversation with the correct fact and shows how dramatically the conclusions differ.

**The lesson:** This is not a model failure. This is a structural property of how context works. Any wrong assumption injected early — by the user, by a tool result, by a previous agent — will propagate forward and compound. Production agents need explicit mechanisms to validate premises, not just rely on the model to notice.

---

## Demo 2: External memory (`memory-store.json`)

Session 1: teaches the model facts about a project. The harness extracts and saves them to `memory-store.json`.

Session 2: completely fresh context (no previous history). The harness loads the stored facts into the system prompt. The model answers questions using facts it has never seen in *this* conversation.

**What to watch:** The model answers correctly in session 2 despite having no history. The facts came from the file, not from the conversation. This is the minimal version of long-term memory.

**The lesson:** In-context memory (the conversation history) is temporary and limited. External memory (files, databases, vector stores) is persistent and unlimited. The harness is responsible for reading external memory into context at the right time and writing new state out of context when it's generated.

**Reset the demo:** Delete `memory-store.json` and run again to see session 2 fail without stored facts.

---

## Demo 3: Checkpointing

Simulates a long conversation (auth refactor planning, ~12 messages). Asks the model to summarize the full conversation. Then:

1. Uses the model itself to generate a structured checkpoint (~150 words)
2. Discards the full history
3. Starts a fresh context with only the checkpoint
4. Asks the same summary question

**What to watch:** Both answers should contain the same decisions. The checkpoint answer uses a fraction of the tokens. The token counts at the end show the compression ratio.

**The lesson:** Models degrade on long contexts — they lose track of earlier information ("lost in the middle"). Periodic checkpointing trades the exact words of earlier turns for a compressed representation the model can actually use. For tasks longer than ~20 steps, this is almost always the right trade.

---

## Memory strategies at a glance

| Strategy | What it solves | Cost | Limitation |
|---|---|---|---|
| In-context (full history) | Nothing — this is the default | Low | Context window fills up; model degrades |
| External state (JSON/DB) | Cross-session persistence | Medium | Only works for structured, pre-known facts |
| RAG (vector search) | Large knowledge bases | Medium | Retrieval quality determines answer quality |
| Checkpointing | Long context degradation | Medium (extra model call) | Lossy — exact wording is lost |
| Human-in-the-loop | Catastrophic wrong turns | High (interrupts flow) | Slows the agent down |

Production agents use all of these. Which one you lean on depends on your task length, tolerance for errors, and latency budget.

---

## Lecture connection

- **Slide 6** — Memory drift and the compounding error problem: demo 1 is this, made concrete
- **Slide 3, component 4** — The four layers of agent memory: demos 2 and 3 implement two of them
- **Slide 11** — What we can't afford to copy: agents without memory management fail quietly on long tasks

## Previous modules

- `01-minimal-harness/` — the loop
- `02-file-agent/` — specialized tools
