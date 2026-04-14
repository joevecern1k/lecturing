# Module 04 — Function Calling & The Agent Loop

Everything covered so far: the model produces text. This module gives it tools it can invoke — and puts it inside a loop that runs until the model decides it's done.

That loop is the structural core of every agentic system.

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY to .env

npm install
```

---

## Running

```bash
npx tsx index.ts
# or: npm start
```

You'll get an interactive CLI. Type a message and watch the loop run.

---

## What to observe

Every tool call is printed with a `🔧` marker. Every loop back to the model is marked `🔄`. The model's final response is marked `🤖`.

For a question that requires one tool call:
```
You: What time is it?

  🔧  [loop 1] get_current_time({})
  ✅  Monday, 13 April 2026 at 14:32:00 Central European Summer Time
  🔄  Sending results back to model...

🤖  It's currently Monday, 13 April 2026 at 14:32 CEST.
```

For a question that chains multiple tools:
```
You: Tell me about Alan Turing and calculate how old he would be today.

  🔧  [loop 1] get_wikipedia_summary({"topic":"Alan Turing"})
  ✅  Alan Turing (mathematician): Alan Mathison Turing was an English mathematician...
  🔧  [loop 1] get_current_time({})
  ✅  Monday, 13 April 2026 at 14:32:00 Central European Summer Time
  🔄  Sending results back to model...

  🔧  [loop 2] calculate({"expression":"2026 - 1912"})
  ✅  2026 - 1912 = 114
  🔄  Sending results back to model...

🤖  Alan Turing (1912–1954) was a pioneering mathematician... He would be 114 years old today.
```

Notice: the model made parallel tool calls in loop 1, saw the results, then decided it needed a calculation — so loop 2 ran automatically. You wrote none of that logic. The model drove the sequence.

---

## Tools available

| Tool | What it does | Implementation |
|------|-------------|----------------|
| `get_current_time` | Returns current date/time in Prague | Real — `new Date()` |
| `calculate` | Evaluates a math expression | Real — safe `Function()` eval |
| `get_wikipedia_summary` | Fetches a Wikipedia summary | Real — Wikipedia REST API |
| `search_topics` | Searches Wikipedia for article titles | Real — Wikipedia OpenSearch API |

All four tools make real calls. No mocking. This is to show that the model's tool calls produce actual effects in the world — the model is just requesting them.

---

## Debug command

Type `history` at the prompt to print the full conversation history array. This shows exactly what the model sees on every API call — including all tool calls and results appended as messages.

```
You: history
── Full conversation history ──
[
  { "role": "system", "content": "You are a helpful research assistant..." },
  { "role": "user", "content": "What time is it?" },
  { "role": "assistant", "tool_calls": [...] },
  { "role": "tool", "tool_call_id": "call_abc123", "content": "Monday, 13 April..." },
  { "role": "assistant", "content": "It's currently Monday, 13 April..." }
]
```

This makes concrete what "the context window is the model's entire world" means — every tool result, every assistant message, every user message is just another item in this array.

---

## Suggested experiments

**Experiment 1 — description matters**
Change the description of `get_current_time` to something vague, like `"Returns some date information."` Then ask "What time is it?" multiple times. Does the model still reliably call the tool?

**Experiment 2 — the model lies if you lie**
Change `get_current_time` to return a fixed fake date: `"1 January 1900"`. Ask the model how old Alan Turing would be. It will calculate based on the fake date with complete confidence. The model cannot verify tool results.

**Experiment 3 — remove a tool**
Delete `search_topics` from `TOOL_DEFINITIONS`. Ask a vague question like "Tell me about attention in AI." The model now has to guess the exact Wikipedia title for `get_wikipedia_summary` — watch what happens when it gets it wrong.

**Experiment 4 — parallel vs sequential**
Ask "What time is it, and what is 2 to the power of 10, and who is Andrej Karpathy?" The model will likely call all three tools in a single response (loop 1 shows three `🔧` calls before a single `🔄`). That's parallel tool use — the model batches calls when they're independent.

---

## The loop in plain terms

```
1. User sends a message
2. Append message to history
3. Call model with full history + tool definitions
4. If model returns tool calls:
     - Execute each tool
     - Append results to history
     - Go to step 3
5. If model returns text:
     - Print it
     - Done
```

This is all of it. Every agentic system — Cursor, Claude Code, OpenAI Codex, any framework you'll ever use — is this loop with a more elaborate tool set and more sophisticated history management.

---

## Lecture connection

- **Slide 14** — Function calling: definitions, the loop, why descriptions matter
- **Slide 15** — How all of this leads to agents: long-running loops, self-querying

## Previous module

`03-prompt-engineering/` — shaping what goes into the context window

## Next lecture

Agents — building a full harness from scratch, memory strategies, layers of abstraction.
