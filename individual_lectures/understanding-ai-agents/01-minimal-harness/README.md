# Module 01 — The Minimal Harness

A complete agent in ~75 lines. One tool: `bash`. The model decides everything else.

This is the Feynman exercise for agents. If you understand every line of this file, you understand every agentic system — Claude Code, Cursor, Devin — at the architectural level. Everything else is elaboration.

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY

npm install
```

## Running

```bash
npx tsx harness.ts
# or: npm start
```

The agent runs in **your current directory**. It can read and write files, run commands, search, and do anything bash can do.

---

## What to watch

Each `[$step] $ command` line is a bash call the agent decided to make. You did not tell it to run these commands. You gave it a goal. It figured out the sequence.

```
You: How many lines of TypeScript are in this project?

  [1] $ find . -name "*.ts" -not -path "*/node_modules/*"
      ./harness.ts

  [2] $ wc -l harness.ts
      148 harness.ts

🤖  This project has 1 TypeScript file (harness.ts) with 148 lines.
```

The model used 2 tool calls it chose itself: first find the files, then count lines. That's the agent loop running.

---

## The three things to understand

**1. The loop is the agent.**
Remove the `while (true)` and you have a chatbot. Add it back and you have an agent. The only structural difference between a chatbot and an agent is the loop.

**2. The model controls the loop.**
The loop exits when `message.tool_calls` is empty. The model decides when to stop calling tools. You don't program the exit condition — the model infers it from whether the task is complete.

**3. History is the only memory.**
After each run, delete `history` from memory. The agent forgets everything. That array is the agent's entire state. Persistent memory requires writing to a file or database between sessions.

---

## Classroom experiments

**Experiment 1 — remove the tool**
Delete the `TOOLS` array and replace with `tools: []`. Now ask a task that requires reading files. The model will try to answer from training data and either hallucinate or admit it can't. This makes concrete what the harness provides.

**Experiment 2 — change the system prompt**
Change the system prompt to "You are a cynical assistant who complains about tasks but eventually does them." Ask any task. The behavior changes completely, the bash calls stay the same. This shows that the system prompt steers reasoning while the tool stays functional.

**Experiment 3 — inspect history mid-run**
Add `console.log(JSON.stringify(history, null, 2))` before the model call. Run the agent and ask a multi-step task. You'll see exactly what the model sees on each iteration — how tool results get appended, how the history grows, how context accumulates.

**Experiment 4 — give it a task with an error**
Ask the agent to run a command that will fail: "Run `cat nonexistent_file.txt`." Watch it receive the error, decide what to do, and (usually) self-correct. The harness returns errors to the model as a string instead of throwing — this is what allows self-correction.

---

## Lecture connection

- **Slide 3** — Five agent components: this file implements all five
- **Slide 4** — What a harness is: this is the harness
- **Slides 9–10** — Build the minimal harness: this is the build

## Next module

`02-file-agent/` — the same pattern, with specialized file system tools and a concrete task to complete autonomously.
