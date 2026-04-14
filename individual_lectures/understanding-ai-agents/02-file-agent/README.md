# Module 02 — File Agent

Same loop as `01-minimal-harness`. Different tools: specialized file system operations instead of raw bash.

This module demonstrates two things:
1. **Specialized tools vs. bash** — more predictable, more auditable, easier to restrict
2. **Autonomous task completion** — the agent receives a goal and decides every step, including when it's done

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY

npm install
```

---

## Running

**Interactive mode:**
```bash
npx tsx agent.ts
# or: npm start
```

**Run a demo task:**
```bash
npx tsx agent.ts --demo 1   # "Create notes.md with 5 facts about Prague"
npx tsx agent.ts --demo 2   # "Create three color poems + an index"
npx tsx agent.ts --demo 3   # "Create a TypeScript interface file"
npx tsx agent.ts --demo 4   # "Create a TODO list with checkboxes"
npx tsx agent.ts --demo 5   # "Summarize notes.md into summary.md"
```

**Give it any task:**
```bash
npx tsx agent.ts --task "Create a changelog.md that tracks 3 fictional versions of AcmeFlow"
```

All file operations happen in `./workspace/` — a sandboxed directory.

---

## What to watch

Each line shows a tool call the agent chose:

```
📋 Task: Create three color poems + an index.

  [1] 📂 list_directory(dir=".")
      → [empty workspace]

  [2] ✏️  write_file(filepath="red.txt", content="Crimson petals fall...")
      → Written 247 characters to "red.txt".

  [3] ✏️  write_file(filepath="green.txt", content="Moss and emerald...")
      → Written 231 characters to "green.txt".

  [4] ✏️  write_file(filepath="blue.txt", content="Oceans deepen...")
      → Written 219 characters to "blue.txt".

  [5] 📖 read_file(filepath="red.txt")
      → Crimson petals fall...

  [6] ✅ task_complete(summary="Created red.txt, green.txt, blue.txt with poems...")

✅ Done in 6 steps.
```

The agent explored first (step 1), created the files (steps 2–4), verified its work (step 5), then signaled completion (step 6). You didn't tell it to do any of those things in that order.

---

## The `task_complete` tool

This is a deliberate design choice. The agent doesn't stop when text response is empty — it stops when it explicitly calls `task_complete`. This forces the model to:

1. Actively decide it is done (rather than running out of things to say)
2. Produce a structured summary of what it accomplished
3. Make the completion point observable and loggable

In production harnesses this kind of "sentinel tool" is common. The agent signals structured state changes (task done, needs human input, encountered an error) rather than the harness guessing from text output.

---

## Specialized tools vs. bash

Compare with `01-minimal-harness`:

| | Bash only | Specialized tools |
|---|---|---|
| Flexibility | Maximum — anything bash can do | Limited to defined operations |
| Predictability | Low — any command is possible | High — only specific operations |
| Auditability | Hard — free-form command strings | Easy — tool name + structured args |
| Sandboxing | Hard — requires careful restrictions | Easy — built into implementation |
| Error messages | Shell error text | Structured, model-friendly messages |

Neither is better. Bash is more powerful; specialized tools are more controlled. Production coding agents often have both: bash for exploration, specialized tools for write operations (with permission gates).

---

## Classroom experiments

**Experiment 1 — watch the agent verify its work**
Run demo 5 ("Summarize notes.md") when notes.md doesn't exist, then when it does. In the first case, the agent should handle the missing file gracefully. Observe how it adapts based on what `list_directory` returns.

**Experiment 2 — the edit_file tool**
Ask: "Create a file called greetings.txt with 'Hello, World!' then change the greeting to 'Hello, Prague!'" The agent should use write_file then edit_file — a two-step sequence it chose, not you.

**Experiment 3 — tool descriptions matter**
Change the `task_complete` description to "Call this after every single tool call." Rerun any demo. The agent will call task_complete after every step, never completing the full task. This is the description-drives-behavior demonstration from the harness lecture.

---

## Lecture connection

- **Slide 3** — Five components: this is the fully realized version with all five
- **Slide 4** — Specialized tools vs. bash — this module makes the tradeoff concrete
- **Slide 7** — ReAct pattern: the list_directory → read → write → verify sequence is ReAct in action

## Next module

`03-memory/` — memory drift, what happens when context gets too long, and how external state helps.
