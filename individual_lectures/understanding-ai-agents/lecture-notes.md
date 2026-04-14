# Understanding AI agents — lecture notes

*See the full generic lesson at `apexflow/notes/areas/side-projects/lecturing/generic-lessons/02-understanding-ai-agents.md`*

## Code modules

- `01-minimal-harness/` — The complete agent in ~75 lines. Bash tool only.
- `02-file-agent/` — File system tools. Give it a task; it decides every step autonomously.
- `03-memory/` — Memory drift demo + external state as a solution.

## Agenda

1. Magic moment — agent demo (Cursor fixing a bug live)
2. What is an agent — the precise definition
3. Five components: model, harness, tools, memory, loop
4. What is a harness — why it matters more than the model
5. AI assistant vs. autonomous agent spectrum
6. Memory drift and the compounding error problem
7. Agentic patterns: ReAct, plan-and-execute, reflection, multi-agent
8. Frameworks: when and when not to use them
9. **Build: minimal harness from scratch** (01-minimal-harness)
10. **Build: file agent** (02-file-agent)
11. **Demo: memory drift** (03-memory)
12. Layers of abstraction
13. What we can and cannot afford to copy
