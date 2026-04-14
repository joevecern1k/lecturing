# Module 03 — Prompt Engineering

The model's weights are fixed at inference time. The only lever you have is what you put in the context window. Prompt engineering is the craft of using that lever deliberately.

This module runs seven side-by-side comparisons that make the difference visible.

---

## Setup

```bash
cp .env.example .env
# add your OPENAI_API_KEY to .env

npm install
```

---

## Running the demos

Run all demos in sequence:
```bash
npx tsx prompts.ts
# or: npm run demo
```

Run a specific demo:
```bash
npx tsx prompts.ts zero-shot
npx tsx prompts.ts few-shot
npx tsx prompts.ts cot
npx tsx prompts.ts system
npx tsx prompts.ts temperature
npx tsx prompts.ts verbosity
npx tsx prompts.ts multi-turn
```

---

## What each demo shows

### `zero-shot`
Describe the task with no examples. The model's output format is unpredictable because you haven't shown it what you want. Works fine for simple, common tasks.

### `few-shot`
Prepend 2–3 examples before the real input. Run this immediately after `zero-shot` and compare: the output format becomes consistent, and edge cases are handled correctly — without any fine-tuning, just examples in the prompt.

### `cot` — Chain-of-Thought
The same logic puzzle, asked with and without "think step by step." Each reasoning step the model writes becomes a token in context — the model uses its own output as a scratchpad. For harder problems, this is the difference between correct and wrong.

### `system`
The same question — "What is a linked list?" — with three different system prompts. The model's knowledge is identical each time. Only the framing changes. Watch how completely the output style, length, and vocabulary change.

### `temperature`
The same prompt run at temperature 0.0 (twice), 1.0 (twice), and 2.0. Temperature controls *how* the model samples from its probability distribution — not the distribution itself. At 0.0 the output is deterministic; at 2.0 it's experimental.

### `verbosity`
Models trained with human feedback develop a verbosity bias — raters tend to prefer longer answers. The demo shows the same question with and without an explicit brevity instruction. The fix is always to instruct for format explicitly; don't assume the model will be concise by default.

### `multi-turn`
A three-turn conversation built manually by appending each response to the history array. Illustrates that the model has no persistent memory — it only knows what's in the messages you send. The third turn asks the model to "forget" something, and it cannot, because the information is still in the array.

---

## Key takeaway

Every technique here is the same thing: **shaping what goes into the context window**. Zero-shot leaves the context sparse. Few-shot adds examples. CoT adds reasoning steps. System prompts add instructions. Multi-turn adds history. Temperature affects what gets sampled from the output — not the context itself.

The model is always the same function. The input is what you control.
