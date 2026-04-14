import "dotenv/config";
import OpenAI from "openai";

// LEARNING: The OpenAI client handles auth and HTTP.
// Every call is a POST to https://api.openai.com/v1/chat/completions — a plain web request.
const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });

// Change this if you have access to a different model.
const MODEL = "gpt-5.4-mini";

// ─────────────────────────────────────────────────────────────────────────────
// HELPER — make one API call and print the result with a label
// ─────────────────────────────────────────────────────────────────────────────

type Message = OpenAI.ChatCompletionMessageParam;

async function ask(
  label: string,
  messages: Message[],
  temperature = 1,
): Promise<string> {
  console.log(`\n${"─".repeat(64)}`);
  console.log(`▶ ${label}`);
  console.log("─".repeat(64));

  const response = await client.chat.completions.create({
    model: MODEL,
    messages,
    temperature,
  });

  const content = response.choices[0].message.content ?? "";
  console.log(content);
  console.log(`\n  [tokens: ${response.usage?.total_tokens} total]`);
  return content;
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 1 — ZERO-SHOT
//
// Describe the task only. No examples. No special instructions.
// The model relies entirely on patterns learned during training.
//
// Works well when: the task is common and well-defined.
// Breaks when: formatting matters, the task is ambiguous, or edge cases arise.
// ─────────────────────────────────────────────────────────────────────────────

async function demoZeroShot() {
  await ask("ZERO-SHOT — task description only, no examples", [
    {
      role: "user",
      content: `Classify the sentiment of this review as Positive, Negative, or Neutral.

Review: "The battery lasts forever, but the screen is annoyingly dim in sunlight."`,
    },
  ]);
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 2 — FEW-SHOT
//
// Prepend examples that demonstrate the pattern you want.
// The model pattern-matches against them — no fine-tuning needed.
//
// Why it works: the model has seen billions of "here's the pattern, continue it"
// sequences during training. In-context examples activate that behaviour.
//
// Notice the examples teach TWO things at once:
//   1. The output format (label + one-sentence reason)
//   2. How to classify ambiguous cases (Mixed vs. Positive/Negative)
// ─────────────────────────────────────────────────────────────────────────────

async function demoFewShot() {
  await ask("FEW-SHOT — examples lock in format and edge-case handling", [
    {
      role: "user",
      content: `Classify each review. Format: [LABEL]: [one-sentence reason]
Labels: Positive | Negative | Mixed

Examples:
Review: "Absolutely love this, would buy again."
→ Positive: Enthusiastic endorsement with intent to repurchase.

Review: "Arrived broken. Terrible experience."
→ Negative: Product damaged on arrival, no positive offset.

Review: "Great camera, but the battery drains in 4 hours."
→ Mixed: Strong camera praise offset by a significant battery complaint.

Now classify:
Review: "The battery lasts forever, but the screen is annoyingly dim in sunlight."`,
    },
  ]);

  // LEARNING: Compare this output to the zero-shot result.
  // Few-shot produces consistent labelling AND a reason, because the examples
  // demonstrated both. Zero-shot had to guess the expected format.
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 3 — CHAIN-OF-THOUGHT (CoT)
//
// Ask the model to reason step-by-step before answering.
// This dramatically improves accuracy on multi-step problems.
//
// WHY it works — and this is important:
//   Each reasoning step the model writes becomes a TOKEN.
//   That token is in context when the next step is generated.
//   The model is using its own previous output as a scratchpad.
//   You are extending the "working memory" available to the model.
//
//   Compare to the default: without CoT, the model generates the answer token
//   immediately after the question — with nothing in between to reason with.
// ─────────────────────────────────────────────────────────────────────────────

async function demoCot() {
  const puzzle = `Alice, Bob, and Charlie are standing in a row.
- Alice is not next to Charlie.
- Bob is not at either end.
Who is in the middle?`;

  // Without CoT: the model answers based on pattern-matching.
  // It may get this right (it's a common puzzle) — but watch how.
  await ask("WITHOUT CoT — answer immediately", [
    { role: "user", content: puzzle + "\n\nAnswer with the name only." },
  ]);

  // With CoT: the model builds its reasoning in the context window.
  // The final answer is conditioned on the correct reasoning, not just pattern-matching.
  await ask('WITH CoT — "think step by step"', [
    {
      role: "user",
      content: puzzle + "\n\nThink through this step by step before giving your final answer.",
    },
  ]);

  // LEARNING: On simple puzzles, both approaches often succeed.
  // Run this with a harder problem (multi-step math, longer logic chains)
  // and the gap becomes dramatic. CoT is essential for anything that requires
  // more than one inferential step.
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 4 — SYSTEM PROMPT
//
// The system prompt is a separate, privileged context that frames everything after.
// The model is trained to treat it as higher-authority than user messages.
//
// Use it to set: role, persona, format constraints, forbidden behaviours.
// Put stable instructions here so you don't repeat them in every user turn.
//
// Here we ask the exact same question with three different system prompts
// and watch how completely the output changes — same model, same weights.
// ─────────────────────────────────────────────────────────────────────────────

async function demoSystemPrompt() {
  const question = "What is a linked list?";

  // No system prompt — the model defaults to a general helpful assistant.
  await ask("NO system prompt — default behaviour", [
    { role: "user", content: question },
  ]);

  // Strict engineering persona — three sentences, no analogies, time complexity required.
  await ask("SYSTEM: strict senior engineer", [
    {
      role: "system",
      content:
        "You are a senior software engineer. Answer in at most 3 sentences. " +
        "Assume a professional audience. No analogies. " +
        "Always include the time complexity of any data structure you mention.",
    },
    { role: "user", content: question },
  ]);

  // Explain-to-a-child persona — analogy required, no jargon, 4 sentences max.
  await ask("SYSTEM: explain to a curious 10-year-old", [
    {
      role: "system",
      content:
        "You explain technical concepts to curious 10-year-olds. " +
        "Every explanation must use one real-world analogy. " +
        "Never use technical jargon. Maximum 4 sentences.",
    },
    { role: "user", content: question },
  ]);

  // LEARNING: The model's knowledge did not change. Its weights are identical.
  // Only the context changed. The system prompt is the steering wheel — the engine is always the same.
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 5 — TEMPERATURE
//
// Temperature controls how the model samples from its probability distribution.
//
// At temperature=0:  always picks the highest-probability token.
//                    Deterministic. Same input → same output, every time.
//                    Use for: code, structured output, factual Q&A.
//
// At temperature=1:  samples according to the raw probability distribution.
//                    The default. Balanced coherence and variety.
//
// At temperature=2:  probability distribution is flattened — unlikely tokens
//                    become much more likely. Creative but sometimes incoherent.
//                    Use for: brainstorming, creative writing, diverse alternatives.
//
// IMPORTANT: Temperature is POST-PROCESSING on the model's output logits.
// The model has not changed. It produces the same probability distribution.
// Temperature controls how you sample from it. It is an external knob, not
// something intrinsic to how the model thinks.
// ─────────────────────────────────────────────────────────────────────────────

async function demoTemperature() {
  const messages: Message[] = [
    { role: "user", content: "Describe rain in one sentence." },
  ];

  await ask("TEMPERATURE 0.0 — deterministic, always the same", messages, 0);
  await ask("TEMPERATURE 0.0 — run again to confirm", messages, 0);
  await ask("TEMPERATURE 1.0 — default, balanced", messages, 1);
  await ask("TEMPERATURE 1.0 — notice it varies slightly", messages, 1);
  await ask("TEMPERATURE 2.0 — chaotic, experimental", messages, 2);
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 6 — VERBOSITY BIAS (a prompt pitfall)
//
// Models trained with RLHF (human feedback) develop a verbosity bias.
// Human raters tend to prefer longer, more confident-sounding answers —
// even when a short correct answer is better.
//
// The fix: instruct for brevity explicitly. Don't rely on the model's
// internal judgment about when to be concise — it doesn't exist.
// ─────────────────────────────────────────────────────────────────────────────

async function demoVerbosity() {
  const question = "What does 'idempotent' mean?";

  // Without instruction: expect a preamble, definition, examples, summary.
  await ask("WITHOUT brevity instruction — default verbosity", [
    { role: "user", content: question },
  ]);

  // With explicit instruction: the model respects hard constraints well.
  await ask("WITH explicit brevity instruction", [
    {
      role: "system",
      content: "Answer in exactly one sentence. No preamble, no examples, no follow-up offer.",
    },
    { role: "user", content: question },
  ]);

  // LEARNING: This also illustrates why system prompts matter for production use.
  // Without them, every response reflects the model's RLHF-trained defaults,
  // not your product's voice or format requirements.
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 7 — MULTI-TURN CONVERSATION
//
// The model has no persistent memory. Everything it "remembers" is in the
// messages array — the conversation history you send with each request.
//
// Each API call is stateless. You are responsible for maintaining the history
// and sending it back on every call. The model sees only what you include.
// ─────────────────────────────────────────────────────────────────────────────

async function demoMultiTurn() {
  console.log(`\n${"═".repeat(64)}`);
  console.log("  DEMO: MULTI-TURN (conversation with history)");
  console.log("═".repeat(64));

  // LEARNING: We build the history manually — adding each response before the next call.
  // This is exactly what every chat interface does under the hood.
  // There is no magic session. It is just an array being extended.

  const history: Message[] = [];

  async function turn(userMessage: string): Promise<void> {
    console.log(`\n  You: ${userMessage}`);
    history.push({ role: "user", content: userMessage });

    const response = await client.chat.completions.create({
      model: MODEL,
      messages: history,
    });

    const reply = response.choices[0].message.content ?? "";
    console.log(`  Assistant: ${reply}`);
    history.push({ role: "assistant", content: reply });
  }

  // A three-turn conversation. Each turn has access to all prior turns.
  await turn("My name is Jan and I work at Make.com.");
  await turn("What do you know about me so far?");
  await turn("Now forget my name and tell me what you still know about me.");

  // LEARNING: Notice what happens on the third turn.
  // The model cannot actually forget — it still sees the first message in history.
  // This demonstrates that "memory" in LLMs is really just context window content.
  // You can only truly remove a fact by removing it from the messages array.
}

// ─────────────────────────────────────────────────────────────────────────────
// RUNNER
// ─────────────────────────────────────────────────────────────────────────────

const demos: Record<string, () => Promise<void>> = {
  "zero-shot": demoZeroShot,
  "few-shot": demoFewShot,
  cot: demoCot,
  system: demoSystemPrompt,
  temperature: demoTemperature,
  verbosity: demoVerbosity,
  "multi-turn": demoMultiTurn,
};

const arg = process.argv[2];

if (!arg || arg === "all") {
  console.log("Running all prompt engineering demos...");
  console.log("(Run with a specific name to run just one)\n");

  for (const [name, fn] of Object.entries(demos)) {
    console.log(`\n${"═".repeat(64)}`);
    console.log(`  ${name.toUpperCase()}`);
    console.log("═".repeat(64));
    await fn();
  }
} else if (demos[arg]) {
  await demos[arg]();
} else {
  console.error(`Unknown demo: "${arg}"`);
  console.error(`Available: ${Object.keys(demos).join(" | ")}`);
  process.exit(1);
}
