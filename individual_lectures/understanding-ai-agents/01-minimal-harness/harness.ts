import "dotenv/config";
import OpenAI from "openai";
import { execSync } from "child_process";
import * as readline from "readline";

// ─────────────────────────────────────────────────────────────────────────────
// THE MINIMAL HARNESS
//
// This is a complete agent. Not a toy, not a simplified demo —
// a real agent that can read files, write code, run commands, and chain
// tool calls autonomously until it decides the task is done.
//
// Count the lines. It is about 75 lines of logic (excluding comments).
// Claude Code, at its core, is this. Everything else is elaboration.
// ─────────────────────────────────────────────────────────────────────────────

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });
const MODEL = "gpt-5.4-mini";

// ─────────────────────────────────────────────────────────────────────────────
// TOOL DEFINITION
//
// We give the agent exactly one tool: bash.
// With bash, it can do EVERYTHING:
//   - Read files:  cat, head, tail
//   - List dirs:   ls, find, tree
//   - Search:      grep, rg
//   - Write files: echo "..." > file, tee
//   - Run code:    node, python, tsx
//   - Network:     curl, wget
//
// LEARNING: The description is the entire interface between the model and the tool.
// The model reads this string and decides how and when to call it.
// The implementation below is invisible to the model.
// ─────────────────────────────────────────────────────────────────────────────

const TOOLS: OpenAI.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "bash",
      description:
        "Run a bash command and return its output. " +
        "Use this to read files (cat, head), list directories (ls, find), " +
        "search code (grep, rg), write files (echo, tee), run scripts, or do anything else. " +
        "Commands run in the current working directory. " +
        "Prefer non-destructive commands unless the user explicitly asks to modify something.",
      parameters: {
        type: "object",
        properties: {
          command: {
            type: "string",
            description: "The bash command to run.",
          },
        },
        required: ["command"],
      },
    },
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// TOOL IMPLEMENTATION
//
// LEARNING: The model cannot run bash. It cannot run anything.
// It emits the string "bash" with a command argument.
// This function actually runs it.
//
// The model never sees this code. It only sees what you return.
// ─────────────────────────────────────────────────────────────────────────────

function runBash(command: string): string {
  try {
    // SAFETY NOTE FOR PRODUCTION: In a real system you would sandbox this.
    // execSync gives the agent full access to the shell — this is intentional
    // for the demo (it lets the agent do anything) but dangerous in production.
    const output = execSync(command, {
      encoding: "utf-8",
      timeout: 15_000,     // 15s timeout — prevents infinite loops
      maxBuffer: 100_000,  // 100KB output cap — prevents context flooding
      cwd: process.cwd(),
    });
    return output || "(command completed with no output)";
  } catch (err: unknown) {
    // Return errors to the model so it can decide what to do about them.
    // LEARNING: If you throw here instead of returning, the harness crashes.
    // If you return the error string, the model can self-correct.
    const error = err as { stdout?: string; stderr?: string; message?: string };
    return `ERROR: ${error.stderr ?? error.stdout ?? error.message ?? String(err)}`;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// THE CONVERSATION HISTORY
//
// LEARNING: This array IS the agent's memory. Every message, every tool call,
// every tool result — it all lives here. The model sees only this array.
// There is no other state.
// ─────────────────────────────────────────────────────────────────────────────

const history: OpenAI.ChatCompletionMessageParam[] = [
  {
    role: "system",
    content:
      "You are a helpful coding assistant with access to a bash tool. " +
      "Use it to explore the file system, read files, run commands, and complete tasks. " +
      "Think step by step. Use bash to verify your work. " +
      "When you are done with a task, say so clearly.",
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// THE AGENT LOOP
//
// LEARNING: This is the heartbeat. Read this function slowly.
//
// The loop runs until the model produces a response with no tool calls.
// The model decides when it's done — not you. Not the user. The model.
// That decision is what makes this an agent, not just a chatbot.
// ─────────────────────────────────────────────────────────────────────────────

async function runAgent(userMessage: string): Promise<void> {
  history.push({ role: "user", content: userMessage });

  let step = 0;

  while (true) {
    step++;

    // ── Call the model ──────────────────────────────────────────────────────
    const response = await client.chat.completions.create({
      model: MODEL,
      messages: history,
      tools: TOOLS,
      tool_choice: "auto",
    });

    const message = response.choices[0].message;

    // Always append the model's response BEFORE executing tool calls.
    // The history must stay coherent: every tool result must follow its tool call.
    history.push(message);

    // ── No tool calls → the model is done ──────────────────────────────────
    if (!message.tool_calls || message.tool_calls.length === 0) {
      console.log(`\n🤖  ${message.content ?? ""}\n`);
      return;
    }

    // ── Execute tool calls ──────────────────────────────────────────────────
    for (const call of message.tool_calls) {
      const args = JSON.parse(call.function.arguments) as { command: string };

      console.log(`\n  [${ step}] $ ${args.command}`);
      const result = runBash(args.command);

      // Print a preview so the audience can see what's happening
      const preview = result.length > 200 ? result.slice(0, 200) + "..." : result;
      console.log(`      ${preview.replace(/\n/g, "\n      ")}`);

      // Append the result — the model will see this on the next loop iteration
      history.push({
        role: "tool",
        tool_call_id: call.id,
        content: result,
      });
    }

    // Loop back — send the updated history to the model
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// CLI
// ─────────────────────────────────────────────────────────────────────────────

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

console.log("┌──────────────────────────────────────────────────────────┐");
console.log("│  01 — Minimal Harness (bash only)                       │");
console.log("│  The agent runs bash commands until it decides it's done │");
console.log("│  Type 'exit' to quit                                     │");
console.log("└──────────────────────────────────────────────────────────┘");
console.log("\nThe agent runs in your current directory. Try:");
console.log("  • What files are in the current directory?");
console.log("  • Read the README and summarise it in 3 bullets.");
console.log("  • How many lines of TypeScript are in this project?");
console.log("  • Create a file called hello.txt with a haiku about agents.");
console.log("  • What is the largest file in this directory?\n");

const prompt = (): void => {
  rl.question("You: ", async (input) => {
    const msg = input.trim();
    if (!msg || msg.toLowerCase() === "exit") {
      console.log("Goodbye.");
      rl.close();
      return;
    }
    await runAgent(msg);
    prompt();
  });
};

prompt();
