import "dotenv/config";
import OpenAI from "openai";
import * as readline from "readline";

// LEARNING: Same client, same API — just a POST to /v1/chat/completions.
// What changes in this module: we also send a `tools` array, and we run
// the response through a loop instead of printing it immediately.
const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });

const MODEL = "gpt-5.4-mini";

// ─────────────────────────────────────────────────────────────────────────────
// TOOL DEFINITIONS
//
// This is what the model sees. It does NOT see the implementation below.
// It reads the name and description, and decides whether and how to call the tool.
//
// The description is the most important part — it determines call reliability.
// A vague description produces inconsistent tool use. A specific description
// that includes "use this when..." dramatically improves accuracy.
// ─────────────────────────────────────────────────────────────────────────────

const TOOL_DEFINITIONS: OpenAI.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "get_current_time",
      description:
        "Returns the current date and time in Prague (CET/CEST). " +
        "Use this whenever the user asks what time or date it is, " +
        "or when you need the current time for any calculation.",
      parameters: {
        type: "object",
        properties: {},
        required: [],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "calculate",
      description:
        "Evaluates a mathematical expression and returns the numeric result. " +
        "Use for any arithmetic, percentage calculations, powers, or unit conversions. " +
        "Supports: +, -, *, /, ** (exponent), and parentheses. " +
        "Examples: '(15 * 8) / 100', '2 ** 32', '1_000_000 / 365'.",
      parameters: {
        type: "object",
        properties: {
          expression: {
            type: "string",
            description: "A mathematical expression using standard operators and parentheses.",
          },
        },
        required: ["expression"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_wikipedia_summary",
      description:
        "Fetches a short factual summary of a topic from Wikipedia. " +
        "Use this when the user asks about a person, place, event, technology, or concept " +
        "and you want accurate, up-to-date information rather than relying on training data. " +
        "Pass the Wikipedia page title exactly (e.g. 'Alan Turing', 'Transformer (deep learning)', 'Prague').",
      parameters: {
        type: "object",
        properties: {
          topic: {
            type: "string",
            description: "The Wikipedia article title to look up.",
          },
        },
        required: ["topic"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search_topics",
      description:
        "Searches Wikipedia for articles matching a query and returns a list of relevant titles. " +
        "Use this BEFORE get_wikipedia_summary when you are not sure of the exact article title. " +
        "Returns up to 5 matching page titles you can then fetch with get_wikipedia_summary.",
      parameters: {
        type: "object",
        properties: {
          query: {
            type: "string",
            description: "A search query (e.g. 'attention mechanism deep learning').",
          },
        },
        required: ["query"],
      },
    },
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// TOOL IMPLEMENTATIONS
//
// Your code. The model never sees this — it only sees the result you return.
// This separation is what makes function calling powerful:
// you can change the implementation entirely without the model knowing.
// You can mock it, call a different API, add caching — the model is unaware.
// ─────────────────────────────────────────────────────────────────────────────

function get_current_time(): string {
  return new Date().toLocaleString("en-GB", {
    dateStyle: "full",
    timeStyle: "long",
    timeZone: "Europe/Prague",
  });
}

function calculate(expression: string): string {
  // Only allow digits, operators, spaces, underscores (numeric separators), and dots.
  if (!/^[\d\s+\-*/().**_]+$/.test(expression)) {
    return `Error: expression contains invalid characters — only numbers and operators allowed.`;
  }
  try {
    // Function constructor is safer than eval: it doesn't have access to local scope.
    const result = Function(`"use strict"; return (${expression.replace(/_/g, "")})`)();
    return `${expression} = ${result}`;
  } catch (e) {
    return `Error evaluating "${expression}": ${e}`;
  }
}

async function get_wikipedia_summary(topic: string): Promise<string> {
  // LEARNING: This is a real HTTP call to the free Wikipedia REST API — no auth needed.
  // The model did NOT make this request. YOUR CODE did.
  // The model sees only the string you return. It has no idea what URL you called,
  // whether you cached the result, or whether this is real data at all.
  const url = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(topic)}`;
  const response = await fetch(url);

  if (!response.ok) {
    return `Wikipedia page not found for: "${topic}". Try search_topics first to find the exact title.`;
  }

  const data = (await response.json()) as { extract?: string; title?: string; description?: string };
  if (!data.extract) return `No summary available for "${topic}".`;

  // Return title + first 800 chars of the summary — enough context without flooding the window.
  return `${data.title} (${data.description ?? ""}): ${data.extract.slice(0, 800)}`;
}

async function search_topics(query: string): Promise<string> {
  // Wikipedia's opensearch API — returns up to 5 matching titles.
  const url = `https://en.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(query)}&limit=5&format=json&origin=*`;
  const response = await fetch(url);

  if (!response.ok) return `Search failed for: "${query}"`;

  const data = (await response.json()) as [string, string[]];
  const titles = data[1];
  if (!titles.length) return `No Wikipedia articles found for: "${query}"`;

  return `Found ${titles.length} articles:\n${titles.map((t, i) => `${i + 1}. ${t}`).join("\n")}`;
}

// ─────────────────────────────────────────────────────────────────────────────
// TOOL DISPATCHER
//
// Routes the model's tool call to the right implementation.
// In a production system this could be dynamic (a registry), but explicit
// switch statements make the flow obvious for learning purposes.
// ─────────────────────────────────────────────────────────────────────────────

async function executeTool(
  name: string,
  args: Record<string, string>,
): Promise<string> {
  switch (name) {
    case "get_current_time":
      return get_current_time();
    case "calculate":
      return calculate(args.expression);
    case "get_wikipedia_summary":
      return await get_wikipedia_summary(args.topic);
    case "search_topics":
      return await search_topics(args.query);
    default:
      return `Unknown tool: "${name}". Check the tool definitions.`;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// THE CONVERSATION HISTORY
//
// LEARNING: This array IS the model's memory. There is no other storage.
// Everything the model knows about this conversation lives here.
// Each API call sends the entire array — the model is stateless between calls.
// ─────────────────────────────────────────────────────────────────────────────

const history: OpenAI.ChatCompletionMessageParam[] = [
  {
    role: "system",
    content:
      "You are a helpful research assistant with access to tools. " +
      "Always use tools for current information — time, calculations, and factual lookups. " +
      "When looking up a topic on Wikipedia, use search_topics first if you are unsure of the exact title. " +
      "Be concise in your final response.",
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// THE AGENT LOOP
//
// This is the core pattern. Study this function carefully.
//
// The loop runs until the model produces a response with NO tool calls.
// The model decides when it has enough information — not us.
// We just keep executing whatever it requests and feeding back the results.
//
// Each iteration:
//   1. Call the model with the full conversation history
//   2. If the model returns tool calls → execute them, append results, loop again
//   3. If the model returns text (no tool calls) → print it and stop
// ─────────────────────────────────────────────────────────────────────────────

async function chat(userMessage: string): Promise<void> {
  history.push({ role: "user", content: userMessage });

  let loopCount = 0;
  const MAX_LOOPS = 10; // safety guard against infinite loops

  while (loopCount < MAX_LOOPS) {
    loopCount++;

    // Step 1: Call the model
    const response = await client.chat.completions.create({
      model: MODEL,
      messages: history,
      tools: TOOL_DEFINITIONS,
      // "auto" = model decides whether to call a tool or respond directly.
      // Alternatives: "none" (force text response), "required" (force tool call),
      // or { type: "function", function: { name: "..." } } (force a specific tool).
      tool_choice: "auto",
    });

    const assistantMessage = response.choices[0].message;

    // Step 2: Always append the model's response to history — even tool call responses.
    // The history must be coherent: every tool result must follow the tool call that
    // requested it, or the API will reject the request.
    history.push(assistantMessage);

    // Step 3: Check whether the model wants to call tools
    if (!assistantMessage.tool_calls || assistantMessage.tool_calls.length === 0) {
      // No tool calls — the model has its answer. Print and exit the loop.
      console.log(`\n🤖  ${assistantMessage.content ?? ""}\n`);
      return;
    }

    // Step 4: Execute each tool call and collect results
    // LEARNING: The model can request multiple tools in a single response.
    // We run them all, then send all results back together in the next request.
    for (const toolCall of assistantMessage.tool_calls) {
      const name = toolCall.function.name;
      const args = JSON.parse(toolCall.function.arguments || "{}") as Record<string, string>;

      // Print the tool call visibly so students can see the loop in action
      console.log(`\n  🔧  [loop ${loopCount}] ${name}(${JSON.stringify(args)})`);

      const result = await executeTool(name, args);

      // Truncate long results in the display (but send the full result to the model)
      const displayResult = result.length > 120 ? result.slice(0, 120) + "..." : result;
      console.log(`  ✅  ${displayResult}`);

      // Step 5: Append the tool result to history
      // LEARNING: The tool_call_id links this result to the specific call that requested it.
      // This matters when the model made multiple tool calls — it needs to know
      // which result belongs to which call.
      history.push({
        role: "tool",
        tool_call_id: toolCall.id,
        content: result,
      });
    }

    // Step 6: Loop back — send the updated history (now including tool results)
    // to the model so it can continue reasoning.
    console.log(`\n  🔄  Sending results back to model...`);
  }

  console.error(`\n⚠️  Reached maximum loop count (${MAX_LOOPS}). Something may be stuck.`);
}

// ─────────────────────────────────────────────────────────────────────────────
// CLI — interactive chat loop
// ─────────────────────────────────────────────────────────────────────────────

const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
});

console.log("┌──────────────────────────────────────────────────────────┐");
console.log("│  Module 04 — Function Calling & The Agent Loop          │");
console.log("│  Tools: time · calculator · wikipedia · search          │");
console.log("│  Type 'exit' to quit  |  'history' to see full context  │");
console.log("└──────────────────────────────────────────────────────────┘");
console.log("\nTry these (watch for 🔧 tool calls and 🔄 loop iterations):");
console.log("  • What time is it right now?");
console.log("  • Who invented the transformer architecture? When?");
console.log("  • How many seconds are in a year? Show me the calculation.");
console.log("  • What is 2 to the power of 32?");
console.log("  • Tell me about Alan Turing and calculate how old he would be today.");
console.log("  • What is attention in the context of deep learning?");
console.log("");

function promptUser(): void {
  rl.question("You: ", async (input) => {
    const trimmed = input.trim();

    if (!trimmed) {
      promptUser();
      return;
    }

    if (trimmed.toLowerCase() === "exit") {
      console.log("\nGoodbye.");
      rl.close();
      return;
    }

    // Hidden debug command: print the full history to understand what the model sees
    if (trimmed.toLowerCase() === "history") {
      console.log("\n── Full conversation history ──");
      console.log(JSON.stringify(history, null, 2));
      console.log("── End of history ──\n");
      promptUser();
      return;
    }

    await chat(trimmed);
    promptUser();
  });
}

promptUser();
