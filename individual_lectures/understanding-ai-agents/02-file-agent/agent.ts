import "dotenv/config";
import OpenAI from "openai";
import * as fs from "fs";
import * as path from "path";
import * as readline from "readline";

// ─────────────────────────────────────────────────────────────────────────────
// FILE AGENT
//
// Same loop as 01-minimal-harness. Different tools.
//
// LEARNING: This demonstrates two things:
//   1. Specialized tools produce more reliable, auditable behavior than bash.
//      The model can't accidentally run rm -rf because there's no such tool.
//   2. Tool descriptions are the interface — changing descriptions changes behavior
//      without changing any implementation code.
//
// The agent is given a task via command line and runs until it believes it's done.
// It operates in a sandboxed ./workspace/ directory so it can't touch anything else.
// ─────────────────────────────────────────────────────────────────────────────

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY! });
const MODEL = "gpt-5.4-mini";

// All file operations are sandboxed to this directory.
const WORKSPACE = path.resolve("./workspace");
if (!fs.existsSync(WORKSPACE)) fs.mkdirSync(WORKSPACE, { recursive: true });

// ─────────────────────────────────────────────────────────────────────────────
// TOOL DEFINITIONS — specialized file system tools
//
// Compared to the bash-only harness, these tools:
//   - Are more predictable (the model can't run arbitrary commands)
//   - Are self-documenting (each tool's purpose is explicit)
//   - Can be restricted (you decide what operations are allowed)
//   - Produce cleaner tool call logs (easier to audit)
//
// LEARNING: Notice how each description tells the model WHEN to use the tool,
// not just what it does. "Use this to..." is more effective than just describing
// the implementation. The model picks tools based on descriptions alone.
// ─────────────────────────────────────────────────────────────────────────────

const TOOLS: OpenAI.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "list_directory",
      description:
        "List files and directories in a given path within the workspace. " +
        "Use this to explore what files exist before reading or writing. " +
        "Returns file names, sizes, and whether each item is a file or directory.",
      parameters: {
        type: "object",
        properties: {
          dir: {
            type: "string",
            description: "Relative path within workspace to list. Use '.' for the workspace root.",
          },
        },
        required: ["dir"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "read_file",
      description:
        "Read the full contents of a file in the workspace. " +
        "Use this to understand what's in a file before modifying it, " +
        "or to gather information needed to complete a task.",
      parameters: {
        type: "object",
        properties: {
          filepath: {
            type: "string",
            description: "Relative path to the file within the workspace.",
          },
        },
        required: ["filepath"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description:
        "Write content to a file in the workspace, creating it if it doesn't exist. " +
        "Use this to create new files or completely replace the content of an existing file. " +
        "For partial edits to an existing file, use edit_file instead.",
      parameters: {
        type: "object",
        properties: {
          filepath: {
            type: "string",
            description: "Relative path to the file within the workspace.",
          },
          content: {
            type: "string",
            description: "The complete content to write to the file.",
          },
        },
        required: ["filepath", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit_file",
      description:
        "Replace a specific string in a file with new content. " +
        "Use this for targeted edits to existing files when you don't want to rewrite everything. " +
        "The old_string must match exactly — including whitespace and line breaks.",
      parameters: {
        type: "object",
        properties: {
          filepath: {
            type: "string",
            description: "Relative path to the file within the workspace.",
          },
          old_string: {
            type: "string",
            description: "The exact string to replace. Must exist in the file.",
          },
          new_string: {
            type: "string",
            description: "The string to replace it with.",
          },
        },
        required: ["filepath", "old_string", "new_string"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search_in_files",
      description:
        "Search for a pattern in files within the workspace. " +
        "Use this to find where a specific word, function, or string appears " +
        "when you don't know which file to look in.",
      parameters: {
        type: "object",
        properties: {
          pattern: {
            type: "string",
            description: "The string or pattern to search for.",
          },
          extension: {
            type: "string",
            description: "Optional: only search files with this extension (e.g. '.ts', '.md').",
          },
        },
        required: ["pattern"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "task_complete",
      description:
        "Signal that the task is complete. " +
        "Call this ONLY when you have finished everything the user asked for. " +
        "Provide a clear summary of what was done.",
      parameters: {
        type: "object",
        properties: {
          summary: {
            type: "string",
            description: "A brief summary of what was accomplished.",
          },
        },
        required: ["summary"],
      },
    },
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// TOOL IMPLEMENTATIONS
// ─────────────────────────────────────────────────────────────────────────────

function safePath(relative: string): string {
  // Prevent path traversal attacks — all operations stay within WORKSPACE.
  const resolved = path.resolve(WORKSPACE, relative);
  if (!resolved.startsWith(WORKSPACE)) {
    throw new Error(`Path escape attempt: "${relative}" resolves outside workspace.`);
  }
  return resolved;
}

function tool_list_directory(dir: string): string {
  const fullPath = safePath(dir);
  if (!fs.existsSync(fullPath)) return `Directory not found: "${dir}"`;

  const entries = fs.readdirSync(fullPath, { withFileTypes: true });
  if (entries.length === 0) return `Directory "${dir}" is empty.`;

  return entries
    .map((e) => {
      if (e.isDirectory()) return `[dir]  ${e.name}/`;
      const stat = fs.statSync(path.join(fullPath, e.name));
      return `[file] ${e.name} (${stat.size} bytes)`;
    })
    .join("\n");
}

function tool_read_file(filepath: string): string {
  const fullPath = safePath(filepath);
  if (!fs.existsSync(fullPath)) return `File not found: "${filepath}"`;
  return fs.readFileSync(fullPath, "utf-8");
}

function tool_write_file(filepath: string, content: string): string {
  const fullPath = safePath(filepath);
  const dir = path.dirname(fullPath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(fullPath, content, "utf-8");
  return `Written ${content.length} characters to "${filepath}".`;
}

function tool_edit_file(filepath: string, oldString: string, newString: string): string {
  const fullPath = safePath(filepath);
  if (!fs.existsSync(fullPath)) return `File not found: "${filepath}"`;

  const content = fs.readFileSync(fullPath, "utf-8");
  if (!content.includes(oldString)) {
    return `ERROR: old_string not found in "${filepath}". The file may have changed. Read it first.`;
  }
  const updated = content.replace(oldString, newString);
  fs.writeFileSync(fullPath, updated, "utf-8");
  return `Replaced ${oldString.length} chars → ${newString.length} chars in "${filepath}".`;
}

function tool_search_in_files(pattern: string, extension?: string): string {
  const results: string[] = [];

  function walk(dir: string): void {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath);
      } else if (!extension || entry.name.endsWith(extension)) {
        const content = fs.readFileSync(fullPath, "utf-8");
        const lines = content.split("\n");
        lines.forEach((line, i) => {
          if (line.includes(pattern)) {
            const rel = path.relative(WORKSPACE, fullPath);
            results.push(`${rel}:${i + 1}: ${line.trim()}`);
          }
        });
      }
    }
  }

  walk(WORKSPACE);
  if (results.length === 0) return `No matches found for "${pattern}".`;
  return results.slice(0, 50).join("\n"); // cap at 50 matches
}

// ─────────────────────────────────────────────────────────────────────────────
// TOOL DISPATCHER
// ─────────────────────────────────────────────────────────────────────────────

type ToolArgs = Record<string, string>;

function executeTool(name: string, args: ToolArgs): { result: string; done: boolean } {
  switch (name) {
    case "list_directory":
      return { result: tool_list_directory(args.dir), done: false };
    case "read_file":
      return { result: tool_read_file(args.filepath), done: false };
    case "write_file":
      return { result: tool_write_file(args.filepath, args.content), done: false };
    case "edit_file":
      return { result: tool_edit_file(args.filepath, args.old_string, args.new_string), done: false };
    case "search_in_files":
      return { result: tool_search_in_files(args.pattern, args.extension), done: false };
    case "task_complete":
      return { result: `Task complete: ${args.summary}`, done: true };
    default:
      return { result: `Unknown tool: "${name}"`, done: false };
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// THE AGENT LOOP
// ─────────────────────────────────────────────────────────────────────────────

const TOOL_EMOJI: Record<string, string> = {
  list_directory: "📂",
  read_file: "📖",
  write_file: "✏️ ",
  edit_file: "🔧",
  search_in_files: "🔍",
  task_complete: "✅",
};

async function runAgent(task: string): Promise<void> {
  const history: OpenAI.ChatCompletionMessageParam[] = [
    {
      role: "system",
      content:
        "You are an autonomous file agent. You operate inside a sandboxed workspace directory. " +
        "When given a task, use your tools to complete it step by step. " +
        "Always explore the workspace first (list_directory) before assuming it is empty. " +
        "When you are completely finished, call task_complete with a summary of what you did. " +
        "Do not ask the user for confirmation — just do the work.",
    },
    { role: "user", content: task },
  ];

  console.log(`\n📋 Task: ${task}`);
  console.log(`🗂️  Workspace: ${WORKSPACE}\n`);

  let step = 0;

  while (true) {
    step++;
    if (step > 30) {
      console.log("\n⚠️  Safety limit: 30 steps reached. Stopping.");
      break;
    }

    const response = await client.chat.completions.create({
      model: MODEL,
      messages: history,
      tools: TOOLS,
      tool_choice: "auto",
    });

    const message = response.choices[0].message;
    history.push(message);

    if (!message.tool_calls || message.tool_calls.length === 0) {
      // Model responded without calling a tool — shouldn't happen often
      // (it should call task_complete), but handle gracefully
      console.log(`\n🤖  ${message.content ?? ""}\n`);
      return;
    }

    for (const call of message.tool_calls) {
      const args = JSON.parse(call.function.arguments) as ToolArgs;
      const emoji = TOOL_EMOJI[call.function.name] ?? "🔧";
      const argsDisplay = Object.entries(args)
        .map(([k, v]) => `${k}="${String(v).slice(0, 60)}${String(v).length > 60 ? "..." : ""}"`)
        .join(", ");

      console.log(`  [${step}] ${emoji} ${call.function.name}(${argsDisplay})`);

      const { result, done } = executeTool(call.function.name, args);

      const preview = result.length > 150 ? result.slice(0, 150) + "..." : result;
      console.log(`      → ${preview.replace(/\n/g, "\n        ")}`);

      history.push({
        role: "tool",
        tool_call_id: call.id,
        content: result,
      });

      if (done) {
        console.log(`\n✅ Done in ${step} steps.\n`);
        return;
      }
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO TASKS
//
// These are predefined tasks that demonstrate different aspects of agent behavior.
// Each requires multiple tool calls and autonomous decision-making.
// ─────────────────────────────────────────────────────────────────────────────

const DEMO_TASKS = [
  "Create a file called notes.md with 5 interesting facts about Prague.",
  "Create three files: red.txt, green.txt, blue.txt — each containing a poem about that color. Then create an index.md that lists all three files and a one-sentence summary of each.",
  "Create a simple TypeScript interface called 'Agent' in a file called agent-types.ts. It should have fields for: name (string), tools (string array), maxSteps (number), and a created timestamp.",
  "Create a TODO list in todo.md with 5 tasks for learning about AI agents. Mark the first two as done with [x]. Leave the rest as [ ].",
  "Read the notes.md file if it exists, then create a summary.md that includes a title, the date, and a 2-sentence summary of the content.",
];

// ─────────────────────────────────────────────────────────────────────────────
// ENTRY POINT
// ─────────────────────────────────────────────────────────────────────────────

const args = process.argv.slice(2);

if (args[0] === "--task" && args[1]) {
  // Run a specific task from command line: npx tsx agent.ts --task "your task here"
  await runAgent(args.slice(1).join(" "));
} else if (args[0] === "--demo" && args[1]) {
  const idx = parseInt(args[1]) - 1;
  if (idx >= 0 && idx < DEMO_TASKS.length) {
    await runAgent(DEMO_TASKS[idx]);
  } else {
    console.error(`Demo ${args[1]} not found. Available: 1–${DEMO_TASKS.length}`);
  }
} else {
  // Interactive mode
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

  console.log("┌──────────────────────────────────────────────────────────┐");
  console.log("│  02 — File Agent (specialized tools)                    │");
  console.log("│  Workspace: ./workspace/  (sandboxed)                   │");
  console.log("│  Type 'exit' to quit  |  'demo N' to run a demo task    │");
  console.log("└──────────────────────────────────────────────────────────┘");
  console.log("\nDemo tasks (run with 'demo 1', 'demo 2', etc.):");
  DEMO_TASKS.forEach((t, i) => console.log(`  ${i + 1}. ${t.slice(0, 70)}...`));
  console.log();

  const prompt = (): void => {
    rl.question("Task: ", async (input) => {
      const msg = input.trim();
      if (!msg || msg.toLowerCase() === "exit") {
        console.log("Goodbye.");
        rl.close();
        return;
      }

      if (msg.startsWith("demo ")) {
        const idx = parseInt(msg.split(" ")[1]) - 1;
        if (idx >= 0 && idx < DEMO_TASKS.length) {
          await runAgent(DEMO_TASKS[idx]);
        } else {
          console.log(`Available demos: 1–${DEMO_TASKS.length}`);
        }
      } else {
        await runAgent(msg);
      }

      prompt();
    });
  };

  prompt();
}
