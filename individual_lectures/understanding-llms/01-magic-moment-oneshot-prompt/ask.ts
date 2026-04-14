import "dotenv/config";
import OpenAI from "openai";

const apiKey = process.env.OPENAI_API_KEY;
if (!apiKey) {
  console.error("Error: OPENAI_API_KEY not set in .env");
  process.exit(1);
}

const prompt = process.argv.slice(2).join(" ");
if (!prompt) {
  console.error('Usage: npx tsx ask.ts "your prompt here"');
  process.exit(1);
}

const client = new OpenAI({ apiKey });

const response = await client.chat.completions.create({
  model: "gpt-5.4-mini",
  messages: [{ role: "user", content: prompt }],
});

console.log(response.choices[0].message.content);
