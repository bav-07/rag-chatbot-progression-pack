import OpenAI from "openai";
import "dotenv/config";

async function main() {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("Missing OPENAI_API_KEY in environment variables");
  }

  const client = new OpenAI({
    apiKey: process.env.OPENAI_API_KEY,
  });

  const models = await client.models.list();
  console.log("Model count:", models.data.length);
}

main().catch((err) => {
  console.error("Error occurred:", err);
  process.exit(1);
});