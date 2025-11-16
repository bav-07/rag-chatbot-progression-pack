import "dotenv/config";
import fs from 'fs';
import path from "path";
import readline from 'readline';
import { OpenAI } from "openai";
import { cosineSimilarity } from "./similarity";

type ChunkRecord = {
  id: string;
  filePath: string;
  chunkIndex: number;
  text: string;
  embedding: number[];
};

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY})

const VECTORSTORE_PATH = path.join(__dirname, "..", "vectorstore.json");

/** Loads the vector store from the JSON file */
function loadVectorStore(): ChunkRecord[] {
  if (!fs.existsSync(VECTORSTORE_PATH)) {
    throw new Error(`Vector store file not found at ${VECTORSTORE_PATH}. Please run the ingestion script first.`);
  }

  const rawData = fs.readFileSync(VECTORSTORE_PATH, "utf-8");
  const data = JSON.parse(rawData) as ChunkRecord[];

  console.log(`Loaded ${data.length} chunks from vector store.`);
  return data;
}

/** Embedding the user's query */
async function embedQuery(query: string): Promise<number[]> {
  const response = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: query,
  });

  const embedding = response.data[0]?.embedding;
  if (!embedding) {
    throw new Error("Failed to get embedding for the query.");
  }

  return embedding as number[];
}

/** Retrieval - compute similarity against each chunk and keep top K values */
function retrieveRelevantChunks(
  queryEmbedding: number[],
  chunks: ChunkRecord[],
  topK: number = 6
): ChunkRecord[] {
  const scored = chunks.map((chunk) => ({
    chunk,
    score: cosineSimilarity(queryEmbedding, chunk.embedding),
  }));

  scored.sort((a, b) => b.score - a.score);

  return scored.slice(0, topK).map((item) => item.chunk);
}

/** Build augmented prompt */
async function answerQuestion(question: string, chunks: ChunkRecord[]): Promise<string> {
  const queryEmbedding = await embedQuery(question);
  const relevantChunks = retrieveRelevantChunks(queryEmbedding, chunks, 6);
  
  const context = relevantChunks.map((c) => `From file: ${c.filePath} (chunk ${c.chunkIndex})\n${c.text.trim()}`).join("\n\n---\n\n");

  const systemPrompt = `
You are an assistant that answers questions about Bav's engineering progression pack at Sky.
Use ONLY the information from the provided context.
If the context does not contain the answer, say you don't know or suggest how Bav could add that information to his progression pack.
When you refer to evidence, mention the filePath so Bav can locate it (e.g. "as described in Hands on Development...").
`.trim();

  const userPrompt = `
Context:
${context}

Question: ${question}
`.trim();

  const completion = await client.chat.completions.create({
    model: "gpt-4.1-mini",
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
  });

  return completion.choices[0].message?.content ?? "I'm sorry, I couldn't generate an answer.";
}

/** CLI */
async function main() {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("OPENAI_API_KEY is not set in environment variables.");
  }

  const chunks = loadVectorStore();

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  const ask = (q: string) =>
    new Promise<string>((resolve) => rl.question(q, resolve));

  console.log("\nRAG chatbot ready. Ask about your progression pack.");
  console.log("Type 'exit' to quit.\n");
    
  // eslint-disable-next-line no-constant-condition
  while (true) {
    const question = (await ask("> ")).trim();
    
    if (!question) continue;
    if (question.toLowerCase() === "exit") {
      break;
    }
    console.log("Thinking...\n");

    try {
      const answer = await answerQuestion(question, chunks);
      console.log("Answer:\n", answer, "\n");
    } catch (err) {
      console.error("Error generating answer:", err);
    }
  }

  rl.close();
}

main().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});