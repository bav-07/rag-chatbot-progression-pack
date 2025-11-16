import "dotenv/config";
import fs from "fs";
import path from "path";
import OpenAI from "openai";

// ---------- Types ----------

type ChunkRecord = {
  id: string;
  filePath: string;     // relative path under data/
  chunkIndex: number;
  text: string;
  embedding: number[];
};

// ---------- Constants ----------

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const DATA_DIR = path.join(__dirname, "..", "data");
const OUTPUT_PATH = path.join(__dirname, "..", "vectorstore.json");

// ---------- Helpers ----------

// Recursively find all .md files under DATA_DIR
function getAllMarkdownFiles(dir: string): string[] {
  const results: string[] = [];

  const entries = fs.readdirSync(dir, { withFileTypes: true });

  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);

    if (entry.isDirectory()) {
      results.push(...getAllMarkdownFiles(fullPath));
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith(".md")) {
      results.push(fullPath);
    }
  }

  return results;
}

// Very simple character-based chunking with overlap
function chunkText(text: string, chunkSize = 2000, overlap = 300): string[] {
  const chunks: string[] = [];
  let start = 0;

  // Normalise line endings
  const clean = text.replace(/\r\n/g, "\n");

  while (start < clean.length) {
    const end = Math.min(start + chunkSize, clean.length);
    const chunk = clean.slice(start, end);
    chunks.push(chunk);
    // Move forward by chunkSize - overlap so we keep some shared context
    start += chunkSize - overlap;
  }

  return chunks;
}

// Embed a batch of texts, with simple batching to avoid huge requests
async function embedTexts(texts: string[]): Promise<number[][]> {
  const embeddings: number[][] = [];
  const batchSize = 64; // safe, small batch size

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);

    const response = await client.embeddings.create({
      model: "text-embedding-3-small",
      input: batch,
    });

    for (const item of response.data) {
      embeddings.push(item.embedding as number[]);
    }
  }

  return embeddings;
}

// ---------- Main ingestion pipeline ----------

async function ingest() {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("OPENAI_API_KEY is not set.");
  }

  console.log("Scanning markdown files under:", DATA_DIR);
  const files = getAllMarkdownFiles(DATA_DIR);

  if (files.length === 0) {
    console.log("No .md files found in data/. Did you copy them in?");
    return;
  }

  console.log(`Found ${files.length} markdown files.\n`);

  const allChunks: ChunkRecord[] = [];

  for (const fullPath of files) {
    const relativePath = path.relative(DATA_DIR, fullPath);
    console.log(`Processing file: ${relativePath}`);

    const raw = fs.readFileSync(fullPath, "utf8");

    const chunks = chunkText(raw);
    console.log(`  -> ${chunks.length} chunks`);

    // Embed all chunks for this file
    const embeddings = await embedTexts(chunks);

    if (embeddings.length !== chunks.length) {
      throw new Error(
        `Embeddings length mismatch for ${relativePath}: chunks=${chunks.length}, embeddings=${embeddings.length}`
      );
    }

    chunks.forEach((text, index) => {
      allChunks.push({
        id: `${relativePath}::${index}`,
        filePath: relativePath,
        chunkIndex: index,
        text,
        embedding: embeddings[index],
      });
    });
  }

  // Save everything to vectorstore.json
  fs.writeFileSync(OUTPUT_PATH, JSON.stringify(allChunks, null, 2), "utf8");

  console.log(`\nIngestion complete.`);
  console.log(`Saved ${allChunks.length} chunks to ${OUTPUT_PATH}`);
}

ingest().catch((err) => {
  console.error("Ingestion failed:", err);
  process.exit(1);
});
