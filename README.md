# RAG Chatbot for Markdown Knowledge Bases

A minimal Retrieval-Augmented Generation (RAG) system built with Node.js and TypeScript that allows you to chat with your markdown documents. This project creates a local vector store from your markdown files and enables AI-powered conversations using only the information from your documents.

## Features

- **Document Ingestion**: Processes markdown files from any folder structure
- **Intelligent Chunking**: Breaks documents into overlapping text chunks for better context retrieval
- **Local Vector Store**: Generates and stores embeddings using OpenAI's embedding model in a local JSON file
- **Semantic Search**: Retrieves relevant information using cosine similarity
- **Context-Aware Chat**: AI assistant answers questions using only your document content
- **Simple Setup**: No external vector databases or cloud services required
- **Command-Line Interface**: Easy-to-use chat interface

## Project Structure

```
.
├── .env                    # Environment configuration
├── .gitignore             # Git ignore rules
├── package.json           # Project dependencies
├── README.md              # This file
├── tsconfig.json          # TypeScript configuration
├── vectorstore.json       # Local vector store (generated)
├── data/                  # Your markdown documents go here
│   ├── *.md              # Any markdown files
│   └── */                # Subfolders supported
└── src/
    ├── chat.ts           # Chat interface implementation
    └── ingest.ts         # Document ingestion and embedding
```

## Setup Instructions

1. **Install Dependencies**
   ```bash
   npm install
   ```

2. **Configure Environment**
   Create a `.env` file with your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```

3. **Add Your Documents**
   Place your markdown files in the `data` folder. Subfolders are supported.

4. **Ingest Documents**
   Process your markdown files and create the vector store:
   ```bash
   npm run ingest
   ```

5. **Start Chatting**
   Launch the interactive chat interface:
   ```bash
   npm run chat
   ```

## How It Works

1. **Document Processing**: The `ingest.ts` script reads all markdown files from the `data` directory
2. **Text Chunking**: Documents are split into overlapping chunks to maintain context
3. **Embedding Generation**: Each chunk is converted to a vector embedding using OpenAI's embedding model
4. **Local Storage**: Embeddings and metadata are stored in `vectorstore.json`
5. **Retrieval**: When you ask a question, the `chat.ts` script finds the most relevant chunks using cosine similarity
6. **Generation**: Retrieved chunks are provided as context to the AI model to generate accurate answers

## Usage Examples

After running the ingestion and starting the chat interface, you can ask questions like:
- "Can you tell me what are the 3 biggest achievements I have made?"
- "Where have I demonstrated leadership and mentoring qualities"
- "What skills can I develop to further improve myself and complement my existing skillset"

The AI will only use information from your markdown documents to answer questions.

## Technical Implementation

This RAG system demonstrates core concepts without heavy frameworks:
- **Embeddings**: OpenAI's `text-embedding-ada-002` model
- **Similarity Search**: Cosine similarity for finding relevant chunks
- **Local Storage**: Simple JSON-based vector store
- **TypeScript**: Full type safety throughout the codebase

## Requirements

- Node.js 16+
- OpenAI API key
- TypeScript knowledge for customization

## License

This project is intended as an educational example of RAG implementation. Feel free to use and modify as needed.
