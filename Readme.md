# Minimal RAG with Gemini + ChromaDB

A minimal, easy-to-understand implementation of Retrieval-Augmented Generation (RAG).
Upload a `.txt` document, ask questions about it in the terminal, and get answers
generated only from that document's content — using Gemini Flash for generation
and a local, free vector database (ChromaDB) for retrieval.

No extra features, no frameworks — just plain Python so the RAG pipeline is easy to follow.

## How it works

1. Your document is split into small text chunks.
2. Each chunk is converted into a vector (embedding) using Gemini's embedding model,
   and stored in a local ChromaDB vector database.
3. When you ask a question, it's embedded the same way, and ChromaDB finds the
   most similar chunks.
4. Those chunks (not the whole document) are inserted into a prompt and sent to
   Gemini Flash, which answers using only that context.

## Project structure

```
.
├── rag.py                 # Main script: index a document, then ask questions about it
├── list_models.py         # Helper: lists which Gemini models your API key can access
├── requirements.txt       # Python dependencies
├── .env                   # Your API key (you create this — not committed to git)
├── RAG_Explanation.md     # Detailed conceptual + code walkthrough
└── mydoc.txt               # Example document (replace with your own)
```

## Setup

### 1. Clone the repo and create a virtual environment

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv ragenv
```

Activate it:
```bash
# Windows
ragenv\Scripts\activate

# macOS/Linux
source ragenv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a free Gemini API key

- Go to [Google AI Studio](https://aistudio.google.com/apikey)
- Sign in and click "Create API Key"

### 4. Create your `.env` file

In the project root, create a file named `.env`:

```
GEMINI_API_KEY=your_actual_key_here
```

This keeps your key out of the source code. **Never commit your `.env` file to GitHub** — it's listed in `.gitignore` for that reason.

### 5. Add your document

Place a plain `.txt` file in the project folder (convert PDFs/Word docs to `.txt` first).

## Usage

```bash
python rag.py mydoc.txt
```

Then ask questions at the prompt:

```
You: what is a process?
Gemini: <answer generated from your document>
```

Type `quit` to exit.

## Troubleshooting

**`404 NOT_FOUND` for a model** — Gemini model names change over time; a model
that's current today may be renamed or retired later. Run:
```bash
python list_models.py
```
This lists every model your API key can currently access. Pick one that supports
`generateContent` (for `GENERATION_MODEL` in `rag.py`) or `embedContent` (for
`EMBEDDING_MODEL`), and update the corresponding line in `rag.py`.

**`429 RESOURCE_EXHAUSTED`** — Your API key's free tier has hit its limit for that
model (a `limit: 0` in the error means that specific model isn't included in your
free tier at all, not that you've used it up). Check current limits at
[ai.dev/rate-limit](https://ai.dev/rate-limit) and switch to a model with available quota.

## Notes / limitations

This project is intentionally minimal:
- Chunking is done by a fixed character count, not by sentence or paragraph boundaries.
- ChromaDB runs in-memory, so the document is re-embedded every time you run the script (nothing persists between runs).
- Only `.txt` files are supported — no PDF/Word parsing included.

These are reasonable next steps if you want to extend the project, but were left out to keep the core RAG pipeline easy to read and understand.
