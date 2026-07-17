"""
Minimal RAG (Retrieval-Augmented Generation) script using:
- Gemini Flash for generating answers
- Gemini's embedding model for turning text into vectors
- ChromaDB (free, runs locally, no server needed) as the vector database

What it does:
1. Reads a text file you give it.
2. Splits it into small chunks.
3. Converts each chunk into a vector (embedding) and stores it in a local Chroma database.
4. When you ask a question, it embeds your question and finds the most similar chunks.
5. It sends only those relevant chunks + your question to Gemini Flash, and prints the answer.
"""

import os
import sys
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# ---------- Step 0: Load API key from .env file ----------

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not found. Make sure you created a .env file (see instructions).")
    sys.exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-flash-latest"


# ---------- Step 1: Load and chunk the document ----------

def load_document(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text


def chunk_text(text, chunk_size=500):
    """Split text into chunks of roughly `chunk_size` characters."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# ---------- Step 2: Embed chunks and store them in a local vector database ----------

def embed_text(text, task_type):
    # task_type is "RETRIEVAL_DOCUMENT" for chunks, "RETRIEVAL_QUERY" for questions
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type)
    )
    return result.embeddings[0].values


def build_index(chunks):
    # A fresh, in-memory Chroma collection (free, local, no account or server needed)
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="document_chunks")

    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk, task_type="RETRIEVAL_DOCUMENT")
        collection.add(
            ids=[str(i)],
            embeddings=[embedding],
            documents=[chunk]
        )
    return collection


# ---------- Step 3: Retrieve the most relevant chunks for a question ----------

def retrieve(question, collection, top_k=3):
    question_embedding = embed_text(question, task_type="RETRIEVAL_QUERY")
    results = collection.query(query_embeddings=[question_embedding], n_results=top_k)
    return results["documents"][0]  # list of chunk texts


# ---------- Step 4: Ask Gemini Flash, using only the retrieved chunks as context ----------

def ask_gemini(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {question}"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )
    return response.text


# ---------- Step 5: Main loop ----------

def main():
    if len(sys.argv) < 2:
        print("Usage: python rag.py <path_to_document.txt>")
        return

    file_path = sys.argv[1]

    print("Loading and processing document...")
    text = load_document(file_path)
    chunks = chunk_text(text)
    collection = build_index(chunks)
    print(f"Document loaded: {len(chunks)} chunks created and embedded.\n")

    print("Ask questions about the document. Type 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() == "quit":
            break
        
        relevant_chunks = retrieve(question, collection)
        
        answer = ask_gemini(question, relevant_chunks)
        #print("testing akshat pandey")
        print(f"\nGemini: {answer}\n")


if __name__ == "__main__":
    main()