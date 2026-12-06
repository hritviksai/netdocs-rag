"""
Phase 1: Pure Python RAG from primitives (no vector DB, no LangChain, no FastAPI).

Pipeline:
1. Load & chunk markdown files into overlapping pieces.
2. Convert each chunk into a 384-dimensional vector using FastEmbed.
3. For a user question, embed the question and find the top-K closest chunks
   using Cosine Similarity written from scratch with NumPy.
4. Send those chunks + the question to local Ollama (llama3.2) over HTTP.
"""

from pathlib import Path
import os
import sys

# Avoid Hugging Face Xet proxy issues and Windows symlink warnings on first model download
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
import numpy as np
from fastembed import TextEmbedding

DOCS_DIR = Path("data/docs")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping character windows."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Step forward by (chunk_size - overlap) so adjacent chunks share context
        start += chunk_size - overlap
    return chunks


def load_documents(docs_dir: Path) -> list[dict]:
    """Read all .md files and return a list of chunk dicts with metadata."""
    records: list[dict] = []
    for file_path in sorted(docs_dir.glob("*.md")):
        raw_text = file_path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_text(raw_text)):
            records.append(
                {
                    "id": f"{file_path.name}::chunk_{idx}",
                    "source": file_path.name,
                    "text": chunk,
                }
            )
    return records


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Measure how similar two vectors are in direction (-1.0 to 1.0)."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def retrieve(
    question: str,
    records: list[dict],
    embedder: TextEmbedding,
    top_k: int = 3,
) -> list[tuple[float, dict]]:
    """Embed the question and rank all chunks by cosine similarity."""
    # embedder.embed() returns a generator of NumPy arrays; next() gets the first one
    query_vec = next(embedder.embed([question]))

    scored: list[tuple[float, dict]] = []
    for rec in records:
        score = cosine_similarity(query_vec, rec["vector"])
        scored.append((score, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def ask_ollama(question: str, retrieved: list[tuple[float, dict]]) -> str:
    """Build a grounded prompt from retrieved chunks and call Ollama over HTTP."""
    context_blocks = [
        f"[Source: {rec['source']} | Score: {score:.3f}]\n{rec['text']}"
        for score, rec in retrieved
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a concise networking troubleshooting assistant. "
        "Answer ONLY using the provided documentation snippets. "
        "Cite the source filename(s) you used. "
        "If the snippets do not contain the answer, say 'I do not have enough information in the docs.'"
    )

    user_prompt = f"Documentation Snippets:\n{context_text}\n\nQuestion: {question}"

    payload = {
        "model": LLM_MODEL,
        "stream": False,
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    # trust_env=False prevents system HTTP_PROXY settings from intercepting localhost calls
    with httpx.Client(trust_env=False, timeout=120.0) as client:
        response = client.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json()["message"]["content"]


def main() -> None:
    print("1. Loading and chunking docs...")
    records = load_documents(DOCS_DIR)
    print(f"   Loaded {len(records)} chunks from {DOCS_DIR}")

    print(f"2. Loading FastEmbed model ({EMBED_MODEL}) and embedding chunks...")
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    vectors = list(embedder.embed([rec["text"] for rec in records]))
    for rec, vec in zip(records, vectors):
        rec["vector"] = vec
    print(f"   Each chunk is now a vector of shape {records[0]['vector'].shape}")

    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Why am I getting 504 Gateway Timeout in Nginx and how do I fix it?"
    )
    print(f"\n3. Question: {question}")

    top_chunks = retrieve(question, records, embedder, top_k=3)
    print("\n4. Top retrieved chunks:")
    for score, rec in top_chunks:
        print(f"   - {rec['id']} (similarity={score:.3f})")

    print("\n5. Asking llama3.2 via Ollama...")
    answer = ask_ollama(question, top_chunks)
    print("\n=== ANSWER ===")
    print(answer)


if __name__ == "__main__":
    main()
