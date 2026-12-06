"""
Phase 2 (Part 2): Query the persistent Qdrant DB + optional metadata filter + Ollama.

Notice how fast this is compared to Phase 1: we do NOT re-embed all docs on every run,
only the single user question!
"""

import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "netdocs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2"


def search_qdrant(
    question: str,
    top_k: int = 3,
    source_filter: str | None = None,
) -> list[models.ScoredPoint]:
    """Embed the question and query Qdrant (with optional SQL-like WHERE source = ...)."""
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    query_vector = next(embedder.embed([question])).tolist()

    qdrant_filter = None
    if source_filter:
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source_filter),
                )
            ]
        )

    client = QdrantClient(path=QDRANT_PATH)
    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )
        return response.points
    finally:
        client.close()


def ask_ollama(question: str, points: list[models.ScoredPoint]) -> str:
    """Send retrieved Qdrant payloads as context to local llama3.2."""
    if not points:
        return "No matching documentation chunks were found."

    context_blocks = [
        f"[Source: {p.payload['source']} | Section: {p.payload['section']} | Score: {p.score:.3f}]\n{p.payload['text']}"
        for p in points
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a concise networking troubleshooting assistant. "
        "Answer ONLY using the provided documentation snippets, copying exact values and commands verbatim. "
        "Cite the source filename(s) and section(s) you used. "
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

    with httpx.Client(trust_env=False, timeout=120.0) as client:
        resp = client.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Query netdocs in Qdrant")
    parser.add_argument("question", help="Troubleshooting question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--source", type=str, default=None, help="Optional filename filter, e.g. nginx_errors.md")
    args = parser.parse_args()

    print(f"1. Searching Qdrant for: {args.question}")
    if args.source:
        print(f"   (Filtered to source == '{args.source}')")

    hits = search_qdrant(args.question, top_k=args.top_k, source_filter=args.source)
    print("\n2. Top Qdrant hits:")
    for h in hits:
        print(f"   - {h.payload['source']} :: {h.payload['section']} (score={h.score:.3f})")

    print("\n3. Asking llama3.2 via Ollama...")
    answer = ask_ollama(args.question, hits)
    print("\n=== ANSWER ===")
    print(answer)


if __name__ == "__main__":
    main()
