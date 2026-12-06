"""
Phase 3 (Part 2): Hybrid Query (Dense + BM25 + Reciprocal Rank Fusion) with Ollama.

Supports --mode dense | bm25 | hybrid so you can compare retrieval quality directly.
"""

import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from phase2_query import ask_ollama

QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "netdocs_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


def build_filter(source_filter: str | None) -> models.Filter | None:
    if not source_filter:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="source",
                match=models.MatchValue(value=source_filter),
            )
        ]
    )


def hybrid_search(
    client: QdrantClient,
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
    question: str,
    top_k: int = 3,
    mode: str = "hybrid",
    source_filter: str | None = None,
) -> list[models.ScoredPoint]:
    """Run dense, bm25, or RRF hybrid search against Qdrant."""
    qdrant_filter = build_filter(source_filter)

    if mode == "dense":
        dense_q = next(dense_model.query_embed(question)).tolist()
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_q,
            using="dense",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        ).points

    if mode == "bm25":
        sparse_q = next(sparse_model.query_embed(question))
        return client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.SparseVector(
                indices=sparse_q.indices.tolist(),
                values=sparse_q.values.tolist(),
            ),
            using="bm25",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        ).points

    # Default: Hybrid search using Prefetch (top candidates from each) + RRF fusion
    dense_q = next(dense_model.query_embed(question)).tolist()
    sparse_q = next(sparse_model.query_embed(question))
    prefetch_limit = max(top_k * 3, 10)

    return client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=dense_q,
                using="dense",
                filter=qdrant_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_q.indices.tolist(),
                    values=sparse_q.values.tolist(),
                ),
                using="bm25",
                filter=qdrant_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=60)),
        limit=top_k,
        with_payload=True,
    ).points


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG query with Qdrant + Ollama")
    parser.add_argument("question", help="Troubleshooting question")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--source", type=str, default=None)
    args = parser.parse_args()

    dense_model = TextEmbedding(model_name=DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    try:
        print(f"1. Running {args.mode.upper()} search for: {args.question}")
        hits = hybrid_search(
            client,
            dense_model,
            sparse_model,
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            source_filter=args.source,
        )
        print("\n2. Top retrieved chunks:")
        for h in hits:
            print(f"   - {h.payload['source']} :: {h.payload['section']} (score={h.score:.4f})")

        print("\n3. Asking llama3.2 via Ollama...")
        answer = ask_ollama(args.question, hits)
        print("\n=== ANSWER ===")
        print(answer)
    finally:
        client.close()


if __name__ == "__main__":
    main()
