"""
Phase 3 (Part 1): Hybrid Ingestion (Dense + BM25 Sparse Vectors) into Qdrant.

Each chunk is stored with TWO named vectors in the same Qdrant collection:
- "dense": 384-dim semantic vector from BAAI/bge-small-en-v1.5 (meaning)
- "bm25":  sparse token-weight vector from Qdrant/bm25 (exact keyword matching)
"""

import os
import uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from phase2_ingest import load_all_chunks

DOCS_DIR = Path("data/docs")
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "netdocs_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
VECTOR_SIZE = 384


def main() -> None:
    print("1. Loading section-aware Markdown chunks...")
    chunks = load_all_chunks(DOCS_DIR)
    texts = [c["text"] for c in chunks]
    print(f"   Prepared {len(chunks)} chunks")

    print(f"2. Generating Dense vectors ({DENSE_MODEL})...")
    dense_model = TextEmbedding(model_name=DENSE_MODEL)
    dense_vectors = list(dense_model.embed(texts))

    print(f"3. Generating BM25 Sparse vectors ({SPARSE_MODEL})...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    sparse_vectors = list(sparse_model.embed(texts))

    print(f"4. Creating hybrid collection '{COLLECTION_NAME}' in {QDRANT_PATH}...")
    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,  # Qdrant applies Inverse Document Frequency weighting
            )
        },
    )

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk['source']}::{idx}")),
            vector={
                "dense": dense_vec.tolist(),
                "bm25": models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
            },
            payload={
                "source": chunk["source"],
                "section": chunk["section"],
                "text": chunk["text"],
            },
        )
        for idx, (chunk, dense_vec, sparse_vec) in enumerate(
            zip(chunks, dense_vectors, sparse_vectors)
        )
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"   Upserted {len(points)} hybrid points into '{COLLECTION_NAME}'.")
    client.close()


if __name__ == "__main__":
    main()
