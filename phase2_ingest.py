"""
Phase 2 (Part 1): Ingest Markdown docs into a persistent local Qdrant database.

Improvements over Phase 1:
1. Markdown-aware chunking: splits by '##' headings so code blocks and sections
   stay intact (with fallback overlap splitting only if a section is very long).
2. Persistent Vector DB: embeds once and saves vectors + payload metadata to ./qdrant_db.
"""

import os
import re
import uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

DOCS_DIR = Path("data/docs")
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "netdocs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384


def chunk_markdown(text: str, source: str, max_chars: int = 900, overlap: int = 100) -> list[dict]:
    """Split a Markdown file by '##' headings, keeping title + heading context."""
    lines = text.splitlines()
    doc_title = ""
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    chunks: list[dict] = []
    for section_title, body_lines in sections:
        header_prefix = f"[{doc_title} > {section_title}]\n" if doc_title else f"[{section_title}]\n"
        body = "\n".join(body_lines).strip()
        full_section = f"{header_prefix}{body}"

        if len(full_section) <= max_chars:
            chunks.append({"source": source, "section": section_title, "text": full_section})
        else:
            # Only slice with overlap if a single section is unusually large
            start = 0
            while start < len(body):
                part = body[start : start + max_chars].strip()
                if part:
                    chunks.append(
                        {
                            "source": source,
                            "section": section_title,
                            "text": f"{header_prefix}{part}",
                        }
                    )
                start += max_chars - overlap

    return chunks


def load_all_chunks(docs_dir: Path) -> list[dict]:
    all_chunks: list[dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(raw, source=path.name))
    return all_chunks


def main() -> None:
    print("1. Chunking Markdown docs by section...")
    chunks = load_all_chunks(DOCS_DIR)
    print(f"   Created {len(chunks)} section-aware chunks from {DOCS_DIR}")

    print(f"2. Embedding chunks with {EMBED_MODEL}...")
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    vectors = list(embedder.embed([c["text"] for c in chunks]))

    print(f"3. Opening local Qdrant DB at {QDRANT_PATH}...")
    client = QdrantClient(path=QDRANT_PATH)

    # Recreate collection cleanly so re-running ingest stays idempotent
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )

    points = [
        models.PointStruct(
            # Deterministic UUID from source + index + text avoids duplicate rows
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk['source']}::{idx}")),
            vector=vec.tolist(),
            payload={
                "source": chunk["source"],
                "section": chunk["section"],
                "text": chunk["text"],
            },
        )
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"   Upserted {len(points)} points into collection '{COLLECTION_NAME}'.")
    client.close()


if __name__ == "__main__":
    main()
