"""RAG service layer coordinating chunking, embedding, Qdrant search, and Ollama."""

from collections.abc import AsyncIterator
import json
from pathlib import Path

from qdrant_client import models

from app.chunker import load_documents_dir
from app.config import Settings
from app.embeddings import HybridEmbedder
from app.llm import LLMClientProtocol
from app.schemas import ChatMessage, QueryResponse, SourceChunk
from app.vector_store import QdrantHybridStore, SearchMode


def _to_source_chunks(hits: list[models.ScoredPoint]) -> list[SourceChunk]:
    return [
        SourceChunk(
            source=hit.payload["source"],
            section=hit.payload["section"],
            score=round(float(hit.score), 4),
            preview=hit.payload["text"][:200].replace("\n", " ").strip(),
        )
        for hit in hits
    ]


class RAGService:
    """High-level orchestration for ingestion, hybrid query, and SSE streaming."""

    def __init__(
        self,
        settings: Settings,
        embedder: HybridEmbedder,
        store: QdrantHybridStore,
        llm: LLMClientProtocol,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm

    def ingest_directory(self, docs_dir: Path | None = None) -> int:
        """Chunk all markdown files in docs_dir, embed them, and upsert into Qdrant."""
        target_dir = docs_dir or self.settings.docs_dir
        if not target_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {target_dir}")

        chunks = load_documents_dir(
            target_dir,
            max_chars=self.settings.max_chunk_chars,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No supported documents (.md, .txt, .pdf) found in: {target_dir}")

        dense_vecs, sparse_vecs = self.embedder.embed_documents(
            [c.text for c in chunks]
        )
        return self.store.upsert_chunks(chunks, dense_vecs, sparse_vecs)

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Embed the question and run hybrid/dense/bm25 search."""
        dense_q, sparse_q = self.embedder.embed_query(question)
        return self.store.search(
            dense_query=dense_q,
            sparse_query=sparse_q,
            top_k=top_k,
            mode=mode,
            source_filter=source_filter,
        )

    async def _prepare_search(
        self,
        question: str,
        top_k: int,
        mode: SearchMode,
        source_filter: str | None,
        history: list[ChatMessage] | None,
    ) -> tuple[str, list[models.ScoredPoint]]:
        """Rewrite follow-ups using chat history, then retrieve matching chunks."""
        search_query = await self.llm.rewrite_question(question, history)
        hits = self.retrieve(
            search_query, top_k=top_k, mode=mode, source_filter=source_filter
        )
        return search_query, hits

    async def query(
        self,
        question: str,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
        history: list[ChatMessage] | None = None,
    ) -> QueryResponse:
        """Execute full Rewrite -> Retrieve -> Augment -> Generate flow."""
        search_query, hits = await self._prepare_search(
            question, top_k, mode, source_filter, history
        )
        answer = await self.llm.generate(question, hits, history=history)
        return QueryResponse(
            question=question,
            search_query=search_query,
            mode=mode,
            answer=answer,
            sources=_to_source_chunks(hits),
        )

    async def query_stream(
        self,
        question: str,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
        history: list[ChatMessage] | None = None,
    ) -> AsyncIterator[str]:
        """Stream rewritten search query, retrieved sources, and LLM tokens via SSE."""
        search_query, hits = await self._prepare_search(
            question, top_k, mode, source_filter, history
        )
        yield f"event: meta\ndata: {json.dumps({'search_query': search_query})}\n\n"

        sources_payload = [s.model_dump() for s in _to_source_chunks(hits)]
        yield f"event: sources\ndata: {json.dumps(sources_payload)}\n\n"

        try:
            async for token in self.llm.stream_generate(question, hits, history=history):
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

        yield "event: done\ndata: {}\n\n"
