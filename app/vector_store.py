"""Qdrant hybrid vector store (Dense + BM25 Sparse + RRF fusion)."""

from typing import Literal
import uuid

from qdrant_client import QdrantClient, models

from app.chunker import DocumentChunk
from app.embeddings import SparseVec

SearchMode = Literal["dense", "bm25", "hybrid"]


class QdrantHybridStore:
    """Manages Qdrant collection schema, ingestion, and hybrid retrieval."""

    def __init__(
        self,
        collection_name: str,
        dense_dim: int,
        rrf_k: int = 60,
        qdrant_path: str = "./qdrant_db",
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.rrf_k = rrf_k
        # Seamless switch between local disk mode and Docker/Qdrant Cloud server
        self.client = (
            QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
            if qdrant_url
            else QdrantClient(path=qdrant_path)
        )

    def recreate_collection(self) -> None:
        """Create (or reset) the hybrid collection with named dense and bm25 vectors."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    def collection_ready(self) -> bool:
        """Return True if the target collection exists."""
        return self.client.collection_exists(self.collection_name)

    def count_points(self) -> int:
        """Return number of indexed chunks in the collection (0 if missing)."""
        if not self.collection_ready():
            return 0
        return self.client.count(collection_name=self.collection_name, exact=True).count

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vecs: list[list[float]],
        sparse_vecs: list[SparseVec],
    ) -> int:
        """Reset collection and upsert chunks with both dense and sparse vectors."""
        if self.collection_ready():
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
        else:
            self.recreate_collection()

        points = [
            models.PointStruct(
                id=str(
                    uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        f"{idx}::{chunk.source}::{chunk.section}::{chunk.text}",
                    )
                ),
                vector={
                    "dense": dense_vec,
                    "bm25": models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                },
                payload={
                    "source": chunk.source,
                    "section": chunk.section,
                    "text": chunk.text,
                },
            )
            for idx, (chunk, dense_vec, sparse_vec) in enumerate(
                zip(chunks, dense_vecs, sparse_vecs)
            )
        ]
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    @staticmethod
    def _build_filter(source_filter: str | None) -> models.Filter | None:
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

    def search(
        self,
        dense_query: list[float],
        sparse_query: SparseVec,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Run dense, bm25, or RRF hybrid search with optional source filtering."""
        qdrant_filter = self._build_filter(source_filter)
        qdrant_sparse = models.SparseVector(
            indices=sparse_query.indices,
            values=sparse_query.values,
        )

        if mode == "dense":
            return self.client.query_points(
                collection_name=self.collection_name,
                query=dense_query,
                using="dense",
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            ).points

        if mode == "bm25":
            return self.client.query_points(
                collection_name=self.collection_name,
                query=qdrant_sparse,
                using="bm25",
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            ).points

        prefetch_limit = max(top_k * 3, 10)
        return self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=qdrant_sparse,
                    using="bm25",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=self.rrf_k)),
            limit=top_k,
            with_payload=True,
        ).points

    def close(self) -> None:
        self.client.close()
