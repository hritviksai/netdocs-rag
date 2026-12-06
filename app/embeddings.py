"""FastEmbed wrapper for local CPU-friendly Dense + BM25 Sparse embeddings."""

from dataclasses import dataclass
from fastembed import SparseTextEmbedding, TextEmbedding


@dataclass(frozen=True)
class SparseVec:
    """JSON/Qdrant-friendly sparse vector representation."""

    indices: list[int]
    values: list[float]


class HybridEmbedder:
    """Loads Dense and BM25 models once and reuses them across requests."""

    def __init__(self, dense_model_name: str, sparse_model_name: str) -> None:
        self.dense_model = TextEmbedding(model_name=dense_model_name)
        self.sparse_model = SparseTextEmbedding(model_name=sparse_model_name)

    def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVec]]:
        """Embed document chunks into aligned dense and sparse vectors."""
        dense_vecs = [vec.tolist() for vec in self.dense_model.embed(texts)]
        sparse_vecs = [
            SparseVec(indices=vec.indices.tolist(), values=vec.values.tolist())
            for vec in self.sparse_model.embed(texts)
        ]
        return dense_vecs, sparse_vecs

    def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        """Embed a user query for hybrid retrieval."""
        dense_q = next(self.dense_model.query_embed(query)).tolist()
        raw_sparse = next(self.sparse_model.query_embed(query))
        sparse_q = SparseVec(
            indices=raw_sparse.indices.tolist(),
            values=raw_sparse.values.tolist(),
        )
        return dense_q, sparse_q
