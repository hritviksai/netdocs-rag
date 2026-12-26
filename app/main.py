"""FastAPI entrypoint for the netdocs-rag microservice."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.chunker import SUPPORTED_EXTENSIONS
from app.config import settings
from app.embeddings import HybridEmbedder
from app.llm import create_llm_client
from app.rag import RAGService
from app.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)
from app.vector_store import QdrantHybridStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models, Qdrant, and Ollama client once at startup; clean up on shutdown."""
    embedder = HybridEmbedder(settings.dense_model, settings.sparse_model)
    store = QdrantHybridStore(
        collection_name=settings.collection_name,
        dense_dim=settings.dense_dim,
        rrf_k=settings.rrf_k,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
    )
    llm = create_llm_client(settings)
    rag = RAGService(settings=settings, embedder=embedder, store=store, llm=llm)

    # Auto-index docs on first boot if the collection is empty
    if store.count_points() == 0 and settings.docs_dir.exists():
        rag.ingest_directory()

    app.state.rag = rag
    try:
        yield
    finally:
        await llm.close()
        store.close()


app = FastAPI(
    title="netdocs-rag",
    description="Self-hosted Hybrid RAG microservice (FastAPI + Qdrant + FastEmbed + Ollama)",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_rag(request: Request) -> RAGService:
    return request.app.state.rag


STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the simple chat web interface at the root URL."""
    return FileResponse(STATIC_INDEX)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Check Qdrant point count and local Ollama connectivity."""
    rag = _get_rag(request)
    ollama_ok = await rag.llm.is_healthy()
    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        qdrant_points=rag.store.count_points(),
        ollama_reachable=ollama_ok,
        llm_model=settings.llm_model,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
    """Re-chunk and index documents (.md, .txt, .pdf) into Qdrant."""
    rag = _get_rag(request)
    target_dir = Path(payload.docs_dir) if payload.docs_dir else None
    try:
        count = rag.ingest_directory(target_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        status="indexed",
        chunks_indexed=count,
        collection=settings.collection_name,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Save an uploaded .md, .txt, or .pdf document and re-index Qdrant."""
    safe_name = Path(file.filename or "").name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: {allowed}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.docs_dir / safe_name
    dest.write_bytes(content)

    rag = _get_rag(request)
    try:
        count = rag.ingest_directory()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(
        status="uploaded_and_indexed",
        filename=safe_name,
        chunks_indexed=count,
        collection=settings.collection_name,
    )


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest, request: Request) -> QueryResponse:
    """Run Hybrid RAG search and return grounded answer + source citations."""
    rag = _get_rag(request)
    if rag.store.count_points() == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call POST /ingest first.")

    return await rag.query(
        question=payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
        source_filter=payload.source,
        history=payload.history,
    )


@app.post("/query/stream")
async def query_stream(payload: QueryRequest, request: Request) -> StreamingResponse:
    """Stream retrieved sources and generated tokens via Server-Sent Events (SSE)."""
    rag = _get_rag(request)
    if rag.store.count_points() == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call POST /ingest first.")

    return StreamingResponse(
        rag.query_stream(
            question=payload.question,
            top_k=payload.top_k,
            mode=payload.mode,
            source_filter=payload.source,
            history=payload.history,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
