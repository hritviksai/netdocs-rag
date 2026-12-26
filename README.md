# netdocs-rag

A lightweight, self-hosted **Hybrid RAG** microservice built from primitives (without LangChain/LlamaIndex) using **FastAPI**, **Qdrant**, **FastEmbed (Dense + BM25)**, and local **Ollama (`llama3.2`)**.

## Architecture

```text
Markdown Docs ─► Section Chunker ─► FastEmbed Dense (384d) + BM25 ─► Qdrant (netdocs_hybrid)
                                                                            │
User Question ─► FastEmbed Dense + BM25 ─► Qdrant Prefetch + RRF (k=60) ────┤
                                                                            ▼
                                          Grounded Prompt ─► Ollama (llama3.2) ─► Answer + Citations
```

## Project Progression (Learning Path)
- `rag_v1.py` — Phase 1: Pure Python RAG (character chunking, NumPy cosine similarity, raw Ollama HTTP)
- `phase2_ingest.py` & `phase2_query.py` — Phase 2: Markdown section-aware chunking + persistent Qdrant + metadata filtering
- `phase3_hybrid_ingest.py` & `phase3_hybrid_query.py` — Phase 3: Named Dense + BM25 sparse vectors with RRF fusion (`k=60`)
- `eval/evaluate.py` — Benchmark comparing Dense vs. BM25 vs. Hybrid retrieval
- `app/` — Phase 4: Production-structured FastAPI microservice (`/health`, `/ingest`, `/query`, `/query/stream`)

## Benchmark Results (15 Networking Questions)
Measured via `python eval/evaluate.py`:

| Mode | Hit@1 | Hit@3 |
| :--- | :--- | :--- |
| Dense (`BAAI/bge-small-en-v1.5`) | 12/15 (80.0%) | 14/15 (93.3%) |
| BM25 (`Qdrant/bm25`) | 14/15 (93.3%) | 15/15 (100.0%) |
| **Hybrid (RRF, `k=60`)** | 13/15 (86.7%) | **15/15 (100.0%)** |

## Running the Microservice

1. Make sure Ollama is running with `llama3.2` pulled:
   ```powershell
   ollama serve
   ```
2. Activate the virtual environment and start FastAPI:
   ```powershell
   .venv\Scripts\activate
   uvicorn app.main:app --reload
   ```
3. Open **http://127.0.0.1:8000** for the Chat Web UI (or **http://127.0.0.1:8000/docs** for Swagger API Docs):
   - `GET /health`
   - `POST /ingest` (indexes `.md`, `.txt`, and `.pdf` files in `data/docs/`)
   - `POST /upload` (upload a `.md`, `.txt`, or `.pdf` file and index immediately)
   - `POST /query`
   - `POST /query/stream` (Server-Sent Events streaming)

## Unit Tests
```powershell
pytest -v
```

## Qdrant Modes (Local Disk vs. Docker Server)
- **Local Disk (default):** Stores vectors in `./qdrant_db` with zero extra software. Single-process file lock (stop `uvicorn` before running `eval/evaluate.py`).
- **Docker Server:** Supports multiple concurrent clients (API + eval scripts at the same time) and a web dashboard at `http://localhost:6333/dashboard`:
  ```powershell
  docker compose up -d
  $env:QDRANT_URL = "http://localhost:6333"
  uvicorn app.main:app --reload
  ```

## Cloud Deployment (Render Free + Qdrant Cloud + Gemini)
Set these environment variables on Render (using the `Dockerfile` runtime):
- `LLM_PROVIDER=gemini`
- `GEMINI_API_KEY=<your-google-ai-studio-key>`
- `QDRANT_URL=<your-qdrant-cloud-cluster-url>`
- `QDRANT_API_KEY=<your-qdrant-cloud-api-key>`


