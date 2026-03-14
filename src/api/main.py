from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.core.config import Settings
from src.core.exceptions import ConfigurationError, GenerationError, IngestionError, RetrievalError
from src.core.schemas import HealthResponse, IngestRequest, IngestResponse, QueryRequest, QueryResponse
from src.pipeline.rag_pipeline import MultimodalRAGPipeline

LOGGER = logging.getLogger(__name__)


def create_app(pipeline: MultimodalRAGPipeline | None = None) -> FastAPI:
    settings = pipeline.settings if pipeline else Settings.from_env()
    active_pipeline = pipeline or MultimodalRAGPipeline(settings=settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = active_pipeline
        if settings.auto_ingest_sample_docs:
            try:
                app.state.pipeline.bootstrap_sample_documents()
            except Exception as exc:  # pragma: no cover - startup side effect
                LOGGER.warning("Failed to auto-ingest sample documents: %s", exc)
        yield

    app = FastAPI(
        title="Multimodal RAG API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.pipeline = active_pipeline

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        active_pipeline: MultimodalRAGPipeline = app.state.pipeline
        return HealthResponse(
            status="ok",
            indexed_chunks=active_pipeline.indexed_chunks(),
            indexed_documents=active_pipeline.indexed_documents(),
        )

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: IngestRequest) -> IngestResponse:
        active_pipeline: MultimodalRAGPipeline = app.state.pipeline
        try:
            results = active_pipeline.ingest_paths([Path(path) for path in request.paths])
        except (ConfigurationError, IngestionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive guard
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
        return IngestResponse(results=results)

    @app.post("/ingest/upload", response_model=IngestResponse)
    async def ingest_upload(files: list[UploadFile] = File(...)) -> IngestResponse:
        active_pipeline: MultimodalRAGPipeline = app.state.pipeline
        if not files:
            raise HTTPException(status_code=400, detail="At least one file upload is required.")

        try:
            results = []
            for file in files:
                try:
                    payload = await file.read()
                    if not payload:
                        raise ValueError(f"Uploaded file '{file.filename or 'unknown'}' is empty.")
                    results.append(active_pipeline.ingest_bytes(file.filename or "uploaded_document", payload))
                finally:
                    await file.close()
        except (ConfigurationError, IngestionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive guard
            raise HTTPException(status_code=500, detail=f"Upload ingestion failed: {exc}") from exc
        return IngestResponse(results=results)

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        active_pipeline: MultimodalRAGPipeline = app.state.pipeline
        try:
            return active_pipeline.query(request.query)
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ConfigurationError, RetrievalError, GenerationError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive guard
            raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

    return app


app = create_app()
