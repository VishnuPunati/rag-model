from __future__ import annotations

import logging
from pathlib import Path
from threading import RLock
from typing import Iterable
from uuid import uuid4

import numpy as np

from src.core.config import Settings
from src.core.exceptions import IngestionError
from src.core.schemas import IngestResult, QueryResponse, RetrievedItem, SourceResponse
from src.embeddings.model_loader import EmbeddingModel, load_embedding_model
from src.generation.generator import VisionLanguageGenerator
from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor
from src.retrieval.retriever import MultimodalRetriever
from src.vector_store.chroma_manager import ChromaManager

LOGGER = logging.getLogger(__name__)


class MultimodalRAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        parser: DocumentParser | None = None,
        embedder: EmbeddingModel | None = None,
        store: ChromaManager | None = None,
        retriever: MultimodalRetriever | None = None,
        generator: VisionLanguageGenerator | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.lock = RLock()
        self.image_processor = parser.image_processor if parser else ImageProcessor(self.settings)
        self.parser = parser or DocumentParser(self.settings, self.image_processor)
        self.embedder = embedder or load_embedding_model(self.settings)
        self.store = store or ChromaManager(self.settings)
        self.retriever = retriever or MultimodalRetriever(self.settings, self.store, self.embedder)
        self.generator = generator or VisionLanguageGenerator(self.settings, self.image_processor)

    def bootstrap_sample_documents(self) -> list[IngestResult]:
        if not self.settings.sample_documents_dir.exists():
            return []
        if self.store.count_chunks() > 0:
            return []
        sample_paths = [
            path
            for path in sorted(self.settings.sample_documents_dir.iterdir())
            if path.is_file() and path.suffix.lower() in self.parser.SUPPORTED_EXTENSIONS
        ]
        if not sample_paths:
            return []
        LOGGER.info("Bootstrapping sample documents from %s", self.settings.sample_documents_dir)
        return self.ingest_paths(sample_paths)

    def ingest_paths(self, paths: Iterable[str | Path]) -> list[IngestResult]:
        results: list[IngestResult] = []
        for path in paths:
            results.append(self.ingest_path(path))
        return results

    def ingest_path(self, path: str | Path) -> IngestResult:
        chunks = self.parser.parse_path(path)
        if not chunks:
            raise IngestionError(f"No chunks were created for {path}")

        with self.lock:
            embeddings = self._embed_chunks(chunks)
            self.store.upsert_chunks(chunks, embeddings)

        document_id = Path(path).name
        return IngestResult(document_id=document_id, chunks_indexed=len(chunks))

    def ingest_bytes(self, filename: str, payload: bytes) -> IngestResult:
        cleaned_name = Path(filename).name
        if not cleaned_name:
            raise IngestionError("Uploaded file is missing a valid filename.")

        target_dir = self.settings.upload_dir / uuid4().hex
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / cleaned_name
        target_path.write_bytes(payload)
        return self.ingest_path(target_path)

    def query(self, query: str, top_k: int | None = None) -> QueryResponse:
        with self.lock:
            if self.store.count_chunks() == 0:
                raise IngestionError("The vector store is empty. Ingest documents before querying.")

            retrieved_items = self.retriever.retrieve(query, top_k=top_k)
            answer = self.generator.generate_answer(query, retrieved_items)

        return QueryResponse(
            answer=answer,
            sources=[self._to_source(item) for item in retrieved_items],
        )

    def indexed_chunks(self) -> int:
        return self.store.count_chunks()

    def indexed_documents(self) -> int:
        return self.store.count_documents()

    def _embed_chunks(self, chunks) -> np.ndarray:
        ordered_embeddings: list[np.ndarray | None] = [None] * len(chunks)

        text_indexes = [
            index for index, chunk in enumerate(chunks) if chunk.metadata.content_type in {"text", "table"}
        ]
        image_indexes = [
            index for index, chunk in enumerate(chunks) if chunk.metadata.content_type == "image" and chunk.metadata.image_path
        ]

        if text_indexes:
            text_embeddings = self.embedder.embed_texts([chunks[index].content for index in text_indexes])
            for idx, embedding in zip(text_indexes, text_embeddings, strict=True):
                ordered_embeddings[idx] = embedding

        if image_indexes:
            image_paths = [chunks[index].metadata.image_path for index in image_indexes]
            surrogate_texts = [chunks[index].content for index in image_indexes]
            image_embeddings = self.embedder.embed_image_paths(image_paths, surrogate_texts=surrogate_texts)
            for idx, embedding in zip(image_indexes, image_embeddings, strict=True):
                ordered_embeddings[idx] = embedding

        missing = [index for index, embedding in enumerate(ordered_embeddings) if embedding is None]
        if missing:
            fallback_embeddings = self.embedder.embed_texts([chunks[index].content for index in missing])
            for idx, embedding in zip(missing, fallback_embeddings, strict=True):
                ordered_embeddings[idx] = embedding

        return np.vstack([embedding for embedding in ordered_embeddings if embedding is not None]).astype(np.float32)

    def _to_source(self, item: RetrievedItem) -> SourceResponse:
        return SourceResponse(
            document_id=item.metadata.document_id,
            page_number=item.metadata.page_number,
            content_type=item.metadata.content_type,
            snippet=item.metadata.snippet,
            image_path=item.metadata.image_path,
        )
