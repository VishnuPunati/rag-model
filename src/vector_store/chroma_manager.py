from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Settings
from src.core.schemas import BoundingBox, ChunkMetadata, DocumentChunk, RetrievedItem

try:
    import chromadb
except ImportError:  # pragma: no cover - dependency import error
    chromadb = None


LOGGER = logging.getLogger(__name__)


class ChromaManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._use_chroma = chromadb is not None
        self._fallback_path = settings.chroma_dir / f"{settings.collection_name}_fallback.json"
        self._fallback_records: dict[str, dict[str, Any]] = {}

        if self._use_chroma:
            self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
            self.collection = self.client.get_or_create_collection(
                name=settings.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            LOGGER.warning("chromadb is not installed. Using a persisted local numpy vector store fallback.")
            self.client = None
            self.collection = None
            self._load_fallback_records()

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk count and embedding count must match.")
        if not chunks:
            return

        if self._use_chroma:
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.content for chunk in chunks],
                embeddings=embeddings.tolist(),
                metadatas=[self._serialize_metadata(chunk.metadata) for chunk in chunks],
            )
            return

        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self._fallback_records[chunk.chunk_id] = {
                "id": chunk.chunk_id,
                "document": chunk.content,
                "embedding": embedding.astype(float).tolist(),
                "metadata": self._serialize_metadata(chunk.metadata),
            }
        self._persist_fallback_records()

    def query(
        self,
        embedding: np.ndarray,
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedItem]:
        if self._use_chroma:
            results = self.collection.query(
                query_embeddings=[embedding.astype(float).tolist()],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )

            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
        else:
            filtered = [
                record
                for record in self._fallback_records.values()
                if self._matches_where(record["metadata"], where)
            ]
            scored: list[tuple[float, dict[str, Any]]] = []
            query_vector = embedding.astype(np.float32)
            query_norm = float(np.linalg.norm(query_vector)) or 1.0
            for record in filtered:
                stored = np.asarray(record["embedding"], dtype=np.float32)
                stored_norm = float(np.linalg.norm(stored)) or 1.0
                cosine_similarity = float(np.dot(query_vector, stored) / (query_norm * stored_norm))
                distance = 1.0 - cosine_similarity
                scored.append((distance, record))
            scored.sort(key=lambda item: item[0])

            ids = [record["id"] for _, record in scored[:top_k]]
            documents = [record["document"] for _, record in scored[:top_k]]
            metadatas = [record["metadata"] for _, record in scored[:top_k]]
            distances = [distance for distance, _ in scored[:top_k]]

        items: list[RetrievedItem] = []
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances, strict=False):
            similarity = 1.0 / (1.0 + float(distance))
            items.append(
                RetrievedItem(
                    chunk_id=chunk_id,
                    score=similarity,
                    content=document,
                    metadata=self._deserialize_metadata(metadata),
                )
            )
        return items

    def count_chunks(self) -> int:
        if self._use_chroma:
            return int(self.collection.count())
        return len(self._fallback_records)

    def count_documents(self) -> int:
        if self._use_chroma:
            records = self.collection.get(include=["metadatas"])
            metadatas = records.get("metadatas", [])
        else:
            metadatas = [record["metadata"] for record in self._fallback_records.values()]
        document_ids = {
            metadata["document_id"]
            for metadata in metadatas
            if metadata and metadata.get("document_id")
        }
        return len(document_ids)

    def _load_fallback_records(self) -> None:
        if not self._fallback_path.exists():
            self._fallback_records = {}
            return
        payload = json.loads(self._fallback_path.read_text(encoding="utf-8"))
        self._fallback_records = {record["id"]: record for record in payload}

    def _persist_fallback_records(self) -> None:
        serialized = list(self._fallback_records.values())
        self._fallback_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    def _matches_where(self, metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        return all(metadata.get(key) == value for key, value in where.items())

    def _serialize_metadata(self, metadata: ChunkMetadata) -> dict[str, Any]:
        payload = metadata.model_dump()
        bounding_box = payload.pop("bounding_box", None)
        payload["bounding_box"] = json.dumps(bounding_box) if bounding_box else None
        payload["extra"] = json.dumps(payload.get("extra", {}))
        payload["source_path"] = str(Path(payload["source_path"]))
        return payload

    def _deserialize_metadata(self, metadata: dict[str, Any]) -> ChunkMetadata:
        payload = dict(metadata)
        payload["bounding_box"] = BoundingBox.model_validate_json(payload["bounding_box"]) if payload.get("bounding_box") else None
        payload["extra"] = json.loads(payload["extra"]) if payload.get("extra") else {}
        return ChunkMetadata.model_validate(payload)
