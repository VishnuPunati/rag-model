from __future__ import annotations

import re
from collections import defaultdict

from src.core.config import Settings
from src.core.schemas import RetrievedItem
from src.embeddings.model_loader import EmbeddingModel
from src.vector_store.chroma_manager import ChromaManager


class MultimodalRetriever:
    def __init__(self, settings: Settings, store: ChromaManager, embedder: EmbeddingModel) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedItem]:
        requested = top_k or self.settings.retrieval_top_k
        query_embedding = self.embedder.embed_query(query)

        ranked_lists = {
            "overall": self.store.query(query_embedding, top_k=self.settings.fusion_fetch_k),
            "text": self.store.query(query_embedding, top_k=max(2, requested), where={"content_type": "text"}),
            "image": self.store.query(query_embedding, top_k=max(2, requested), where={"content_type": "image"}),
            "table": self.store.query(query_embedding, top_k=max(2, requested), where={"content_type": "table"}),
        }
        return self._fuse_results(query, ranked_lists, top_k=requested)

    def _fuse_results(
        self,
        query: str,
        ranked_lists: dict[str, list[RetrievedItem]],
        top_k: int,
    ) -> list[RetrievedItem]:
        k = 60
        weights = {"overall": 1.0, "text": 0.9, "image": 1.1, "table": 1.0}
        scores: dict[str, float] = defaultdict(float)
        items: dict[str, RetrievedItem] = {}

        for list_name, results in ranked_lists.items():
            weight = weights.get(list_name, 1.0)
            for rank, item in enumerate(results, start=1):
                scores[item.chunk_id] += weight / (k + rank)
                scores[item.chunk_id] += 0.15 * item.score
                scores[item.chunk_id] += 0.25 * self._lexical_overlap(query, item)
                items[item.chunk_id] = item

        reranked = sorted(
            (
                RetrievedItem(
                    chunk_id=item.chunk_id,
                    score=scores[item.chunk_id],
                    content=item.content,
                    metadata=item.metadata,
                )
                for item in items.values()
            ),
            key=lambda item: item.score,
            reverse=True,
        )
        return reranked[:top_k]

    def _lexical_overlap(self, query: str, item: RetrievedItem) -> float:
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not query_terms:
            return 0.0
        haystack = " ".join(
            filter(
                None,
                [
                    item.content.lower(),
                    item.metadata.snippet.lower(),
                    (item.metadata.associated_text or "").lower(),
                ],
            )
        )
        if not haystack:
            return 0.0
        hits = sum(1 for token in query_terms if token in haystack)
        return hits / max(1, len(query_terms))
