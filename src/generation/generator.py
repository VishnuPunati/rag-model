from __future__ import annotations

import logging
import re
from typing import Sequence

from src.core.config import Settings
from src.core.exceptions import GenerationError
from src.core.schemas import RetrievedItem
from src.ingestion.image_processor import ImageProcessor

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - dependency import error
    OpenAI = None


LOGGER = logging.getLogger(__name__)


class VisionLanguageGenerator:
    def __init__(self, settings: Settings, image_processor: ImageProcessor) -> None:
        self.settings = settings
        self.image_processor = image_processor
        self.provider = settings.vlm_provider

    def generate_answer(self, query: str, retrieved_items: Sequence[RetrievedItem]) -> str:
        if not retrieved_items:
            return "I could not find any relevant evidence in the indexed documents."

        if self.provider == "openai" and self.settings.openai_api_key and OpenAI is not None:
            try:
                return self._generate_with_openai(query, retrieved_items)
            except Exception as exc:  # pragma: no cover - external API call
                LOGGER.warning("OpenAI generation failed, falling back to extractive synthesis: %s", exc)

        return self._generate_extractive_answer(query, retrieved_items)

    def _generate_with_openai(self, query: str, retrieved_items: Sequence[RetrievedItem]) -> str:
        if OpenAI is None:
            raise GenerationError("openai package is not installed.")

        client = OpenAI(api_key=self.settings.openai_api_key)
        context = self._build_text_context(retrieved_items)
        content = [
            {
                "type": "input_text",
                "text": (
                    "Answer the user's question only with evidence from the provided text and images. "
                    "Reference document ids and page numbers explicitly. "
                    "If the evidence is incomplete, say that directly.\n\n"
                    f"Question: {query}\n\n"
                    f"Retrieved context:\n{context}"
                ),
            }
        ]

        image_count = 0
        for item in retrieved_items:
            if item.metadata.content_type != "image" or not item.metadata.image_path:
                continue
            content.append(
                {
                    "type": "input_image",
                    "image_url": self.image_processor.image_to_data_url(item.metadata.image_path),
                }
            )
            image_count += 1
            if image_count >= self.settings.max_generation_images:
                break

        response = client.responses.create(
            model=self.settings.openai_vlm_model,
            input=[
                {
                    "role": "user",
                    "content": content,
                }
            ],
        )
        answer = getattr(response, "output_text", "") or ""
        if not answer:
            raise GenerationError("The OpenAI response did not contain text output.")
        return answer.strip()

    def _generate_extractive_answer(self, query: str, retrieved_items: Sequence[RetrievedItem]) -> str:
        primary = self._select_primary_item(query, retrieved_items)
        lead = self._lead_sentence(primary)
        primary_summary = self._summarize_item(primary, query)
        support = [
            f"{self._reference(item)} supports this with {self._summarize_item(item, query).lower()}"
            for item in retrieved_items
            if item.chunk_id != primary.chunk_id
        ][:2]
        support_text = " ".join(support)
        return (
            f"{lead} {primary_summary} {support_text} "
            f"This answer is grounded in retrieved {primary.metadata.content_type} evidence."
        ).strip()

    def _select_primary_item(self, query: str, retrieved_items: Sequence[RetrievedItem]) -> RetrievedItem:
        visual_terms = {"chart", "image", "figure", "diagram", "photo", "graph"}
        query_tokens = set(query.lower().split())
        if query_tokens & visual_terms:
            for item in retrieved_items:
                if item.metadata.content_type == "image":
                    return item
        return retrieved_items[0]

    def _build_text_context(self, retrieved_items: Sequence[RetrievedItem]) -> str:
        lines: list[str] = []
        for item in retrieved_items:
            lines.append(
                f"[{item.metadata.content_type.upper()}] {self._reference(item)}\n"
                f"Snippet: {item.metadata.snippet}\n"
                f"Content: {item.content[:1200]}"
            )
        return "\n\n".join(lines)

    def _lead_sentence(self, item: RetrievedItem) -> str:
        reference = self._reference(item)
        if item.metadata.content_type == "image":
            return f"As shown in the image evidence from {reference},"
        if item.metadata.content_type == "table":
            return f"Based on the retrieved table from {reference},"
        return f"Based on the retrieved text from {reference},"

    def _summarize_item(self, item: RetrievedItem, query: str) -> str:
        candidate = item.metadata.associated_text or item.content or item.metadata.snippet
        normalized = " ".join(candidate.split())
        if not normalized:
            return f"the retrieved {item.metadata.content_type} did not include readable text."
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", normalized) if segment.strip()]
        if sentences and query_terms:
            summary = max(
                sentences,
                key=lambda sentence: (
                    sum(1 for term in query_terms if term in sentence.lower()),
                    len(sentence),
                ),
            )
        else:
            summary = sentences[0] if sentences else normalized
        summary = summary[:220].rstrip(",;: ")
        if not summary.endswith("."):
            summary += "."
        return summary

    def _reference(self, item: RetrievedItem) -> str:
        if item.metadata.page_number is None:
            return f"{item.metadata.document_id}"
        return f"{item.metadata.document_id} page {item.metadata.page_number}"
