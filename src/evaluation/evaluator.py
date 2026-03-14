from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.core.config import Settings
from src.pipeline.rag_pipeline import MultimodalRAGPipeline


def _matches_relevance(source: dict[str, Any], relevance: dict[str, Any]) -> bool:
    return all(source.get(key) == value for key, value in relevance.items())


def evaluate_retrieval(
    pipeline: MultimodalRAGPipeline,
    examples: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, float]:
    if not examples:
        raise ValueError("Evaluation dataset is empty.")

    hits = 0
    reciprocal_rank_sum = 0.0

    for example in examples:
        retrieved = pipeline.retriever.retrieve(example["query"], top_k=top_k)
        rank = 0
        for index, item in enumerate(retrieved, start=1):
            source_payload = {
                "document_id": item.metadata.document_id,
                "page_number": item.metadata.page_number,
                "content_type": item.metadata.content_type,
            }
            if any(_matches_relevance(source_payload, relevance) for relevance in example["relevant_sources"]):
                rank = index
                break

        if rank:
            hits += 1
            reciprocal_rank_sum += 1.0 / rank

    total = len(examples)
    return {
        "queries": float(total),
        "hit_rate": hits / total,
        "mrr": reciprocal_rank_sum / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval hit rate and MRR for the multimodal RAG system.")
    parser.add_argument("--dataset", required=True, help="Path to evaluation JSON file.")
    parser.add_argument(
        "--documents",
        nargs="*",
        default=[],
        help="Optional document paths to ingest before evaluation.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved results to score.")
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = MultimodalRAGPipeline(settings=settings)

    document_paths = [Path(path) for path in args.documents]
    if document_paths:
        pipeline.ingest_paths(document_paths)

    examples = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    metrics = evaluate_retrieval(pipeline, examples, top_k=args.top_k)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
