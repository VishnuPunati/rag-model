from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor
from src.pipeline.rag_pipeline import MultimodalRAGPipeline


def test_query_endpoint_returns_grounded_answer(test_settings, tmp_path):
    document_path = tmp_path / "brief.txt"
    document_path.write_text(
        "Page one summary: the operations chart shows output rising by 18 percent in Q4.",
        encoding="utf-8",
    )

    image_processor = ImageProcessor(test_settings)
    parser = DocumentParser(test_settings, image_processor)
    pipeline = MultimodalRAGPipeline(settings=test_settings, parser=parser)
    pipeline.ingest_path(document_path)

    client = TestClient(create_app(pipeline))
    response = client.post("/query", json={"query": "What does the chart show?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["sources"]
    assert payload["sources"][0]["document_id"] == "brief.txt"


def test_ingest_endpoint_indexes_documents(test_settings, tmp_path):
    document_path = tmp_path / "report.txt"
    document_path.write_text("A table summary says customer growth is highest in Asia.", encoding="utf-8")

    image_processor = ImageProcessor(test_settings)
    parser = DocumentParser(test_settings, image_processor)
    pipeline = MultimodalRAGPipeline(settings=test_settings, parser=parser)

    client = TestClient(create_app(pipeline))
    response = client.post("/ingest", json={"paths": [str(document_path)]})

    assert response.status_code == 200
    payload = response.json()
    assert payload["results"][0]["document_id"] == "report.txt"
    assert payload["results"][0]["chunks_indexed"] >= 1


def test_upload_ingest_endpoint_indexes_uploaded_documents(test_settings, tmp_path):
    image_processor = ImageProcessor(test_settings)
    parser = DocumentParser(test_settings, image_processor)
    pipeline = MultimodalRAGPipeline(settings=test_settings, parser=parser)

    client = TestClient(create_app(pipeline))
    response = client.post(
        "/ingest/upload",
        files={"files": ("uploaded_note.txt", b"Uploaded report says Q4 is the strongest quarter.", "text/plain")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["results"][0]["document_id"] == "uploaded_note.txt"
    assert payload["results"][0]["chunks_indexed"] >= 1
