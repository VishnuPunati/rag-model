from __future__ import annotations

from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageDraw

from src.embeddings.model_loader import HashingEmbeddingModel
from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor
from src.pipeline.rag_pipeline import MultimodalRAGPipeline


def _create_chart_image(path: Path) -> Path:
    image = Image.new("RGB", (320, 180), color="white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), "Sales Chart", fill="black")
    draw.rectangle((40, 120, 90, 160), fill="navy")
    draw.rectangle((120, 90, 170, 160), fill="teal")
    draw.rectangle((200, 60, 250, 160), fill="orange")
    image.save(path)
    return path


def _create_pdf(path: Path, image_path: Path) -> Path:
    document = fitz.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "Quarterly report. Revenue increased from Q1 to Q4 and the nearby chart shows the strongest gain in Q4.",
    )
    page.insert_text(
        (72, 110),
        "The chart compares quarterly sales and highlights that Q4 is the tallest bar.",
    )
    page.insert_image(fitz.Rect(72, 140, 320, 300), filename=str(image_path))
    document.save(path)
    document.close()
    return path


def test_document_parser_extracts_text_and_images_from_pdf(test_settings, tmp_path):
    image_path = _create_chart_image(tmp_path / "chart.png")
    pdf_path = _create_pdf(tmp_path / "report.pdf", image_path)

    image_processor = ImageProcessor(test_settings)
    image_processor.extract_text = lambda _: "Sales chart showing Q4 as the highest bar."  # type: ignore[method-assign]
    parser = DocumentParser(test_settings, image_processor)

    chunks = parser.parse_path(pdf_path)

    assert any(chunk.metadata.content_type == "text" for chunk in chunks)
    assert any(chunk.metadata.content_type == "image" for chunk in chunks)
    assert all(chunk.metadata.document_id == "report.pdf" for chunk in chunks)
    assert any(chunk.metadata.bounding_box is not None for chunk in chunks)


def test_embedding_cache_reuses_hash_embeddings(test_settings):
    embedder = HashingEmbeddingModel(test_settings.embedding_cache_dir, dimension=32)
    first = embedder.embed_texts(["revenue growth in q4"])
    second = embedder.embed_texts(["revenue growth in q4"])

    cache_files = list(test_settings.embedding_cache_dir.glob("*.npy"))
    assert np.allclose(first, second)
    assert cache_files


def test_pipeline_retrieves_cross_modal_evidence_for_chart_query(test_settings, tmp_path):
    image_path = _create_chart_image(tmp_path / "sales_chart.png")
    pdf_path = _create_pdf(tmp_path / "quarterly_report.pdf", image_path)
    text_path = tmp_path / "notes.txt"
    text_path.write_text(
        "The quarterly summary says the sales chart peaks in Q4 and that revenue rises each quarter.",
        encoding="utf-8",
    )

    image_processor = ImageProcessor(test_settings)
    image_processor.extract_text = lambda _: "Sales chart with Q4 highest bar and Q1 lowest bar."  # type: ignore[method-assign]
    parser = DocumentParser(test_settings, image_processor)
    pipeline = MultimodalRAGPipeline(settings=test_settings, parser=parser)

    pipeline.ingest_paths([pdf_path, text_path, image_path])
    response = pipeline.query("What does the sales chart show?", top_k=4)

    content_types = {source.content_type for source in response.sources}
    assert response.answer
    assert "chart" in response.answer.lower()
    assert "image" in content_types or "text" in content_types


def test_pdf_image_extraction_uses_stable_sequential_names(test_settings, tmp_path):
    first_image = _create_chart_image(tmp_path / "first_chart.png")
    second_image = _create_chart_image(tmp_path / "second_chart.png")
    pdf_path = tmp_path / "two_charts.pdf"

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Two charts appear on this page.")
    page.insert_image(fitz.Rect(72, 120, 220, 260), filename=str(first_image))
    page.insert_image(fitz.Rect(250, 120, 398, 260), filename=str(second_image))
    document.save(pdf_path)
    document.close()

    image_processor = ImageProcessor(test_settings)
    image_processor.extract_text = lambda _: "Chart image"  # type: ignore[method-assign]
    parser = DocumentParser(test_settings, image_processor)

    chunks = parser.parse_path(pdf_path)
    image_paths = sorted(
        Path(chunk.metadata.image_path).name
        for chunk in chunks
        if chunk.metadata.content_type == "image" and chunk.metadata.image_path
    )

    assert image_paths == ["two_charts_page_1_image_0.png", "two_charts_page_1_image_1.png"]
