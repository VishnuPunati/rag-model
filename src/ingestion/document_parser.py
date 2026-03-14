from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.core.config import Settings
from src.core.exceptions import IngestionError
from src.core.schemas import BoundingBox, ChunkMetadata, DocumentChunk
from src.ingestion.image_processor import ImageProcessor

try:
    import fitz
except ImportError:  # pragma: no cover - dependency import error
    fitz = None


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TextBlock:
    text: str
    bbox: BoundingBox


class DocumentParser:
    SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".md"}

    def __init__(self, settings: Settings, image_processor: ImageProcessor) -> None:
        self.settings = settings
        self.image_processor = image_processor

    def parse_path(self, file_path: str | Path) -> list[DocumentChunk]:
        path = Path(file_path).resolve()
        if not path.exists():
            raise IngestionError(f"Document does not exist: {path}")

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_EXTENSIONS:
            raise IngestionError(f"Unsupported file type: {suffix}")

        if suffix == ".pdf":
            return self._parse_pdf(path)
        if suffix in {".png", ".jpg", ".jpeg"}:
            return self._parse_image(path)
        return self._parse_text(path)

    def parse_paths(self, paths: Iterable[str | Path]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for path in paths:
            chunks.extend(self.parse_path(path))
        return chunks

    def _parse_text(self, file_path: Path) -> list[DocumentChunk]:
        text = file_path.read_text(encoding="utf-8")
        chunks: list[DocumentChunk] = []
        for index, chunk_text in enumerate(self._chunk_text(text)):
            chunks.append(
                self._build_chunk(
                    document_id=file_path.name,
                    source_path=file_path,
                    page_number=1,
                    content_type="text",
                    chunk_index=index,
                    content=chunk_text,
                    snippet=chunk_text[:220],
                )
            )
        return chunks

    def _parse_image(self, file_path: Path) -> list[DocumentChunk]:
        try:
            ocr_text = self.image_processor.extract_text(file_path)
        except Exception as exc:
            LOGGER.warning("OCR failed for %s: %s", file_path, exc)
            ocr_text = ""

        width, height = self.image_processor.image_size(file_path)
        content = ocr_text or f"Image document {file_path.name}"
        return [
            self._build_chunk(
                document_id=file_path.name,
                source_path=file_path,
                page_number=1,
                content_type="image",
                chunk_index=0,
                content=content,
                snippet=(ocr_text or file_path.name)[:220],
                image_path=file_path,
                bounding_box=BoundingBox(x0=0, y0=0, x1=float(width), y1=float(height)),
            )
        ]

    def _parse_pdf(self, file_path: Path) -> list[DocumentChunk]:
        if fitz is None:
            raise IngestionError("PyMuPDF is not installed. Install requirements.txt to enable PDF parsing.")

        chunks: list[DocumentChunk] = []
        image_counter = 0

        try:
            document = fitz.open(file_path)
        except Exception as exc:  # pragma: no cover - depends on parser runtime
            raise IngestionError(f"Unable to open PDF: {file_path}") from exc

        try:
            for page_index, page in enumerate(document, start=1):
                text_blocks = self._extract_text_blocks(page)
                for chunk_index, text_chunk in enumerate(self._chunk_text_blocks(text_blocks)):
                    chunks.append(
                        self._build_chunk(
                            document_id=file_path.name,
                            source_path=file_path,
                            page_number=page_index,
                            content_type="text",
                            chunk_index=chunk_index,
                            content=text_chunk["content"],
                            snippet=text_chunk["content"][:220],
                            bounding_box=text_chunk["bbox"],
                        )
                    )

                table_rows = self._extract_tables(page)
                for table_index, table in enumerate(table_rows):
                    summary = self._summarize_table(table["rows"])
                    table_content = self._rows_to_markdown(table["rows"])
                    content = f"{summary}\n\n{table_content}".strip()
                    chunks.append(
                        self._build_chunk(
                            document_id=file_path.name,
                            source_path=file_path,
                            page_number=page_index,
                            content_type="table",
                            chunk_index=table_index,
                            content=content,
                            snippet=summary[:220],
                            bounding_box=table["bbox"],
                            extra={"table_rows": json.dumps(table["rows"])},
                        )
                    )

                extracted_images = self._extract_images(document, page, file_path, page_index, image_counter, text_blocks)
                chunks.extend(extracted_images)
                image_counter += len(extracted_images)
        finally:
            document.close()

        if not chunks:
            raise IngestionError(f"No parsable content found in {file_path}")
        return chunks

    def _extract_text_blocks(self, page: "fitz.Page") -> list[TextBlock]:
        blocks: list[TextBlock] = []
        for raw_block in page.get_text("blocks"):
            x0, y0, x1, y1, text, *_ = raw_block
            normalized = " ".join((text or "").split())
            if not normalized:
                continue
            blocks.append(
                TextBlock(
                    text=normalized,
                    bbox=BoundingBox(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1)),
                )
            )
        blocks.sort(key=lambda block: (block.bbox.y0, block.bbox.x0))
        return blocks

    def _extract_tables(self, page: "fitz.Page") -> list[dict[str, object]]:
        if not hasattr(page, "find_tables"):
            return []
        try:
            finder = page.find_tables()
        except Exception:
            return []

        tables = getattr(finder, "tables", finder) or []
        extracted: list[dict[str, object]] = []
        for table in tables:
            try:
                rows = table.extract()
            except Exception:
                continue
            cleaned_rows = [[(cell or "").strip() for cell in row] for row in rows if row]
            if not cleaned_rows:
                continue
            bbox = getattr(table, "bbox", None)
            extracted.append(
                {
                    "rows": cleaned_rows,
                    "bbox": BoundingBox(
                        x0=float(bbox[0]),
                        y0=float(bbox[1]),
                        x1=float(bbox[2]),
                        y1=float(bbox[3]),
                    )
                    if bbox
                    else None,
                }
            )
        return extracted

    def _extract_images(
        self,
        document: "fitz.Document",
        page: "fitz.Page",
        file_path: Path,
        page_number: int,
        image_counter: int,
        text_blocks: list[TextBlock],
    ) -> list[DocumentChunk]:
        image_chunks: list[DocumentChunk] = []
        try:
            image_infos = page.get_image_info(xrefs=True)
        except Exception:
            image_infos = []

        for local_index, image_info in enumerate(image_infos):
            xref = image_info.get("xref")
            if not xref:
                continue
            try:
                extracted = document.extract_image(xref)
            except Exception:
                continue

            extension = extracted.get("ext", "png")
            image_name = f"{file_path.stem}_page_{page_number}_image_{image_counter + local_index}.{extension}"
            image_path = self.settings.image_output_dir / image_name
            self.image_processor.save_image_bytes(extracted["image"], image_path)

            bbox = image_info.get("bbox")
            bbox_model = (
                BoundingBox(x0=float(bbox[0]), y0=float(bbox[1]), x1=float(bbox[2]), y1=float(bbox[3]))
                if bbox
                else None
            )

            try:
                ocr_text = self.image_processor.extract_text(image_path)
            except Exception as exc:
                LOGGER.warning("OCR failed for extracted image %s: %s", image_path, exc)
                ocr_text = ""

            nearby_text = self._nearest_text(text_blocks, bbox_model)
            content = ocr_text or nearby_text or f"Image extracted from {file_path.name} page {page_number}"
            snippet = (ocr_text or nearby_text or image_name)[:220]

            image_chunks.append(
                self._build_chunk(
                    document_id=file_path.name,
                    source_path=file_path,
                    page_number=page_number,
                    content_type="image",
                    chunk_index=local_index,
                    content=content,
                    snippet=snippet,
                    image_path=image_path,
                    bounding_box=bbox_model,
                    associated_text=nearby_text,
                )
            )
        return image_chunks

    def _chunk_text(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + self.settings.chunk_size, len(words))
            chunk = " ".join(words[start:end]).strip()
            if chunk:
                chunks.append(chunk)
            if end == len(words):
                break
            start = max(end - self.settings.chunk_overlap, start + 1)
        return chunks

    def _chunk_text_blocks(self, blocks: list[TextBlock]) -> list[dict[str, object]]:
        if not blocks:
            return []

        chunks: list[dict[str, object]] = []
        start = 0
        while start < len(blocks):
            token_count = 0
            end = start
            selected: list[TextBlock] = []

            while end < len(blocks):
                block = blocks[end]
                block_tokens = len(block.text.split())
                if selected and token_count + block_tokens > self.settings.chunk_size:
                    break

                if not selected and block_tokens > self.settings.chunk_size:
                    block_segments = self._chunk_text(block.text)
                    for segment in block_segments:
                        chunks.append({"content": segment, "bbox": block.bbox})
                    end += 1
                    selected = []
                    break

                selected.append(block)
                token_count += block_tokens
                end += 1

            if selected:
                chunks.append(
                    {
                        "content": " ".join(block.text for block in selected).strip(),
                        "bbox": self._merge_bounding_boxes([block.bbox for block in selected]),
                    }
                )

            if end >= len(blocks):
                break

            overlap_tokens = 0
            overlap_blocks = 0
            for candidate in reversed(blocks[start:end]):
                overlap_tokens += len(candidate.text.split())
                overlap_blocks += 1
                if overlap_tokens >= self.settings.chunk_overlap:
                    break
            start = max(end - overlap_blocks, start + 1)
        return chunks

    def _merge_bounding_boxes(self, boxes: list[BoundingBox]) -> BoundingBox | None:
        if not boxes:
            return None
        return BoundingBox(
            x0=min(box.x0 for box in boxes),
            y0=min(box.y0 for box in boxes),
            x1=max(box.x1 for box in boxes),
            y1=max(box.y1 for box in boxes),
        )

    def _nearest_text(self, text_blocks: list[TextBlock], bbox: BoundingBox | None) -> str | None:
        if not bbox or not text_blocks:
            return None
        scored_blocks = sorted(
            text_blocks,
            key=lambda block: self._bbox_distance(block.bbox, bbox),
        )
        nearby = " ".join(block.text for block in scored_blocks[:2]).strip()
        return nearby or None

    def _bbox_distance(self, left: BoundingBox, right: BoundingBox) -> float:
        left_center = ((left.x0 + left.x1) / 2.0, (left.y0 + left.y1) / 2.0)
        right_center = ((right.x0 + right.x1) / 2.0, (right.y0 + right.y1) / 2.0)
        return math.dist(left_center, right_center)

    def _rows_to_markdown(self, rows: list[list[str]]) -> str:
        if not rows:
            return ""
        normalized = [row if row else [""] for row in rows]
        widths = max(len(row) for row in normalized)
        padded = [row + [""] * (widths - len(row)) for row in normalized]
        header = padded[0]
        separator = ["---"] * widths
        body = padded[1:] or [[]]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def _summarize_table(self, rows: list[list[str]]) -> str:
        header = ", ".join(cell for cell in rows[0] if cell) if rows else "unknown columns"
        preview_cells = []
        if len(rows) > 1:
            preview_cells = [cell for cell in rows[1] if cell][:3]
        preview = ", ".join(preview_cells) if preview_cells else "no preview available"
        return f"Table with columns {header}. First row highlights: {preview}."

    def _build_chunk(
        self,
        document_id: str,
        source_path: Path,
        page_number: int | None,
        content_type: str,
        chunk_index: int,
        content: str,
        snippet: str,
        image_path: Path | None = None,
        bounding_box: BoundingBox | None = None,
        associated_text: str | None = None,
        extra: dict[str, str] | None = None,
    ) -> DocumentChunk:
        digest = hashlib.sha1(
            f"{document_id}:{page_number}:{content_type}:{chunk_index}:{content[:400]}".encode("utf-8")
        ).hexdigest()
        return DocumentChunk(
            chunk_id=f"{document_id}-{content_type}-{page_number or 0}-{chunk_index}-{digest[:10]}",
            content=content.strip(),
            metadata=ChunkMetadata(
                document_id=document_id,
                source_path=str(source_path),
                page_number=page_number,
                content_type=content_type,  # type: ignore[arg-type]
                snippet=snippet.strip(),
                image_path=str(image_path) if image_path else None,
                bounding_box=bounding_box,
                associated_text=associated_text,
                extra=extra or {},
            ),
        )
