from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from src.core.config import Settings
from src.core.exceptions import ConfigurationError

try:
    import pytesseract
except ImportError:  # pragma: no cover - exercised only when dependency is missing
    pytesseract = None


LOGGER = logging.getLogger(__name__)


class ImageProcessor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._configure_tesseract()

    def _configure_tesseract(self) -> None:
        if pytesseract is None:
            return
        if self.settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd

    def _load_image(self, image_path: str | Path) -> Image.Image:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path).convert("RGB")

    def preprocess_for_ocr(self, image_path: str | Path) -> Image.Image:
        image = self._load_image(image_path)
        grayscale = ImageOps.grayscale(image)
        autocontrasted = ImageOps.autocontrast(grayscale)
        sharpened = autocontrasted.filter(ImageFilter.SHARPEN)
        return sharpened

    def extract_text(self, image_path: str | Path) -> str:
        if pytesseract is None:
            raise ConfigurationError(
                "pytesseract is not installed. Install dependencies from requirements.txt to enable OCR."
            )
        image = self.preprocess_for_ocr(image_path)
        try:
            text = pytesseract.image_to_string(image, config="--psm 6")
        except Exception as exc:  # pragma: no cover - depends on external tesseract binary
            raise ConfigurationError(
                "Tesseract OCR is unavailable. Set TESSERACT_CMD in the environment if it is not on PATH."
            ) from exc
        return " ".join(text.split())

    def image_to_data_url(self, image_path: str | Path) -> str:
        path = Path(image_path)
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        payload = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{payload}"

    def save_image_bytes(self, image_bytes: bytes, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file_handle:
            file_handle.write(image_bytes)
        return path

    def normalize_and_save(self, image_path: str | Path, output_path: str | Path) -> Path:
        image = self._load_image(image_path)
        image.thumbnail((1024, 1024))
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return path

    def image_size(self, image_path: str | Path) -> tuple[int, int]:
        image = self._load_image(image_path)
        return image.size

    def image_bytes(self, image_path: str | Path) -> bytes:
        image = self._load_image(image_path)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
