from __future__ import annotations

import hashlib
import importlib.util
import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from src.core.config import Settings

LOGGER = logging.getLogger(__name__)


class EmbeddingModel(Protocol):
    dimension: int

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...

    def embed_image_paths(self, image_paths: list[str], surrogate_texts: list[str] | None = None) -> np.ndarray:
        ...


class EmbeddingCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> np.ndarray | None:
        path = self.cache_dir / f"{key}.npy"
        if not path.exists():
            return None
        return np.load(path)

    def set(self, key: str, vector: np.ndarray) -> None:
        np.save(self.cache_dir / f"{key}.npy", vector.astype(np.float32))


class ClipEmbeddingModel:
    def __init__(self, model_name: str, cache_dir: str | Path) -> None:
        self.model_name = model_name
        self.cache = EmbeddingCache(cache_dir)
        self._fallback = HashingEmbeddingModel(cache_dir)
        self._model = None
        self.dimension = 512
        self._fallback_mode = False

    def _load_model(self):
        if self._fallback_mode:
            raise RuntimeError("CLIP fallback mode is active.")
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self.dimension = self._infer_dimension()
        return self._model

    def _switch_to_fallback(self, exc: Exception) -> None:
        LOGGER.warning("Switching to hashing embeddings because CLIP embedding failed: %s", exc)
        self._fallback_mode = True
        self.dimension = self._fallback.dimension

    def _infer_dimension(self) -> int:
        probe = self._model.encode(["dimension probe"], convert_to_numpy=True, normalize_embeddings=True)
        return int(probe.shape[1])

    def _cache_key(self, prefix: str, payload: str | bytes) -> str:
        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        if isinstance(payload, str):
            digest.update(payload.encode("utf-8"))
        else:
            digest.update(payload)
        return f"{prefix}_{digest.hexdigest()}"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indexes: list[int] = []

        for index, text in enumerate(texts):
            key = self._cache_key("text", text)
            cached = self.cache.get(key)
            if cached is not None:
                vectors[index] = cached
                continue
            missing_indexes.append(index)
            missing_texts.append(text)

        if missing_texts:
            try:
                model = self._load_model()
                computed = model.encode(
                    missing_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                for index, vector in zip(missing_indexes, computed, strict=True):
                    vectors[index] = vector.astype(np.float32)
                    self.cache.set(self._cache_key("text", texts[index]), vectors[index])
            except Exception as exc:
                self._switch_to_fallback(exc)
                return self._fallback.embed_texts(texts)

        return np.vstack([vector for vector in vectors if vector is not None]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def embed_image_paths(self, image_paths: list[str], surrogate_texts: list[str] | None = None) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, self.dimension), dtype=np.float32)

        vectors: list[np.ndarray | None] = [None] * len(image_paths)
        missing_images: list[Image.Image] = []
        missing_indexes: list[int] = []

        for index, image_path in enumerate(image_paths):
            payload = Path(image_path).read_bytes()
            key = self._cache_key("image", payload)
            cached = self.cache.get(key)
            if cached is not None:
                vectors[index] = cached
                continue
            missing_indexes.append(index)
            missing_images.append(Image.open(image_path).convert("RGB"))

        if missing_images:
            try:
                model = self._load_model()
                computed = model.encode(
                    missing_images,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                for index, vector in zip(missing_indexes, computed, strict=True):
                    vectors[index] = vector.astype(np.float32)
                    payload = Path(image_paths[index]).read_bytes()
                    self.cache.set(self._cache_key("image", payload), vectors[index])
            except Exception as exc:
                self._switch_to_fallback(exc)
                return self._fallback.embed_image_paths(image_paths, surrogate_texts=surrogate_texts)

        return np.vstack([vector for vector in vectors if vector is not None]).astype(np.float32)


class HashingEmbeddingModel:
    def __init__(self, cache_dir: str | Path, dimension: int = 384) -> None:
        self.cache = EmbeddingCache(cache_dir)
        self.dimension = dimension

    def _cache_key(self, prefix: str, payload: str) -> str:
        digest = hashlib.sha256(f"{self.dimension}:{payload}".encode("utf-8")).hexdigest()
        return f"{prefix}_{digest}"

    def _encode_text(self, text: str) -> np.ndarray:
        normalized = text.lower()
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", normalized):
            token_hash = int(hashlib.sha1(token.encode("utf-8")).hexdigest(), 16)
            vector[token_hash % self.dimension] += 1.0
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        vectors: list[np.ndarray] = []
        for text in texts:
            key = self._cache_key("text", text)
            cached = self.cache.get(key)
            if cached is None:
                cached = self._encode_text(text)
                self.cache.set(key, cached)
            vectors.append(cached.astype(np.float32))
        return np.vstack(vectors).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def embed_image_paths(self, image_paths: list[str], surrogate_texts: list[str] | None = None) -> np.ndarray:
        fallback_texts: list[str] = []
        for index, image_path in enumerate(image_paths):
            surrogate = surrogate_texts[index] if surrogate_texts and index < len(surrogate_texts) else ""
            fallback_texts.append(surrogate or Path(image_path).stem.replace("_", " "))
        return self.embed_texts(fallback_texts)


def load_embedding_model(settings: Settings) -> EmbeddingModel:
    backend = settings.embedding_backend
    if backend == "hash":
        return HashingEmbeddingModel(settings.embedding_cache_dir)

    if importlib.util.find_spec("sentence_transformers") is None:
        LOGGER.warning("sentence-transformers is not installed. Falling back to hashing embeddings.")
        return HashingEmbeddingModel(settings.embedding_cache_dir)

    try:
        return ClipEmbeddingModel(settings.clip_model_name, settings.embedding_cache_dir)
    except Exception as exc:  # pragma: no cover - depends on runtime dependency state
        LOGGER.warning("Falling back to hashing embeddings because CLIP model loading failed: %s", exc)
        return HashingEmbeddingModel(settings.embedding_cache_dir)
