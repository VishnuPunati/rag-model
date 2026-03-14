from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    chroma_dir: Path
    image_output_dir: Path
    embedding_cache_dir: Path
    upload_dir: Path
    collection_name: str
    clip_model_name: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    fusion_fetch_k: int
    openai_api_key: str | None
    openai_vlm_model: str
    vlm_provider: str
    tesseract_cmd: str | None
    auto_ingest_sample_docs: bool
    sample_documents_dir: Path
    embedding_backend: str
    max_generation_images: int

    @classmethod
    def from_env(cls, root_dir: str | Path | None = None) -> "Settings":
        base_dir = Path(root_dir or os.getenv("MULTIMODAL_RAG_ROOT", ".")).resolve()
        settings = cls(
            chroma_dir=(base_dir / os.getenv("CHROMA_DIR", "data/chroma")).resolve(),
            image_output_dir=(base_dir / os.getenv("IMAGE_OUTPUT_DIR", "data/extracted_images")).resolve(),
            embedding_cache_dir=(base_dir / os.getenv("EMBEDDING_CACHE_DIR", "data/embedding_cache")).resolve(),
            upload_dir=(base_dir / os.getenv("UPLOAD_DIR", "data/uploads")).resolve(),
            collection_name=os.getenv("CHROMA_COLLECTION_NAME", "multimodal_rag"),
            clip_model_name=os.getenv("CLIP_MODEL_NAME", "clip-ViT-B-32"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "400")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "6")),
            fusion_fetch_k=int(os.getenv("FUSION_FETCH_K", "10")),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_vlm_model=os.getenv("OPENAI_VLM_MODEL", "gpt-4o-mini"),
            vlm_provider=os.getenv("VLM_PROVIDER", "openai").lower(),
            tesseract_cmd=os.getenv("TESSERACT_CMD"),
            auto_ingest_sample_docs=_env_flag("AUTO_INGEST_SAMPLE_DOCS", False),
            sample_documents_dir=(base_dir / os.getenv("SAMPLE_DOCUMENTS_DIR", "sample_documents")).resolve(),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "clip").lower(),
            max_generation_images=int(os.getenv("MAX_GENERATION_IMAGES", "3")),
        )
        settings.ensure_directories()
        return settings

    def ensure_directories(self) -> None:
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.image_output_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.sample_documents_dir.mkdir(parents=True, exist_ok=True)
