FROM python:3.12-slim-bookworm

ARG INSTALL_CLIP_DEPS=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/app/data/hf_cache \
    CHROMA_DIR=/app/data/chroma \
    IMAGE_OUTPUT_DIR=/app/data/extracted_images \
    EMBEDDING_CACHE_DIR=/app/data/embedding_cache \
    UPLOAD_DIR=/app/data/uploads \
    SAMPLE_DOCUMENTS_DIR=/app/sample_documents \
    EMBEDDING_BACKEND=hash \
    VLM_PROVIDER=extractive \
    AUTO_INGEST_SAMPLE_DOCS=true \
    TESSERACT_CMD=/usr/bin/tesseract \
    PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        libgl1 \
        libglib2.0-0 \
        tesseract-ocr \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.docker-base.txt /app/requirements.docker-base.txt
COPY requirements.docker-clip.txt /app/requirements.docker-clip.txt

RUN pip install --upgrade pip \
    && pip install -r /app/requirements.docker-base.txt \
    && if [ "$INSTALL_CLIP_DEPS" = "true" ]; then pip install -r /app/requirements.docker-clip.txt; fi

COPY . /app

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/chroma /app/data/embedding_cache /app/data/extracted_images /app/data/uploads /app/data/hf_cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
