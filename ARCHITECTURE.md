# Architecture

## Overview

The system follows a modular multimodal RAG pipeline:

1. Ingestion
2. Chunking
3. Embedding
4. Indexing
5. Retrieval
6. Generation

Each stage is isolated behind explicit classes so the production stack can use CLIP, ChromaDB, and OpenAI vision models while tests use local deterministic substitutes.

## Data Flow

```mermaid
flowchart LR
    A[PDF / Image / Text] --> B[DocumentParser]
    B --> C[Text Chunks]
    B --> D[Image Chunks + OCR]
    B --> E[Table Summaries]
    C --> F[Embedding Model]
    D --> F
    E --> F
    F --> G[ChromaDB]
    H[User Query] --> I[Retriever]
    I --> G
    G --> I
    I --> J[Retrieved Text + Images + Tables]
    J --> K[VisionLanguageGenerator]
    K --> L[Grounded Answer + Sources]
```

## Components

### Ingestion

- `DocumentParser` dispatches by file type.
- PDFs are parsed with PyMuPDF for text blocks, table candidates, and embedded images.
- `ImageProcessor` runs OCR and image normalization.
- Metadata is preserved per chunk:
  - document id
  - page number
  - content type
  - snippet
  - image path
  - bounding box when available

### Chunking

- Text is chunked into roughly 400-token windows with overlap.
- Images are indexed as standalone chunks.
- PDF image chunks retain nearby text as `associated_text` for grounding and retrieval.
- Tables are stored as markdown plus a compact summary for retrieval.

### Embeddings

- Production: `ClipEmbeddingModel` using a `sentence-transformers` CLIP model.
- Offline/test: `HashingEmbeddingModel`.
- A file-backed cache stores embeddings by content hash to avoid recomputation.

### Vector Store

- `ChromaManager` persists vectors and metadata to disk.
- Metadata is serialized into Chroma-safe scalar fields.
- Chunk ids are deterministic, allowing idempotent upserts.

### Retrieval

- A text query is embedded once.
- The retriever issues:
  - one global query
  - one text-only query
  - one image-only query
  - one table-only query
- Results are merged with reciprocal-rank fusion and lexical overlap reranking.

### Generation

- `VisionLanguageGenerator` builds a grounded context bundle from retrieved items.
- Production path sends text plus selected images to an OpenAI multimodal model.
- Fallback path creates extractive, citation-style answers for local execution and tests.

## Operational Concerns

- Query latency is bounded by:
  - embedding model load time
  - Chroma search time
  - VLM latency
- Repeated calls are faster because:
  - embeddings are cached
  - Chroma is persistent
- The API is safe for local concurrent access through a pipeline-level re-entrant lock.

## Failure Handling

- Unsupported file types fail fast.
- Missing OCR or vector store dependencies raise explicit configuration errors.
- OpenAI generation failures fall back to extractive answer synthesis rather than returning a blank result.
