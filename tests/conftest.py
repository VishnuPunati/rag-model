from __future__ import annotations

from uuid import uuid4

import pytest

from src.core.config import Settings


@pytest.fixture()
def test_settings(tmp_path):
    settings = Settings.from_env(root_dir=tmp_path)
    settings.collection_name = f"test_collection_{uuid4().hex}"
    settings.embedding_backend = "hash"
    settings.vlm_provider = "extractive"
    settings.auto_ingest_sample_docs = False
    settings.ensure_directories()
    return settings
