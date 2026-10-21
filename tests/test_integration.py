# tests/test_integration.py

import pytest

from app.services.embedding import EXPECTED_DIMENSIONS, generate_embedding


@pytest.mark.integration
def test_real_ollama_embedding():
    """Only runs when explicitly requested: pytest -m integration"""
    vec = generate_embedding("Document retrieval is based on semantic similarity.")
    assert len(vec) == EXPECTED_DIMENSIONS
    assert all(isinstance(v, float) for v in vec[:5])