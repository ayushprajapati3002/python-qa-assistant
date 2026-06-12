"""
API Endpoint Tests for Python Q&A Assistant.

Tests: 7 tests covering health, validation, Q&A, sources, and routing.
"""

import os
import pytest
from fastapi.testclient import TestClient

# Ensure tests run from the project root so ChromaDB can find its data
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with lifespan events (startup loads vector store)."""
    with TestClient(app) as c:
        yield c




def test_health_check(client):
    """Test the /health endpoint returns correct structure and 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()

    assert "status" in data
    assert "version" in data
    assert "vector_store_documents" in data
    assert "llm_provider" in data
    assert "embedding_model" in data




def test_health_status_is_healthy(client):
    """Test that health status reports 'healthy' when vector store is loaded."""
    response = client.get("/health")
    data = response.json()
    assert data["status"] == "healthy"
    assert data["vector_store_documents"] > 0




def test_ask_rejects_short_question(client):
    """Test that the /ask endpoint rejects questions that are too short."""
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422




def test_ask_rejects_missing_field(client):
    """Test that the /ask endpoint rejects requests with no question field."""
    response = client.post("/ask", json={})
    assert response.status_code == 422




def test_ask_returns_valid_answer(client):
    """Test the /ask endpoint with a valid Python question returns a proper answer."""
    response = client.post(
        "/ask",
        json={"question": "How do I reverse a list in Python?"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["question"] == "How do I reverse a list in Python?"
    assert len(data["answer"]) > 50, "Answer should be substantive"
    assert isinstance(data["sources"], list)
    assert data["response_time_ms"] > 0




def test_ask_sources_have_correct_fields(client):
    """Test that source documents returned by /ask have the expected schema."""
    response = client.post(
        "/ask",
        json={"question": "What is a Python dictionary?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data["sources"]) > 0, "Should return at least one source"

    source = data["sources"][0]
    assert "question_id" in source
    assert "score" in source
    assert "title" in source
    assert "snippet" in source




def test_root_redirects_to_docs(client):
    """Test that the root URL redirects to Swagger documentation."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert "/docs" in response.headers.get("location", "")
