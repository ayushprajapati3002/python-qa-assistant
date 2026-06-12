"""
RAG Pipeline & Vector Store Tests for Python Q&A Assistant.

Tests: 3 tests covering vector store, retrieval quality, and pipeline output.
"""

import os
import pytest

# Ensure tests run from the project root
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import get_settings
from app.services.vector_store import VectorStoreManager
from app.services.rag_pipeline import RAGPipeline


@pytest.fixture(scope="module")
def settings():
    return get_settings()


@pytest.fixture(scope="module")
def vector_store(settings):
    vs = VectorStoreManager(settings)
    vs.initialize()
    return vs


@pytest.fixture(scope="module")
def rag_pipeline(vector_store, settings):
    return RAGPipeline(vector_store, settings)




def test_vector_store_has_documents(vector_store):
    """Test that the vector store has been populated with documents."""
    count = vector_store.count()
    assert count > 0, "Vector store should contain documents after ingestion"
    assert count > 1000, "Should have a substantial number of documents"




def test_retriever_returns_relevant_results(vector_store):
    """Test that similarity search returns results related to the query."""
    results = vector_store.similarity_search_with_score(
        "How to read a CSV file in Python", k=3
    )

    assert len(results) > 0, "Should return at least one result"

    # Each result should be a (Document, score) tuple
    doc, score = results[0]
    assert hasattr(doc, "page_content")
    assert hasattr(doc, "metadata")
    assert len(doc.page_content) > 0




@pytest.mark.asyncio
async def test_rag_pipeline_generates_answer(rag_pipeline):
    """Test that the RAG pipeline retrieves sources and generates a real answer."""
    result = await rag_pipeline.ask(
        "What is the difference between a list and a tuple in Python?"
    )

    assert "answer" in result
    assert "sources" in result

    # Verify it actually generated a real answer
    assert len(result["answer"]) > 50, "Answer should be substantive"
    assert not result["answer"].startswith("I encountered an error")

    # Verify it retrieved sources
    assert len(result["sources"]) > 0, "Should retrieve at least one source"
    source = result["sources"][0]
    assert "question_id" in source
    assert "title" in source
