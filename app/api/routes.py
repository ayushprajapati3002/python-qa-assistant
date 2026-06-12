"""
API route definitions for the Python Q&A Assistant.

Endpoints:
    GET  /health  — Service health check with metadata
    POST /ask     — Submit a Python question, get a grounded RAG answer
"""

import time
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.models.schemas import (
    QuestionRequest,
    AnswerResponse,
    HealthResponse,
    ErrorResponse,
    SourceDocument,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ──────────────────────────────────────────────────────────
# Dependency Injection — set by main.py during app startup
# ──────────────────────────────────────────────────────────

_rag_pipeline = None
_vector_store = None


def set_dependencies(rag_pipeline, vector_store):
    """Called by main.py to inject initialized services into routes."""
    global _rag_pipeline, _vector_store
    _rag_pipeline = rag_pipeline
    _vector_store = vector_store


# ──────────────────────────────────────────────────────────
# GET /health
# ──────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns the service health status and metadata about the system.",
    tags=["System"],
)
async def health_check(settings: Annotated[Settings, Depends(get_settings)]):
    """
    Returns service health status including:
    - Vector store document count
    - LLM provider being used
    - Embedding model being used
    """
    try:
        doc_count = _vector_store.count() if _vector_store else 0
        status = "healthy" if doc_count > 0 else "degraded"
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        status = "unhealthy"
        doc_count = 0

    return HealthResponse(
        status=status,
        version=settings.APP_VERSION,
        vector_store_documents=doc_count,
        llm_provider=settings.GROQ_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
    )


# ──────────────────────────────────────────────────────────
# POST /ask
# ──────────────────────────────────────────────────────────

@router.post(
    "/ask",
    response_model=AnswerResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Ask a Python Question",
    description=(
        "Submit a Python-related question and receive a grounded answer "
        "backed by Stack Overflow Q&A data."
    ),
    tags=["Q&A"],
)
async def ask_question(request: QuestionRequest):
    """
    Accepts a Python question, retrieves relevant Stack Overflow context,
    and generates a grounded answer using the RAG pipeline.
    """
    if _rag_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized. Please try again later.",
        )

    start = time.perf_counter()

    try:
        result = await _rag_pipeline.ask(request.question)
    except Exception as e:
        logger.error(f"RAG pipeline error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000

    # Convert source dicts to SourceDocument Pydantic models
    sources = [
        SourceDocument(
            question_id=src.get("question_id"),
            score=src.get("score"),
            title=src.get("title"),
            snippet=src.get("snippet", ""),
        )
        for src in result.get("sources", [])
    ]

    return AnswerResponse(
        question=request.question,
        answer=result["answer"],
        sources=sources,
        response_time_ms=round(elapsed_ms, 2),
    )
