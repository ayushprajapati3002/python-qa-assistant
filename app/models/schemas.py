"""
Pydantic models for API request/response validation.
Ensures strictly typed, documented API contracts.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# ──────────────────────────────────────────────
# Request Models
# ──────────────────────────────────────────────

class QuestionRequest(BaseModel):
    """Request body for the POST /ask endpoint."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="A Python-related question from a data science learner.",
        examples=["How do I reverse a string in Python?"],
    )


# ──────────────────────────────────────────────
# Response Models
# ──────────────────────────────────────────────

class SourceDocument(BaseModel):
    """A source document used to ground the generated answer."""

    question_id: Optional[int] = Field(
        None, description="Original Stack Overflow question ID"
    )
    score: Optional[int] = Field(
        None, description="Stack Overflow vote score of the source"
    )
    title: Optional[str] = Field(
        None, description="Original question title from Stack Overflow"
    )
    snippet: str = Field(
        ..., description="Short preview of the source content used"
    )


class AnswerResponse(BaseModel):
    """Response body for the POST /ask endpoint."""

    question: str = Field(..., description="The original user question")
    answer: str = Field(..., description="AI-generated grounded answer")
    sources: List[SourceDocument] = Field(
        default_factory=list,
        description="Source documents used to generate the answer",
    )
    response_time_ms: float = Field(
        ..., description="Total response time in milliseconds"
    )


class HealthResponse(BaseModel):
    """Response body for the GET /health endpoint."""

    status: str = Field(..., description="Service health status", examples=["healthy"])
    version: str = Field(..., description="Application version")
    vector_store_documents: int = Field(
        ..., description="Number of documents in the vector store"
    )
    llm_provider: str = Field(..., description="LLM model being used")
    embedding_model: str = Field(..., description="Embedding model being used")


class ErrorResponse(BaseModel):
    """Standard error response body."""

    detail: str = Field(..., description="Error description")
    status_code: int = Field(..., description="HTTP status code")
