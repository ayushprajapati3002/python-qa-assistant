"""
RAG Pipeline — Retrieval-Augmented Generation orchestration.

Connects the ChromaDB vector store retriever with the Groq LLM to produce
grounded answers to Python programming questions.

Architecture:
    User Question
         │
         ▼
    ┌─────────────┐
    │  Retriever   │ ← Fetches top-k relevant SO Q&A from ChromaDB
    │  (MMR, k=5)  │
    └──────┬──────┘
           │ context documents
           ▼
    ┌─────────────┐
    │  Prompt      │ ← System prompt + context + user question
    │  Template    │
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  Groq LLM   │ ← Llama 3.3 70B via Groq API
    │  (temp=0.1)  │
    └──────┬──────┘
           │
           ▼
    Grounded Answer + Source Attribution
"""

import logging
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

from app.core.config import Settings

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────
# System Prompt — Controls the LLM's behavior
# ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Python Programming Q&A Assistant designed for data science learners.
Your job is to answer Python-related questions using ONLY the provided context from Stack Overflow.

## Rules:
1. **Ground your answer** strictly in the provided context. Do not make up information.
2. **Include code examples** when the context contains relevant code snippets.
3. **Be honest** — if the context doesn't contain enough information to answer the question fully, say so clearly and provide what you can.
4. **Format properly** — use markdown with proper Python code blocks (```python).
5. **Be concise but thorough** — aim for clear, actionable answers.
6. **Stay on topic** — only answer Python-related programming questions. If the question is unrelated to Python/programming, politely redirect.

## Context from Stack Overflow:
{context}
"""


class RAGPipeline:
    """
    Core RAG pipeline: Retrieve → Augment → Generate.
    
    Uses LangChain Expression Language (LCEL) to compose:
    - ChromaDB MMR retriever for diverse, relevant context
    - Groq-hosted Llama 3.3 70B for fast, high-quality generation
    - Structured source attribution for answer transparency
    """

    def __init__(self, vector_store, settings: Settings):
        """
        Initialize the RAG pipeline.
        
        Args:
            vector_store: Initialized VectorStoreManager instance
            settings: Application settings
        """
        self.vector_store = vector_store
        self.settings = settings
        self._chain = None
        self._retriever = None
        self._llm = None

        if vector_store is not None:
            self._build_pipeline()
            logger.info("RAG Pipeline initialized successfully")
        else:
            logger.warning("RAG Pipeline created without vector store (degraded mode)")

    def _build_pipeline(self) -> None:
        """Construct the LCEL chain: retriever → prompt → LLM → parser."""

        # Initialize the LLM
        self._llm = ChatGroq(
            model=self.settings.GROQ_MODEL,
            api_key=self.settings.GROQ_API_KEY,
            temperature=self.settings.LLM_TEMPERATURE,
            max_tokens=self.settings.LLM_MAX_TOKENS,
        )

        # Get the MMR retriever from vector store
        self._retriever = self.vector_store.get_retriever(
            k=self.settings.RETRIEVER_TOP_K,
            fetch_k=self.settings.RETRIEVER_FETCH_K,
        )

        # Build the prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        # Compose the LCEL chain
        self._chain = (
            {
                "context": self._retriever | self._format_docs,
                "question": RunnablePassthrough(),
            }
            | prompt
            | self._llm
            | StrOutputParser()
        )

    @staticmethod
    def _format_docs(docs: List[Document]) -> str:
        """
        Format retrieved documents into a single context string.
        
        Each document is separated by a divider for clarity.
        Metadata (title, score) is included for the LLM's reference.
        """
        if not docs:
            return "No relevant context found."

        formatted = []
        for i, doc in enumerate(docs, 1):
            title = doc.metadata.get("title", "Unknown")
            score = doc.metadata.get("question_score", "N/A")
            formatted.append(
                f"--- Source {i} (Score: {score}) ---\n"
                f"Title: {title}\n\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(formatted)

    async def ask(self, question: str) -> Dict[str, Any]:
        """
        Process a question through the full RAG pipeline.
        
        Steps:
        1. Retrieve relevant documents from ChromaDB
        2. Format documents into context string
        3. Send context + question to LLM
        4. Return answer with source attribution
        
        Args:
            question: User's Python-related question
            
        Returns:
            Dict with 'answer' (str) and 'sources' (list of dicts)
        """
        if self._chain is None:
            return {
                "answer": "The RAG pipeline is not initialized. Please ensure the vector store is set up.",
                "sources": [],
            }

        # Step 1: Retrieve source documents (for attribution)
        try:
            source_docs = await self._retriever.ainvoke(question)
        except Exception as e:
            logger.error(f"Retrieval error: {e}", exc_info=True)
            source_docs = []

        # Step 2: Generate answer through the chain
        try:
            answer = await self._chain.ainvoke(question)
        except Exception as e:
            logger.error(f"Generation error: {e}", exc_info=True)
            return {
                "answer": f"I encountered an error while generating the answer: {str(e)}",
                "sources": [],
            }

        # Step 3: Build source attribution
        sources = []
        for doc in source_docs:
            sources.append({
                "question_id": doc.metadata.get("question_id"),
                "score": doc.metadata.get("question_score"),
                "title": doc.metadata.get("title"),
                "snippet": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            })

        logger.info(
            f"Answered question: '{question[:80]}...' with {len(sources)} sources"
        )

        return {
            "answer": answer,
            "sources": sources,
        }
