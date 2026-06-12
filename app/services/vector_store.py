"""
Vector Store Manager for ChromaDB.

Handles:
- Initializing ChromaDB with persistent storage
- Loading sentence-transformer embeddings
- Providing LangChain-compatible retrievers
- Batch ingestion of documents
- Collection statistics and health checks
"""

import logging
from typing import List, Optional, Tuple

import chromadb
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import SentenceTransformerEmbeddings as HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.core.config import Settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages the ChromaDB vector store lifecycle.
    
    Provides:
    - Singleton-pattern initialization (prevents re-loading embeddings per request)
    - MMR-based retriever for diverse, relevant results
    - Batch document ingestion with progress logging
    - Collection statistics for health checks
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._embedding_fn: Optional[HuggingFaceEmbeddings] = None
        self._vectorstore: Optional[Chroma] = None
        self._initialized = False

    def initialize(self) -> None:
        """
        Initialize the embedding model and ChromaDB connection.
        Called once during application startup.
        """
        if self._initialized:
            logger.info("Vector store already initialized, skipping.")
            return

        logger.info(
            f"Initializing embedding model: {self._settings.EMBEDDING_MODEL}"
        )
        self._embedding_fn = HuggingFaceEmbeddings(
            model_name=self._settings.EMBEDDING_MODEL
        )

        logger.info(
            f"Connecting to ChromaDB at: {self._settings.CHROMA_PERSIST_DIR}"
        )
        self._vectorstore = Chroma(
            collection_name=self._settings.CHROMA_COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            persist_directory=self._settings.CHROMA_PERSIST_DIR,
        )

        self._initialized = True

        doc_count = self.count()
        logger.info(
            f"Vector store initialized. Collection '{self._settings.CHROMA_COLLECTION_NAME}' "
            f"contains {doc_count} documents."
        )

    def get_retriever(self, k: Optional[int] = None, fetch_k: Optional[int] = None):
        """
        Get a LangChain retriever with MMR (Maximal Marginal Relevance).
        
        MMR ensures diversity in retrieved results — prevents returning
        5 near-duplicate answers about the same thing.
        
        Args:
            k: Number of documents to return (default from settings)
            fetch_k: Number of candidates to fetch before MMR selection
            
        Returns:
            LangChain VectorStoreRetriever
        """
        self._ensure_initialized()

        k = k or self._settings.RETRIEVER_TOP_K
        fetch_k = fetch_k or self._settings.RETRIEVER_FETCH_K

        return self._vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": fetch_k,
                "lambda_mult": 0.7,  # Balance relevance (1.0) vs diversity (0.0)
            },
        )

    def similarity_search_with_score(
        self, query: str, k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search with relevance scores — useful for debugging and testing.
        
        Returns:
            List of (Document, score) tuples sorted by relevance.
        """
        self._ensure_initialized()
        return self._vectorstore.similarity_search_with_score(query, k=k)

    def add_documents(
        self, documents: List[Document], batch_size: int = 5000
    ) -> int:
        """
        Ingest documents into ChromaDB in batches.
        
        ChromaDB has a ~5,461 document batch limit, so we process
        in configurable batches with progress logging.
        
        Args:
            documents: List of LangChain Documents to ingest
            batch_size: Documents per batch (max ~5000 for ChromaDB)
            
        Returns:
            Total number of documents ingested
        """
        self._ensure_initialized()

        total = len(documents)
        ingested = 0

        logger.info(f"Starting ingestion of {total} documents in batches of {batch_size}")

        for i in range(0, total, batch_size):
            batch = documents[i : i + batch_size]
            self._vectorstore.add_documents(batch)
            ingested += len(batch)
            progress = (ingested / total) * 100
            logger.info(
                f"Ingested {ingested}/{total} documents ({progress:.1f}%)"
            )

        logger.info(f"Ingestion complete. Total documents in store: {self.count()}")
        return ingested

    def count(self) -> int:
        """Return the number of documents in the collection."""
        self._ensure_initialized()
        try:
            collection = self._vectorstore._collection
            return collection.count()
        except Exception:
            return 0

    def _ensure_initialized(self) -> None:
        """Raise if the vector store hasn't been initialized yet."""
        if not self._initialized:
            raise RuntimeError(
                "VectorStoreManager not initialized. Call initialize() first."
            )

    @property
    def embedding_function(self):
        """Expose the embedding function for external use (e.g., ingestion script)."""
        self._ensure_initialized()
        return self._embedding_fn
