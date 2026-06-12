"""
Data Ingestion Script — One-Time Setup.

Downloads and processes the Stack Overflow Python Q&A dataset,
then embeds and stores it in ChromaDB.

Usage:
    python -m scripts.ingest_data

Prerequisites:
    1. Download the dataset from:
       https://www.kaggle.com/datasets/stackoverflow/pythonquestions
    2. Extract Questions.csv and Answers.csv into the data/ directory
    3. Ensure .env file has the correct settings (or use defaults)
"""

import sys
import time
import logging
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings
from app.services.data_processor import DataProcessor
from app.services.vector_store import VectorStoreManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    """Run the full data ingestion pipeline."""
    start_time = time.time()
    settings = get_settings()

    logger.info("=" * 60)
    logger.info("Python Q&A Assistant — Data Ingestion Pipeline")
    logger.info("=" * 60)
    logger.info(f"Data directory    : {settings.DATA_DIR}")
    logger.info(f"ChromaDB path     : {settings.CHROMA_PERSIST_DIR}")
    logger.info(f"Embedding model   : {settings.EMBEDDING_MODEL}")
    logger.info(f"Min question score: {settings.MIN_QUESTION_SCORE}")
    logger.info(f"Max documents     : {settings.MAX_DOCUMENTS}")
    logger.info(f"Chunk size        : {settings.CHUNK_SIZE}")
    logger.info(f"Chunk overlap     : {settings.CHUNK_OVERLAP}")
    logger.info("")

    # ── Step 1: Process data ─────────────────────────────────
    logger.info("STEP 1/2: Processing Stack Overflow dataset...")
    processor = DataProcessor(
        data_dir=settings.DATA_DIR,
        min_question_score=settings.MIN_QUESTION_SCORE,
        max_documents=settings.MAX_DOCUMENTS,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    documents = processor.load_and_process()
    process_time = time.time() - start_time
    logger.info(f"Data processing completed in {process_time:.1f}s")
    logger.info(f"Total document chunks to ingest: {len(documents)}")
    logger.info("")

    # ── Step 2: Ingest into ChromaDB ─────────────────────────
    logger.info("STEP 2/2: Embedding and storing in ChromaDB...")
    logger.info("(This may take 15-30 minutes depending on hardware)")
    logger.info("")

    vector_store = VectorStoreManager(settings)
    vector_store.initialize()

    # Check if collection already has documents
    existing_count = vector_store.count()
    if existing_count > 0:

        logger.warning(
            f"Collection already contains {existing_count} documents."
        )
        response = input("Do you want to add more? (y/n): ").strip().lower()
        if response != "y":
            logger.info("Ingestion cancelled. Existing data preserved.")
            return

    ingested = vector_store.add_documents(documents, batch_size=5000)

    # ── Summary ──────────────────────────────────────────────
    total_time = time.time() - start_time
    logger.info("")
    logger.info("=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Documents ingested : {ingested}")
    logger.info(f"Total in store     : {vector_store.count()}")
    logger.info(f"Total time         : {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info(f"ChromaDB persisted : {settings.CHROMA_PERSIST_DIR}")
    logger.info("")
    logger.info("You can now start the API server with:")
    logger.info("  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
