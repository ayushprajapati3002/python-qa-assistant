"""
FastAPI Application — Entry Point.

Initializes the application with:
- CORS middleware for cross-origin requests
- Lifespan events for startup/shutdown resource management
- API router registration
- Global exception handling
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.core.config import get_settings
from app.api.routes import router, set_dependencies
from app.services.vector_store import VectorStoreManager
from app.services.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)




@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application lifecycle:
    - Startup: Initialize vector store and RAG pipeline
    - Shutdown: Cleanup resources
    """
    settings = get_settings()

    logger.info("=" * 60)
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 60)

    # Initialize Vector Store
    vector_store = VectorStoreManager(settings)
    try:
        vector_store.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize vector store: {e}")
        logger.warning("Application starting in degraded mode — no vector store")
        vector_store = None

    # Initialize RAG Pipeline
    rag_pipeline = RAGPipeline(vector_store, settings)

    # Inject dependencies into routes
    set_dependencies(rag_pipeline, vector_store)

    logger.info("")
    logger.info("Application startup complete!")
    logger.info("Swagger UI:  http://localhost:8000/docs")
    logger.info("ReDoc:       http://localhost:8000/redoc")
    logger.info("")

    yield  # ← Application runs here

    # Shutdown
    logger.info("Shutting down application...")




settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)




app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Open for assessment — restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




app.include_router(router)




@app.get("/", include_in_schema=False)
async def root():
    """Redirect root URL to Swagger documentation."""
    return RedirectResponse(url="/docs")




@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all exception handler for unhandled errors."""
    logger.error(f"Unhandled exception on {request.method} {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected error occurred. Please try again.",
            "status_code": 500,
        },
    )
