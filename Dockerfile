# ──────────────────────────────────────────────
# Stage 1: Build dependencies
# ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ──────────────────────────────────────────────
# Stage 2: Production image
# ──────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY conftest.py .
COPY pyproject.toml .

# Download the database from Hugging Face Datasets during the build process
# We use Python and huggingface_hub (already installed via sentence-transformers)
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='AyushDaiyya/python-qa-db', repo_type='dataset', local_dir='./', allow_patterns='chroma_db/*')"

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Start the server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
