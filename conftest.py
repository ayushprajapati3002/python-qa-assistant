"""Pytest configuration — suppress third-party warnings at import time."""

import warnings

# Suppress Starlette's httpx deprecation warning (fires during import)
warnings.filterwarnings(
    "ignore",
    message="Using `httpx`",
)
