"""
=========================================================
Application Entry Point

Module : backends/main.py

Starts the FastAPI server.

Author : Lipakshi Maurya
=========================================================
"""

import logging

import uvicorn

from backends.app import app
from backends.config import get_config

logger = logging.getLogger(__name__)


def main():
    """
    Run FastAPI application.
    """

    config = get_config()

    logger.info(
        f"Starting Semantic Image Retrieval API "
        f"({config.environment})"
    )

    uvicorn.run(
    "backends.main:app",
    host="127.0.0.1",
    port=8000,
    reload=True,
)


if __name__ == "__main__":
    main()