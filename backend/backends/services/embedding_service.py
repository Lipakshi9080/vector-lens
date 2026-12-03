"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/services/embedding_service.py

Description:
Service responsible for image embedding generation and
embedding model lifecycle management.

Responsibilities
----------------
• Load embedding models
• Generate embeddings
• Batch embedding generation
• Model lifecycle management

Author : Lipakshi Maurya
=========================================================
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from backends.config import get_config
from backends.core import (
    InvalidImageError,
    EmbeddingGenerationError,
)
from backends.embeddings import (
    EmbeddingModelPool,
    EmbeddingModelFactoryImpl,
)

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service responsible for embedding generation.
    """

    def __init__(self, config=None):

        self.config = config or get_config()

        self.model_pool = EmbeddingModelPool()

        self.factory = EmbeddingModelFactoryImpl()

        logger.info("Initialized EmbeddingService")

    # =====================================================
    # Model Information
    # =====================================================

    def get_available_models(self) -> List[str]:
        """
        Return all supported embedding models.
        """

        return self.factory.get_available_models()

    def get_model_dimension(
        self,
        model_id: str,
    ) -> int:
        """
        Return embedding dimension of a model.
        """

        try:

            model_config = self.config.get_model_config(
                model_id
            )

            return model_config["embedding_dim"]

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Failed to get model configuration: {exc}"
            ) from exc

    def get_loaded_models(self) -> List[str]:
        """
        Return all currently loaded models.
        """

        return self.model_pool.get_loaded_models()

    # =====================================================
    # Embedding Generation
    # =====================================================

    def generate_embedding(
        self,
        image_path: Path,
        model_id: str,
    ) -> Tuple[np.ndarray, float]:
        """
        Generate embedding for a single image.

        Returns
        -------
        Tuple[np.ndarray, float]
            Embedding vector and execution time (ms).
        """

        try:

            model = self.model_pool.get_model(model_id)

            start_time = time.perf_counter()

            embedding = model.generate_embedding(
                image_path
            )

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            logger.debug(
                "Generated embedding for %s in %.2f ms",
                image_path,
                elapsed_ms,
            )

            return embedding, elapsed_ms

        except InvalidImageError:
            raise

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Embedding generation failed: {exc}"
            ) from exc

    def generate_embeddings_batch(
        self,
        image_paths: List[Path],
        model_id: str,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Generate embeddings for multiple images.
        """

        if batch_size is None:

            batch_size = (
                self.config.processing
                .embedding_batch_size
            )

        try:

            model = self.model_pool.get_model(
                model_id
            )

            start_time = time.perf_counter()

            embeddings = model.batch_generate(
                image_paths,
                batch_size,
            )

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            logger.info(
                "Generated %d embeddings in %.2f ms",
                len(embeddings),
                elapsed_ms,
            )

            return embeddings, elapsed_ms

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Batch embedding generation failed: {exc}"
            ) from exc

    # =====================================================
    # Model Lifecycle
    # =====================================================

    def unload_model(
        self,
        model_id: str,
    ) -> None:
        """
        Unload a model from memory.
        """

        self.model_pool.unload_model(model_id)

        logger.info(
            "Unloaded model '%s'",
            model_id,
        )

    def unload_all_models(self) -> None:
        """
        Unload all loaded models.
        """

        self.model_pool.unload_all()

        logger.info(
            "Unloaded all embedding models."
        )