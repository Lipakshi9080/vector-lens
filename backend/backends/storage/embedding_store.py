"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/embedding_store.py

Description:
Repository for storing and loading image embeddings.

Responsibilities
----------------
• Save embedding vectors
• Load embedding vectors
• Check embedding availability

Author : Lipakshi Maurya
=========================================================
"""

import logging
from pathlib import Path

import numpy as np

from backends.core import StorageError
from .base_store import BaseStore

logger = logging.getLogger(__name__)


class EmbeddingsStore(BaseStore):
    """
    Repository for embedding vectors.
    """

    def _get_embedding_path(self, model_id: str) -> Path:
        """
        Return the embedding file path for a model.
        """

        return self.base_path / f"embeddings_{model_id}.npz"

    def save_embeddings(
        self,
        model_id: str,
        embeddings: np.ndarray,
        image_ids: list[str],
    ) -> None:
        """
        Save embeddings for a model.
        """

        if len(embeddings) != len(image_ids):
            raise StorageError(
                f"Embeddings count ({len(embeddings)}) "
                f"!= image IDs count ({len(image_ids)})"
            )

        path = self._get_embedding_path(model_id)

        try:
            np.savez_compressed(
                path,
                embeddings=embeddings,
                image_ids=np.array(image_ids, dtype=object),
            )

            logger.info(
                f"Saved {len(embeddings)} embeddings "
                f"for model '{model_id}'"
            )

        except Exception as exc:
            raise StorageError(
                f"Failed to save embeddings: {exc}"
            ) from exc

    def load_embeddings(
        self,
        model_id: str,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Load embeddings for a model.
        """

        path = self._get_embedding_path(model_id)

        if not path.exists():
            raise StorageError(
                f"Embeddings file not found: {path}"
            )

        try:
            data = np.load(
                path,
                allow_pickle=True,
            )

            embeddings = data["embeddings"]
            image_ids = data["image_ids"].tolist()

            logger.info(
                f"Loaded {len(embeddings)} embeddings "
                f"for model '{model_id}'"
            )

            return embeddings, image_ids

        except Exception as exc:
            raise StorageError(
                f"Failed to load embeddings: {exc}"
            ) from exc

    def embeddings_exist(
        self,
        model_id: str,
    ) -> bool:
        """
        Check whether embeddings exist.
        """

        return self._get_embedding_path(model_id).exists()