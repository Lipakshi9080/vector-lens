"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/faiss_store.py
=========================================================
"""

import logging
from pathlib import Path

import faiss

from backends.core import StorageError
from .base_store import BaseStore

logger = logging.getLogger(__name__)


class IndexStore(BaseStore):
    """
    Repository for FAISS indices.
    """

    def _get_index_path(
        self,
        model_id: str,
        extension: str = "faiss",
    ) -> Path:
        return self.base_path / f"index_{model_id}.{extension}"

    def get_index_path(
        self,
        model_id: str,
    ) -> Path:
        return self._get_index_path(model_id)

    def save_index(
        self,
        model_id: str,
        index,
    ) -> None:
        """
        Save FAISS index to disk.
        """

        path = self._get_index_path(model_id)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)

            faiss.write_index(index, str(path))

            logger.info(
                "Saved FAISS index to %s",
                path,
            )

        except Exception as exc:
            raise StorageError(
                f"Failed to save index: {exc}"
            ) from exc

    def load_index(
        self,
        model_id: str,
    ):
        """
        Load FAISS index from disk.
        """

        path = self._get_index_path(model_id)

        if not path.exists():
            raise StorageError(
                f"Index file not found: {path}"
            )

        try:
            index = faiss.read_index(str(path))

            logger.info(
                "Loaded FAISS index from %s",
                path,
            )

            return index

        except Exception as exc:
            raise StorageError(
                f"Failed to load index: {exc}"
            ) from exc

    def index_exists(
        self,
        model_id: str,
    ) -> bool:
        return self._get_index_path(model_id).exists()