"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/projection_store.py

Description:
Repository for storing and loading dimensionality
reduction projections.

Responsibilities
----------------
• Save PCA projections
• Save t-SNE projections
• Save UMAP projections
• Load projections
• Check projection availability

Author : Lipakshi Maurya
=========================================================
"""

import logging
from pathlib import Path

import numpy as np

from backends.core import (
    StorageError,
    ReducerType,
)

from .base_store import BaseStore

logger = logging.getLogger(__name__)


class ProjectionStore(BaseStore):
    """
    Repository for dimensionality reduction projections.
    """

    def _get_projection_path(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ) -> Path:
        """
        Return the projection file path.
        """

        return (
            self.base_path
            / f"projection_{model_id}_{reducer_type.value}.npz"
        )

    def save_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
        projections: np.ndarray,
        image_ids: list[str],
    ) -> None:
        """
        Save projection data.
        """

        if len(projections) != len(image_ids):
            raise StorageError(
                f"Projection count ({len(projections)}) "
                f"!= image ID count ({len(image_ids)})"
            )

        path = self._get_projection_path(
            model_id,
            reducer_type,
        )

        try:
            np.savez_compressed(
                path,
                projections=projections,
                image_ids=np.array(
                    image_ids,
                    dtype=object,
                ),
            )

            logger.info(
                f"Saved {reducer_type.value} projection "
                f"for model '{model_id}'"
            )

        except Exception as exc:
            raise StorageError(
                f"Failed to save projection: {exc}"
            ) from exc

    def load_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Load projection data.
        """

        path = self._get_projection_path(
            model_id,
            reducer_type,
        )

        if not path.exists():
            raise StorageError(
                f"Projection file not found: {path}"
            )

        try:
            data = np.load(
                path,
                allow_pickle=True,
            )

            projections = data["projections"]
            image_ids = data["image_ids"].tolist()

            logger.info(
                f"Loaded {reducer_type.value} projection "
                f"for model '{model_id}'"
            )

            return projections, image_ids

        except Exception as exc:
            raise StorageError(
                f"Failed to load projection: {exc}"
            ) from exc

    def projection_exists(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ) -> bool:
        """
        Check whether projection exists.
        """

        return self._get_projection_path(
            model_id,
            reducer_type,
        ).exists()