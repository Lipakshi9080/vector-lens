"""
=========================================================

Semantic Image Retrieval Explorer

Module : backends/services/projection_service.py

Description:
Service for dimensionality reduction.

Responsibilities
----------------
• Build projections from embeddings
• Load cached projections
• Load parameter-specific precomputed projections
• Save projections
• Cache fitted reducers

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
    ProjectionError,
    ReducerType,
    StorageError,
)
from backends.reducers import ReducerFactoryImpl
from backends.storage import StorageManager

logger = logging.getLogger(__name__)


class ProjectionService:
    """
    Service for dimensionality reduction.

    Responsibilities:
    - Compute PCA / t-SNE / UMAP projections
    - Cache fitted reducers
    - Save projections
    - Load projections
    - Load parameter-specific precomputed projections
    """

    def __init__(
        self,
        storage: Optional[StorageManager] = None,
        config=None,
    ):
        """
        Initialize projection service.

        Args:
            storage:
                StorageManager instance.

            config:
                Application configuration.
        """
        self.config = config or get_config()

        self.storage = storage or StorageManager(
            self.config
        )

        self.factory = ReducerFactoryImpl(
            self.config
        )

        self._reducers = {}

        # backend/data/projections
        self.projection_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "projections"
        )

        logger.info(
            "Initialized ProjectionService"
        )


    # =====================================================
    # Projection Computation
    # =====================================================

    def compute_projection(
        self,
        embeddings: np.ndarray,
        image_ids: list[str],
        model_id: str,
        reducer_type: ReducerType,
        perplexity: float | None = None,
        n_neighbors: int | None = None,
    ) -> np.ndarray:
        """
        Compute a dimensionality reduction projection.

        Args:
            embeddings:
                High-dimensional embedding vectors.

            image_ids:
                Image IDs corresponding to embeddings.

            model_id:
                Embedding model identifier.

            reducer_type:
                Dimensionality reduction method.

            perplexity:
                Optional t-SNE perplexity.

            n_neighbors:
                Optional UMAP number of neighbors.

        Returns:
            2D projection coordinates.
        """

        if len(embeddings) != len(image_ids):
            raise ProjectionError(
                f"Embedding count ({len(embeddings)}) "
                f"!= image ID count ({len(image_ids)})"
            )

        try:
            logger.info(
                "Computing %s projection for model '%s'",
                reducer_type.value,
                model_id,
            )

            reducer = self.factory.create(
                reducer_type,
                perplexity=perplexity,
                n_neighbors=n_neighbors,
            )

            projections = reducer.fit_transform(
                embeddings
            )

            logger.info(
                "Computed %s projection: %s",
                reducer_type.value,
                projections.shape,
            )

            return projections

        except ProjectionError:
            raise

        except Exception as exc:
            raise ProjectionError(
                f"Failed to compute "
                f"{reducer_type.value} projection "
                f"for model '{model_id}': {exc}"
            ) from exc


    # =====================================================
    # Embeddings
    # =====================================================

    def load_embeddings(
        self,
        model_id: str,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Load stored embeddings and their corresponding
        image IDs.
        """

        try:
            return self.storage.load_embeddings(
                model_id
            )

        except Exception as exc:
            raise StorageError(
                f"Failed to load embeddings for "
                f"model '{model_id}': {exc}"
            ) from exc


    # =====================================================
    # Storage
    # =====================================================

    def save_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
        projections: np.ndarray,
        image_ids: List[str],
    ) -> None:
        """
        Save projection to storage.
        """

        try:
            self.storage.save_projection(
                model_id,
                reducer_type,
                projections,
                image_ids,
            )

            logger.info(
                "Saved %s projection",
                reducer_type.value,
            )

        except Exception as exc:
            raise StorageError(
                f"Failed to save projection: {exc}"
            ) from exc


    # =====================================================
    # Load Projection
    # =====================================================

    def load_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
        perplexity: float | None = None,
        n_neighbors: int | None = None,
    ) -> Tuple[np.ndarray, List[str], float]:
        """
        Load a projection from storage.

        For PCA:
            Loads the standard PCA projection.

        For t-SNE:
            Loads a precomputed projection based on
            the requested perplexity.

        For UMAP:
            Loads a precomputed projection based on
            the requested number of neighbors.

        Supported parameter values:
            5, 10, 15, 20, 25,
            30, 35, 40, 45, 50
        """

        try:
            start_time = time.time()

            # -------------------------------------------------
            # PCA
            # -------------------------------------------------
            if reducer_type == ReducerType.PCA:
                projections, image_ids = (
                    self.storage.load_projection(
                        model_id,
                        reducer_type,
                    )
                )

            # -------------------------------------------------
            # t-SNE
            # -------------------------------------------------
            elif reducer_type == ReducerType.TSNE:

                if perplexity is None:
                    perplexity = 30

                if perplexity not in {
                    5,
                    10,
                    15,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                }:
                    raise ProjectionError(
                        "Invalid t-SNE perplexity. "
                        "Supported values are "
                        "5, 10, 15, 20, 25, 30, "
                        "35, 40, 45, 50."
                    )

                projection_path = (
                    self.projection_dir
                    / (
                        f"projection_{model_id}_"
                        f"tsne_p{int(perplexity)}.npz"
                    )
                )

                projections, image_ids = (
                    self._load_precomputed_projection(
                        projection_path
                    )
                )

                logger.info(
                    "Loaded precomputed t-SNE "
                    "projection with perplexity=%s",
                    perplexity,
                )

            # -------------------------------------------------
            # UMAP
            # -------------------------------------------------
            elif reducer_type == ReducerType.UMAP:

                if n_neighbors is None:
                    n_neighbors = 30

                if n_neighbors not in {
                    5,
                    10,
                    15,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                }:
                    raise ProjectionError(
                        "Invalid UMAP n_neighbors. "
                        "Supported values are "
                        "5, 10, 15, 20, 25, 30, "
                        "35, 40, 45, 50."
                    )

                projection_path = (
                    self.projection_dir
                    / (
                        f"projection_{model_id}_"
                        f"umap_n{int(n_neighbors)}.npz"
                    )
                )

                projections, image_ids = (
                    self._load_precomputed_projection(
                        projection_path
                    )
                )

                logger.info(
                    "Loaded precomputed UMAP "
                    "projection with n_neighbors=%s",
                    n_neighbors,
                )

            else:
                raise ProjectionError(
                    f"Unsupported reducer type: "
                    f"{reducer_type}"
                )

            elapsed_ms = (
                time.time() - start_time
            ) * 1000

            logger.debug(
                "Loaded projection in %.2f ms",
                elapsed_ms,
            )

            return (
                projections,
                image_ids,
                elapsed_ms,
            )

        except ProjectionError:
            raise

        except Exception as exc:
            raise StorageError(
                f"Failed to load projection: {exc}"
            ) from exc


    # =====================================================
    # Precomputed Projection Loader
    # =====================================================

    def _load_precomputed_projection(
        self,
        projection_path: Path,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Load a precomputed projection from an NPZ file.

        Expected arrays:
            projections
            image_ids
        """

        if not projection_path.exists():
            raise StorageError(
                "Projection artifact not found: "
                f"{projection_path}"
            )

        try:
            data = np.load(
                projection_path,
                allow_pickle=True,
            )

            projections = data["projections"]
            image_ids = data["image_ids"]

            image_ids = image_ids.tolist()

            if len(projections) != len(image_ids):
                raise StorageError(
                    f"Projection count "
                    f"({len(projections)}) does not match "
                    f"image ID count "
                    f"({len(image_ids)})"
                )

            return (
                projections,
                image_ids,
            )

        except KeyError as exc:
            raise StorageError(
                "Invalid projection artifact. "
                "Expected 'projections' and "
                "'image_ids' arrays."
            ) from exc

        except Exception as exc:
            raise StorageError(
                f"Failed to read projection artifact "
                f"'{projection_path}': {exc}"
            ) from exc