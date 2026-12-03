"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/pipeline.py

Description:
Offline artifact generation pipeline.

Responsibilities
----------------
• Generate image embeddings
• Build FAISS indices
• Generate PCA/t-SNE/UMAP projections
• Save all generated artifacts

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from backends.config import get_config
from backends.storage.manager import StorageManager
from backends.embeddings import EmbeddingModelPool
from backends.retrieval import IndexBuilder
from backends.reducers import ReducerFactoryImpl
from backends.core import ReducerType

logger = logging.getLogger(__name__)


# =====================================================
# Build Result
# =====================================================

@dataclass
class BuildResult:
    """
    Summary returned after artifact generation.
    """

    model_id: str
    total_images: int
    embedding_dimension: int
    index_type: str
    projections: list[str]
    elapsed_time: float


# =====================================================
# Artifact Builder
# =====================================================

class ArtifactBuilder:
    """
    Offline pipeline responsible for generating all
    retrieval artifacts.

    Pipeline
    --------
    Images
        ↓
    Embeddings
        ↓
    FAISS Index
        ↓
    PCA
        ↓
    t-SNE
        ↓
    UMAP
    """

    def __init__(self, config=None):

        self.config = config or get_config()

        self.storage = StorageManager(self.config)

        self.embedding_pool = EmbeddingModelPool()

        self.index_builder = IndexBuilder(self.config)

        self.reducer_factory = ReducerFactoryImpl(self.config)

        logger.info(
            "ArtifactBuilder initialized successfully."
        )
    # =====================================================
    # Embedding Generation
    # =====================================================

    def build_embeddings(
        self,
        model_id: str,
        force_rebuild: bool = False,
    ):
        """
        Generate image embeddings for the selected model.
        """

        if (
            self.storage.embeddings_exist(model_id)
            and not force_rebuild
        ):

            logger.info(
                "Embeddings already exist for '%s'. Loading from storage.",
                model_id,
            )

            return self.storage.load_embeddings(model_id)

        logger.info(
            "Generating embeddings using model '%s'...",
            model_id,
        )

        image_ids = self.storage.get_all_image_ids()

        image_paths = [
            self.storage.get_image_path(image_id)
            for image_id in image_ids
        ]

        if len(image_paths) == 0:
            raise ValueError("No images found in the dataset.")

        model = self.embedding_pool.get_model(model_id)

        embeddings = model.batch_generate(
            image_paths=image_paths,
            batch_size=self.config.processing.embedding_batch_size,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self.storage.save_embeddings(
            model_id=model_id,
            embeddings=embeddings,
            image_ids=image_ids,
        )

        logger.info(
            "Generated %d embeddings (dimension=%d).",
            embeddings.shape[0],
            embeddings.shape[1],
        )

        return embeddings


    # =====================================================
    # FAISS Index Generation
    # =====================================================

    def build_index(
        self,
        model_id: str,
        embeddings: np.ndarray,
        force_rebuild: bool = False,
    ):
        """
        Build and save the FAISS index.
        """

        if (
            self.storage.index_exists(model_id)
            and not force_rebuild
        ):
            logger.info(
                "FAISS index already exists for '%s'.",
                model_id,
            )
            return None

        logger.info("Building FAISS index...")

        image_ids = self.storage.get_all_image_ids()

        index = self.index_builder.build_index(
            embeddings=embeddings,
            image_ids=image_ids,
            dimension=embeddings.shape[1],
        )

        self.storage.save_index(
            model_id=model_id,
            index=index,
        )

        logger.info(
            "FAISS index saved successfully."
        )

        return index


    # =====================================================
    # Projection Generation
    # =====================================================

    def build_projections(
        self,
        model_id: str,
        embeddings: np.ndarray,
        force_rebuild: bool = False,
    ):
        """
        Generate PCA, t-SNE and UMAP projections.
        """

        image_ids = self.storage.get_all_image_ids()

        reducers = [
            ReducerType.PCA,
            ReducerType.TSNE,
            ReducerType.UMAP,
        ]

        generated = []

        for reducer_type in reducers:

            if (
                self.storage.projection_exists(
                    model_id,
                    reducer_type,
                )
                and not force_rebuild
            ):
                logger.info(
                    "%s projection already exists.",
                    reducer_type.value,
                )
                generated.append(
                    reducer_type.value
                )
                continue

            logger.info(
                "Generating %s projection...",
                reducer_type.value,
            )

            reducer = self.reducer_factory.create(
                reducer_type
            )

            projections = reducer.fit_transform(
                embeddings
            )

            self.storage.save_projection(
                model_id=model_id,
                reducer_type=reducer_type,
                projections=projections,
                image_ids=image_ids,
            )

            logger.info(
                "%s projection saved.",
                reducer_type.value,
            )

            generated.append(
                reducer_type.value
            )

        return generated
    
    # =====================================================
    # Complete Pipeline
    # =====================================================

    def build_all(
        self,
        model_id: str,
        force_rebuild: bool = False,
    ) -> BuildResult:
        """
        Build all artifacts required for semantic retrieval.

        Steps
        -----
        1. Generate embeddings
        2. Build FAISS index
        3. Generate PCA projection
        4. Generate t-SNE projection
        5. Generate UMAP projection

        Returns
        -------
        BuildResult
            Summary of generated artifacts.
        """

        logger.info(
            "Starting artifact generation for model '%s'...",
            model_id,
        )

        start_time = time.time()

        # ---------------------------------------------
        # Step 1 : Embeddings
        # ---------------------------------------------
        embeddings = self.build_embeddings(
            model_id=model_id,
            force_rebuild=force_rebuild,
        )

        # ---------------------------------------------
        # Step 2 : FAISS Index
        # ---------------------------------------------
        self.build_index(
            model_id=model_id,
            embeddings=embeddings,
            force_rebuild=force_rebuild,
        )

        # ---------------------------------------------
        # Step 3 : Projections
        # ---------------------------------------------
        projections = self.build_projections(
            model_id=model_id,
            embeddings=embeddings,
            force_rebuild=force_rebuild,
        )

        elapsed = time.time() - start_time

        result = BuildResult(
            model_id=model_id,
            total_images=embeddings.shape[0],
            embedding_dimension=embeddings.shape[1],
            index_type=self.config.faiss.index_type,
            projections=projections,
            elapsed_time=elapsed,
        )

        logger.info(
            "Artifact generation completed in %.2f seconds.",
            elapsed,
        )

        return result