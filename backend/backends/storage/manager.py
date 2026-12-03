"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/manager.py

Description:
Unified storage interface for the Semantic Image Retrieval
Explorer.

Acts as the single facade for all filesystem operations.

Responsibilities
----------------
• Image storage
• Embedding storage
• FAISS index storage
• Projection storage
• Metadata storage

Author : Lipakshi Maurya
=========================================================
"""

import logging

import numpy as np

from backends.config import get_config
from backends.core import ReducerType

from .image_store import ImageStore
from .embedding_store import EmbeddingsStore
from .faiss_store import IndexStore
from .projection_store import ProjectionStore
from .metadata_store import MetadataStore

logger = logging.getLogger(__name__)


class StorageManager:
    """
    Unified storage interface.

    All filesystem operations should go through this class.
    """

    def __init__(self, config=None):

        self.config = config or get_config()

        self.images = ImageStore(
            self.config.storage.full_images_path
        )

        self.embeddings = EmbeddingsStore(
            self.config.storage.full_embeddings_path
        )

        self.indices = IndexStore(
            self.config.storage.full_indices_path
        )

        self.projections = ProjectionStore(
            self.config.storage.full_projections_path
        )

        self.metadata = MetadataStore(
            self.config.storage.full_metadata_path
        )

        logger.info(
            "StorageManager initialized successfully."
        )

    # =====================================================
    # Image Operations
    # =====================================================

    def get_image_path(self, image_id: str):
        return self.images.get_image_path(image_id)

    def image_exists(self, image_id: str):
        return self.images.image_exists(image_id)

    def get_all_image_ids(self):
        return self.images.list_images()

    # =====================================================
    # Embedding Operations
    # =====================================================

    def save_embeddings(
        self,
        model_id: str,
        embeddings: np.ndarray,
        image_ids: list[str],
    ):
        self.embeddings.save_embeddings(
            model_id,
            embeddings,
            image_ids,
        )

    def load_embeddings(self, model_id: str):
        return self.embeddings.load_embeddings(model_id)

    def embeddings_exist(self, model_id: str):
        return self.embeddings.embeddings_exist(model_id)

    # =====================================================
    # Index Operations
    # =====================================================

    def save_index(
        self,
        model_id: str,
        index_data: bytes,
    ):
        self.indices.save_index(
            model_id,
            index_data,
        )

    def load_index(self, model_id: str):
        return self.indices.load_index(model_id)

    def index_exists(self, model_id: str):
        return self.indices.index_exists(model_id)

    def get_index_path(
        self,
        model_id: str,
    ):
        """
        Return the filesystem path for the FAISS index.
        """
        return self.indices.get_index_path(model_id)

    # =====================================================
    # Projection Operations
    # =====================================================

    def save_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
        projections: np.ndarray,
        image_ids: list[str],
    ):
        self.projections.save_projection(
            model_id,
            reducer_type,
            projections,
            image_ids,
        )

    def load_projection(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ):
        return self.projections.load_projection(
            model_id,
            reducer_type,
        )

    def projection_exists(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ):
        return self.projections.projection_exists(
            model_id,
            reducer_type,
        )

    # =====================================================
    # Metadata Operations
    # =====================================================

    def save_metadata(
        self,
        image_id: str,
        metadata: dict,
    ):
        self.metadata.save_metadata(
            image_id,
            metadata,
        )

    def load_metadata(self, image_id: str):
        return self.metadata.load_metadata(image_id)

    def save_batch_metadata(
        self,
        metadatas: dict[str, dict],
    ):
        self.metadata.save_batch_metadata(
            metadatas,
        )

    def load_batch_metadata(
        self,
        image_ids: list[str],
    ):
        return self.metadata.load_batch_metadata(
            image_ids,
        )

    # =====================================================
    # Utility
    # =====================================================

    def get_index_stats(self):
        return {
            "base_path": str(
                self.config.storage.base_path
            ),
            "total_images": len(
                self.get_all_image_ids()
            ),
            "available_models": (
                self.config.get_available_models()
            ),
        }