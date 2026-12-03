"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/services/retrieval_service.py

Description:
High-level retrieval service responsible for creating,
loading, saving and querying FAISS indices.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import faiss
import numpy as np

from backends.config import get_config
from backends.core import (
    RetrievalError,
    StorageError,
)
from backends.storage import StorageManager

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    High level service for semantic image retrieval.
    """

    def __init__(
        self,
        storage: Optional[StorageManager] = None,
        config=None,
    ):

        self.config = config or get_config()

        self.storage = storage or StorageManager(
            self.config
        )

        # Cache:
        # model_id -> {
        #     "index": faiss.Index,
        #     "image_ids": list[str]
        # }
        self._indices: Dict[str, dict] = {}

    # =====================================================
    # Helper Methods
    # =====================================================

    @staticmethod
    def _validate_embedding(
        embedding: np.ndarray,
    ) -> np.ndarray:
        """
        Validate embedding.
        """

        if embedding is None:
            raise RetrievalError(
                "Embedding cannot be None."
            )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim == 1:
            embedding = embedding.reshape(
                1,
                -1,
            )

        if embedding.size == 0:
            raise RetrievalError(
                "Empty embedding received."
            )

        return embedding

    @staticmethod
    def _normalize_embedding(
        embedding: np.ndarray,
    ) -> np.ndarray:
        """
        L2 normalize embedding.
        """

        embedding = embedding.astype(
            np.float32
        )

        faiss.normalize_L2(
            embedding
        )

        return embedding

    # =====================================================
    # Index Management
    # =====================================================

    def build_index(
        self,
        embeddings: np.ndarray,
        image_ids: List[str],
        model_id: str,
    ):
        """
        Build a FAISS index from embeddings.
        """

        embeddings = self._validate_embedding(
            embeddings
        )

        embeddings = self._normalize_embedding(
            embeddings
        )

        dimension = embeddings.shape[1]

        index_type = (
            self.config.faiss.index_type
        )

        logger.info(
            "Building %s index for '%s'",
            index_type,
            model_id,
        )

        if index_type == "flat":

            index = faiss.IndexFlatIP(
                dimension
            )

        elif index_type == "ivf":

            quantizer = faiss.IndexFlatIP(
                dimension
            )

            index = faiss.IndexIVFFlat(
                quantizer,
                dimension,
                self.config.faiss.n_clusters,
                faiss.METRIC_INNER_PRODUCT,
            )

            index.train(
                embeddings
            )

        elif index_type == "hnsw":

            index = faiss.IndexHNSWFlat(
                dimension,
                self.config.faiss.hnsw_m,
            )

        else:

            raise RetrievalError(
                f"Unsupported index type: {index_type}"
            )

        index.add(
            embeddings
        )

        self._indices[model_id] = {
            "index": index,
            "image_ids": image_ids,
        }

        logger.info(
            "Indexed %d embeddings.",
            len(image_ids),
        )

        return index

    def save_index(
        self,
        model_id: str,
    ) -> None:
        """
        Save cached index.
        """

        if model_id not in self._indices:

            raise RetrievalError(
                f"No cached index for '{model_id}'."
            )

        try:

            serialized = (
                faiss.serialize_index(
                    self._indices[model_id][
                        "index"
                    ]
                )
            )

            self.storage.save_index(
                model_id,
                serialized,
            )

            logger.info(
                "Saved index '%s'",
                model_id,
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
        Load index from cache or storage.
        """

        if model_id in self._indices:

            return self._indices[
                model_id
            ]

        try:

            embeddings, image_ids = (
                self.storage.load_embeddings(    
                    model_id
                )
            )

            index = self.storage.load_index(
                model_id
            )

            self._indices[model_id] = {
                "index": index,
                "image_ids": image_ids,
            }

            logger.info(
                "Loaded index '%s'",
                model_id,
            )

            return self._indices[
                model_id
            ]

        except Exception as exc:

            raise StorageError(
                f"Failed to load index: {exc}"
            ) from exc

    # =====================================================
    # Cache Management
    # =====================================================

    def reload_index(
        self,
        model_id: str,
    ):

        self._indices.pop(
            model_id,
            None,
        )

        return self.load_index(
            model_id
        )

    def clear_cache(
        self,
    ):

        self._indices.clear()

        logger.info(
            "Retrieval cache cleared."
        )

    def index_exists(
        self,
        model_id: str,
    ) -> bool:

        return self.storage.index_exists(
            model_id
        )

    # =====================================================
    # Search Operations
    # =====================================================
    def search(
        self,
        query_embedding: np.ndarray,
        model_id: str,
        top_k: Optional[int] = None,
    ) -> List[dict]:
        """
        Search for the most similar images.
        """

        if top_k is None:
            top_k = (
                self.config.retrieval.default_top_k
            )

        top_k = min(
            top_k,
            self.config.retrieval.max_top_k,
        )

        cache = self.load_index(
            model_id
        )

        index = cache["index"]
        image_ids = cache["image_ids"]

        query_embedding = (
            self._validate_embedding(
                query_embedding
            )
        )

        query_embedding = (
            self._normalize_embedding(
                query_embedding
            )
        )

        scores, indices = index.search(
            query_embedding,
            top_k,
        )

        results = []

        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):

            if idx < 0:
                continue

            if (
                score
                < self.config.retrieval.min_similarity_threshold
            ):
                continue

            image_path = image_ids[idx]

            parts = image_path.split("/")

            filename = parts[-1]

            category = (
                parts[0]
                if len(parts) > 1
                else "Unknown"
            )

            results.append(
        {
            "id": image_path,
            "imagePath": image_path,
            "filename": filename,
            "category": category,
            "similarity": float(score),
            "rank": rank,
            "embeddingModel": model_id,
        }
    )

        logger.info(
            "Retrieved %d images.",
            len(results),
        )

        print("========== SEARCH RESULTS ==========")
        print(results[0])
        print("====================================")
        return results

    def search_by_embedding(
        self,
        embedding: np.ndarray,
        model_id: str,
        top_k: Optional[int] = None,
    ) -> List[dict]:
        """
        Search directly using an embedding.
        """

        return self.search(
            query_embedding=embedding,
            model_id=model_id,
            top_k=top_k,
        )

    def search_by_image(
        self,
        image_id: str,
        model_id: str,
        top_k: Optional[int] = None,
    ) -> List[dict]:
        """
        Search using an image already stored
        in the embedding database.
        """

        embeddings, image_ids = (
            self.storage.load_embeddings(
                model_id
            )
        )

        try:

            index = image_ids.index(
                image_id
            )

        except ValueError as exc:

            raise RetrievalError(
                f"Image '{image_id}' not found."
            ) from exc

        query_embedding = embeddings[
            index
        ]

        return self.search(
            query_embedding=query_embedding,
            model_id=model_id,
            top_k=top_k,
        )

    def batch_search(
        self,
        embeddings: np.ndarray,
        model_id: str,
        top_k: Optional[int] = None,
    ) -> List[List[dict]]:
        """
        Perform retrieval for multiple
        query embeddings.
        """

        results = []

        for embedding in embeddings:

            results.append(
                self.search(
                    query_embedding=embedding,
                    model_id=model_id,
                    top_k=top_k,
                )
            )

        return results

    # =====================================================
    # Information
    # =====================================================

    def get_index_info(
        self,
        model_id: str,
    ) -> dict:
        """
        Return information about an index.
        """

        cache = self.load_index(
            model_id
        )

        index = cache["index"]

        return {
            "model_id": model_id,
            "dimension": index.d,
            "vector_count": index.ntotal,
            "cached": (
                model_id
                in self._indices
            ),
        }

    # =====================================================
    # Delete Operations
    # =====================================================

    def delete_index(
        self,
        model_id: str,
    ) -> bool:
        """
        Remove an index from memory.

        Storage deletion is intentionally
        not implemented.
        """

        if model_id in self._indices:

            del self._indices[
                model_id
            ]

        logger.info(
            "Removed '%s' from cache.",
            model_id,
        )

        return True

    # =====================================================
    # Utility
    # =====================================================

    def available_indices(
        self,
    ) -> List[str]:
        """
        Return cached model ids.
        """

        return list(
            self._indices.keys()
        )