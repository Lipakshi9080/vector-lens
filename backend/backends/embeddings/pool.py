"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/embeddings/pool.py

Description:
Caches embedding models to avoid repeated loading.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from .base import BaseEmbeddingModel
from .factory import EmbeddingModelFactoryImpl


class EmbeddingModelPool:
    """
    Cache of loaded embedding models.

    Models are created on first use and reused for
    subsequent requests to avoid repeated loading.
    """

    def __init__(self) -> None:

        self._factory = EmbeddingModelFactoryImpl()

        self._models: dict[
            str,
            BaseEmbeddingModel,
        ] = {}

    def get_model(
        self,
        model_id: str,
    ) -> BaseEmbeddingModel:
        """
        Return a loaded model.

        If the model is not already loaded, it will be
        created and cached automatically.
        """

        if model_id not in self._models:

            self._models[
                model_id
            ] = self._factory.create_model(
                model_id
            )

        return self._models[model_id]

    def unload_model(
        self,
        model_id: str,
    ) -> None:
        """
        Remove a single model from the cache.
        """

        self._models.pop(
            model_id,
            None,
        )

    def unload_all(
        self,
    ) -> None:
        """
        Remove all cached models.
        """

        self._models.clear()

    def get_loaded_models(
        self,
    ) -> list[str]:
        """
        Return the IDs of all currently loaded models.
        """

        return list(self._models.keys())