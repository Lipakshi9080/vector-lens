"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/embeddings/factory.py

Description:
Factory responsible for creating embedding model instances.

Author : Lipakshi Maurya
=========================================================
"""

from backends.core import EmbeddingGenerationError

from .base import BaseEmbeddingModel
from .clip import CLIPEmbeddingModel


class EmbeddingModelFactoryImpl:
    """
    Factory for creating embedding model instances.
    """

    _SUPPORTED_MODELS = {
        "clip_vitb32": CLIPEmbeddingModel,
        "clip_vitb16": CLIPEmbeddingModel,
    }

    def get_available_models(self) -> list[str]:
        """
        Return the list of supported embedding models.
        """

        return list(self._SUPPORTED_MODELS.keys())

    def create_model(
        self,
        model_id: str,
    ) -> BaseEmbeddingModel:
        """
        Create and return an embedding model instance.
        """

        model_id = model_id.lower()

        model_cls = self._SUPPORTED_MODELS.get(model_id)

        if model_cls is None:
            raise EmbeddingGenerationError(
                f"Unsupported embedding model: {model_id}"
            )

        return model_cls(model_id)