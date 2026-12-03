from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import numpy as np


class BaseEmbeddingModel(ABC):
    """
    Abstract base class for all embedding models.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique model identifier."""
        pass

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimension of generated embeddings."""
        pass

    @abstractmethod
    def generate_embedding(
        self,
        image_path: Path,
    ) -> np.ndarray:
        """
        Generate embedding for a single image.
        """
        pass

    @abstractmethod
    def batch_generate(
        self,
        image_paths: List[Path],
        batch_size: int,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple images.
        """
        pass