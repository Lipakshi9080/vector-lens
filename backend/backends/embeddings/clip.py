"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/embeddings/clip.py

Description:
OpenAI CLIP embedding model implementation.

Responsibilities
----------------
• Load OpenAI CLIP models
• Generate embeddings for images
• Batch embedding generation
• L2 normalization
• Device management (CPU / CUDA)

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import clip
import numpy as np
import torch
from PIL import Image

from backends.config import get_config
from backends.core import (
    InvalidImageError,
    EmbeddingGenerationError,
)

from .base import BaseEmbeddingModel

logger = logging.getLogger(__name__)


class CLIPEmbeddingModel(BaseEmbeddingModel):
    """
    OpenAI CLIP embedding model.
    """

    def __init__(self, model_id: str):

        self.config = get_config()

        self.model_id_ = model_id

        model_config = self.config.get_model_config(
            model_id
        )

        self.model_name = model_config["model_name"]

        self.embedding_dimension = model_config[
            "embedding_dim"
        ]

        configured_device = (
            self.config.processing.device.lower()
        )

        if (
            configured_device == "cuda"
            and torch.cuda.is_available()
        ):
            self.device = "cuda"

        else:
            self.device = "cpu"

        logger.info(
            "Loading CLIP model '%s' on %s",
            self.model_name,
            self.device,
        )

        try:

            self.model, self.preprocess = clip.load(
                self.model_name,
                device=self.device,
            )

            self.model.eval()

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Failed to load CLIP model: {exc}"
            ) from exc

    @property
    def model_id(self) -> str:

        return self.model_id_

    @property
    def embedding_dim(self) -> int:

        return self.embedding_dimension

    @torch.no_grad()
    def generate_embedding(
        self,
        image_path: Path,
    ) -> np.ndarray:
        """
        Generate embedding for a single image.
        """

        try:

            if not image_path.exists():

                raise InvalidImageError(
                    f"Image not found: {image_path}"
                )

            image = Image.open(image_path).convert(
                "RGB"
            )

            image_tensor = self.preprocess(image)

            image_tensor = image_tensor.unsqueeze(
                0
            ).to(self.device)

            embedding = self.model.encode_image(
                image_tensor
            )

            embedding = embedding / embedding.norm(
                dim=-1,
                keepdim=True,
            )

            return (
                embedding.squeeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        except InvalidImageError:
            raise

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Failed to generate embedding: {exc}"
            ) from exc

    @torch.no_grad()
    def batch_generate(
        self,
        image_paths: List[Path],
        batch_size: int,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple images.
        """

        embeddings = []

        try:

            for start in range(
                0,
                len(image_paths),
                batch_size,
            ):

                batch_paths = image_paths[
                    start : start + batch_size
                ]

                batch_images = []

                for image_path in batch_paths:

                    if not image_path.exists():

                        raise InvalidImageError(
                            f"Image not found: {image_path}"
                        )

                    image = Image.open(
                        image_path
                    ).convert("RGB")

                    image = self.preprocess(image)

                    batch_images.append(image)

                batch_tensor = torch.stack(
                    batch_images
                ).to(self.device)

                batch_embeddings = (
                    self.model.encode_image(
                        batch_tensor
                    )
                )

                batch_embeddings = (
                    batch_embeddings
                    / batch_embeddings.norm(
                        dim=-1,
                        keepdim=True,
                    )
                )

                embeddings.append(
                    batch_embeddings.cpu().numpy()
                )

            return np.vstack(embeddings).astype(
                np.float32
            )

        except InvalidImageError:
            raise

        except Exception as exc:

            raise EmbeddingGenerationError(
                f"Batch embedding generation failed: {exc}"
            ) from exc