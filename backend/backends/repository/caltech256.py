"""
=========================================================
Caltech-256 Repository

Module : backends/repository/caltech256.py

Description:
Repository implementation for the Caltech-256 dataset.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

from PIL import Image
from torchvision.datasets import Caltech256

from .base import BaseRepository


class Caltech256Repository(BaseRepository):
    """
    Repository for Caltech-256 dataset.
    """

    def __init__(
        self,
        root: str = "./data/cache",
        download: bool = True,
    ):

        self.dataset = Caltech256(
            root=root,
            download=download,
        )

    def __len__(self) -> int:

        return len(self.dataset)

    def get_image(self, image_id: int) -> Image.Image:

        image, _ = self.dataset[image_id]

        return image

    def get_label(self, image_id: int):

        _, label = self.dataset[image_id]

        return label

    def get_metadata(self, image_id: int) -> Dict:

        _, label = self.dataset[image_id]

        return {
            "id": image_id,
            "label": label,
            "dataset": "Caltech256",
        }

    def get_all_ids(self) -> List[int]:

        return list(range(len(self.dataset)))

    def iter_images(self) -> Iterator[Tuple[int, Image.Image]]:

        for idx in range(len(self.dataset)):

            image, _ = self.dataset[idx]

            yield idx, image