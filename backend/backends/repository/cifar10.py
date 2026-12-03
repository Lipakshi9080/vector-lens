"""
=========================================================
CIFAR-10 Repository

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

from PIL import Image
from torchvision.datasets import CIFAR10

from .base import BaseRepository


class CIFAR10Repository(BaseRepository):

    def __init__(
        self,
        root: str = "./data/cache",
        train: bool = False,
        download: bool = True,
    ):

        self.dataset = CIFAR10(
            root=root,
            train=train,
            download=download,
        )

    def __len__(self):

        return len(self.dataset)

    def get_image(self, image_id: int) -> Image.Image:

        image, _ = self.dataset[image_id]

        return image

    def get_label(self, image_id: int):

        _, label = self.dataset[image_id]

        return label

    def get_metadata(self, image_id: int) -> Dict:

        return {
            "id": image_id,
            "label": self.get_label(image_id),
            "class_name": self.dataset.classes[
                self.get_label(image_id)
            ],
            "dataset": "CIFAR10",
        }

    def get_all_ids(self) -> List[int]:

        return list(range(len(self.dataset)))

    def iter_images(self) -> Iterator[Tuple[int, Image.Image]]:

        for idx in range(len(self.dataset)):

            image, _ = self.dataset[idx]

            yield idx, image