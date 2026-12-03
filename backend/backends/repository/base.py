"""
=========================================================
Repository Interface

Module : backends/repository/base.py

Description:
Defines a common interface for all image repositories.

Every dataset implementation (CIFAR10, OxfordPets,
Folder, etc.) must inherit from this class.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Tuple

from PIL import Image


class BaseRepository(ABC):
    """
    Abstract image repository.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return number of images."""
        pass

    @abstractmethod
    def get_image(self, image_id: int) -> Image.Image:
        """Return a PIL image."""
        pass

    @abstractmethod
    def get_label(self, image_id: int) -> Any:
        """Return label/class of image."""
        pass

    @abstractmethod
    def get_metadata(self, image_id: int) -> Dict:
        """Return metadata dictionary."""
        pass

    @abstractmethod
    def get_all_ids(self) -> List[int]:
        """Return list of image ids."""
        pass

    @abstractmethod
    def iter_images(self) -> Iterator[Tuple[int, Image.Image]]:
        """
        Iterate over all images.

        Returns
        -------
        (image_id, image)
        """
        pass