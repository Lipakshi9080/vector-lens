"""
=========================================================
Folder Repository

Module : backends/repository/folder.py

Description:
Loads images from a local folder. Each image is assigned
an integer ID based on its position in the repository.

Supported formats:
    - jpg
    - jpeg
    - png
    - bmp
    - webp

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from PIL import Image

from .base import BaseRepository


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


class FolderRepository(BaseRepository):
    """
    Repository for images stored inside a local folder.

    Example
    -------
    Folder structure:

    images/
    ├── cat/
    │   ├── cat1.jpg
    │   └── cat2.jpg
    ├── dog/
    │   ├── dog1.jpg
    │   └── dog2.jpg

    or

    images/
    ├── image1.jpg
    ├── image2.png
    └── image3.jpeg
    """

    def __init__(self, folder: str):

        self.folder = Path(folder)

        if not self.folder.exists():
            raise FileNotFoundError(
                f"Folder not found: {self.folder}"
            )

        self.image_paths: List[Path] = []

        for extension in SUPPORTED_EXTENSIONS:
            self.image_paths.extend(
                self.folder.rglob(f"*{extension}")
            )

        self.image_paths.sort()

    def __len__(self) -> int:
        return len(self.image_paths)

    def get_image(self, image_id: int) -> Image.Image:

        return Image.open(
            self.image_paths[image_id]
        ).convert("RGB")

    def get_label(self, image_id: int):

        path = self.image_paths[image_id]

        # If images are inside class folders,
        # parent folder becomes the label.
        if path.parent != self.folder:
            return path.parent.name

        return "Unknown"

    def get_metadata(self, image_id: int) -> Dict:

        path = self.image_paths[image_id]

        return {
            "id": image_id,
            "filename": path.name,
            "path": str(path),
            "label": self.get_label(image_id),
            "dataset": "Folder",
        }

    def get_all_ids(self) -> List[int]:

        return list(range(len(self.image_paths)))

    def iter_images(self) -> Iterator[Tuple[int, Image.Image]]:

        for image_id in self.get_all_ids():
            yield image_id, self.get_image(image_id)