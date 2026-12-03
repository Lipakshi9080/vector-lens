"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/image_store.py

Description:
Repository for managing image files stored on disk.

Supports nested folders such as Caltech-256.

Author : Lipakshi Maurya
=========================================================
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

from .base_store import BaseStore


class ImageStore(BaseStore):
    """
    Repository for image files.
    """

    def get_image_path(self, image_id: str) -> Path:
        """
        image_id example:
        001.ak47/001_0001.jpg
        """
        return self.base_path / image_id

    def image_exists(self, image_id: str) -> bool:
        """
        Check whether an image exists.
        """
        return self.get_image_path(image_id).exists()

    def get_image_info(
        self,
        image_id: str,
    ) -> Optional[dict]:
        """
        Return information about an image.
        """

        path = self.get_image_path(image_id)

        if not path.exists():
            return None

        stat = path.stat()

        return {
            "image_id": image_id,
            "path": str(path.relative_to(self.base_path)),
            "file_size_bytes": stat.st_size,
            "modified_time": datetime.fromtimestamp(
                stat.st_mtime
            ),
        }

    def list_images(self) -> list[str]:
        """
        Return all available image IDs.
        """

        image_ids = []

        for path in self.base_path.rglob("*.jpg"):
            image_ids.append(
                str(path.relative_to(self.base_path))
            )

        for path in self.base_path.rglob("*.png"):
            image_ids.append(
                str(path.relative_to(self.base_path))
            )

        return sorted(image_ids)