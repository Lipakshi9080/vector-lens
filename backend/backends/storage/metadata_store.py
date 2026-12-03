"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/metadata_store.py

Description:
Repository for loading image metadata.

Loads a single metadata.json file and caches it.

Author : Lipakshi Maurya
=========================================================
"""

import json
import logging
from pathlib import Path

from backends.core import StorageError
from .base_store import BaseStore

logger = logging.getLogger(__name__)


class MetadataStore(BaseStore):
    """
    Metadata repository backed by one metadata.json file.
    """

    def __init__(self, base_path):

        super().__init__(base_path)

        self.metadata_path = self.base_path / "metadata.json"

        self._cache = None

    # --------------------------------------------------
    # Internal
    # --------------------------------------------------

    def _load_cache(self):

        if self._cache is not None:
            return

        if not self.metadata_path.exists():
            raise StorageError(
                f"Metadata file not found: {self.metadata_path}"
            )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        self._cache = {
            item["id"]: item
            for item in data
        }

        logger.info(
            "Loaded %d metadata records.",
            len(self._cache),
        )

    # --------------------------------------------------
    # Public
    # --------------------------------------------------

    def load_metadata(
        self,
        image_id: int,
    ) -> dict:

        self._load_cache()

        return self._cache.get(image_id, {})

    def load_batch_metadata(
        self,
        image_ids,
    ):

        self._load_cache()

        return {
            image_id: self._cache.get(image_id, {})
            for image_id in image_ids
        }

    # --------------------------------------------------
    # Compatibility
    # --------------------------------------------------

    def save_metadata(self, *args, **kwargs):
        raise NotImplementedError(
            "Metadata is generated offline."
        )

    def save_batch_metadata(self, *args, **kwargs):
        raise NotImplementedError(
            "Metadata is generated offline."
        )