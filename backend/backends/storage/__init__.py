"""
=========================================================
Semantic Image Retrieval Explorer

Package : storage

Description:
Storage layer for the Semantic Image Retrieval Explorer.

This package provides repositories for managing:

• Image files
• Embedding vectors
• FAISS indices
• Projection data
• Image metadata

It also exposes the StorageManager facade used by the
service layer.

Author : Lipakshi Maurya
=========================================================
"""

from .base_store import BaseStore
from .image_store import ImageStore
from .embedding_store import EmbeddingsStore
from .faiss_store import IndexStore
from .projection_store import ProjectionStore
from .metadata_store import MetadataStore
from .manager import StorageManager

__all__ = [
    "BaseStore",
    "ImageStore",
    "EmbeddingsStore",
    "IndexStore",
    "ProjectionStore",
    "MetadataStore",
    "StorageManager",
]