"""
=========================================================
Semantic Image Retrieval Explorer

Package : backends.services

Description:
Business logic layer for the Semantic Image Retrieval
Explorer.

This package provides high-level services responsible for:

• Embedding generation
• Vector retrieval
• Dimensionality reduction
• Visualization preparation
• Performance metrics

Each service focuses on a single business domain,
keeping the architecture modular and maintainable.

Author : Lipakshi Maurya
=========================================================
"""

from .embedding_service import EmbeddingService
from .retrieval_service import RetrievalService
from .projection_service import ProjectionService
from .visualization_service import VisualizationService
from .metrics_service import MetricsService

__all__ = [
    "EmbeddingService",
    "RetrievalService",
    "ProjectionService",
    "VisualizationService",
    "MetricsService",
]