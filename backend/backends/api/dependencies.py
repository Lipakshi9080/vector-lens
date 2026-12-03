"""
=========================================================
Dependency Container

Module : backends/api/dependencies.py

Description:
Initializes and stores shared backend services.

This module follows Dependency Injection principles so
that services are created only once during application
startup and reused by all API routes.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from fastapi import FastAPI

from backends.config import get_config

from backends.storage import StorageManager

from backends.services import (
    EmbeddingService,
    RetrievalService,
    ProjectionService,
    VisualizationService,
    MetricsService,
)


class ServiceContainer:
    """
    Stores singleton service instances.
    """

    storage: StorageManager | None = None

    embedding: EmbeddingService | None = None

    retrieval: RetrievalService | None = None

    projection: ProjectionService | None = None

    visualization: VisualizationService | None = None

    metrics: MetricsService | None = None


services = ServiceContainer()


def initialize_services(app: FastAPI) -> None:
    """
    Initialize all backend services.

    Called exactly once during application startup.
    """

    config = get_config()

    services.storage = StorageManager(config)

    services.embedding = EmbeddingService(config)

    services.retrieval = RetrievalService(
        services.storage,
        config,
    )

    services.projection = ProjectionService(
        services.storage,
        config,
    )

    services.visualization = VisualizationService(
        services.storage,
        config,
    )

    services.metrics = MetricsService()

    # Store container in FastAPI app state
    app.state.services = services


# ------------------------------------------------------------------
# Dependency Getters
# ------------------------------------------------------------------


def get_storage() -> StorageManager:
    return services.storage


def get_embedding_service() -> EmbeddingService:
    return services.embedding


def get_retrieval_service() -> RetrievalService:
    return services.retrieval


def get_projection_service() -> ProjectionService:
    return services.projection


def get_visualization_service() -> VisualizationService:
    return services.visualization


def get_metrics_service() -> MetricsService:
    return services.metrics