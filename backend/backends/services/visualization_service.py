"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/services/visualization_service.py

Description:
Service responsible for preparing visualization data
for the frontend.

Responsibilities
----------------
• Load saved projections
• Prepare visualization-ready data
• Return projection points for Plotly/Streamlit

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
from typing import Optional

from backends.config import get_config
from backends.core import (
    ReducerType,
    StorageError,
)
from backends.storage import StorageManager

logger = logging.getLogger(__name__)


class VisualizationService:
    """
    Service responsible for preparing visualization data.
    """

    def __init__(
        self,
        storage: Optional[StorageManager] = None,
        config=None,
    ):

        self.config = config or get_config()

        self.storage = storage or StorageManager(
            self.config
        )

        logger.info(
            "Initialized VisualizationService"
        )

    # =====================================================
    # Visualization
    # =====================================================

    def prepare_visualization(
        self,
        model_id: str,
        reducer_type: ReducerType,
    ) -> dict:
        """
        Load a saved projection and convert it into
        frontend-friendly visualization data.
        """

        try:

            projections, image_ids = (
                self.storage.load_projection(
                    model_id,
                    reducer_type,
                )
            )

            points = []

            for image_id, projection in zip(
                image_ids,
                projections,
            ):

                points.append(
                    {
                        "image_id": image_id,
                        "x": float(projection[0]),
                        "y": float(projection[1]),
                    }
                )

            logger.info(
                "Prepared %d visualization points.",
                len(points),
            )

            return {
                "model_id": model_id,
                "reducer": reducer_type.value,
                "num_points": len(points),
                "points": points,
            }

        except Exception as exc:

            raise StorageError(
                f"Failed to prepare visualization: {exc}"
            ) from exc