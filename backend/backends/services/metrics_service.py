"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/services/metrics_service.py

Description:
Service for computing retrieval and performance metrics.

Responsibilities
----------------
• Precision@K
• Recall@K
• Average Precision (AP)
• Mean Average Precision (mAP)
• Cosine Similarity

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class MetricsService:
    """
    Service for computing retrieval metrics.
    """

    # =====================================================
    # Precision@K
    # =====================================================

    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: Optional[int] = None,
    ) -> float:
        """
        Compute Precision@K.

        Precision@K =
            (# Relevant retrieved) / K
        """

        if k is None:
            k = len(retrieved_ids)

        if k == 0:
            return 0.0

        relevant_set = set(relevant_ids)

        retrieved_set = set(
            retrieved_ids[:k]
        )

        true_positives = len(
            retrieved_set & relevant_set
        )

        return true_positives / k

    # =====================================================
    # Recall@K
    # =====================================================

    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: Optional[int] = None,
    ) -> float:
        """
        Compute Recall@K.

        Recall@K =
            (# Relevant retrieved) /
            (# Total relevant)
        """

        if len(relevant_ids) == 0:
            return 0.0

        if k is None:
            k = len(retrieved_ids)

        relevant_set = set(
            relevant_ids
        )

        retrieved_set = set(
            retrieved_ids[:k]
        )

        true_positives = len(
            relevant_set & retrieved_set
        )

        return (
            true_positives
            / len(relevant_set)
        )

    # =====================================================
    # Average Precision
    # =====================================================

    @staticmethod
    def average_precision(
        retrieved_ids: List[str],
        relevant_ids: List[str],
    ) -> float:
        """
        Compute Average Precision (AP).
        """

        if len(relevant_ids) == 0:
            return 0.0

        relevant_set = set(
            relevant_ids
        )

        score = 0.0

        hits = 0

        for rank, image_id in enumerate(
            retrieved_ids,
            start=1,
        ):

            if image_id in relevant_set:

                hits += 1

                score += hits / rank

        return score / len(relevant_set)

    # =====================================================
    # Mean Average Precision
    # =====================================================

    @staticmethod
    def mean_average_precision(
        all_retrieved: List[List[str]],
        all_relevant: List[List[str]],
    ) -> float:
        """
        Compute Mean Average Precision.
        """

        if len(all_retrieved) == 0:
            return 0.0

        scores = [

            MetricsService.average_precision(
                retrieved,
                relevant,
            )

            for retrieved, relevant in zip(
                all_retrieved,
                all_relevant,
            )
        ]

        return float(
            np.mean(scores)
        )

    # =====================================================
    # Cosine Similarity
    # =====================================================

    @staticmethod
    def cosine_similarity(
        vector_1: np.ndarray,
        vector_2: np.ndarray,
    ) -> float:
        """
        Compute cosine similarity between
        two embedding vectors.
        """

        vector_1 = (
            vector_1
            / (
                np.linalg.norm(vector_1)
                + 1e-8
            )
        )

        vector_2 = (
            vector_2
            / (
                np.linalg.norm(vector_2)
                + 1e-8
            )
        )

        return float(
            np.dot(
                vector_1,
                vector_2,
            )
        )