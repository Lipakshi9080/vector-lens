"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/build_artifacts.py

Description:
Offline artifact generation entry point.

This script generates:

• Image Embeddings
• FAISS Index
• PCA Projection
• t-SNE Projection
• UMAP Projection

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
import traceback

from backends.pipeline import ArtifactBuilder


# =====================================================
# Logging Configuration
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =====================================================
# Main
# =====================================================
def main():
    print("Step 1")

    from backends.pipeline import ArtifactBuilder
    print("Step 2")

    builder = ArtifactBuilder()
    print("Step 3")

    result = builder.build_all(
        model_id="clip_vitb32",
        force_rebuild=True,
    )

    print("Step 4")
    print(result)

# =====================================================
# Entry Point
# =====================================================

if __name__ == "__main__":
    main()