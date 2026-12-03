"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/api/routes.py

Description:
Defines all REST API endpoints for the Semantic Image
Retrieval Explorer.

Business logic is delegated to the service layer.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from backends.config import get_config

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
)

from backends.api.dependencies import (
    get_embedding_service,
    get_metrics_service,
    get_projection_service,
    get_retrieval_service,
    get_visualization_service,
)

from backends.core import ReducerType

from backends.services.embedding_service import (
    EmbeddingService,
)

from backends.services.metrics_service import (
    MetricsService,
)

from backends.services.projection_service import (
    ProjectionService,
)

from backends.services.retrieval_service import (
    RetrievalService,
)

from backends.services.visualization_service import (
    VisualizationService,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1",
    tags=["Semantic Image Retrieval"],
)


# ==========================================================
# Health Check
# ==========================================================

@router.get(
    "/health",
    summary="Health Check",
)
async def health():
    """
    Verify backend availability.
    """

    return {
        "status": "ok",
        "message": "Semantic Image Retrieval API is running.",
    }


# ==========================================================
# Available Models
# ==========================================================

@router.get(
    "/models",
    summary="Available Models",
)
async def available_models(
    embedding_service: EmbeddingService = Depends(
        get_embedding_service,
    ),
):
    """
    Return supported embedding models.
    """

    try:

        models = embedding_service.get_available_models()

        return {
            "status": "success",
            "models": models,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Generate Image Embedding
# ==========================================================

@router.post(
    "/embed",
    summary="Generate Image Embedding",
)
async def generate_embedding(
    image: UploadFile = File(...),
    model_id: str = "clip_vitb32",
    embedding_service: EmbeddingService = Depends(
        get_embedding_service,
    ),
):
    """
    Generate an embedding vector for an uploaded image.
    """

    temp_path = None

    try:

        suffix = Path(image.filename).suffix or ".jpg"

        with NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:

            shutil.copyfileobj(
                image.file,
                temp_file,
            )

            temp_path = Path(temp_file.name)

        embedding, elapsed_ms = (
            embedding_service.generate_embedding(
                image_path=temp_path,
                model_id=model_id,
            )
        )

        logger.info(
            "Generated embedding using '%s'.",
            model_id,
        )

        return {
            "status": "success",
            "model_id": model_id,
            "embedding_dimension": len(embedding),
            "processing_time_ms": elapsed_ms,
            "embedding": embedding.tolist(),
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    finally:

        if temp_path and temp_path.exists():

            os.remove(temp_path)


# ==========================================================
# Semantic Image Retrieval
# ==========================================================

@router.post(
    "/retrieve",
    summary="Retrieve Similar Images",
)
async def retrieve_images(
    image: UploadFile = File(...),
    model_id: str = "clip_vitb32",
    top_k: int = 5,
    embedding_service: EmbeddingService = Depends(
        get_embedding_service,
    ),
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Retrieve the Top-K most similar images for an uploaded
    query image.
    """

    temp_path = None

    try:

        suffix = Path(image.filename).suffix or ".jpg"

        with NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:

            shutil.copyfileobj(
                image.file,
                temp_file,
            )

            temp_path = Path(temp_file.name)

        query_embedding, embedding_time = (
            embedding_service.generate_embedding(
                image_path=temp_path,
                model_id=model_id,
            )
        )

        retrieval_results = retrieval_service.search(
            query_embedding=query_embedding,
            model_id=model_id,
            top_k=top_k,
        )

        logger.info(
            "Retrieved %d images using '%s'.",
            len(retrieval_results),
            model_id,
        )

        return {
            "status": "success",
            "model": model_id,
            "topK": top_k,
            "queryImagePath": image.filename,
            "results": retrieval_results,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    finally:

        if temp_path and temp_path.exists():

            os.remove(temp_path)


# ==========================================================
# Semantic Image Retrieval by Dataset Image Path
# ==========================================================

@router.post(
    "/retrieve-by-path",
    summary="Retrieve Similar Images Using Dataset Image",
)
async def retrieve_by_path(
    image_path: str,
    model_id: str = "clip_vitb32",
    top_k: int = 5,
    embedding_service: EmbeddingService = Depends(
        get_embedding_service,
    ),
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Retrieve the Top-K most similar images using an existing
    dataset image as the query image.
    """

    try:

        config = get_config()

        # Resolve the requested dataset image.
        images_root = config.storage.full_images_path.resolve()
        query_path = (images_root / image_path).resolve()

        # Prevent paths outside the image directory.
        if not query_path.is_relative_to(images_root):

            raise HTTPException(
                status_code=400,
                detail="Invalid image path.",
            )

        if not query_path.is_file():

            raise HTTPException(
                status_code=404,
                detail=f"Image not found: {image_path}",
            )

        # Generate embedding directly from the dataset image.
        query_embedding, embedding_time = (
            embedding_service.generate_embedding(
                image_path=query_path,
                model_id=model_id,
            )
        )

        # Search the existing FAISS index.
        retrieval_results = retrieval_service.search(
            query_embedding=query_embedding,
            model_id=model_id,
            top_k=top_k,
        )

        logger.info(
            "Retrieved %d images using dataset image '%s' "
            "with model '%s'.",
            len(retrieval_results),
            image_path,
            model_id,
        )

        return {
            "status": "success",
            "model": model_id,
            "topK": top_k,
            "queryImagePath": image_path,
            "results": retrieval_results,
        }

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Projection Data
# ==========================================================

@router.get(
    "/projection",
    summary="Projection Data",
)
async def projection(
    model_id: str = "clip_vitb32",
    reducer: str = "pca",
    perplexity: int = 30,
    n_neighbors: int = 30,
    projection_service: ProjectionService = Depends(
        get_projection_service,
    ),
):
    """
    Return precomputed 2D projection data.

    For t-SNE, the perplexity parameter selects
    the corresponding precomputed artifact.

    For UMAP, the n_neighbors parameter selects
    the corresponding precomputed artifact.

    PCA ignores both parameters.
    """

    try:

        # ---------------------------------------------
        # Validate reducer
        # ---------------------------------------------

        try:

            reducer_type = ReducerType(
                reducer.lower(),
            )

        except ValueError:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid reducer '{reducer}'. "
                    "Supported values are: "
                    "pca, tsne, umap."
                ),
            )

        # ---------------------------------------------
        # Validate model
        # ---------------------------------------------

        supported_models = {
            "clip_vitb32",
            "clip_vitb16",
        }

        if model_id not in supported_models:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid model_id '{model_id}'. "
                    "Supported models are: "
                    "clip_vitb32, clip_vitb16."
                ),
            )

        # ---------------------------------------------
        # Validate slider values
        # ---------------------------------------------

        allowed_values = {
            5,
            10,
            15,
            20,
            25,
            30,
            35,
            40,
            45,
            50,
        }

        if reducer_type == ReducerType.TSNE:

            if perplexity not in allowed_values:

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Invalid t-SNE perplexity. "
                        "Supported values are "
                        "5, 10, 15, 20, 25, 30, "
                        "35, 40, 45, 50."
                    ),
                )

        if reducer_type == ReducerType.UMAP:

            if n_neighbors not in allowed_values:

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Invalid UMAP n_neighbors. "
                        "Supported values are "
                        "5, 10, 15, 20, 25, 30, "
                        "35, 40, 45, 50."
                    ),
                )

        # ---------------------------------------------
        # Load precomputed projection
        # ---------------------------------------------

        projections, image_ids, elapsed_ms = (
            projection_service.load_projection(
                model_id=model_id,
                reducer_type=reducer_type,
                perplexity=perplexity,
                n_neighbors=n_neighbors,
            )
        )

        # ---------------------------------------------
        # Convert to API response
        # ---------------------------------------------

        points = []

        for image_id, point in zip(
            image_ids,
            projections,
        ):

            points.append(
                {
                    "image_id": image_id,
                    "x": float(point[0]),
                    "y": float(point[1]),
                }
            )

        logger.info(
            "Loaded %d precomputed projected points "
            "in %.2f ms.",
            len(points),
            elapsed_ms,
        )

        return {
            "status": "success",
            "model_id": model_id,
            "reducer": reducer_type.value,
            "perplexity": (
                perplexity
                if reducer_type == ReducerType.TSNE
                else None
            ),
            "n_neighbors": (
                n_neighbors
                if reducer_type == ReducerType.UMAP
                else None
            ),
            "num_points": len(points),
            "points": points,
        }

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Visualization Data
# ==========================================================

@router.get(
    "/visualization",
    summary="Visualization Data",
)
async def visualization(
    model_id: str = "clip_vitb32",
    reducer: str = "pca",
    visualization_service: VisualizationService = Depends(
        get_visualization_service,
    ),
):
    """
    Return visualization-ready data.
    """

    try:

        try:

            reducer_type = ReducerType(
                reducer.lower(),
            )

        except ValueError:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid reducer '{reducer}'. "
                    "Supported reducers are: "
                    "pca, tsne, umap."
                ),
            )

        visualization_data = (
            visualization_service.prepare_visualization(
                model_id=model_id,
                reducer_type=reducer_type,
            )
        )

        logger.info(
            "Prepared visualization using '%s'.",
            reducer_type.value,
        )

        return {
            "status": "success",
            "data": visualization_data,
        }

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Reload Search Index
# ==========================================================

@router.post(
    "/reload-index",
    summary="Reload Search Index",
)
async def reload_index(
    model_id: str = "clip_vitb32",
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Reload an existing retrieval index from disk.
    """

    try:

        retrieval_service.reload_index(
            model_id=model_id,
        )

        logger.info(
            "Reloaded index '%s'.",
            model_id,
        )

        return {
            "status": "success",
            "message": "Index reloaded successfully.",
            "model_id": model_id,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Index Information
# ==========================================================

@router.get(
    "/index-info",
    summary="Index Information",
)
async def index_info(
    model_id: str = "clip_vitb32",
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Return metadata about the retrieval index.
    """

    try:

        info = retrieval_service.get_index_info(
            model_id=model_id,
        )

        return {
            "status": "success",
            "data": info,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Delete Search Index
# ==========================================================

@router.delete(
    "/delete-index",
    summary="Delete Search Index",
)
async def delete_index(
    model_id: str = "clip_vitb32",
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Remove an index from memory.
    """

    try:

        retrieval_service.delete_index(
            model_id=model_id,
        )

        logger.info(
            "Deleted index '%s'.",
            model_id,
        )

        return {
            "status": "success",
            "message": "Index deleted successfully.",
            "model_id": model_id,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Metrics
# ==========================================================

@router.get(
    "/metrics",
    summary="System Metrics",
)
async def metrics(
    metrics_service: MetricsService = Depends(
        get_metrics_service,
    ),
):
    """
    Return evaluation metrics.
    """

    try:

        metrics = metrics_service.get_metrics()

        return {
            "status": "success",
            "data": metrics,
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ==========================================================
# Clear Retrieval Cache
# ==========================================================

@router.post(
    "/clear-cache",
    summary="Clear Retrieval Cache",
)
async def clear_cache(
    retrieval_service: RetrievalService = Depends(
        get_retrieval_service,
    ),
):
    """
    Clear all cached retrieval indices.
    """

    try:

        retrieval_service.clear_cache()

        logger.info(
            "Cleared retrieval cache."
        )

        return {
            "status": "success",
            "message": "Retrieval cache cleared successfully.",
        }

    except Exception as exc:

        logger.exception(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )