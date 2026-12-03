"""
=========================================================
Exception Handlers

Module : backends/api/exceptions.py

Description:
Centralized exception handling for the Semantic Image
Retrieval API.

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from backends.core import (
    InvalidImageError,
    EmbeddingGenerationError,
    RetrievalError,
    ProjectionError,
    StorageError,
    ValidationError,
    ModelNotFoundError,
    IndexNotFoundError,
    SemanticSearchException,
    ErrorResponse,
)

logger = logging.getLogger(__name__)


def _error_response(
    request: Request,
    status_code: int,
    exc: Exception,
) -> JSONResponse:
    """
    Build a standard API error response.
    """

    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(
            ErrorResponse(
                error=str(exc),
                error_type=exc.__class__.__name__,
                request_id=getattr(request.state, "request_id", None),
            )
        ),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """
    Register all custom exception handlers.
    """

    # --------------------------------------------------
    # 400 - Bad Request
    # --------------------------------------------------

    @app.exception_handler(InvalidImageError)
    async def invalid_image_handler(
        request: Request,
        exc: InvalidImageError,
    ):
        return _error_response(request, 400, exc)

    @app.exception_handler(ValidationError)
    async def validation_handler(
        request: Request,
        exc: ValidationError,
    ):
        return _error_response(request, 400, exc)

    # --------------------------------------------------
    # 404 - Not Found
    # --------------------------------------------------

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(
        request: Request,
        exc: ModelNotFoundError,
    ):
        return _error_response(request, 404, exc)

    @app.exception_handler(IndexNotFoundError)
    async def index_not_found_handler(
        request: Request,
        exc: IndexNotFoundError,
    ):
        return _error_response(request, 404, exc)

    # --------------------------------------------------
    # 500 - Internal Server Error
    # --------------------------------------------------

    @app.exception_handler(EmbeddingGenerationError)
    async def embedding_handler(
        request: Request,
        exc: EmbeddingGenerationError,
    ):
        logger.exception(exc)
        return _error_response(request, 500, exc)

    @app.exception_handler(RetrievalError)
    async def retrieval_handler(
        request: Request,
        exc: RetrievalError,
    ):
        logger.exception(exc)
        return _error_response(request, 500, exc)

    @app.exception_handler(ProjectionError)
    async def projection_handler(
        request: Request,
        exc: ProjectionError,
    ):
        logger.exception(exc)
        return _error_response(request, 500, exc)

    @app.exception_handler(StorageError)
    async def storage_handler(
        request: Request,
        exc: StorageError,
    ):
        logger.exception(exc)
        return _error_response(request, 500, exc)

    @app.exception_handler(SemanticSearchException)
    async def semantic_handler(
        request: Request,
        exc: SemanticSearchException,
    ):
        logger.exception(exc)
        return _error_response(request, 500, exc)

    # --------------------------------------------------
    # Unexpected Exceptions
    # --------------------------------------------------

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ):
        logger.exception(exc)

        return JSONResponse(
            status_code=500,
            content=jsonable_encoder(
                ErrorResponse(
                    error="Internal Server Error",
                    error_type="InternalServerError",
                    request_id=getattr(request.state, "request_id", None),
                )
            ),
        )