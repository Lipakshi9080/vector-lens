"""
=========================================================

Application Factory

Module : backends/app.py

Creates and configures the FastAPI application.

=========================================================
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backends.config import get_config
from backends.api.middleware import register_middlewares
from backends.api.exceptions import register_exception_handlers
from backends.api.dependencies import initialize_services
from backends.api.routes import router


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application.
    """

    config = get_config()

    app = FastAPI(
        title=config.api_title,
        version=config.api_version,
        description="Semantic Image Retrieval System API",
    )

    # ----------------------------------------------------
    # CORS
    # ----------------------------------------------------

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:5175",
            "http://127.0.0.1:5175",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ----------------------------------------------------
    # Middleware
    # ----------------------------------------------------

    register_middlewares(app)

    # ----------------------------------------------------
    # Exception Handlers
    # ----------------------------------------------------

    register_exception_handlers(app)

    # ----------------------------------------------------
    # Services
    # ----------------------------------------------------

    initialize_services(app)

    # ----------------------------------------------------
    # API Routes
    # ----------------------------------------------------

    app.include_router(router)

    # ----------------------------------------------------
    # IMAGE SERVING
    # ----------------------------------------------------

    app.mount(
        "/api/v1/images",
        StaticFiles(
            directory=str(config.storage.full_images_path)
        ),
        name="images",
    )

    return app


app = create_app()