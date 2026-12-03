"""
=========================================================
Semantic Image Retrieval Explorer

Package : api

Description:
FastAPI routing package for the Semantic Image Retrieval
Explorer backend.

This package exposes the application's API router.

Author : Lipakshi Maurya
=========================================================
"""

from .routes import router

__all__ = [
    "router",
]