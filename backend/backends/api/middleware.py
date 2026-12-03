"""
=========================================================
Middleware Registration

Module : backends/api/middleware.py

Description:
Registers custom FastAPI middleware.

Current Middleware
------------------
• Request ID Tracking

Author : Lipakshi Maurya
=========================================================
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request


def register_middlewares(app: FastAPI) -> None:
    """
    Register all application middleware.
    """

    @app.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next,
    ):
        """
        Attach a unique request ID to every request.
        """

        request_id = str(uuid.uuid4())

        request.state.request_id = request_id

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id

        return response