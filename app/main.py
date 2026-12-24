"""ASGI entry point for uvicorn (``uvicorn app.main:app``)."""

from __future__ import annotations

from app.api.app import create_app

app = create_app()
