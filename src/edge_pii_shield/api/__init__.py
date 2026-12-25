"""Local FastAPI reversible privacy proxy package."""

from edge_pii_shield.api.app import app, create_app, serve

__all__ = ["app", "create_app", "serve"]
