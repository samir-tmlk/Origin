"""HTTP API over the ledger. Run with `uvicorn --factory origin.api:create_app`."""

from ._app import create_app

__all__ = ["create_app"]
