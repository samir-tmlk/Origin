"""Discovery connectors. Remove temporary downloads after ingestion."""

from ._connectors import (
    InternetArchiveConnector,
    LocalCorpusConnector,
    UserURLConnector,
    WikimediaCommonsConnector,
    YouTubeConnector,
)

__all__ = [
    "InternetArchiveConnector",
    "LocalCorpusConnector",
    "UserURLConnector",
    "WikimediaCommonsConnector",
    "YouTubeConnector",
]
