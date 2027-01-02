"""Discovery connectors. Remove temporary downloads after ingestion."""

from ._connectors import (
    InternetArchiveConnector,
    LocalCorpusConnector,
    UserURLConnector,
    WikimediaCommonsConnector,
    YouTubeConnector,
)
from ._social import CloudVisionFrameConnector, FilmotConnector

__all__ = [
    "CloudVisionFrameConnector",
    "FilmotConnector",
    "InternetArchiveConnector",
    "LocalCorpusConnector",
    "UserURLConnector",
    "WikimediaCommonsConnector",
    "YouTubeConnector",
]
