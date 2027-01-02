"""Trace a clip by what is said in it or shown in it, when its title and description do not help.

Both connectors only list pages. Neither supplies media, so a hit is a lead and not a match.
"""

import math
import re
from base64 import b64encode
from datetime import UTC, datetime
from html import unescape
from pathlib import Path
from urllib.parse import quote

import httpx

from origin.contracts.models import ConnectorPolicy, Lead, Source

from ._base import BaseConnector, read_key
from ._http import public_address

_IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
_MAX_IMAGE_BYTES = 4 * 1024 * 1024


def _text(value) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _entries(value) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


class FilmotConnector(BaseConnector):
    """YouTube videos whose subtitles contain a quote, at the second it is spoken."""

    _policy = ConnectorPolicy(connector="filmot", may_fetch_media=False, may_persist=False, daily_quota=100)
    _host = "filmot-tube-metadata-archive.p.rapidapi.com"

    def __init__(self, api_key: str | None = None):
        super().__init__()
        self._key = read_key(api_key, "FILMOT_API_KEY", "Filmot")

    def _search(self, lead: Lead) -> list[Source]:
        if lead.kind != "speech_quote":
            return []
        # Double quotes ask for the exact phrase, so the quote's own must not end it early.
        phrase = " ".join(re.sub(r'["\\]', " ", lead.value).split())
        if not phrase:
            return []
        query = quote(f'"{phrase}"', safe="")
        data = self._json(
            f"https://{self._host}/getsubtitlesearch?query={query}",
            headers={"X-RapidAPI-Key": self._key, "X-RapidAPI-Host": self._host},
        )
        if not isinstance(data.get("result"), list):
            raise RuntimeError("filmot API returned an unexpected response")  # noqa: TRY004 - service failure
        hits = {}
        for video in _entries(data["result"]):
            video_id = video.get("id")
            if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                continue
            published = self._date(video.get("uploaddate"))
            for match in _entries(video.get("hits")):
                start = match.get("start")
                if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
                    continue
                url = f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"
                hits[url] = self._source(
                    url,
                    title=_text(video.get("title")),
                    publisher=_text(video.get("channelname")),
                    published_at=published,
                    published_at_basis="filmot_api" if published else None,
                )
        return list(hits.values())

    @staticmethod
    def _date(value) -> datetime | None:
        try:
            date = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
        return date if date.tzinfo else date.replace(tzinfo=UTC)


class CloudVisionFrameConnector(BaseConnector):
    """Web pages and images that show a keyframe. Only image files under `media_root` are ever sent."""

    _policy = ConnectorPolicy(
        connector="cloud_vision", may_fetch_media=False, may_persist=False, daily_quota=30
    )

    def __init__(self, media_root: Path, api_key: str | None = None):
        super().__init__()
        self._key = read_key(api_key, "GOOGLE_VISION_API_KEY", "Google Vision")
        self._given_root = Path(media_root).absolute()
        self.media_root = self._given_root.resolve(strict=True)
        if not self.media_root.is_dir():
            raise NotADirectoryError(media_root)

    def _search(self, lead: Lead) -> list[Source]:
        if lead.kind != "keyframe":
            return []
        image = b64encode(self._read(lead.value)).decode("ascii")
        data = self._json(
            "https://vision.googleapis.com/v1/images:annotate",
            headers={"X-Goog-Api-Key": self._key},
            body={"requests": [{"image": {"content": image}, "features": [{"type": "WEB_DETECTION"}]}]},
        )
        responses = _entries(data.get("responses"))
        if len(responses) != 1:
            raise RuntimeError("cloud_vision API returned an unexpected response")
        if "error" in responses[0]:
            raise RuntimeError("cloud_vision API error")
        found = responses[0].get("webDetection", {})  # absent when nothing was found
        if not isinstance(found, dict):
            raise RuntimeError("cloud_vision API returned an unexpected response")  # noqa: TRY004 - as above
        hits = {}
        for kind in ("pagesWithMatchingImages", "fullMatchingImages", "partialMatchingImages"):
            for item in _entries(found.get(kind)):
                url = self._public(item.get("url"))
                if url and url not in hits:
                    hits[url] = self._source(url, title=self._title(item.get("pageTitle")))
        return list(hits.values())

    def _read(self, value: str) -> bytes:
        """The image, or an error raised before any of a disallowed file is read."""
        path = Path(value)
        if ".." in path.parts:
            raise PermissionError("Keyframe is outside the media folder")
        if path.is_absolute():
            root = next((r for r in (self._given_root, self.media_root) if path.is_relative_to(r)), None)
            if root is None:
                raise PermissionError("Keyframe is outside the media folder")
            path = path.relative_to(root)
        path = self.media_root / path
        if path.suffix.lower() not in _IMAGE:
            raise ValueError("Keyframe is not a supported image")
        if path.resolve(strict=True) != path:
            raise PermissionError("Keyframe path contains a symbolic link")
        if not path.is_file():
            raise ValueError("Keyframe is not a regular file")
        if path.stat().st_size > _MAX_IMAGE_BYTES:
            raise ValueError("Keyframe exceeds 4 MB")
        with path.open("rb") as file:
            content = file.read(_MAX_IMAGE_BYTES + 1)  # it may have grown since
        if len(content) > _MAX_IMAGE_BYTES:
            raise ValueError("Keyframe exceeds 4 MB")
        webp = content[:4] == b"RIFF" and content[8:12] == b"WEBP"
        if not webp and not content.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            raise ValueError("Keyframe is not a supported image")
        return content

    @staticmethod
    def _public(value) -> str | None:
        """The URL if anyone could open it. Its host is looked up to check the address; it is not requested."""
        if not isinstance(value, str):
            return None
        try:
            url = httpx.URL(value)
            public_address(url, cite_only=True)
        except (httpx.InvalidURL, ValueError, OSError):
            return None
        return str(url)

    @staticmethod
    def _title(value) -> str | None:
        """Google documents that page titles may contain HTML markup."""
        return _text(unescape(re.sub(r"</?[A-Za-z][^>]*>", "", value))) if isinstance(value, str) else None
