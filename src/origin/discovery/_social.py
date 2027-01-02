"""Trace a clip by what is said in it or shown in it, when its title and description do not help.

Both connectors only list pages. Neither supplies media, so a hit is a lead and not a match.
"""

import math
import os
import re
import socket
import stat
import weakref
from base64 import b64encode
from datetime import UTC, datetime
from html import unescape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image

from origin.contracts.models import ConnectorPolicy, Lead, Source

from ._base import BaseConnector, read_key
from ._http import public_address

_IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
_MAX_IMAGE_BYTES = 4 * 1024 * 1024
_MAX_IMAGE_PIXELS = 50_000_000  # above an 8K frame; a small file can otherwise decode to gigabytes


def _text(value) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _entries(holder: dict, key: str, missing=None) -> list[dict]:
    """The objects listed under `key`. Any other shape is a failure, so it cannot pass for "nothing found"."""
    value = holder.get(key, missing)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise RuntimeError(f"API returned an unexpected response: {key}")
    return value


def _check_image(content: bytes) -> None:
    """Decode the whole image: a signature or header alone can sit in front of anything."""
    try:
        with Image.open(BytesIO(content), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > _MAX_IMAGE_PIXELS:
                raise ValueError("Too many pixels")
            image.load()
    except Exception as error:  # Pillow raises many types on corrupt data
        raise ValueError("Keyframe is not a supported image") from error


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
        hits = {}
        for video in _entries(data, "result"):
            video_id = video.get("id")
            if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                continue
            published = self._date(video.get("uploaddate"))
            for match in _entries(video, "hits", []):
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
        # Held open, so replacing the folder or its parents later cannot redirect a read.
        self._root = os.open(self.media_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        weakref.finalize(self, os.close, self._root)

    def _search(self, lead: Lead) -> list[Source]:
        if lead.kind != "keyframe":
            return []
        image = b64encode(self._read(lead.value)).decode("ascii")
        data = self._json(
            "https://vision.googleapis.com/v1/images:annotate",
            headers={"X-Goog-Api-Key": self._key},
            body={"requests": [{"image": {"content": image}, "features": [{"type": "WEB_DETECTION"}]}]},
        )
        responses = _entries(data, "responses")
        if len(responses) != 1:
            raise RuntimeError("API returned an unexpected response: responses")
        if "error" in responses[0]:
            raise RuntimeError("cloud_vision API error")
        found = responses[0].get("webDetection", {})  # absent when nothing was found
        if not isinstance(found, dict):
            raise RuntimeError("API returned an unexpected response: webDetection")  # noqa: TRY004 - service failure
        hits = {}
        for kind in ("pagesWithMatchingImages", "fullMatchingImages", "partialMatchingImages"):
            for item in _entries(found, kind, []):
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
        if path.suffix.lower() not in _IMAGE:
            raise ValueError("Keyframe is not a supported image")
        content = self._read_inside(path.parts)
        _check_image(content)
        return content

    def _read_inside(self, parts: tuple[str, ...]) -> bytes:
        """Open one path component at a time, each from its parent's descriptor and never through a symlink.

        The checks are on the open file, so swapping a path while this runs cannot change what is read.
        """
        opened = []
        try:
            folder = self._root
            for name in parts[:-1]:
                folder = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
                opened.append(folder)
            # Non-blocking, or opening a named pipe would hang before it could be refused.
            frame = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            opened.append(frame)
            info = os.fstat(frame)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Keyframe is not a regular file")
            if info.st_size > _MAX_IMAGE_BYTES:
                raise ValueError("Keyframe exceeds 4 MB")
            with open(frame, "rb", closefd=False) as file:
                content = file.read(_MAX_IMAGE_BYTES + 1)  # it may have grown since
            if len(content) > _MAX_IMAGE_BYTES:
                raise ValueError("Keyframe exceeds 4 MB")
            return content
        finally:
            for descriptor in opened:
                os.close(descriptor)

    @staticmethod
    def _public(value) -> str | None:
        """The URL if anyone could open it. Its host is looked up to check the address; it is not requested."""
        if not isinstance(value, str):
            return None
        try:
            url = httpx.URL(value)
            public_address(url, cite_only=True)
        except (httpx.InvalidURL, ValueError, PermissionError):
            return None
        except socket.gaierror as error:
            # A missing host or address disqualifies this URL. Resolver failures fail the search.
            if error.errno in (socket.EAI_NONAME, getattr(socket, "EAI_NODATA", socket.EAI_NONAME)):
                return None
            raise
        return str(url)

    @staticmethod
    def _title(value) -> str | None:
        """Google documents that page titles may contain HTML markup."""
        return _text(unescape(re.sub(r"</?[A-Za-z][^>]*>", "", value))) if isinstance(value, str) else None
