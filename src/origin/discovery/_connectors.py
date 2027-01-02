import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import httpx

from origin.contracts.models import ConnectorPolicy, Lead, Source

from ._base import BaseConnector
from ._http import download, public_address

_VIDEO = {".mp4", ".m4v", ".webm", ".mov", ".ogv", ".mkv", ".avi", ".mpeg", ".mpg"}


class LocalCorpusConnector(BaseConnector):
    _policy = ConnectorPolicy(connector="local", may_fetch_media=True, may_persist=True)

    def __init__(self, root: Path, licences: dict[str, str] | None = None):
        super().__init__()
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(root)
        self.licences = licences or {}  # keyed by relative path

    def _search(self, lead: Lead) -> list[Source]:
        hits = []
        for path in sorted(self.root.rglob("*")):
            if path.suffix.lower() not in _VIDEO or lead.value.casefold() not in path.stem.casefold():
                continue
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(self.root):
                licence = self.licences.get(path.relative_to(self.root).as_posix())
                hits.append(self._source(path.as_uri(), title=path.stem, licence=licence))
        return hits

    def _fetch(self, source: Source) -> Path | None:
        url = urlsplit(source.url)
        if url.scheme != "file" or url.netloc:
            return None
        path = Path(unquote(url.path)).resolve()
        if path.is_relative_to(self.root) and path.suffix.lower() in _VIDEO and path.is_file():
            return path
        return None


class UserURLConnector(BaseConnector):
    _policy = ConnectorPolicy(connector="user_url", may_fetch_media=True, may_persist=False)

    def _search(self, lead: Lead) -> list[Source]:
        if lead.kind != "url":
            return []
        url = httpx.URL(lead.value)
        public_address(url)
        return [self._source(str(url))]

    def _fetch(self, source: Source) -> Path | None:
        return download(source.url)


class WikimediaCommonsConnector(BaseConnector):
    _policy = ConnectorPolicy(connector="wikimedia_commons", may_fetch_media=True, may_persist=True)
    _cache_seconds = 300

    def _search(self, lead: Lead) -> list[Source]:
        data = self._json(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": f"{lead.value} filetype:video",
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata",
            },
        )
        if "query" not in data and "batchcomplete" in data:
            return []
        hits = []
        for page in data["query"]["pages"].values():
            for info in page.get("imageinfo", []):
                if not info["mime"].startswith("video/"):
                    continue
                metadata = info.get("extmetadata", {})
                licence = metadata.get("LicenseUrl", {}).get("value") or metadata.get(
                    "LicenseShortName", {}
                ).get("value")
                hits.append(self._source(info["url"], title=page["title"], licence=licence))
        return hits

    def _fetch(self, source: Source) -> Path | None:
        if not source.licence:
            return None
        return download(source.url, domains=("upload.wikimedia.org",))


class InternetArchiveConnector(BaseConnector):
    _policy = ConnectorPolicy(connector="internet_archive", may_fetch_media=True, may_persist=True)
    _cache_seconds = 300
    _details = "https://archive.org/details/"

    def _search(self, lead: Lead) -> list[Source]:
        data = self._json(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f"({lead.value}) AND mediatype:movies",
                "output": "json",
                "rows": 20,
                "fl[]": ["identifier", "title", "mediatype", "licenseurl", "creator"],
            },
        )
        hits = []
        for doc in data["response"]["docs"]:
            if doc.get("mediatype") != "movies":
                continue
            url = self._details + quote(doc["identifier"], safe="")
            creator = doc.get("creator")
            if isinstance(creator, list):
                creator = ", ".join(creator)
            hits.append(
                self._source(url, title=doc.get("title"), publisher=creator, licence=doc.get("licenseurl"))
            )
        return hits

    def _fetch(self, source: Source) -> Path | None:
        identifier = source.url.removeprefix(self._details)
        if not source.licence or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", identifier):
            return None
        item = self._json(f"https://archive.org/metadata/{identifier}")
        metadata = item["metadata"]
        if metadata.get("access-restricted-item") or metadata.get("licenseurl") != source.licence:
            return None
        for file in item["files"]:
            name = file["name"]
            if file.get("private") or Path(name).suffix.lower() not in _VIDEO or "/" in name:
                continue
            url = f"https://archive.org/download/{identifier}/{quote(name)}"
            return download(url, domains=("archive.org",))
        return None


class YouTubeConnector(BaseConnector):
    _policy = ConnectorPolicy(connector="youtube", may_fetch_media=False, may_persist=False, daily_quota=100)

    def __init__(self, api_key: str | None = None):
        super().__init__()
        self._key = api_key or os.environ.get("YOUTUBE_API_KEY")
        if not self._key:
            raise ValueError("Missing YouTube API key")

    def _search(self, lead: Lead) -> list[Source]:
        data = self._json(
            "https://www.googleapis.com/youtube/v3/search",
            params={"q": lead.value, "type": "video", "part": "snippet"},
            headers={"X-Goog-Api-Key": self._key},
        )
        hits = []
        for item in data["items"]:
            if item["id"]["kind"] != "youtube#video":
                continue
            snippet = item["snippet"]
            published = snippet.get("publishedAt")
            url = str(httpx.URL("https://www.youtube.com/watch", params={"v": item["id"]["videoId"]}))
            hits.append(
                self._source(
                    url,
                    title=snippet["title"],
                    publisher=snippet.get("channelTitle"),
                    published_at=datetime.fromisoformat(published) if published else None,
                    published_at_basis="youtube_api" if published else None,
                )
            )
        return hits
