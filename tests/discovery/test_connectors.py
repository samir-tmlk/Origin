"""Offline synthetic provider and filesystem fixtures."""

import socket

import httpx
import pytest

from origin.contracts import Lead
from origin.discovery import (
    InternetArchiveConnector,
    LocalCorpusConnector,
    UserURLConnector,
    WikimediaCommonsConnector,
    YouTubeConnector,
)

QUERY = Lead(id="fixture", kind="event", value="beach")
CC = "https://creativecommons.org/licenses/by/4.0/"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def resolve(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def test_pinned_connection(monkeypatch):
    def connect(address, *args, **kwargs):
        assert address == ("93.184.216.34", 443)
        raise ConnectionRefusedError("fixture refused")

    monkeypatch.setattr(socket, "create_connection", connect)
    connector = UserURLConnector()
    (hit,) = connector.search(Lead(id="fixture", kind="url", value="https://video.test/file"))
    with pytest.raises(httpx.ConnectError, match="fixture refused"):
        connector.fetch(hit)


def test_local_checks_path_again(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    video = root / "Beach day.mp4"
    video.write_bytes(b"fixture")
    connector = LocalCorpusConnector(root, {video.name: CC})
    (hit,) = connector.search(QUERY)
    assert hit.licence == CC
    outside = video.rename(tmp_path / video.name)
    video.symlink_to(outside)
    assert connector.fetch(hit) is None
    assert connector.search(QUERY) == []


def test_archive_cache_and_file_selection(monkeypatch):
    paths = []

    def respond(self, request):
        paths.append(request.url.path)
        if request.url.path == "/advancedsearch.php":
            doc = {"identifier": "fixture", "mediatype": "movies", "licenseurl": CC}
            return httpx.Response(200, json={"response": {"docs": [doc]}})
        if request.url.path == "/metadata/fixture":
            return httpx.Response(
                200,
                json={
                    "metadata": {"licenseurl": CC},
                    "files": [
                        {"name": "hidden.webm", "private": True},
                        {"name": "notes.txt"},
                        {"name": "beach.mp4"},
                    ],
                },
            )
        assert request.url.path == "/download/fixture/beach.mp4"
        return httpx.Response(200, content=b"fixture media")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    connector = InternetArchiveConnector()
    (hit,) = connector.search(QUERY)
    hit.licence = None
    assert connector.fetch(hit) is None
    (cached,) = connector.search(QUERY)
    assert cached.licence == CC
    assert paths == ["/advancedsearch.php"]
    path = connector.fetch(cached)
    try:
        assert path.read_bytes() == b"fixture media"
    finally:
        path.unlink()


def test_commons_blocks_offsite_redirect(monkeypatch):
    def respond(self, request):
        if request.url.host == "commons.wikimedia.org":
            info = {
                "url": "https://upload.wikimedia.org/fixture.webm",
                "mime": "video/webm",
                "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}},
            }
            page = {"title": "Fixture beach", "imageinfo": [info]}
            return httpx.Response(200, json={"query": {"pages": {"1": page}}})
        assert request.url.host == "upload.wikimedia.org"
        return httpx.Response(302, headers={"Location": "https://other.test/video"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    connector = WikimediaCommonsConnector()
    (hit,) = connector.search(QUERY)
    assert hit.licence == "CC BY 4.0"
    with pytest.raises(PermissionError, match="off-provider"):
        connector.fetch(hit)


def test_failed_calls_count_and_policy_is_defensive(monkeypatch):
    def respond(self, request):
        assert "fixture-key" not in str(request.url)
        return httpx.Response(503)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    connector = YouTubeConnector(api_key="fixture-key")
    limit = connector.policy.daily_quota
    connector.policy.daily_quota = None
    for _ in range(limit):
        with pytest.raises(httpx.HTTPStatusError):
            connector.search(QUERY)
    with pytest.raises(RuntimeError, match="quota"):
        connector.search(QUERY)
