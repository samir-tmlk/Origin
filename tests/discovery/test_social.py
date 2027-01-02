"""Offline tests. Every HTTP response here is a synthetic fixture, not a recording of a real service."""

import json
import socket

import httpx
import pytest

from origin.contracts import Lead
from origin.discovery import CloudVisionFrameConnector, FilmotConnector

JPEG = b"\xff\xd8\xff fixture"


@pytest.fixture
def replay(monkeypatch):
    def resolve(host, port, **kwargs):
        if host == b"gone.test":
            raise socket.gaierror("fixture: no such host")
        address = "10.0.0.1" if host == b"internal.test" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    def install(payload, status=200):
        calls = []

        def respond(self, request):
            request.read()
            calls.append(request)
            return httpx.Response(status, json=payload)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
        return calls

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    for name in ("FILMOT_API_KEY", "GOOGLE_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return install


def quote_lead(value="we never said that"):
    return Lead(id="fixture", kind="speech_quote", value=value)


def frame_lead(value):
    return Lead(id="fixture", kind="keyframe", value=str(value))


def test_filmot_searches_for_the_exact_phrase_with_the_key_in_a_header(replay):
    calls = replay({"result": []})
    connector = FilmotConnector(api_key="fixture-key")
    assert connector.search(quote_lead('he said "never & ever" | 100%')) == []
    (request,) = calls
    assert dict(request.url.params) == {"query": '"he said never & ever | 100%"'}
    assert request.headers["X-RapidAPI-Key"] == "fixture-key"
    assert "fixture-key" not in str(request.url)
    assert connector.search(quote_lead('""')) == []
    assert len(calls) == 1


def test_filmot_lists_each_second_once_and_skips_malformed_entries(replay):
    starts = [12.1, 12.9, 300, "40", True, None, -1]
    videos = [
        {"id": "FixtVid0001", "title": 7, "uploaddate": "soon", "hits": [{"start": s} for s in starts]},
        {"id": "FixtVid0002", "hits": None},
        {"id": ["FixtVid0003"], "hits": [{"start": 1}]},
        "not a video",
    ]
    replay({"result": videos})
    hits = FilmotConnector(api_key="fixture-key").search(quote_lead())
    watch = "https://www.youtube.com/watch?v=FixtVid0001"
    assert [hit.url for hit in hits] == [f"{watch}&t=12s", f"{watch}&t=300s"]
    assert {(hit.title, hit.published_at, hit.published_at_basis) for hit in hits} == {(None, None, None)}


@pytest.mark.parametrize("payload", [{}, {"message": "fixture notice"}, {"result": None}])
def test_filmot_unexpected_response_is_a_failure_not_an_empty_result(replay, payload):
    replay(payload)
    with pytest.raises(RuntimeError, match="unexpected"):
        FilmotConnector(api_key="fixture-key").search(quote_lead())


def test_failed_calls_use_up_the_quota(replay, tmp_path):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    calls = replay({}, status=503)
    connector = CloudVisionFrameConnector(tmp_path, api_key="fixture-key")
    for _ in range(connector.policy.daily_quota):
        with pytest.raises(httpx.HTTPStatusError):
            connector.search(frame_lead("frame.jpg"))
    with pytest.raises(RuntimeError, match="quota"):
        connector.search(frame_lead("frame.jpg"))
    assert len(calls) == connector.policy.daily_quota


def test_malformed_key_is_refused_without_being_quoted(replay, tmp_path):
    for build in (FilmotConnector, lambda api_key: CloudVisionFrameConnector(tmp_path, api_key)):
        with pytest.raises(ValueError, match="Malformed") as error:
            build(api_key="fixture\nsecret")
        assert "secret" not in str(error.value)
        with pytest.raises(ValueError, match="Missing"):
            build(api_key="  ")


def test_vision_accepts_a_root_behind_a_symlink_and_relative_paths(replay, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "frame.JPG").write_bytes(JPEG)
    root = tmp_path / "root"
    root.symlink_to(real, target_is_directory=True)
    calls = replay({"responses": [{}]})
    connector = CloudVisionFrameConnector(root, api_key="fixture-key")
    for value in (root / "frame.JPG", real / "frame.JPG", "frame.JPG"):
        assert connector.search(frame_lead(value)) == []
    assert len(calls) == 3
    for request in calls:
        assert request.headers["X-Goog-Api-Key"] == "fixture-key"
        assert "fixture-key" not in str(request.url)
        assert [f["type"] for f in json.loads(request.content)["requests"][0]["features"]] == ["WEB_DETECTION"]


def test_vision_does_not_send_a_file_that_only_has_an_image_name(replay, tmp_path):
    (tmp_path / "notes.jpg").write_bytes(b"private notes")
    calls = replay({"responses": [{}]})
    with pytest.raises(ValueError, match="not a supported image"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("notes.jpg"))
    assert calls == []


def test_vision_lists_youtube_pages_once_but_never_youtube_media(replay, tmp_path):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    watch = "https://www.youtube.com/watch?v=FixtVid0001"
    pages = [
        {"url": watch, "pageTitle": "<b>Harbor</b> &amp; report"},
        {"url": watch, "pageTitle": "Again"},
        {"url": "https://gone.test/"},
        {"url": "https://internal.test/"},
        {"url": "https://bad.test:port/"},
        {"url": None},
    ]
    images = [{"url": "https://r1.googlevideo.com/videoplayback"}]
    replay({"responses": [{"webDetection": {"pagesWithMatchingImages": pages, "fullMatchingImages": images}}]})
    connector = CloudVisionFrameConnector(tmp_path, api_key="fixture-key")
    (hit,) = connector.search(frame_lead("frame.jpg"))
    assert (hit.url, hit.title) == (watch, "Harbor & report")
    assert connector.fetch(hit) is None


@pytest.mark.parametrize("payload", [{}, {"responses": []}, {"responses": [{"webDetection": []}]}])
def test_vision_unexpected_response_is_a_failure_not_an_empty_result(replay, tmp_path, payload):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    replay(payload)
    with pytest.raises(RuntimeError, match="unexpected"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("frame.jpg"))
