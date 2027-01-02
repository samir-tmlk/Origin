"""Offline tests. Every HTTP response here is a synthetic fixture, not a recording of a real service."""

import json
import os
import socket
from base64 import b64decode
from io import BytesIO

import httpx
import pytest
from PIL import Image

from origin.contracts import Lead
from origin.discovery import CloudVisionFrameConnector, FilmotConnector, YouTubeConnector


def encode(format, size=(16, 16), color=(24, 96, 180)):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format=format)
    return buffer.getvalue()


JPEG = encode("JPEG")
OUTSIDE = encode("JPEG", color=(200, 0, 0))


@pytest.fixture
def replay(monkeypatch):
    def resolve(host, port, **kwargs):
        if host == b"gone.test":
            raise socket.gaierror(socket.EAI_NONAME, "fixture: no such host")
        if host == b"unavailable.test":
            raise socket.gaierror(socket.EAI_AGAIN, "fixture: temporary resolver failure")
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
        {"id": "FixtVid0002"},
        {"id": ["FixtVid0003"], "hits": [{"start": 1}]},
    ]
    replay({"result": videos})
    hits = FilmotConnector(api_key="fixture-key").search(quote_lead())
    watch = "https://www.youtube.com/watch?v=FixtVid0001"
    assert [hit.url for hit in hits] == [f"{watch}&t=12s", f"{watch}&t=300s"]
    assert {(hit.title, hit.published_at, hit.published_at_basis) for hit in hits} == {(None, None, None)}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "fixture notice"},
        {"result": None},
        {"result": {"id": "FixtVid0001"}},
        {"result": ["not a video"]},
        {"result": [{"id": "FixtVid0001", "hits": {"start": 1}}]},
        {"result": [{"id": "FixtVid0001", "hits": None}]},
    ],
)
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


class BrokenStream(httpx.SyncByteStream):
    def __iter__(self):
        raise httpx.ReadError("fixture cut off")


def refuse_connection():
    raise httpx.ConnectError("fixture refused")


FAILURES = {
    "forbidden": lambda: httpx.Response(403, json={}),
    "redirect": lambda: httpx.Response(302, headers={"Location": "/elsewhere"}),
    "connection": refuse_connection,
    "body": lambda: httpx.Response(200, stream=BrokenStream()),
}


@pytest.mark.parametrize("fail", FAILURES.values(), ids=FAILURES.keys())
@pytest.mark.parametrize("service", ["filmot", "vision", "youtube"])
def test_http_failures_do_not_carry_the_key(replay, tmp_path, monkeypatch, service, fail):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    connector, lead = {
        "filmot": (FilmotConnector("fixture-key"), quote_lead()),
        "vision": (CloudVisionFrameConnector(tmp_path, "fixture-key"), frame_lead("frame.jpg")),
        "youtube": (YouTubeConnector("fixture-key"), quote_lead()),
    }[service]
    sent = []

    def respond(self, request):
        sent.append("fixture-key" in request.headers.values())
        return fail()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    with pytest.raises(httpx.HTTPError) as caught:
        connector.search(lead)
    assert sent == [True]
    requests = [caught.value.request]
    if isinstance(caught.value, httpx.HTTPStatusError):
        requests += [caught.value.response.request, caught.value.response.next_request]
    for request in filter(None, requests):
        assert "fixture-key" not in str(request.headers.raw)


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


NOT_IMAGES = {
    "text": b"private notes",
    "jpeg signature": b"\xff\xd8\xff private notes",
    "png signature": b"\x89PNG\r\n\x1a\n private notes",
    "webp signature": b"RIFF\x10\x00\x00\x00WEBP private notes",
    "jpeg header only": JPEG[: JPEG.index(b"\xff\xda")] + b"private notes",
    "truncated png": encode("PNG", (64, 64))[:-40],
    "other format": encode("GIF"),
}


@pytest.mark.parametrize("content", NOT_IMAGES.values(), ids=NOT_IMAGES.keys())
def test_vision_does_not_send_a_file_that_only_looks_like_an_image(replay, tmp_path, content):
    (tmp_path / "notes.jpg").write_bytes(content)
    calls = replay({"responses": [{}]})
    with pytest.raises(ValueError, match="not a supported image"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("notes.jpg"))
    assert calls == []


def test_vision_refuses_an_image_too_large_to_decode(replay, tmp_path, monkeypatch):
    monkeypatch.setattr("origin.discovery._social._MAX_IMAGE_PIXELS", 16 * 16 - 1)
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    calls = replay({"responses": [{}]})
    with pytest.raises(ValueError, match="not a supported image"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("frame.jpg"))
    assert calls == []


def test_vision_refuses_a_named_pipe_without_waiting_on_it(replay, tmp_path):
    os.mkfifo(tmp_path / "pipe.jpg")
    calls = replay({"responses": [{}]})
    with pytest.raises(ValueError, match="regular file"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("pipe.jpg"))
    assert calls == []


@pytest.fixture
def swap(replay, tmp_path, monkeypatch):
    """Search for media/shots/frame.jpg, replacing `target` with a symlink just before `name` is opened."""
    for folder, content in (("media/shots", JPEG), ("outside/shots", OUTSIDE)):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "frame.jpg").write_bytes(content)
    calls = replay({"responses": [{}]})
    connector = CloudVisionFrameConnector(tmp_path / "media", api_key="fixture-key")
    real_open = os.open

    def run(target, name):
        swapped = []

        def racing_open(path, *args, **kwargs):
            if path == name and not swapped:
                swapped.append(path)
                victim = tmp_path / "media" / target
                victim.rename(tmp_path / "moved")
                victim.symlink_to(tmp_path / "outside" / target)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", racing_open)
        try:
            connector.search(frame_lead(tmp_path / "media/shots/frame.jpg"))
        finally:
            assert swapped
        return [b64decode(json.loads(c.content)["requests"][0]["image"]["content"]) for c in calls]

    run.calls = calls
    return run


@pytest.mark.parametrize(("target", "name"), [("shots/frame.jpg", "frame.jpg"), ("shots", "shots")])
def test_vision_refuses_a_symlink_swapped_in_during_the_read(swap, target, name):
    with pytest.raises(OSError):
        swap(target, name)
    assert swap.calls == []


@pytest.mark.parametrize(("target", "name"), [("shots", "frame.jpg"), ("", "shots")])
def test_vision_keeps_reading_the_folder_it_opened_when_that_is_replaced(swap, target, name):
    assert swap(target, name) == [JPEG]


def test_vision_closes_what_it_opens(replay, tmp_path, monkeypatch):
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots/frame.jpg").write_bytes(JPEG)
    (tmp_path / "shots/notes.jpg").write_bytes(b"private notes")
    replay({"responses": [{}]})
    opened, closed = [], []
    real_open, real_close = os.open, os.close

    def tracked_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def tracked_close(descriptor):
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "close", tracked_close)
    connector = CloudVisionFrameConnector(tmp_path, api_key="fixture-key")
    connector.search(frame_lead("shots/frame.jpg"))
    for name in ("shots/notes.jpg", "shots/missing.jpg"):
        with pytest.raises((ValueError, OSError)):
            connector.search(frame_lead(name))
    assert opened[0] not in closed
    del connector
    assert sorted(closed) == sorted(opened)


def test_vision_reports_temporary_dns_failure_for_a_matching_page(replay, tmp_path):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    pages = [{"url": "https://unavailable.test/"}]
    calls = replay({"responses": [{"webDetection": {"pagesWithMatchingImages": pages}}]})
    connector = CloudVisionFrameConnector(tmp_path, api_key="fixture-key")
    with pytest.raises(socket.gaierror) as error:
        connector.search(frame_lead("frame.jpg"))
    assert error.value.errno == socket.EAI_AGAIN
    assert len(calls) == 1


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


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"responses": []},
        {"responses": {}},
        {"responses": [{"webDetection": []}]},
        {"responses": [{"webDetection": {"pagesWithMatchingImages": {"url": "https://a.test/"}}}]},
        {"responses": [{"webDetection": {"fullMatchingImages": None}}]},
        {"responses": [{"webDetection": {"partialMatchingImages": ["https://a.test/"]}}]},
    ],
)
def test_vision_unexpected_response_is_a_failure_not_an_empty_result(replay, tmp_path, payload):
    (tmp_path / "frame.jpg").write_bytes(JPEG)
    replay(payload)
    with pytest.raises(RuntimeError, match="unexpected"):
        CloudVisionFrameConnector(tmp_path, api_key="fixture-key").search(frame_lead("frame.jpg"))
