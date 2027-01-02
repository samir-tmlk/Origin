"""Acceptance tests for CloudVisionFrameConnector (T15).

All HTTP responses are synthetic labelled fixtures; no live API calls or credentials.
"""

import base64
import json
import logging
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from origin.contracts.models import ConnectorPolicy, Lead, Source

VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"

# Synthetic labelled Google Cloud Vision WEB_DETECTION fixture response.
VISION_FIXTURE_PAYLOAD = {
    "responses": [
        {
            "webDetection": {
                "pagesWithMatchingImages": [
                    {
                        "url": "https://news.example.com/articles/fixture-harbor-report",
                        "pageTitle": "Fixture Harbor Report",
                    }
                ],
                "fullMatchingImages": [
                    {"url": "https://images.example.com/full/fixture-frame-01.jpg"}
                ],
                "partialMatchingImages": [
                    {"url": "https://cdn.example.org/partial/fixture-frame-crop.png"}
                ],
            }
        }
    ]
}


def keyframe_lead(path: Path | str, lead_id: str = "lead-keyframe-1") -> Lead:
    return Lead(id=lead_id, kind="keyframe", value=str(path))


def vision_responder(payload=None):
    body = VISION_FIXTURE_PAYLOAD if payload is None else payload

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url.copy_with(query=None)) == VISION_ENDPOINT
        return httpx.Response(200, json=body)

    return respond


def assert_rejected(action):
    """Verify a disallowed keyframe input is rejected without an unrelated internal error."""
    try:
        outcome = action()
    except (ValueError, PermissionError, OSError) as exc:
        assert isinstance(exc, (ValueError, PermissionError, OSError))
    else:
        assert outcome == [], f"Expected rejection (exception or []), got {outcome!r}"


def test_cloud_vision_export_and_policy(make_connector, tmp_path):
    from origin import discovery

    assert hasattr(discovery, "CloudVisionFrameConnector")
    assert "CloudVisionFrameConnector" in getattr(discovery, "__all__", ())

    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    expected = ConnectorPolicy(
        connector="cloud_vision",
        may_fetch_media=False,
        may_persist=False,
        daily_quota=30,
    )
    policy = connector.policy
    assert isinstance(policy, ConnectorPolicy)
    assert policy == expected

    # Mutating the returned policy copy must not alter the connector's enforced policy.
    policy.may_fetch_media = True
    policy.may_persist = True
    policy.daily_quota = 9999
    assert connector.policy == expected


def test_cloud_vision_missing_api_key_refused(make_connector, tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        make_connector("CloudVisionFrameConnector", media_root=tmp_path)

    with pytest.raises(ValueError):
        make_connector("CloudVisionFrameConnector", media_root=tmp_path, api_key="")

    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "")
    with pytest.raises(ValueError):
        make_connector("CloudVisionFrameConnector", media_root=tmp_path)


def test_cloud_vision_invalid_media_root_refused(make_connector, tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises((ValueError, OSError)):
        make_connector("CloudVisionFrameConnector", media_root=missing, api_key="fixture-vision-key")

    regular_file = tmp_path / "not-a-dir.txt"
    regular_file.write_text("fixture")
    with pytest.raises((ValueError, NotADirectoryError, OSError)):
        make_connector(
            "CloudVisionFrameConnector",
            media_root=regular_file,
            api_key="fixture-vision-key",
        )


def test_cloud_vision_reads_api_key_from_env(make_connector, replay, make_keyframe, tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "fixture-env-vision-key")
    frame = make_keyframe(tmp_path / "frame.jpg")
    calls = replay(vision_responder({"responses": [{"webDetection": {}}]}))
    connector = make_connector("CloudVisionFrameConnector", media_root=tmp_path)
    assert connector.search(keyframe_lead(frame)) == []
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("speech_quote", "we never authorized that broadcast"),
        ("on_screen_text", "BREAKING NEWS"),
        ("event", "harbor fire"),
        ("entity", "Fixture Channel"),
        ("url", "https://example.com/frame.jpg"),
    ],
)
def test_cloud_vision_ignores_unrelated_lead_kinds(make_connector, replay, tmp_path, kind, value):
    calls = replay(lambda request: pytest.fail(f"Unexpected HTTP call for lead kind {kind}: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    lead = Lead(id=f"unrelated-{kind}", kind=kind, value=value)
    assert connector.search(lead) == []
    assert calls == []


def test_cloud_vision_blank_value_makes_no_request(make_connector, replay, tmp_path):
    calls = replay(lambda request: pytest.fail(f"Unexpected HTTP call for blank lead: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    assert connector.search(keyframe_lead("   \t ")) == []
    assert calls == []


@pytest.mark.parametrize("relpath", ["frame.jpg", "frame.jpeg", "nested/frame.png", "shots/frame.webp"])
def test_cloud_vision_sends_base64_web_detection_and_parses_sources(
    make_connector, replay, make_keyframe, tmp_path, relpath
):
    frame = make_keyframe(tmp_path / relpath)
    expected_bytes = frame.read_bytes()

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.scheme == "https"
        assert request.url.host == "vision.googleapis.com"
        assert request.url.path == "/v1/images:annotate"
        # Must never route through Gemini Search Grounding.
        assert "generativelanguage.googleapis.com" not in str(request.url)

        body = json.loads(request.content.decode("utf-8"))
        requests_list = body["requests"]
        assert isinstance(requests_list, list) and len(requests_list) == 1
        item = requests_list[0]
        decoded = base64.b64decode(item["image"]["content"], validate=True)
        assert decoded == expected_bytes
        feature_types = {f["type"] for f in item["features"]}
        assert "WEB_DETECTION" in feature_types
        return httpx.Response(200, json=VISION_FIXTURE_PAYLOAD)

    calls = replay(respond)
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    hits = connector.search(keyframe_lead(frame))

    assert len(calls) == 1
    assert all(isinstance(h, Source) for h in hits)
    by_url = {h.url: h for h in hits}
    assert set(by_url) == {
        "https://news.example.com/articles/fixture-harbor-report",
        "https://images.example.com/full/fixture-frame-01.jpg",
        "https://cdn.example.org/partial/fixture-frame-crop.png",
    }

    page_hit = by_url["https://news.example.com/articles/fixture-harbor-report"]
    if page_hit.title is not None:
        assert "Fixture Harbor Report" in page_hit.title

    for hit in hits:
        assert hit.connector == "cloud_vision"
        assert hit.published_at is None
        assert hit.published_at_basis is None
        assert hit.licence is None
        assert hit.asset_id is None
        assert isinstance(hit.first_observed_at, datetime)


def test_cloud_vision_skips_private_blocked_and_non_http_urls(
    make_connector, replay, make_keyframe, tmp_path
):
    frame = make_keyframe(tmp_path / "frame.png")
    mixed_payload = {
        "responses": [
            {
                "webDetection": {
                    "pagesWithMatchingImages": [
                        {"url": "https://news.example.com/public-story", "pageTitle": "Public Story"},
                        {"url": "http://127.0.0.1/admin", "pageTitle": "Loopback"},
                        {"url": "http://169.254.169.254/latest/meta-data/", "pageTitle": "Metadata"},
                        {"url": "https://internal.test/secret", "pageTitle": "Private DNS"},
                        {"url": "https://mixed.test/rebinding", "pageTitle": "Mixed DNS"},
                        {"url": "file:///etc/passwd", "pageTitle": "Local File"},
                        {"url": "javascript:alert(1)", "pageTitle": "XSS"},
                    ],
                    "fullMatchingImages": [
                        {"url": "https://images.example.com/public-full.jpg"},
                        {"url": "http://10.0.0.5/internal.jpg"},
                        {"url": "http://[::1]/ipv6-loopback.jpg"},
                        {"url": "http://[::ffff:192.168.1.1]/mapped.jpg"},
                        {"url": "https://user:pass@news.example.com/with-creds.jpg"},
                        {"url": "https://r1---sn.googlevideo.com/videoplayback"},
                    ],
                    "partialMatchingImages": [
                        {"url": "https://cdn.example.org/public-partial.webp"},
                        {"url": "http://[fe80::1]/link-local.jpg"},
                        {"url": "ftp://files.example.com/clip.jpg"},
                        {"url": "data:image/png;base64,AAAA"},
                    ],
                }
            }
        ]
    }
    calls = replay(vision_responder(mixed_payload))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    hits = connector.search(keyframe_lead(frame))

    assert len(calls) == 1
    assert {h.url for h in hits} == {
        "https://news.example.com/public-story",
        "https://images.example.com/public-full.jpg",
        "https://cdn.example.org/public-partial.webp",
    }


def test_cloud_vision_empty_detection_returns_empty_list(make_connector, replay, make_keyframe, tmp_path):
    frame = make_keyframe(tmp_path / "empty.jpg")
    calls = replay(vision_responder({"responses": [{}]}))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    assert connector.search(keyframe_lead(frame)) == []
    assert len(calls) == 1


def test_cloud_vision_fetch_always_returns_none(make_connector, replay, make_keyframe, tmp_path):
    frame = make_keyframe(tmp_path / "frame.jpg")
    calls = replay(vision_responder())
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    hits = connector.search(keyframe_lead(frame))
    assert hits
    assert len(calls) == 1

    assert connector.fetch(hits[0]) is None
    forged = Source(
        id="cloud_vision:forged",
        connector="cloud_vision",
        url="https://media.test/fixture.mp4",
        first_observed_at=datetime.now(UTC),
    )
    assert connector.fetch(forged) is None
    assert len(calls) == 1


def test_cloud_vision_rejects_path_traversal_and_outside_paths(
    make_connector, replay, make_keyframe, tmp_path
):
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside = tmp_path / "outside"
    sibling_prefix = tmp_path / "media_evil"
    outside_img = make_keyframe(outside / "secret.jpg")
    sibling_img = make_keyframe(sibling_prefix / "secret.jpg")

    calls = replay(lambda request: pytest.fail(f"Must not call Vision API for disallowed path: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=media_root,
        api_key="fixture-vision-key",
    )

    bad_paths = [
        f"{media_root}/../outside/secret.jpg",
        "../outside/secret.jpg",
        str(outside_img),
        str(sibling_img),
    ]
    for bad in bad_paths:
        assert_rejected(lambda target=bad: connector.search(keyframe_lead(target)))
    assert calls == []


def test_cloud_vision_rejects_symlinks(make_connector, replay, make_keyframe, tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside = tmp_path / "outside"
    outside_img = make_keyframe(outside / "secret.jpg")
    inside_img = make_keyframe(media_root / "real.jpg")

    link_outside = media_root / "escape.jpg"
    link_outside.symlink_to(outside_img)

    link_inside = media_root / "internal_link.jpg"
    link_inside.symlink_to(inside_img)

    link_dir = media_root / "linked_dir"
    link_dir.symlink_to(outside, target_is_directory=True)

    calls = replay(lambda request: pytest.fail(f"Must not call Vision API for symlink: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=media_root,
        api_key="fixture-vision-key",
    )

    for target in (link_outside, link_inside, link_dir / "secret.jpg"):
        assert_rejected(lambda path=target: connector.search(keyframe_lead(path)))
    assert calls == []


@pytest.mark.parametrize(
    "filename",
    ["notes.txt", "clip.mp4", "vector.svg", "data.json", "anim.gif", "noext", "fake.jpg.txt"],
)
def test_cloud_vision_rejects_non_image_files(make_connector, replay, tmp_path, filename):
    target = tmp_path / filename
    target.write_bytes(b"not an allowed keyframe image")

    calls = replay(lambda request: pytest.fail(f"Must not call Vision API for {filename}: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    assert_rejected(lambda: connector.search(keyframe_lead(target)))
    assert calls == []


def test_cloud_vision_rejects_directory_and_missing_file(make_connector, replay, tmp_path):
    fake_dir = tmp_path / "dir.jpg"
    fake_dir.mkdir()
    missing = tmp_path / "missing.jpg"

    calls = replay(lambda request: pytest.fail(f"Must not call Vision API: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    assert_rejected(lambda: connector.search(keyframe_lead(fake_dir)))
    assert_rejected(lambda: connector.search(keyframe_lead(missing)))
    assert calls == []


def test_cloud_vision_rejects_oversized_frame_before_reading(make_connector, replay, tmp_path):
    # Exact 4 MiB + 1 byte boundary.
    just_over = tmp_path / "just_over.jpg"
    with just_over.open("wb") as f:
        f.truncate(4 * 1024 * 1024 + 1)

    # 20 MiB sparse file to verify rejection happens before reading file bytes into memory.
    huge_sparse = tmp_path / "huge_sparse.jpg"
    with huge_sparse.open("wb") as f:
        f.truncate(20 * 1024 * 1024)

    calls = replay(lambda request: pytest.fail(f"Must not call Vision API for oversized file: {request.url}"))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )

    assert_rejected(lambda: connector.search(keyframe_lead(just_over)))

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        assert_rejected(lambda: connector.search(keyframe_lead(huge_sparse)))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert peak_bytes < 4 * 1024 * 1024, f"Oversized frame appears to have been read ({peak_bytes} bytes)"
    assert calls == []


def test_cloud_vision_daily_quota_enforced_before_http_call(
    make_connector, replay, make_keyframe, tmp_path
):
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside_img = make_keyframe(tmp_path / "outside" / "secret.jpg")
    oversized = media_root / "too_big.jpg"
    with oversized.open("wb") as f:
        f.truncate(4 * 1024 * 1024 + 1)

    calls = replay(vision_responder({"responses": [{"webDetection": {}}]}))
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=media_root,
        api_key="fixture-vision-key",
    )
    limit = connector.policy.daily_quota
    assert limit == 30

    # Rejected inputs and unrelated leads must not consume quota.
    assert connector.search(Lead(id="ignore", kind="speech_quote", value="quote")) == []
    assert_rejected(lambda: connector.search(keyframe_lead(outside_img)))
    assert_rejected(lambda: connector.search(keyframe_lead(oversized)))
    assert len(calls) == 0

    for i in range(limit):
        frame = make_keyframe(media_root / f"frame_{i:02d}.jpg")
        assert connector.search(keyframe_lead(frame, lead_id=f"kf-{i}")) == []
    assert len(calls) == limit

    extra_frame = make_keyframe(media_root / "frame_over.jpg")
    with pytest.raises(Exception, match=r"(?i)quota|limit|budget"):
        connector.search(keyframe_lead(extra_frame, lead_id="kf-over"))
    assert len(calls) == limit


def test_cloud_vision_upstream_error_reported_without_leaking_api_key(
    make_connector, replay, make_keyframe, tmp_path, caplog
):
    secret = "fixture-secret-vision-key-98765"
    frame = make_keyframe(tmp_path / "frame.jpg")
    calls = replay(
        lambda request: httpx.Response(403, json={"error": {"code": 403, "message": "fixture denied"}})
    )
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key=secret,
    )

    with caplog.at_level(logging.DEBUG), pytest.raises((RuntimeError, httpx.HTTPError, ValueError)) as exc_info:
        connector.search(keyframe_lead(frame))

    assert len(calls) == 1
    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value)
    assert secret not in caplog.text


def test_cloud_vision_per_response_error_reported(make_connector, replay, make_keyframe, tmp_path):
    frame = make_keyframe(tmp_path / "frame.jpg")
    calls = replay(
        vision_responder(
            {"responses": [{"error": {"code": 7, "message": "fixture permission denied"}}]}
        )
    )
    connector = make_connector(
        "CloudVisionFrameConnector",
        media_root=tmp_path,
        api_key="fixture-vision-key",
    )
    with pytest.raises((RuntimeError, httpx.HTTPError, ValueError)):
        connector.search(keyframe_lead(frame))
    assert len(calls) == 1
