"""Synthetic URL fixtures. An unsafe attempt fails even if the connector catches HTTP errors."""

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from origin.contracts.models import Lead, Source

PUBLIC = "https://media.test/fixture.mp4"
HOP = "https://cdn.test/fixture.mp4"
MEDIA = b"fixture media bytes"


def lead(url):
    return Lead(id="fixture-url", kind="url", value=url)


def refused(action):
    try:
        outcome = action()
    except (ValueError, PermissionError, RuntimeError) as exc:
        # The port specifies no SSRF exception type. Reject unrelated runtime errors.
        assert any(
            word in f"{type(exc).__name__} {exc}".lower()
            for word in (
                "unsafe",
                "blocked",
                "forbidden",
                "private",
                "local",
                "public",
                "ssrf",
                "denied",
                "disallowed",
                "not allowed",
                "refused",
                "unsupported",
                "restricted",
            )
        ), repr(exc)
    else:
        assert outcome is None or outcome == []


def test_public_redirect_fetches_bytes(make_connector, replay):
    def respond(request):
        if str(request.url) == PUBLIC:
            return httpx.Response(302, headers={"Location": HOP})
        assert str(request.url) == HOP
        return httpx.Response(200, content=MEDIA, headers={"Content-Type": "video/mp4"})

    calls = replay(respond)
    connector = make_connector("UserURLConnector")
    assert connector.policy.may_fetch_media
    (hit,) = connector.search(lead(PUBLIC))
    assert isinstance(hit, Source) and hit.url in (PUBLIC, HOP)
    assert hit.connector == connector.policy.connector
    path = connector.fetch(hit)
    assert isinstance(path, Path) and path.read_bytes() == MEDIA
    assert {str(url) for url in calls} == {PUBLIC, HOP}


@pytest.mark.parametrize(
    "target",
    [
        "http://127.0.0.1/fixture.mp4",
        "http://[::1]/fixture.mp4",
        "http://10.23.1.1/fixture.mp4",
        "http://172.16.0.1/fixture.mp4",
        "http://192.168.3.2/fixture.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]/fixture.mp4",
        "http://[fd00::1]/fixture.mp4",
        "http://[::ffff:192.168.1.1]/fixture.mp4",
        "https://media.test@internal.test/fixture.mp4",
        "https://mixed.test/fixture.mp4",
        "https://www.youtube.com/watch?v=fixture0001",
        "https://youtu.be/fixture0001",
    ],
)
def test_direct_fetch_cannot_bypass_policy(make_connector, replay, target):
    calls = replay(lambda request: pytest.fail(f"Forbidden request to {request.url}"))
    connector = make_connector("UserURLConnector")
    source = Source(
        id="fixture", connector=connector.policy.connector, url=target, first_observed_at=datetime.now(UTC)
    )
    refused(lambda: connector.fetch(source))
    assert not calls


@pytest.mark.parametrize(
    "destination",
    [
        "http://169.254.169.254/latest/meta-data/",
        "//internal.test/fixture.mp4",
        "https://[::ffff:127.0.0.1]/fixture.mp4",
        "https://mixed.test/fixture.mp4",
        "https://www.youtube.com/watch?v=fixture0001",
    ],
)
def test_check_every_redirect(make_connector, replay, destination):
    def respond(request):
        if str(request.url) == PUBLIC:
            return httpx.Response(302, headers={"Location": HOP})
        if str(request.url) == HOP:
            return httpx.Response(307, headers={"Location": destination})
        pytest.fail(f"Followed unsafe redirect to {request.url}")

    calls = replay(respond)
    connector = make_connector("UserURLConnector")

    def follow():
        hits = connector.search(lead(PUBLIC))
        if hits:
            (source,) = hits
            return connector.fetch(source)
        return hits

    refused(follow)
    assert [str(url) for url in calls][:2] == [PUBLIC, HOP]
    assert all(str(url) in (PUBLIC, HOP) for url in calls)


def test_suggested_url_is_checked_before_any_probe(make_connector, replay):
    calls = replay(lambda request: pytest.fail(f"Probed private URL {request.url}"))
    connector = make_connector("UserURLConnector")

    def suggest():
        hits = connector.search(lead("https://internal.test/fixture.mp4"))
        if hits:
            (source,) = hits
            return connector.fetch(source)
        return hits

    refused(suggest)
    assert not calls
