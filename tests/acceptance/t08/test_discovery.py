"""Synthetic provider response fixtures. No live searches or captured credentials."""

from pathlib import Path

import httpx
import pytest

from origin.contracts.models import ConnectorPolicy, Lead, Source


def query(value="fixture harbor"):
    return Lead(id=value, kind="event", value=value)


def result(connector, lead):
    assert isinstance(connector.policy, ConnectorPolicy)
    hits = connector.search(lead)
    assert isinstance(hits, list)
    (source,) = hits
    assert isinstance(source, Source)
    assert source.id and source.connector == connector.policy.connector
    return source


def test_local_corpus(make_connector, tmp_path):
    path = tmp_path / "harbor.mp4"
    path.write_bytes(b"fixture local media")
    connector = make_connector("LocalCorpusConnector", root=tmp_path)
    assert connector.policy.may_fetch_media
    hit = result(connector, query("harbor"))
    media = connector.fetch(hit)
    assert isinstance(media, Path) and media.read_bytes() == path.read_bytes()


CC = "https://creativecommons.org/licenses/by/4.0/"
TITLE = "Fixture harbor"
COMMONS = {
    "query": {
        "pages": {
            "42": {
                "pageid": 42,
                "ns": 6,
                "title": f"File:{TITLE}.webm",
                "imageinfo": [
                    {
                        "url": "https://upload.wikimedia.org/fixture.webm",
                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Fixture_harbor.webm",
                        "mime": "video/webm",
                        "extmetadata": {
                            "LicenseShortName": {"value": "CC BY 4.0"},
                            "LicenseUrl": {"value": CC},
                        },
                    }
                ],
            }
        }
    }
}
ARCHIVE = {
    "response": {
        "numFound": 1,
        "start": 0,
        "docs": [
            {
                "identifier": "fixture-harbor",
                "title": TITLE,
                "mediatype": "movies",
                "licenseurl": CC,
            }
        ],
    }
}


@pytest.mark.parametrize(
    ("name", "host", "payload"),
    [
        ("WikimediaCommonsConnector", "commons.wikimedia.org", COMMONS),
        ("InternetArchiveConnector", "archive.org", ARCHIVE),
    ],
)
def test_open_search_preserves_licence_and_caches(make_connector, replay, name, host, payload):
    def respond(request):
        assert request.url.host == host
        assert any("harbor" in v for v in request.url.params.values())
        return httpx.Response(200, json=payload)

    calls = replay(respond)
    connector = make_connector(name)
    hit = result(connector, query())
    assert calls and TITLE in hit.title and hit.url
    assert hit.licence in {CC, "CC BY 4.0", "CC-BY-4.0"}
    count = len(calls)
    again = result(connector, query())
    assert again.url == hit.url and again.licence == hit.licence
    assert len(calls) == count


def youtube_response(request):
    url = request.url
    assert url.host in {"www.googleapis.com", "youtube.googleapis.com"}
    assert url.path == "/youtube/v3/search"
    assert request.method == "GET"
    return httpx.Response(
        200,
        json={
            "items": [
                {
                    "kind": "youtube#searchResult",
                    "id": {"kind": "youtube#video", "videoId": "fixture0001"},
                    "snippet": {"title": TITLE, "channelTitle": "Fixture channel"},
                }
            ]
        },
    )


def test_youtube_search_only(make_connector, replay):
    calls = replay(youtube_response)
    connector = make_connector("YouTubeConnector", api_key="fixture")
    hit = result(connector, query())
    assert len(calls) == 1 and calls[0].params["q"] == query().value
    assert hit.title == TITLE and "fixture0001" in hit.url
    assert hit.asset_id is None
    assert not connector.policy.may_fetch_media
    assert connector.fetch(hit) is None
    forged = hit.model_copy(update={"url": "https://media.test/fixture.mp4"})
    assert connector.fetch(forged) is None
    assert len(calls) == 1


def test_daily_limit_precedes_request(make_connector, replay):
    calls = replay(youtube_response)
    connector = make_connector("YouTubeConnector", api_key="fixture")
    limit = connector.policy.daily_quota
    assert limit is not None and 0 < limit <= 100
    for i in range(limit):
        result(connector, query(f"fixture {i}"))
    assert len(calls) == limit
    with pytest.raises(Exception, match=r"(?i)quota|limit|budget"):
        connector.search(query("another distinct fixture"))
    assert len(calls) == limit


def test_empty_search_is_not_a_failure_or_stale_hit(make_connector, replay):
    calls = replay(lambda request: httpx.Response(200, json={"items": []}))
    connector = make_connector("YouTubeConnector", api_key="fixture")
    assert connector.search(query()) == []
    assert len(calls) == 1


def test_upstream_failure_is_reported(make_connector, replay):
    calls = replay(lambda request: httpx.Response(403, json={"error": {"message": "fixture denied"}}))
    connector = make_connector("YouTubeConnector", api_key="fixture")
    with pytest.raises(Exception, match=r"(?i)403|denied|forbidden"):
        connector.search(query())
    assert calls
