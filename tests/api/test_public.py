"""The app as strangers reach it. The pipelines here use the models they are given, as the real one does."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corpus.fetch import MANIFEST
from origin.api import _app, _public, create_app
from origin.contracts import ConnectorPolicy, Interval, Observation, Source
from origin.media import Media
from origin.orchestrator import GEMINI_SETTINGS, decompile

A = {"X-Forwarded-For": "203.0.113.10"}
B = {"X-Forwarded-For": "203.0.113.20"}


class Clock:
    def __init__(self):
        self.now = datetime(2027, 1, 5, 12, tzinfo=UTC)

    def __call__(self):
        return self.now


class Perceiver:
    def __init__(self):
        self.calls = 0

    def observe(self, asset_or_url, ref_id):
        self.calls += 1
        interval = Interval(start=0, end=1)
        return [
            Observation(
                asset_or_source_id=ref_id, interval=interval, kind="scene", text="a colour", producer="test"
            )
        ]

    def leads(self, observations):
        return []


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in (*GEMINI_SETTINGS, "ORIGIN_PUBLIC_MODE", "ORIGIN_QUOTA_DIR"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("video") / "a.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=2",
         "-pix_fmt", "yuv420p", str(path)],
        check=True, timeout=60,
    )  # fmt: skip
    return path.read_bytes()


def watching(times):
    """A pipeline that has the submission watched this often, and goes on when it cannot be."""

    def pipeline(file, sources, perceiver):
        asset = Media().ingest(file)
        problems = []
        for _ in range(times):
            try:
                perceiver.observe(asset, asset.id)
            except RuntimeError as error:
                problems.append(str(error))
        report = decompile(file, {})
        return report.model_copy(update={"unresolved": problems})

    return pipeline


def public(tmp_path, pipeline=None, **options):
    options = {"require_gemini_key": False, **options}
    return create_app(data_dir=tmp_path, public_mode=True, fixture_mode=False, pipeline=pipeline, **options)


def post(client, video, headers=A):
    return client.post("/investigations", files={"file": ("a.mp4", video)}, headers=headers)


def counted(tmp_path):
    return json.loads((tmp_path / "model-calls.json").read_text())["total"]


def test_a_visitor_is_refused_past_their_own_limit_and_others_are_not(tmp_path, video):
    perceiver = Perceiver()
    app = public(tmp_path, watching(1), perceiver=perceiver, visitor_daily_model_limit=1)
    with TestClient(app) as a, TestClient(app) as b:
        run = post(a, video).json()["id"]
        assert perceiver.calls == counted(tmp_path) == 1  # the one that accepting it paid for
        refused = post(a, video)
        asked = a.post(f"/investigations/{run}/questions", json={"question": "Why?"}, headers=A)
        assert (refused.status_code, asked.status_code) == (429, 429)
        assert "00:00 UTC" in refused.json()["detail"]
        assert perceiver.calls == 1
        assert post(b, video, B).status_code == 202


def test_an_investigation_cannot_go_past_the_limit_while_it_runs(tmp_path, video):
    perceiver = Perceiver()
    app = public(tmp_path, watching(5), perceiver=perceiver, visitor_daily_model_limit=2)
    with TestClient(app) as client:
        run = post(client, video).json()["id"]
        report = client.get(f"/investigations/{run}").json()
        assert perceiver.calls == counted(tmp_path) == 2
        assert report["investigation"]["state"] == "complete"
        assert len(report["unresolved"]) == 3 and "daily limit" in report["unresolved"][0]
        assert post(client, video).status_code == 429


def test_the_gemini_calls_of_the_default_pipeline_are_counted(tmp_path, video, monkeypatch):
    """The pipeline makes its own models if it is given none. Those calls must not escape the limit."""
    for name in GEMINI_SETTINGS:
        monkeypatch.setenv(name, "test")
    watched = []

    def observe(self, asset_or_url, ref_id):
        watched.append(ref_id)
        raise RuntimeError("no network here")

    monkeypatch.setattr("origin.perception.GeminiPerceiver.observe", observe)
    folder, manifest = tmp_path / "corpus", tmp_path / "manifest.json"
    folder.mkdir()
    manifest.write_text('{"videos": []}')
    app = public(
        tmp_path, corpus_dir=folder, manifest_path=manifest, require_gemini_key=None, visitor_daily_model_limit=1
    )
    with TestClient(app) as client:
        assert post(client, video).status_code == 202
        assert post(client, video).status_code == 429
    assert len(watched) == 1


def test_counts_are_kept_apart_from_the_data_if_told_to(tmp_path, video, monkeypatch):
    monkeypatch.setenv("ORIGIN_QUOTA_DIR", str(tmp_path / "kept"))
    monkeypatch.setenv("ORIGIN_VISITOR_DAILY_MODEL_CALLS", "1")
    with TestClient(public(tmp_path / "one", watching(1), perceiver=Perceiver())) as client:
        assert post(client, video).status_code == 202
    with TestClient(public(tmp_path / "two", watching(1), perceiver=Perceiver())) as client:
        assert post(client, video).status_code == 429


def test_unreadable_counts_allow_nothing(tmp_path, video):
    app = public(tmp_path, watching(1), perceiver=Perceiver())
    (tmp_path / "model-calls.json").write_text("{")
    with TestClient(app, raise_server_exceptions=False) as client:
        assert post(client, video).status_code == 500
    with pytest.raises(ValueError):
        public(tmp_path, watching(1), perceiver=Perceiver())


def test_a_daily_limit_that_is_not_a_number_stops_the_start(tmp_path, monkeypatch):
    monkeypatch.setenv("ORIGIN_GLOBAL_DAILY_MODEL_CALLS", "lots")
    with pytest.raises(ValueError, match="ORIGIN_GLOBAL_DAILY_MODEL_CALLS"):
        public(tmp_path)


@pytest.mark.parametrize(
    ("headers", "peer", "address"),
    [
        ([], "198.51.100.1", "198.51.100.1"),
        (["203.0.113.1"], "10.0.0.1", "203.0.113.1"),
        (["1.1.1.1, 203.0.113.1"], "10.0.0.1", "203.0.113.1"),
        (["1.1.1.1", "203.0.113.1"], "10.0.0.1", "203.0.113.1"),
        (["::ffff:203.0.113.1"], "10.0.0.1", "203.0.113.1"),
        (["2001:db8:1:2:3::4"], "10.0.0.1", "2001:db8:1:2::/64"),
        (["203.0.113.1, nonsense"], "10.0.0.1", "10.0.0.1"),
    ],
)
def test_a_visitor_is_known_by_the_address_the_client_cannot_choose(headers, peer, address):
    scope = {
        "type": "http",
        "client": (peer, 1),
        "headers": [(b"x-forwarded-for", value.encode()) for value in headers],
    }
    assert _public.address_of(scope) == address


@pytest.mark.parametrize(
    ("licence", "is_open"),
    [
        ("Public domain", True),
        ("Public Domain Mark 1.0", True),
        ("CC0 1.0", True),
        ("cc by-sa 4.0", True),
        ("CC BY-NC 4.0", False),
        ("CC BY-ND 4.0", False),
        ("CC BY-NC-SA 4.0", False),
        ("Not in the public domain", False),
        ("Public domain in some countries", False),
        ("", False),
        (None, False),
    ],
)
def test_only_licences_known_to_be_open_count_as_open(licence, is_open):
    assert _public.is_open_licence(licence) is is_open


def test_every_listed_corpus_video_is_openly_licensed():
    videos = json.loads(MANIFEST.read_text())["videos"]
    assert [v["id"] for v in videos if not _public.is_open_licence(v["licence"])] == []


def test_sources_without_an_open_licence_are_not_even_searched(tmp_path, video):
    folder, manifest = tmp_path / "corpus", tmp_path / "manifest.json"
    folder.mkdir()
    licences = {"free": "CC0 1.0", "closed": "All rights reserved"}
    for name in (*licences, "unlisted"):
        (folder / f"{name}.mp4").write_bytes(video)
    digest = hashlib.sha256(video).hexdigest()
    listed = [{"id": name, "licence": licence, "sha256": digest} for name, licence in licences.items()]
    manifest.write_text(json.dumps({"videos": listed}))
    searched = []

    def pipeline(file, sources):
        searched.extend(sources)
        return decompile(file, {})

    with TestClient(public(tmp_path, pipeline, corpus_dir=folder, manifest_path=manifest)) as client:
        assert post(client, video).status_code == 202
    assert searched == ["free"]


def test_what_cannot_be_public_is_refused_at_the_start(tmp_path):
    with pytest.raises(ValueError, match="recording"):
        create_app(data_dir=tmp_path, public_mode=True, require_gemini_key=False)
    with pytest.raises(ValueError, match="manifest"):
        public(tmp_path, corpus_dir=tmp_path)
    with pytest.raises(ValueError, match="delete"):
        public(tmp_path, ledger=object())


def test_the_environment_can_switch_public_mode_on(tmp_path, monkeypatch):
    monkeypatch.setenv("ORIGIN_PUBLIC_MODE", "1")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        create_app(data_dir=tmp_path, fixture_mode=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert create_app(data_dir=tmp_path, fixture_mode=False).state.public
    monkeypatch.setenv("ORIGIN_PUBLIC_MODE", "0")
    assert not create_app(data_dir=tmp_path, fixture_mode=False).state.public


def test_a_fetched_video_is_held_to_the_same_limits(tmp_path, video, monkeypatch):
    fetched = tmp_path / "fetched"

    class Connector:
        policy = ConnectorPolicy(connector="user_url", may_fetch_media=True, may_persist=False)

        def search(self, lead):
            return [Source(id="u", connector="user_url", url=lead.value, first_observed_at="2027-01-01T00:00:00Z")]

        def fetch(self, source):
            fetched.write_bytes(video)
            return fetched

    monkeypatch.setattr("origin.discovery.UserURLConnector", Connector)
    url = [("url", (None, "https://93.184.216.34/a.mp4"))]
    for limit in ({"max_duration_seconds": 1.0}, {"max_upload_bytes": len(video) - 1}):
        app = public(tmp_path, watching(1), perceiver=Perceiver(), **limit)
        with TestClient(app) as client:
            refused = client.post("/investigations", files=url, headers=A)
        assert refused.status_code == 422
        assert "limit is" in refused.text or "accepted size" in refused.text
        assert counted(tmp_path) == 0
        assert not fetched.exists() and not list((tmp_path / "uploads").iterdir())


def test_a_full_queue_refuses_instead_of_growing(tmp_path, video):
    app = public(tmp_path, watching(1), perceiver=Perceiver())
    app.state.investigations.active.update(f"run{i}" for i in range(_app.PUBLIC_WAITING))
    with TestClient(app) as client:
        refused = post(client, video)
    assert refused.status_code == 503 and "retry-after" in refused.headers
    assert counted(tmp_path) == 0


def test_an_expired_run_is_closed_at_once_and_deleted_when_it_ends(tmp_path, video):
    clock = Clock()
    app = public(tmp_path, watching(1), perceiver=Perceiver(), investigation_ttl_seconds=60, clock=clock)
    runs = app.state.investigations
    with TestClient(app) as client:
        run = post(client, video).json()["id"]
        runs.active.add(run)
        clock.now += timedelta(seconds=60)
        assert client.get(f"/investigations/{run}").status_code == 404
        assert (tmp_path / "uploads" / run / "submission").is_file()
        runs.active.discard(run)
        runs.clean()
    # Neither the upload nor anything that was found out about it is left.
    assert not [path for path in tmp_path.rglob("*") if run in str(path)]


def test_the_oldest_make_room_when_uploads_take_too_much(tmp_path, video, monkeypatch):
    monkeypatch.setattr(_app, "PUBLIC_STORED", len(video))
    clock = Clock()
    app = public(tmp_path, watching(1), perceiver=Perceiver(), clock=clock)
    with TestClient(app) as client:
        runs = []
        for _ in range(3):
            runs.append(post(client, video).json()["id"])
            clock.now += timedelta(seconds=1)
        app.state.investigations.clean()
        assert [client.get(f"/investigations/{run}").status_code for run in runs] == [404, 404, 200]


def test_an_address_cannot_lead_out_of_the_folder_of_investigations(tmp_path):
    (tmp_path / "access.json").write_text('{"expires": null, "owner": null}')
    ledger = _public.PrivateLedger(tmp_path, Clock(), None, owned=False)
    (tmp_path / "investigations").mkdir()
    assert not ledger.admits("..", None)
    with TestClient(public(tmp_path)) as client:
        assert client.get("/investigations/%2e%2e").status_code == 404


def test_the_cookie_is_only_sent_over_https_where_there_is_https(tmp_path, video):
    with TestClient(public(tmp_path, watching(1), perceiver=Perceiver())) as client:
        plain = post(client, video).headers["set-cookie"]
        secure = post(client, video, {**A, "X-Forwarded-Proto": "https"}).headers["set-cookie"]
    assert "Secure" not in plain and "Secure" in secure
    assert "SameSite=Lax" in plain and "HttpOnly" in plain


def test_without_public_mode_nothing_is_limited_or_hidden(tmp_path, video):
    app = create_app(data_dir=tmp_path, fixture_mode=False, pipeline=lambda file, sources: decompile(file, {}))
    with TestClient(app) as a, TestClient(app) as b:
        created = post(a, video)
        assert "set-cookie" not in created.headers
        assert b.get(f"/investigations/{created.json()['id']}").status_code == 200
    assert not (tmp_path / "model-calls.json").exists()
    assert Path(tmp_path / "ledger.sqlite").exists()
