import hashlib
import threading
from datetime import UTC, datetime

import opentimelineio as otio
import pytest
from fastapi.testclient import TestClient

from origin.api import _fixture, create_app
from origin.api._guards import check_public_url
from origin.api._otio import to_otio
from origin.contracts import ConnectorPolicy, Finding, Investigation, MediaAsset, Source, Status
from origin.ledger import Ledger, fold_report

NOW = datetime(2027, 1, 1, tzinfo=UTC)


def seed(ledger, path="uploads/sub", content=b"video"):
    digest = hashlib.sha256(content).hexdigest()
    investigation = Investigation(
        id="inv",
        submission=MediaAsset(id="sub", path=path, duration=1.0, sha256=digest),
        state="running",
        created_at=NOW,
    )
    ledger.append("inv", "stage", {"investigation": investigation.model_dump(mode="json")})


@pytest.mark.parametrize(
    "url",
    [
        "http://[::ffff:127.0.0.1]/a",
        "http://[64:ff9b::a00:1]/a",
        "http://2130706433/a",
        "http://0.0.0.0/a",
        "http://224.0.0.1/a",
        "http://93.184.216.34\\@127.0.0.1/a",
        "http://93.184.216.34:99999/a",
    ],
)
def test_disguised_local_addresses_are_refused(url):
    with pytest.raises(ValueError):
        check_public_url(url)


def test_without_a_pipeline_a_submission_fails_unlabelled(tmp_path):
    with TestClient(create_app(data_dir=tmp_path, fixture_mode=False)) as client:
        response = client.post("/investigations", files={"file": ("a.mp4", b"abc")})
    assert response.status_code == 503
    assert "x-origin-fixture" not in response.headers


def test_oversized_body_is_refused_with_or_without_a_declared_length(tmp_path):
    app = create_app(data_dir=tmp_path, max_upload_bytes=10)
    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    head = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'

    def chunks():
        yield head
        for _ in range(20):
            yield b"x" * 8192

    with TestClient(app) as client:
        declared = client.post("/investigations", content=head + b"x" * 200_000, headers=headers)
        streamed = client.post("/investigations", content=chunks(), headers=headers)
    assert declared.status_code == 413
    assert streamed.status_code == 413


def test_the_event_stream_follows_a_run_until_it_ends(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    app = create_app(data_dir=tmp_path, ledger=ledger, fixture_mode=False, sse_idle_seconds=10)
    later = [
        threading.Timer(0.3, ledger.append, ("inv", "failure", {"component": "c", "message": "m"})),
        threading.Timer(0.6, ledger.append, ("inv", "stage", {"state": "complete"})),
    ]
    with TestClient(app) as client:
        for timer in later:
            timer.start()
        body = client.get("/investigations/inv/events").text
    # A failure does not end the stream; the run's own final state does.
    assert [line for line in body.splitlines() if line.startswith("id:")] == ["id: 0", "id: 1", "id: 2"]


@pytest.mark.parametrize(
    ("may_fetch", "may_persist", "status"), [(True, True, 200), (True, False, 403), (False, True, 403)]
)
def test_the_upload_is_served_only_under_a_submission_policy(tmp_path, may_fetch, may_persist, status):
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "sub").write_bytes(b"video")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    policy = ConnectorPolicy(connector="submission", may_fetch_media=may_fetch, may_persist=may_persist)
    app = create_app(data_dir=tmp_path, ledger=ledger, policies={"submission": policy}, fixture_mode=False)
    with TestClient(app) as client:
        assert client.get("/investigations/inv/media/sub").status_code == status


@pytest.mark.parametrize(
    ("path", "content", "status"),
    [
        ("media/sub", b"video", 200),  # the submission's own media file
        ("media/other", b"video", 404),  # another asset's file, whatever it holds
        ("media/sub", b"changed", 404),  # not the bytes that were submitted
        ("uploads/other", b"changed", 404),  # someone else's upload
    ],
)
def test_the_submission_policy_opens_only_the_submissions_own_file(tmp_path, path, content, status):
    (tmp_path / path).parent.mkdir()
    (tmp_path / path).write_bytes(content)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger, path=str(tmp_path / path))
    policy = ConnectorPolicy(connector="submission", may_fetch_media=True, may_persist=True)
    app = create_app(data_dir=tmp_path, ledger=ledger, policies={"submission": policy}, fixture_mode=False)
    with TestClient(app) as client:
        assert client.get("/investigations/inv/media/sub").status_code == status


def test_an_interpretation_is_labelled_in_an_answer(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    evidence = _fixture.load().evidence[0]
    ledger.append("inv", "evidence", evidence.model_dump(mode="json"))
    for ident, statement, interpretation in (("m", "Measured.", False), ("i", "Meaning\nchanged.", True)):
        finding = Finding(
            id=ident,
            statement=statement,
            status=Status.SUPPORTED,
            evidence_ids=[evidence.id],
            interpretation=interpretation,
        )
        ledger.append("inv", "finding", finding.model_dump(mode="json"))
    with TestClient(create_app(data_dir=tmp_path, ledger=ledger, fixture_mode=False)) as client:
        response = client.post("/investigations/inv/questions", json={"question": "?"})
    lines = response.json()["answer"].split("\n")
    assert "- Measured. (supported)" in lines
    assert "- [Interpretation by a model, not a measurement] Meaning changed. (supported)" in lines


@pytest.mark.parametrize(
    ("url", "kept"),
    [
        ("https://example.org/watch?v=1", True),
        ("file:///etc/passwd", False),
        ("//server/share/a.mp4", False),
        ("/Volumes/a.mp4", False),
        ("http://[broken", False),
    ],
)
def test_a_publication_url_never_becomes_export_media(url, kept):
    report = _fixture.load()
    report.sources[0].url = url
    timeline = otio.adapters.read_from_string(to_otio(report, True), adapter_name="otio_json")
    clips = list(timeline.find_clips())
    assert clips
    for clip in clips:
        assert isinstance(clip.media_reference, otio.schema.MissingReference)
        assert clip.metadata["origin"].get("publication_url") == (url if kept else None)


def test_an_asset_shared_with_a_forbidding_connector_is_refused(tmp_path):
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "a").write_bytes(b"video")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    for name in ("corpus", "youtube"):
        source = Source(id=name, connector=name, asset_id="a", first_observed_at=NOW)
        ledger.append("inv", "source", source.model_dump(mode="json"))
    allow = ConnectorPolicy(connector="corpus", may_fetch_media=True, may_persist=True)
    app = create_app(data_dir=tmp_path, ledger=ledger, policies={"corpus": allow}, fixture_mode=False)
    with TestClient(app) as client:
        assert client.get("/investigations/inv/media/a").status_code == 403


def test_a_replay_that_breaks_is_reported_as_failed(tmp_path):
    class Flaky(Ledger):
        def append(self, investigation_id, kind, payload):
            if kind == "timeline":
                raise OSError("disk full")
            return super().append(investigation_id, kind, payload)

    ledger = Flaky(tmp_path / "ledger.sqlite")
    recorded = _fixture.load()
    investigation = _fixture.start(ledger, recorded)
    _fixture.replay(ledger, investigation.id, recorded)

    report = fold_report(ledger.read(investigation.id))
    assert report.investigation.state == "failed"
    assert report.unresolved == ["fixture_pipeline failed: OSError"]
