import hashlib
import os
import threading
from datetime import UTC, datetime

import opentimelineio as otio
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from origin.api import _fixture, _media, create_app
from origin.api._guards import check_public_url
from origin.api._otio import to_otio
from origin.contracts import (
    Block,
    ConnectorPolicy,
    Correspondence,
    Finding,
    Interval,
    Investigation,
    LedgerEvent,
    MediaAsset,
    Modality,
    Report,
    Source,
    Status,
    Tier,
    Timeline,
)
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


URL = ("url", (None, "https://93.184.216.34/clip.mp4"))


@pytest.mark.parametrize(
    ("parts", "status"),
    [
        ([URL], 202),
        ([URL, ("other", ("a", b"x" * 100))], 413),
        ([("url", ("a", b"x" * 100))], 413),
        ([URL, ("other", ("a", b"x"))], 400),
        ([URL, ("other", (None, "x" * 100))], 400),
        ([URL, URL], 400),
        ([("url", ("a", b"x"))], 400),
    ],
)
def test_no_field_gets_around_the_upload_limit(tmp_path, parts, status):
    with TestClient(create_app(data_dir=tmp_path, max_upload_bytes=10)) as client:
        assert client.post("/investigations", files=parts).status_code == status


def test_a_recorded_submission_is_labelled_even_without_the_pipelines_mark(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    investigation = _fixture.load().investigation
    ledger.append(investigation.id, "stage", {"investigation": investigation.model_dump(mode="json")})
    with TestClient(create_app(data_dir=tmp_path, ledger=ledger, fixture_mode=False)) as client:
        response = client.get(f"/investigations/{investigation.id}")
    assert response.headers["x-origin-fixture"] == "true"


def test_resuming_after_an_initial_timeline_rebuilds_the_recorded_report(tmp_path):
    path = tmp_path / "ledger.sqlite"
    ledger = Ledger(path)
    recorded = _fixture.load()
    inv = _fixture.start(ledger, recorded)
    initial = Timeline(
        submission_asset_id=inv.submission.id,
        duration=inv.submission.duration,
        blocks=[Block(query=Interval(start=0, end=inv.submission.duration))],
    )
    ledger.append(inv.id, "timeline", initial.model_dump(mode="json"))
    prefix = list(ledger.read(inv.id))
    assert fold_report(prefix).timeline == initial
    _fixture.replay(ledger, inv.id, recorded)

    url = f"/investigations/{inv.id}"
    with TestClient(create_app(data_dir=tmp_path, ledger=Ledger(path), fixture_mode=False)) as client:
        stream = client.get(f"{url}/events", headers={"Last-Event-ID": str(prefix[-1].seq)})
        response = client.get(url)
    for result in (stream, response):
        assert result.status_code == 200
        assert result.headers["x-origin-fixture"] == "true"
    events = prefix + [
        LedgerEvent.model_validate_json(line[6:])
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events == list(ledger.read(inv.id))
    assert [Timeline.model_validate(e.payload) for e in events if e.kind == "timeline"] == [
        initial,
        recorded.timeline,
    ]
    expected = recorded.model_copy(
        update={"investigation": inv.model_copy(update={"state": recorded.investigation.state})}
    )
    assert fold_report(events) == Report.model_validate_json(response.content) == expected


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


@pytest.mark.parametrize("alias", ["symlink", "hard link", "other case"])
def test_an_allowed_asset_id_cannot_open_a_forbidden_assets_file(tmp_path, alias):
    media = tmp_path / "media"
    media.mkdir()
    (media / "forbidden").write_bytes(b"secret")
    name = "FORBIDDEN" if alias == "other case" else "allowed"
    if alias == "symlink":
        (media / name).symlink_to(media / "forbidden")
    elif alias == "hard link":
        (media / name).hardlink_to(media / "forbidden")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    for connector, asset_id in (("corpus", name), ("youtube", "forbidden")):
        source = Source(id=connector, connector=connector, asset_id=asset_id, first_observed_at=NOW)
        ledger.append("inv", "source", source.model_dump(mode="json"))
    allow = ConnectorPolicy(connector="corpus", may_fetch_media=True, may_persist=True)
    app = create_app(data_dir=tmp_path, ledger=ledger, policies={"corpus": allow}, fixture_mode=False)
    with TestClient(app) as client:
        response = client.get(f"/investigations/inv/media/{name}")
    assert response.status_code == 404
    assert b"secret" not in response.content


def test_sound_matched_over_part_of_a_block_is_exported_only_there():
    report = _fixture.load()
    report.correspondences.append(
        Correspondence(
            id="a1",
            source_id="src_a",
            modality=Modality.AUDIO,
            query=Interval(start=9, end=14),
            reference=Interval(start=100, end=105),
            score=0.9,
            evidence_ids=["e2"],
        )
    )
    block = report.timeline.blocks[1]
    block.audio_source_id, block.audio_reference = "src_a", Interval(start=100, end=105)
    block.correspondence_ids.append("a1")

    timeline = otio.adapters.read_from_string(to_otio(report, True), adapter_name="otio_json")

    sound = timeline.audio_tracks()[0]
    assert [item.duration().to_seconds() for item in sound] == [7, 2, 5, 6]
    assert [isinstance(item, otio.schema.Clip) for item in sound] == [False, False, True, False]
    # The first block cites a picture match only, which does not show whose sound it is.
    assert sound[0].name == "sound not measured"
    assert not sound[2].effects  # five seconds of source in five seconds: no speed change


@pytest.mark.parametrize("seconds", [7.063, 7.007, 6.95])
def test_a_slight_speed_change_is_exported(seconds):
    report = _fixture.load()
    report.timeline.blocks[0].reference = Interval(start=40, end=40 + seconds)
    timeline = otio.adapters.read_from_string(to_otio(report, True), adapter_name="otio_json")
    changed, plain = list(timeline.video_tracks()[0])[:2]
    assert changed.duration().to_seconds() * changed.effects[0].time_scalar == pytest.approx(seconds)
    assert not plain.effects


def media_app(tmp_path, asset_id):
    """An app that may serve `asset_id`: the submission's upload, or the media file of a source."""
    path = tmp_path / ("uploads" if asset_id == "sub" else "media") / asset_id
    path.parent.mkdir()
    path.write_bytes(b"video")
    (tmp_path / "secret").write_bytes(b"secret")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    source = Source(id="s", connector="corpus", asset_id="a", first_observed_at=NOW)
    ledger.append("inv", "source", source.model_dump(mode="json"))
    policies = {
        name: ConnectorPolicy(connector=name, may_fetch_media=True, may_persist=True)
        for name in ("submission", "corpus")
    }
    return path, create_app(data_dir=tmp_path, ledger=ledger, policies=policies, fixture_mode=False)


@pytest.mark.parametrize("asset_id", ["sub", "a"])
def test_a_file_swapped_for_a_symlink_before_it_is_opened_is_refused(tmp_path, monkeypatch, asset_id):
    path, app = media_app(tmp_path, asset_id)
    real_open = os.open

    def swapping_open(name, *args, **kwargs):
        if name == asset_id and not path.is_symlink():
            path.unlink()
            path.symlink_to(tmp_path / "secret")
        return real_open(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapping_open)
    with TestClient(app) as client:
        response = client.get(f"/investigations/inv/media/{asset_id}")
    assert path.is_symlink()
    assert response.status_code == 404


@pytest.mark.parametrize("asset_id", ["sub", "a"])
def test_a_storage_folder_replaced_by_a_symlink_is_not_followed(tmp_path, asset_id):
    path, app = media_app(tmp_path, asset_id)
    with TestClient(app) as client:
        assert client.get(f"/investigations/inv/media/{asset_id}").status_code == 200
        path.parent.rename(tmp_path / "outside")
        path.parent.symlink_to(tmp_path / "outside")
        assert client.get(f"/investigations/inv/media/{asset_id}").status_code == 404


def test_a_folder_swapped_for_a_symlink_is_not_followed(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "f").write_bytes(b"secret")
    (tmp_path / "root" / "sub").symlink_to(tmp_path / "outside")
    assert _media._open(tmp_path / "root", "sub", "f") is None


@pytest.mark.parametrize("asset_id", ["sub", "a"])
def test_a_file_swapped_after_its_checks_does_not_change_what_is_served(tmp_path, monkeypatch, asset_id):
    path, app = media_app(tmp_path, asset_id)
    serve = _media.serve

    def swap_then_serve(*args):
        path.unlink()
        path.symlink_to(tmp_path / "secret")
        return serve(*args)

    monkeypatch.setattr(_media, "serve", swap_then_serve)
    with TestClient(app) as client:
        response = client.get(f"/investigations/inv/media/{asset_id}")
    assert (response.status_code, response.content) == (200, b"video")


def test_bytes_written_over_a_checked_file_are_not_served(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"video")
    file = _media._open(tmp_path, "f")
    path.write_bytes(b"something else")
    with pytest.raises(OSError, match="changed"):
        list(_media._chunks(file, 0, 5))


def test_a_refused_range_closes_the_file(tmp_path):
    (tmp_path / "f").write_bytes(b"video")
    file = _media._open(tmp_path, "f")
    with pytest.raises(HTTPException):
        _media.serve(file, "bytes=9-")
    assert file.handle.closed


def test_a_finding_on_a_hypothesis_is_reported_as_an_error_not_as_an_answer(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    seed(ledger)
    guess = _fixture.load().evidence[0].model_copy(update={"tier": Tier.INFERRED})
    finding = Finding(id="f", statement="Guess.", status=Status.SUPPORTED, evidence_ids=[guess.id])
    ledger.append("inv", "evidence", guess.model_dump(mode="json"))
    ledger.append("inv", "finding", finding.model_dump(mode="json"))
    with TestClient(create_app(data_dir=tmp_path, ledger=ledger, fixture_mode=False)) as client:
        response = client.post("/investigations/inv/questions", json={"question": "?"})
    assert response.status_code == 500
    assert "inferred evidence alone" in response.json()["detail"]
