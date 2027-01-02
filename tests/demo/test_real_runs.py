"""The API on a real pipeline: what is recorded, kept and served, and what happens when a part fails."""

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from origin.api import create_app
from origin.api._run import reason
from origin.contracts import Block, ConnectorPolicy, Interval, Source, Timeline
from origin.ledger import Ledger
from origin.orchestrator import decompile


def app(corpus, tmp_path, **options):
    folder, manifest = corpus
    return create_app(
        data_dir=tmp_path, corpus_dir=folder, manifest_path=manifest, fixture_mode=False, **options
    )


def upload(client, corpus, name="red", **fields):
    files = [("file", ("a.mp4", (corpus[0] / f"{name}.mp4").read_bytes()))]
    return client.post("/investigations", files=files + [(k, (None, v)) for k, v in fields.items()])


def test_an_unchecked_claim_is_reported_as_unchecked(corpus, tmp_path):
    with TestClient(app(corpus, tmp_path)) as client:
        told = upload(client, corpus, claim="Filmed yesterday.").json()["id"]
        plain = upload(client, corpus, claim="  ").json()["id"]
        told, plain = (client.get(f"/investigations/{i}").json()["unresolved"] for i in (told, plain))
    assert any("claim" in line for line in told)
    assert not any("claim" in line for line in plain)


def test_a_report_the_ledger_would_refuse_is_recorded_as_a_failure(corpus, tmp_path):
    def careless(file, sources):
        """Attributes the picture without any match."""
        report = decompile(file, {})
        whole = Interval(start=0, end=report.timeline.duration)
        block = Block(query=whole, source_id="red", reference=whole, correspondence_ids=["none"])
        report.timeline = Timeline(
            submission_asset_id=report.timeline.submission_asset_id, duration=whole.end, blocks=[block]
        )
        return report

    with TestClient(app(corpus, tmp_path, pipeline=careless)) as client:
        report = client.get(f"/investigations/{upload(client, corpus).json()['id']}").json()
    assert report["investigation"]["state"] == "failed"
    assert report["timeline"] is None
    assert "unknown correspondence" in report["unresolved"][0]


def test_a_failure_does_not_show_the_servers_folders():
    assert reason(ValueError("cannot read /srv/data/corpus/a.mp4")) == "ValueError: cannot read a.mp4"
    assert reason(ValueError("see https://example.org/a/b")) == "ValueError: see https://example.org/a/b"
    assert reason(TimeoutError()) == "TimeoutError"


def test_a_source_file_replaced_after_the_run_is_not_served(corpus, tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "red.mp4").write_bytes((corpus[0] / "red.mp4").read_bytes())
    with TestClient(app((folder, corpus[1]), tmp_path)) as client:
        run = upload(client, corpus, "blue").json()["id"]
        (asset,) = (s["asset_id"] for s in client.get(f"/investigations/{run}").json()["sources"])
        url = f"/investigations/{run}/media/{asset}"
        assert client.get(url).status_code == 200
        (folder / "red.mp4").write_bytes(b"something else")
        assert client.get(url).status_code == 404


def test_a_file_that_is_not_the_one_in_the_manifest_gets_no_credit(corpus, tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "red.mp4").write_bytes((corpus[0] / "blue.mp4").read_bytes())
    (folder / "unlisted.mp4").write_bytes((corpus[0] / "blue.mp4").read_bytes())
    with TestClient(app((folder, corpus[1]), tmp_path)) as client:
        run = upload(client, corpus).json()["id"]
        (source,) = client.get(f"/investigations/{run}").json()["sources"]
    assert (source["id"], source["licence"], source["title"]) == ("red", None, None)


def test_a_fetched_address_is_examined_and_not_kept(corpus, tmp_path, monkeypatch):
    fetched = tmp_path / "fetched"
    fetched.write_bytes((corpus[0] / "red.mp4").read_bytes())

    class Connector:
        policy = ConnectorPolicy(connector="user_url", may_fetch_media=True, may_persist=False)

        def search(self, lead):
            return [Source(id="u", connector="user_url", url=lead.value, first_observed_at="2027-01-01T00:00:00Z")]

        def fetch(self, source):
            return fetched

    monkeypatch.setattr("origin.discovery.UserURLConnector", Connector)
    with TestClient(app(corpus, tmp_path)) as client:
        posted = client.post("/investigations", files=[("url", (None, "https://93.184.216.34/a.mp4"))])
        assert posted.status_code == 202, posted.text
        run = posted.json()
        report = client.get(f"/investigations/{run['id']}").json()
        media = client.get(f"/investigations/{run['id']}/media/{run['submission']['id']}")
    assert {b["source_id"] for b in report["timeline"]["blocks"]} == {"red"}
    assert media.status_code == 404
    assert not fetched.exists() and not list((tmp_path / "uploads").iterdir())


def test_an_address_that_cannot_be_fetched_starts_nothing(corpus, tmp_path, monkeypatch):
    class Connector:
        policy = ConnectorPolicy(connector="user_url", may_fetch_media=True, may_persist=False)

        def search(self, lead):
            raise PermissionError("YouTube media is blocked")

    monkeypatch.setattr("origin.discovery.UserURLConnector", Connector)
    with TestClient(app(corpus, tmp_path)) as client:
        posted = client.post("/investigations", files=[("url", (None, "https://93.184.216.34/a"))])
    assert posted.status_code == 422
    assert "YouTube media is blocked" in posted.json()["detail"]
    assert not (tmp_path / "uploads").exists()


def test_a_recording_cannot_be_mixed_with_a_real_pipeline(corpus, tmp_path):
    with pytest.raises(ValueError, match="fixture_mode"):
        create_app(data_dir=tmp_path, corpus_dir=corpus[0])


def test_the_stream_stays_open_while_a_run_is_silent(corpus, tmp_path):
    """Analysis takes longer than the idle limit, which only ends streams of runs nobody is working on."""
    release = threading.Event()

    def slow(file: Path, sources):
        release.wait(20)
        return decompile(file, sources)

    ledger = Ledger(tmp_path / "ledger.sqlite")
    server = app(corpus, tmp_path, pipeline=slow, ledger=ledger, sse_idle_seconds=0.2)
    runs = server.state.investigations
    with (corpus[0] / "red.mp4").open("rb") as stream:
        job = runs.receive(stream)
    worker = threading.Thread(target=runs.run, args=(job,))
    worker.start()
    timer = threading.Timer(1.5, release.set)
    timer.start()
    with TestClient(server) as client:
        body = client.get(f"/investigations/{job.investigation.id}/events").text
    worker.join()
    assert '"state": "complete"' in body
