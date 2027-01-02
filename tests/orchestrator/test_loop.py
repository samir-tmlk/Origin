"""The investigation loop. Every connector and model here is synthetic; no network is used."""

import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from origin.contracts import (
    Block,
    ConnectorPolicy,
    Finding,
    Interval,
    Investigation,
    Lead,
    MediaAsset,
    Observation,
    Source,
    Status,
    Tier,
    Timeline,
)
from origin.ledger import Ledger, fold_report
from origin.orchestrator import Budget, investigate
from origin.orchestrator.__main__ import main
from origin.orchestrator.budget import BudgetSpent, Meter, MeteredPerceiver, MeteredSkeptic
from origin.orchestrator.loop import CANDIDATES_PER_SEARCH, MAX_FAILURES, Search
from origin.orchestrator.record import Record

from .conftest import ffmpeg

SUBMISSION = MediaAsset(id="asset-sub", path="unused.mp4", duration=12, sha256="0" * 64)


def seen(start, end, text, ref="asset-sub"):
    interval = Interval(start=start, end=end)
    return Observation(
        asset_or_source_id=ref, interval=interval, kind="speech", text=text, producer="gemini:synthetic"
    )


def lead(value, priority=0.5):
    return Lead(id=f"lead-{value}", kind="event", value=value, priority=priority)


def listed(name, connector="archive", **fields):
    fields = {"url": f"https://example.test/{name}"} | fields
    return Source(id=name, connector=connector, first_observed_at=datetime.now(UTC), **fields)


class Archive:
    def __init__(self, find=lambda lead: [], files=None, name="archive", fetch=True, persist=True, quota=None):
        self.policy = ConnectorPolicy(
            connector=name, may_fetch_media=fetch, may_persist=persist, daily_quota=quota
        )
        self.find, self.files = find, files or {}
        self.searched, self.fetched = [], []

    def search(self, lead):
        self.searched.append(lead.value)
        return self.find(lead)

    def fetch(self, source):
        self.fetched.append(source)
        return self.files.get(source.id)


class Viewer:
    """Perceiver and Skeptic. It counts no tokens, as the Gemini roles do not."""

    def __init__(self, *leads, seen=()):
        self.found, self.reports = leads, list(seen)
        self.watched, self.read = [], []

    def observe(self, asset_or_url, ref_id):
        self.watched.append(ref_id)
        return self.reports or [seen(0, 2, "words", ref_id)]

    def leads(self, observations):
        self.read.append([o.text for o in observations])
        return list(self.found)

    def challenge(self, finding, evidence):
        return finding


class EmptyBench:
    """A submission that nothing matches."""

    submission = SUBMISSION

    def __init__(self, *blocks):
        self.blocks = blocks or [Block(query=Interval(start=0, end=12))]
        self.added = []

    def add(self, sources, refused=None):
        self.added += sources
        return [listed(name, "local", asset_id=f"asset-{name}") for name in sources], [], []

    def holds(self, path):
        return None

    def timeline(self):
        return Timeline(submission_asset_id="asset-sub", duration=12, blocks=self.blocks), []


def search(connectors, viewer, bench=None, **budget):
    run = Investigation(id="inv", submission=SUBMISSION, state="running", created_at=datetime.now(UTC))
    meter = Meter(Budget(**budget))
    record = Record(run, None)
    loop = Search(bench or EmptyBench(), record, meter, connectors, MeteredPerceiver(viewer, meter))
    return loop, record, loop.run({})


@pytest.fixture(scope="module")
def montage(sources, tmp_path_factory):
    """Four seconds of `one`, then four of `two`."""
    out = tmp_path_factory.mktemp("loop") / "montage.mp4"
    graph = "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]"
    inputs = ["-ss", 1, "-t", 4, "-i", sources["one"], "-ss", 3, "-t", 4, "-i", sources["two"]]
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", out)
    return out


def names(report):
    return {block.source_id for block in report.timeline.blocks}


# With real media


def test_the_ledger_tells_the_same_story_as_the_report(sources, montage, tmp_path):
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    archive = Archive(lambda _: [listed("found", title="File:Two.webm", publisher="P")], {"found": sources["two"]})
    viewer, ledger = Viewer(lead("anything")), Ledger(tmp_path / "ledger.sqlite")
    report = investigate(
        montage,
        {"one": sources["one"], "corrupt": corrupt},
        connectors=[archive],
        perceiver=viewer,
        skeptic=viewer,
        ledger=ledger,
        investigation_id="inv-1",
    )
    assert names(report) == {"one", "found"}
    # One unreadable local file costs only itself.
    assert report.investigation.state == "partial"
    assert any("corrupt" in note for note in report.unresolved)
    assert report.stop_reason == "Every interval attributed"
    assert {f.status for f in report.findings} == {Status.SUPPORTED} and len(report.findings) == 2
    events = list(ledger.read("inv-1"))
    assert fold_report(events) == report
    states = [e.payload["state"] for e in events if e.kind == "hypothesis"]
    assert states == ["open", "supported"]


def test_metadata_that_may_not_be_kept_is_not_in_the_ledger(sources, montage, tmp_path):
    tube = Archive(
        lambda _: [listed("clip", "youtube", title="Secret title", publisher="Secret name")],
        name="youtube", fetch=False, persist=False, quota=100,
    )  # fmt: skip
    ledger = Ledger(tmp_path / "ledger.sqlite")
    report = investigate(
        montage,
        {"one": sources["one"]},
        connectors=[tube],
        perceiver=Viewer(lead("anything")),
        ledger=ledger,
        investigation_id="inv-1",
    )
    assert next(s for s in report.sources if s.id == "clip").title == "Secret title"
    stored = " ".join(e.model_dump_json() for e in ledger.read("inv-1"))
    assert "https://example.test/clip" in stored and "Secret" not in stored
    fold_report(ledger.read("inv-1"))


def test_downloads_are_removed_and_other_files_are_not(sources, montage, tmp_path):
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as out:
        download = Path(out.name)
    shutil.copyfile(sources["two"], download)
    kept = tmp_path / "kept.mp4"
    shutil.copyfile(sources["one"], kept)
    archive = Archive(
        lambda _: [listed("kept"), listed("download")], {"kept": kept, "download": download}
    )
    report = investigate(montage, {}, connectors=[archive], perceiver=Viewer(lead("anything")))
    assert names(report) == {"kept", "download"}
    assert kept.exists() and not download.exists()


def test_a_copy_of_the_submission_or_of_a_known_source_explains_nothing(sources, montage):
    archive = Archive(
        lambda _: [listed("itself"), listed("again")], {"itself": montage, "again": sources["one"]}
    )
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[archive], perceiver=Viewer(lead("anything"))
    )
    assert names(report) == {"one", None}
    assert sum("is a copy of a file" in note for note in report.unresolved) == 2


def test_a_submission_replaced_during_the_search_is_refused(sources, montage, tmp_path):
    query = tmp_path / "query.mp4"
    shutil.copyfile(montage, query)
    ledger = Ledger(tmp_path / "ledger.sqlite")

    def replace(_):
        shutil.copyfile(sources["two"], query)
        return []

    with pytest.raises(ValueError, match="submission changed"):
        investigate(
            query,
            {"one": sources["one"]},
            connectors=[Archive(replace)],
            perceiver=Viewer(lead("anything")),
            ledger=ledger,
            investigation_id="inv-1",
        )
    assert list(ledger.read("inv-1"))[-1].payload == {"state": "failed"}


def test_cli_investigates_within_the_given_budget(sources, montage, tmp_path, monkeypatch, capsys):
    (tmp_path / "corpus").mkdir()
    shutil.copyfile(sources["one"], tmp_path / "corpus" / "one.mp4")
    archive = Archive()
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("origin.orchestrator.__main__.public_connectors", lambda: [archive])
    monkeypatch.setattr(sys, "argv", ["origin", "investigate", str(montage), "--recursion-depth", "0"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "Recursion depth budget (0 rounds) spent" in out and not archive.searched
    monkeypatch.setattr(sys, "argv", ["origin", "investigate", str(montage), "--model-tokens", "-1"])
    assert main() == 1
    assert "investigate failed" in capsys.readouterr().err


# The loop alone


def test_leads_come_from_what_was_seen_in_the_gap():
    place = {"source_id": "one", "reference": Interval(start=0, end=6), "correspondence_ids": ["c"]}
    bench = EmptyBench(Block(query=Interval(start=0, end=6), **place), Block(query=Interval(start=6, end=12)))
    viewer = Viewer(seen=[seen(0, 2, "elsewhere"), seen(7, 9, "in the gap")])
    search([Archive()], viewer, bench)
    assert viewer.read == [["in the gap"]]


def test_a_failing_connector_is_left_alone_after_a_while():
    def outage(_):
        raise RuntimeError("synthetic outage")

    broken, working = Archive(outage, name="broken"), Archive()
    _, record, reason = search([broken, working], Viewer(*(lead(str(i)) for i in range(4))))
    assert len(broken.searched) == MAX_FAILURES and len(working.searched) == 4
    assert record.failed
    assert reason == f"broken failed {MAX_FAILURES} times in a row"


def test_a_connector_cannot_take_the_name_of_another_source():
    bench = EmptyBench()
    first = Archive(lambda _: [listed("same", url="https://a.test/1")], {"same": Path(__file__)}, name="a")
    second = Archive(lambda _: [listed("same", "a", url="https://b.test/1")], {"same": Path(__file__)}, name="b")
    _, record, _ = search([first, second], Viewer(lead("anything")), bench)
    assert len(set(bench.added)) == 2
    claimed = {e.data["source_id"]: e.producer for e in record.evidence.values() if e.tier is Tier.REPORTED}
    assert claimed["same"] == "connector:a" and sorted(claimed.values()) == ["connector:a", "connector:b"]


def test_only_the_first_results_of_a_search_are_examined():
    hits = [listed(f"hit-{i}") for i in range(CANDIDATES_PER_SEARCH + 3)]
    loop, _, _ = search([Archive(lambda _: hits)], Viewer(lead("anything")))
    assert any("gave more results" in note for note in loop.unresolved())
    assert loop.scope()[1] == f"archive (searches: 1, candidates examined: {CANDIDATES_PER_SEARCH})"


def test_an_impossible_priority_does_not_decide_the_order():
    archive = Archive()
    search([archive], Viewer(lead("nan", float("nan")), lead("huge", 9e9), lead("good", 1.0), lead("low", 0.1)))
    assert archive.searched == ["huge", "good", "low", "nan"]


# The meter


def test_tokens_are_estimated_for_a_port_that_does_not_count_them():
    meter, viewer = Meter(Budget(model_tokens=5000)), Viewer()
    perceiver = MeteredPerceiver(viewer, meter)
    perceiver.observe(SUBMISSION, "asset-sub")
    perceiver.observe(SUBMISSION, "asset-sub")
    assert viewer.watched == ["asset-sub"]  # once for searching and interpreting
    assert meter.estimated and 3600 <= meter.tokens < 5000
    other = SUBMISSION.model_copy(update={"id": "other"})
    with pytest.raises(BudgetSpent, match="Model token budget"):
        perceiver.observe(other, "other")  # known in advance to be too long for what is left
    assert viewer.watched == ["asset-sub"] and meter.refused


def test_a_failed_call_is_paid_for():
    class Broken:
        tokens_used = 7  # from an earlier investigation

        def challenge(self, finding, evidence):
            self.tokens_used += 40
            raise RuntimeError("synthetic outage")

    meter = Meter(Budget(model_tokens=40))
    skeptic = MeteredSkeptic(Broken(), meter)
    finding = Finding(id="f", statement="s", status=Status.SUPPORTED, evidence_ids=["e"])
    with pytest.raises(RuntimeError):
        skeptic.challenge(finding, [])
    assert meter.tokens == 40 and not meter.estimated
    with pytest.raises(BudgetSpent):
        skeptic.challenge(finding, [])


def test_no_model_is_called_when_time_is_up():
    now = [0.0]
    meter, viewer = Meter(Budget(wall_seconds=5), lambda: now[0]), Viewer()
    now[0] = 5.0
    with pytest.raises(BudgetSpent, match="Wall time"):
        MeteredPerceiver(viewer, meter).observe(SUBMISSION, "asset-sub")
    assert not viewer.watched
