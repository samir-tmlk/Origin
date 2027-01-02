"""The investigation loop. Every connector and model here is synthetic; no network is used."""

import contextlib
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

import origin.orchestrator
from origin.contracts import (
    Block,
    ConnectorPolicy,
    Finding,
    Interval,
    Investigation,
    Lead,
    MediaAsset,
    Modality,
    Observation,
    Source,
    Status,
    Tier,
    Timeline,
)
from origin.ledger import Ledger, fold_report
from origin.media import Media
from origin.orchestrator import Budget, _Bench, investigate
from origin.orchestrator.__main__ import main
from origin.orchestrator.budget import (
    FAILED_DOWNLOAD,
    UNKNOWN_SECONDS,
    VIDEO_TOKENS,
    BudgetSpent,
    Meter,
    MeteredPerceiver,
    MeteredSkeptic,
)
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
        self.added, self.unfinished = [], set()

    def add(self, sources, refused=None):
        self.added += sources
        return [listed(name, "local", asset_id=f"asset-{name}") for name in sources], [], []

    def holds(self, path):
        return None

    def timeline(self):
        return Timeline(submission_asset_id="asset-sub", duration=12, blocks=self.blocks), []


def search(connectors, viewer, bench=None, clock=time.monotonic, **budget):
    run = Investigation(id="inv", submission=SUBMISSION, state="running", created_at=datetime.now(UTC))
    meter = Meter(Budget(**budget), clock)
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


@pytest.fixture
def temporary(tmp_path, monkeypatch):
    """A temporary folder that nothing else uses."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


class Downloader(Archive):
    """Leaves a new copy in the temporary folder, as the connectors in `origin.discovery` do."""

    def fetch(self, source):
        original = super().fetch(source)
        with tempfile.NamedTemporaryFile(delete=False) as out:
            out.write(original.read_bytes())
        return Path(out.name)


def test_downloads_are_removed(sources, montage, temporary):
    archive = Downloader(lambda _: [listed("download")], {"download": sources["two"]})
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[archive], perceiver=Viewer(lead("anything"))
    )
    assert names(report) == {"one", "download"}
    assert not list(temporary.iterdir())


def test_files_that_were_there_before_are_never_removed(sources, montage, temporary):
    submission, corpus, other = (temporary / f"{name}.mp4" for name in ("submission", "corpus", "other"))
    for original, copy in ((montage, submission), (sources["one"], corpus), (sources["two"], other)):
        shutil.copyfile(original, copy)
    files = {"itself": submission, "again": corpus, "other": other}
    archive = Archive(lambda _: [listed(name) for name in files], files)
    report = investigate(
        submission, {"one": corpus}, connectors=[archive], perceiver=Viewer(lead("anything"))
    )
    assert names(report) == {"one", "other"}
    assert sorted(temporary.iterdir()) == sorted(files.values())


def test_a_file_that_cannot_be_removed_does_not_cost_the_report(sources, montage, temporary, monkeypatch):
    def refuse(self, missing_ok=False):
        raise PermissionError("synthetic")

    archive = Downloader(lambda _: [listed("download")], {"download": sources["two"]})
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", refuse)
        report = investigate(
            montage, {"one": sources["one"]}, connectors=[archive], perceiver=Viewer(lead("anything"))
        )
    assert names(report) == {"one", "download"} and report.investigation.state == "complete"


def test_malformed_results_leave_a_partial_report_and_valid_hits_still_run(sources, montage):
    invalid = listed("bad").model_copy(update={"id": []})
    broken = Archive(lambda _: [None, invalid, listed("other")], name="broken")
    working = Archive(lambda _: [listed("found")], {"found": sources["two"]})
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[broken, working], perceiver=Viewer(lead("anything"))
    )
    assert report.investigation.state == "partial"
    assert any("broken" in note and "invalid" in note for note in report.unresolved)
    assert [source.id for source in broken.fetched] == ["other"]
    assert names(report) == {"one", "found"}


def test_another_connector_can_recover_the_same_url_after_fetch_failure(sources, montage):
    class Broken(Archive):
        def fetch(self, source):
            raise OSError("synthetic outage")

    broken = Broken(lambda _: [listed("clip")], name="broken")
    working = Archive(lambda _: [listed("clip")], {"clip": sources["two"]})
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[broken, working], perceiver=Viewer(lead("anything"))
    )
    assert report.investigation.state == "partial"
    assert [source.id for source in working.fetched] == ["clip"]
    recovered = next(s for s in report.sources if s.connector == "archive")
    assert recovered.id != "clip" and names(report) == {"one", recovered.id}


def test_a_folder_instead_of_a_file_is_a_failed_fetch(sources, montage, temporary):
    def fetch(source):
        folder = temporary / "folder"
        folder.mkdir()
        return folder

    archive = Archive(lambda _: [listed("odd")])
    archive.fetch = fetch
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[archive], perceiver=Viewer(lead("anything"))
    )
    assert report.investigation.state == "partial" and names(report) == {"one", None}


class Boaster(Viewer):
    """A Skeptic that adds a claim of its own."""

    def __init__(self, status):
        super().__init__()
        self.status = status

    def challenge(self, finding, evidence):
        statement = f"{finding.statement}. It was first published by Jane Doe"
        return finding.model_copy(update={"statement": statement, "status": self.status})


@pytest.mark.parametrize("status", [Status.SUPPORTED, Status.PARTIAL])
def test_the_skeptic_adds_no_claim_to_a_measured_match(sources, montage, status):
    report = investigate(montage, {"one": sources["one"]}, skeptic=Boaster(status))
    (finding,) = report.findings
    assert "same picture as one" in finding.statement and "Jane Doe" not in finding.statement
    lowered = status is not Status.SUPPORTED
    assert finding.status is status and finding.interpretation is lowered
    # Its reason is still told, as its own words.
    quoted = [note for note in report.unresolved if "Jane Doe" in note]
    assert len(quoted) == lowered and all("not checked" in note for note in quoted)


def test_no_local_source_is_compared_once_time_is_up(sources, montage):
    report = investigate(montage, {"one": sources["one"]}, budget=Budget(wall_seconds=0))
    assert names(report) == {None} and not report.sources
    assert report.stop_reason == "Wall time budget (0 s) spent"
    assert report.searched_scope == ["Local corpus (0 sources)"]
    assert any("1 of 1 local sources were not completely compared" in note for note in report.unresolved)


def test_the_mirrored_pass_does_not_start_once_time_is_up(sources, montage, monkeypatch):
    now, passes = [0.0], []

    class Slow:
        def fingerprint(self, asset, mirrored=False):
            passes.append((asset.id, mirrored))
            now[0] += 10
            return []

    monkeypatch.setattr("origin.orchestrator._printer", Slow())
    submission, meter = Media().ingest(montage), Meter(Budget(wall_seconds=5), lambda: now[0])
    bench = _Bench(submission, meter.out_of_time)
    assert bench.add({"one": sources["one"]}) == ([], [], [])
    assert passes == [(submission.id, False)]
    assert bench.unfinished == {"one"} and list(meter.refused) == ["Wall time budget (5 s) spent"]


def test_shots_are_not_looked_for_once_time_is_up(sources, montage, monkeypatch):
    late, decode = [], origin.orchestrator._submission_stills

    def slow(asset):
        late.append("late")
        return decode(asset)

    media = SimpleNamespace(ingest=Media().ingest, shots=lambda _: pytest.fail("the search for shots started"))
    monkeypatch.setattr("origin.orchestrator._submission_stills", slow)
    monkeypatch.setattr("origin.orchestrator._media", media)
    bench = _Bench(Media().ingest(montage), lambda: late[0] if late else None)
    _, matches, _ = bench.add({"one": sources["one"]})
    assert late and bench.unfinished == {"one"}
    assert not any(match.modality is Modality.VISUAL for match in matches)


def test_what_was_measured_before_time_ran_out_stands(sources, montage):
    submission, files = Media().ingest(montage), {name: sources[name] for name in ("one", "two")}
    attributed = []
    for allowed in range(40):
        asked = iter(range(allowed))
        bench = _Bench(submission, lambda asked=asked: None if next(asked, None) is not None else "late")
        _, matches, _ = bench.add(files)
        timeline, _ = bench.timeline()
        found = {block.source_id for block in timeline.blocks} - {None}
        assert found <= {match.source_id for match in matches}
        assert found | bench.unfinished == set(files)  # every source was compared, or is said not to have been
        attributed.append(len(found))
        if not bench.unfinished:
            break
        with pytest.raises(BudgetSpent):
            bench.passage("one", Interval(start=0, end=1), montage.parent)
    assert not bench.unfinished
    assert attributed == sorted(attributed) and set(attributed) == {0, 1, 2}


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


@pytest.mark.parametrize("called", [("a", "b", "c"), ("same", "same", "same")])
def test_equal_ids_without_urls_are_different_candidates(called):
    bench = EmptyBench()
    archives = [Archive(lambda _: [listed("42", url=None)], {"42": Path(__file__)}, name=name) for name in called]
    search(archives, Viewer(lead("first"), lead("second")), bench)
    assert [len(archive.searched) for archive in archives] == [2, 2, 2]
    assert [len(archive.fetched) for archive in archives] == [1, 1, 1]  # the second lead finds nothing new
    assert len(bench.added) == len(set(bench.added)) == 3


def test_one_url_is_one_candidate_whoever_lists_it():
    bench = EmptyBench()
    first = Archive(lambda _: [listed("x", url="https://a.test/1")], {"x": Path(__file__)}, name="a")
    second = Archive(lambda _: [listed("y", url="https://a.test/1")], {"y": Path(__file__)}, name="b")
    search([first, second], Viewer(lead("anything")), bench)
    assert bench.added == ["x"]


class NoPolicy(Archive):
    """A connector whose policy cannot be read."""

    @property
    def policy(self):
        raise RuntimeError("synthetic policy outage")

    @policy.setter
    def policy(self, _):
        pass


@pytest.mark.parametrize("raises", [True, False])
def test_a_connector_without_a_policy_costs_only_itself(raises):
    broken, working = NoPolicy() if raises else Archive(), Archive()
    if not raises:
        broken.policy = None
    _, record, reason = search([broken, working], Viewer(lead("anything")))
    assert record.failed and working.searched == ["anything"] and not broken.searched
    assert reason == "No leads left to search for"


def test_a_policy_that_cannot_be_read_yields_a_partial_report(sources, montage):
    report = investigate(
        montage, {"one": sources["one"]}, connectors=[NoPolicy()], perceiver=Viewer(lead("anything"))
    )
    assert report.investigation.state == "partial" and names(report) == {"one", None}
    assert any("synthetic policy outage" in note for note in report.unresolved)
    assert report.stop_reason == "Local search complete; no connector could be used (NoPolicy failed)"


def test_only_the_first_results_of_a_search_are_examined():
    hits = [listed(f"hit-{i}") for i in range(CANDIDATES_PER_SEARCH + 3)]
    loop, _, _ = search([Archive(lambda _: hits)], Viewer(lead("anything")))
    assert any("gave more results" in note for note in loop.unresolved())
    assert loop.scope()[1] == f"archive (searches: 1, candidates examined: {CANDIDATES_PER_SEARCH})"


def test_no_fetch_when_recording_the_candidate_spends_the_remaining_time():
    now = [0.0]

    class SlowLedger:
        def append(self, investigation_id, kind, payload):
            if kind == "evidence" and payload["tier"] == "reported":
                now[0] = 5.0

    run = Investigation(id="inv", submission=SUBMISSION, state="running", created_at=datetime.now(UTC))
    record = Record(run, SlowLedger())
    meter = Meter(Budget(wall_seconds=5), lambda: now[0])
    archive = Archive(lambda _: [listed("clip")])
    loop = Search(EmptyBench(), record, meter, [archive], MeteredPerceiver(Viewer(lead("a")), meter))
    assert loop.run({}) == "Wall time budget (5 s) spent"
    assert not archive.fetched and not record.failed
    assert meter.downloaded == 0
    assert any("clip was found but not fetched: Wall time" in note for note in loop.unresolved())


def test_no_fetch_when_preparing_the_download_spends_the_remaining_time(monkeypatch):
    now = [0.0]

    def slow_scan(folder):
        now[0] = 5.0
        return set()

    monkeypatch.setattr("origin.orchestrator.downloads._present", slow_scan)
    archive = Archive(lambda _: [listed("clip")])
    _, record, reason = search([archive], Viewer(lead("a")), clock=lambda: now[0], wall_seconds=5)
    assert reason == "Wall time budget (5 s) spent"
    assert not archive.fetched and not record.failed


def test_nothing_is_measured_after_a_download_that_took_all_the_time():
    now, bench = [0.0], EmptyBench()

    class Slow(Archive):
        def fetch(self, source):
            now[0] += 10
            return super().fetch(source)

    slow = Slow(lambda _: [listed("first"), listed("second")], dict.fromkeys(("first", "second"), Path(__file__)))
    bench.holds = lambda path: pytest.fail("the file was examined")
    loop, record, reason = search([slow], Viewer(lead("a")), bench, lambda: now[0], wall_seconds=5)
    assert reason == "Wall time budget (5 s) spent" and not record.failed
    assert len(slow.fetched) == 1 and not bench.added
    assert any("first was fetched but not compared: Wall time" in note for note in loop.unresolved())


def test_failed_downloads_use_up_the_budget():
    class Broken(Archive):
        def fetch(self, source):
            super().fetch(source)
            raise OSError("synthetic reset after most of the file")

    broken = Broken(lambda wanted: [listed(f"{wanted.value}-{i}") for i in range(4)])
    limit = 2 * FAILED_DOWNLOAD
    _, record, reason = search([broken], Viewer(lead("a"), lead("b")), downloaded_bytes=limit)
    assert len(broken.fetched) == 2 and record.failed
    assert reason.startswith(f"Downloaded bytes budget ({limit}) spent, counting {FAILED_DOWNLOAD} for each")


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


@pytest.mark.parametrize("fails", [False, True])
def test_watching_a_url_is_never_free(fails):
    class Blank(Viewer):
        def observe(self, asset_or_url, ref_id):
            self.watched.append(ref_id)
            if fails:
                raise RuntimeError("synthetic outage")
            return []

    def watch_ten(tokens):
        meter, viewer = Meter(Budget(model_tokens=tokens)), Blank()
        perceiver = MeteredPerceiver(viewer, meter)
        for i in range(10):
            with contextlib.suppress(BudgetSpent, RuntimeError):
                perceiver.observe(f"https://example.test/{i}", f"clip-{i}")
        return len(viewer.watched), meter.tokens

    each = UNKNOWN_SECONDS * VIDEO_TOKENS
    assert watch_ten(1) == (0, 0)
    assert watch_ten(2 * each) == (2, 2 * each)


def test_a_url_that_shows_to_be_long_is_charged_for_its_length():
    meter = Meter(Budget())
    MeteredPerceiver(Viewer(seen=[seen(3590, 3600, "the end")]), meter).observe("https://example.test/1", "clip")
    assert meter.tokens >= 3600 * VIDEO_TOKENS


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
