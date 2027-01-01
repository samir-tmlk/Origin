"""Offline acceptance tests for the SQLite Ledger port and Report event folding (T06).

Public surface tested through contracts and ports:
- ``origin.ledger.Ledger(db_path: Path | str)`` implementing ``origin.contracts.ports.Ledger``.
- ``origin.ledger.fold_report(events: Iterable[LedgerEvent], investigation: Investigation | None = None) -> Report``
  folding an append-only event sequence into a validated ``Report``.

Event payload conventions derived from ``origin.contracts``:
- ``source``, ``evidence``, ``correspondence``, ``timeline``, ``finding``, ``edge``,
  ``hypothesis``, ``lead`` carry the corresponding contract model's JSON dict.
- ``stage`` may initialize ``{"investigation": Investigation}`` and/or update
  ``state``, ``searched_scope``, ``unresolved``, ``stop_reason``.
- ``failure`` records a component error (e.g. ``{"component": ..., "message": ...}``)
  without discarding prior evidence or silently pretending completion.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Iterator
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from origin.contracts import (
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Evidence,
    Finding,
    Hypothesis,
    Interval,
    Investigation,
    Lead,
    LedgerEvent,
    MediaAsset,
    Modality,
    ProvenanceEdge,
    Report,
    Source,
    Status,
    Tier,
    Timeline,
    ports,
)

FIXTURE_REPORT_PATH = Path(__file__).parents[2] / "fixtures" / "report.json"
NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def make_ledger(db_path: Path) -> ports.Ledger:
    from origin.ledger import Ledger

    return Ledger(db_path)


def fold_events(
    events: Iterable[LedgerEvent],
    investigation: Investigation | None = None,
) -> Report:
    from origin.ledger import fold_report

    if investigation is None:
        return fold_report(events)
    return fold_report(events, investigation=investigation)


def load_fixture_report() -> Report:
    return Report.model_validate(json.loads(FIXTURE_REPORT_PATH.read_text()))


def make_investigation(
    inv_id: str = "inv_test",
    *,
    state: str = "running",
    duration: float = 20.0,
) -> Investigation:
    return Investigation(
        id=inv_id,
        submission=MediaAsset(
            id=f"sub_{inv_id}",
            path=f"uploads/{inv_id}.mp4",
            duration=duration,
            sha256="a" * 64,
        ),
        state=state,
        created_at=NOW,
    )


def make_evidence(
    ev_id: str,
    *,
    tier: Tier = Tier.MEASURED,
    producer: str = "aligner",
    summary: str = "Measured match",
) -> Evidence:
    return Evidence(
        id=ev_id,
        tier=tier,
        producer=producer,
        summary=summary,
        data={"inliers": 24, "score": 0.91},
        created_at=NOW,
    )


def make_source(source_id: str, *, connector: str = "corpus", asset_id: str | None = None) -> Source:
    return Source(
        id=source_id,
        connector=connector,
        title=f"Source {source_id}",
        first_observed_at=NOW,
        asset_id=asset_id,
    )


def append_report_events(ledger: ports.Ledger, report: Report) -> list[LedgerEvent]:
    """Emit a full report into a ledger as append-only events."""
    inv_id = report.investigation.id
    emitted: list[LedgerEvent] = []
    initial_inv = report.investigation.model_copy(update={"state": "queued"})
    emitted.append(
        ledger.append(inv_id, "stage", {"investigation": initial_inv.model_dump(mode="json")})
    )
    for src in report.sources:
        emitted.append(ledger.append(inv_id, "source", src.model_dump(mode="json")))
    for ev in report.evidence:
        emitted.append(ledger.append(inv_id, "evidence", ev.model_dump(mode="json")))
    for corr in report.correspondences:
        emitted.append(ledger.append(inv_id, "correspondence", corr.model_dump(mode="json")))
    if report.timeline is not None:
        emitted.append(ledger.append(inv_id, "timeline", report.timeline.model_dump(mode="json")))
    for finding in report.findings:
        emitted.append(ledger.append(inv_id, "finding", finding.model_dump(mode="json")))
    for edge in report.edges:
        emitted.append(ledger.append(inv_id, "edge", edge.model_dump(mode="json")))
    emitted.append(
        ledger.append(
            inv_id,
            "stage",
            {
                "state": report.investigation.state,
                "searched_scope": list(report.searched_scope),
                "unresolved": list(report.unresolved),
                "stop_reason": report.stop_reason,
            },
        )
    )
    return emitted


# ---------------------------------------------------------------------------
# SQLite Ledger: append-only storage, sequence ordering, persistence, isolation
# ---------------------------------------------------------------------------


def test_ledger_is_backed_by_sqlite_and_reads_in_strict_order(tmp_path):
    db_path = tmp_path / "ledger.sqlite"
    ledger = make_ledger(db_path)

    e0 = ledger.append("inv_1", "stage", {"state": "queued"})
    e1 = ledger.append("inv_1", "source", make_source("src_1").model_dump(mode="json"))
    e2 = ledger.append("inv_1", "evidence", make_evidence("e1").model_dump(mode="json"))

    assert db_path.exists()
    assert db_path.read_bytes()[:16] == b"SQLite format 3\x00"

    for ev in (e0, e1, e2):
        assert isinstance(ev, LedgerEvent)
        assert ev.investigation_id == "inv_1"
        assert ev.seq >= 0
        assert isinstance(ev.at, datetime)
        assert ev.at.tzinfo is not None

    assert e0.seq < e1.seq < e2.seq

    stream = ledger.read("inv_1")
    assert isinstance(stream, Iterator)
    assert list(stream) == [e0, e1, e2]
    assert list(ledger.read("inv_1", after_seq=e0.seq)) == [e1, e2]
    assert list(ledger.read("inv_1", after_seq=e1.seq)) == [e2]
    assert list(ledger.read("inv_1", after_seq=e2.seq)) == []
    assert list(ledger.read("inv_1", after_seq=e2.seq + 100)) == []
    assert list(ledger.read("nonexistent")) == []


def test_ledger_persists_across_instances_and_subprocesses(tmp_path):
    db_path = tmp_path / "persist.sqlite"
    ledger1 = make_ledger(db_path)
    e0 = ledger1.append("inv_p", "stage", {"state": "running"})
    e1 = ledger1.append("inv_p", "evidence", make_evidence("ev_p").model_dump(mode="json"))

    # Fresh instance in the same process continues sequence without collision.
    ledger2 = make_ledger(db_path)
    assert list(ledger2.read("inv_p")) == [e0, e1]
    e2 = ledger2.append("inv_p", "stage", {"state": "complete"})
    assert e2.seq > e1.seq
    assert list(ledger2.read("inv_p")) == [e0, e1, e2]

    # Fresh Python process sees identical persisted events from SQLite.
    code = (
        "import json, sys; from pathlib import Path; from origin.ledger import Ledger; "
        "events = list(Ledger(Path(sys.argv[1])).read('inv_p')); "
        "print(json.dumps([e.model_dump(mode='json') for e in events]))"
    )
    out = subprocess.check_output([sys.executable, "-c", code, str(db_path)], timeout=20)
    restored = [LedgerEvent.model_validate(item) for item in json.loads(out)]
    assert restored == [e0, e1, e2]


def test_ledger_isolates_interleaved_investigations(tmp_path):
    ledger = make_ledger(tmp_path / "multi.sqlite")
    a0 = ledger.append("inv_a", "stage", {"state": "queued"})
    b0 = ledger.append("inv_b", "stage", {"state": "queued"})
    a1 = ledger.append("inv_a", "source", make_source("src_a").model_dump(mode="json"))
    b1 = ledger.append("inv_b", "source", make_source("src_b").model_dump(mode="json"))
    a2 = ledger.append("inv_a", "stage", {"state": "complete"})

    assert list(ledger.read("inv_a")) == [a0, a1, a2]
    assert list(ledger.read("inv_b")) == [b0, b1]
    assert list(ledger.read("inv_a", after_seq=a0.seq)) == [a1, a2]
    assert list(ledger.read("inv_b", after_seq=b0.seq)) == [b1]


def test_ledger_is_append_only_and_immutable_against_caller_mutations(tmp_path):
    ledger = make_ledger(tmp_path / "immutable.sqlite")
    for forbidden_method in ("delete", "update", "remove", "truncate", "clear"):
        assert not hasattr(ledger, forbidden_method), f"Ledger must be append-only, found {forbidden_method}"

    payload = {"state": "running", "nested": {"count": 1}}
    snapshot = deepcopy(payload)
    ev = ledger.append("inv_mut", "stage", payload)

    # Mutate both caller input and returned event payload.
    payload["state"] = "corrupted"
    payload["nested"]["count"] = 999
    ev.payload["state"] = "tampered"

    (stored,) = list(ledger.read("inv_mut"))
    assert stored.payload == snapshot


@pytest.mark.parametrize("bad_kind", ["", "unknown", "delete", "source; DROP TABLE events; --"])
def test_ledger_rejects_invalid_event_kind_without_writing(tmp_path, bad_kind):
    ledger = make_ledger(tmp_path / "bad_kind.sqlite")
    valid = ledger.append("inv_v", "stage", {"state": "queued"})

    with pytest.raises((ValueError, ValidationError)):
        ledger.append("inv_v", bad_kind, {"x": 1})

    assert list(ledger.read("inv_v")) == [valid]


def test_ledger_rejects_empty_investigation_id_and_non_json_payload(tmp_path):
    ledger = make_ledger(tmp_path / "bad_input.sqlite")

    with pytest.raises((ValueError, ValidationError)):
        ledger.append("", "stage", {"state": "queued"})

    with pytest.raises((TypeError, ValueError, ValidationError)):
        ledger.append("inv_bad", "stage", {"unserializable": object()})

    assert list(ledger.read("inv_bad")) == []


def test_ledger_treats_sql_injection_strings_as_inert_data(tmp_path):
    ledger = make_ledger(tmp_path / "sqli.sqlite")
    sentinel = ledger.append("inv_safe", "stage", {"state": "complete"})

    evil_id = "inv'; DROP TABLE ledger_events; DROP TABLE events; --"
    evil_payload = {"note": "'); DELETE FROM ledger_events; --", "nested": ["' OR '1'='1"]}
    stored = ledger.append(evil_id, "stage", evil_payload)

    assert list(ledger.read(evil_id)) == [stored]
    assert stored.payload == evil_payload
    assert list(ledger.read("inv_safe")) == [sentinel]


# ---------------------------------------------------------------------------
# Folding events into a Report
# ---------------------------------------------------------------------------


def test_replaying_fixture_events_rebuilds_identical_report(tmp_path):
    expected = load_fixture_report()
    db_path = tmp_path / "replay.sqlite"
    ledger = make_ledger(db_path)

    append_report_events(ledger, expected)

    replayed = fold_events(ledger.read(expected.investigation.id))
    assert replayed == expected

    # Reopening SQLite and folding again must yield the exact same Report.
    reopened = make_ledger(db_path)
    replayed_again = fold_events(reopened.read(expected.investigation.id))
    assert replayed_again == expected


def test_fold_handles_all_event_kinds_including_edges_hypotheses_and_leads(tmp_path):
    inv = make_investigation("inv_all", state="complete", duration=10.0)
    ledger = make_ledger(tmp_path / "all_kinds.sqlite")

    src_a = make_source("src_a", asset_id="asset_a")
    src_b = make_source("src_b", connector="archive", asset_id="asset_b")
    ev_match = make_evidence("e_match")
    ev_dir = make_evidence("e_dir", tier=Tier.REPORTED, producer="connector:archive", summary="Earlier timestamp")
    corr = Correspondence(
        id="c1",
        source_id="src_a",
        modality=Modality.VISUAL,
        query=Interval(start=0.0, end=10.0),
        reference=Interval(start=5.0, end=15.0),
        score=0.95,
        evidence_ids=["e_match"],
    )
    timeline = Timeline(
        submission_asset_id=inv.submission.id,
        duration=10.0,
        blocks=[
            Block(
                query=Interval(start=0.0, end=10.0),
                source_id="src_a",
                reference=Interval(start=5.0, end=15.0),
                correspondence_ids=["c1"],
            )
        ],
    )
    hyp = Hypothesis(id="h1", statement="Clip may come from press conference", state="supported", evidence_ids=["e_match"])
    lead = Lead(id="l1", kind="speech_quote", value="good morning everyone", hypothesis_id="h1", priority=0.8)
    finding = Finding(id="f1", statement="Segment matches src_a", status=Status.SUPPORTED, evidence_ids=["e_match"])
    edge_undirected = ProvenanceEdge(
        from_source_id="src_a",
        to_source_id="src_b",
        directed=False,
        relation="shares_footage",
        evidence_ids=["e_match"],
    )
    edge_directed = ProvenanceEdge(
        from_source_id="src_b",
        to_source_id="src_a",
        directed=True,
        relation="derived_from",
        evidence_ids=["e_match"],
        direction_evidence_ids=["e_dir"],
    )

    ledger.append(inv.id, "stage", {"investigation": inv.model_dump(mode="json")})
    ledger.append(inv.id, "hypothesis", hyp.model_dump(mode="json"))
    ledger.append(inv.id, "lead", lead.model_dump(mode="json"))
    ledger.append(inv.id, "source", src_a.model_dump(mode="json"))
    ledger.append(inv.id, "source", src_b.model_dump(mode="json"))
    ledger.append(inv.id, "evidence", ev_match.model_dump(mode="json"))
    ledger.append(inv.id, "evidence", ev_dir.model_dump(mode="json"))
    ledger.append(inv.id, "correspondence", corr.model_dump(mode="json"))
    ledger.append(inv.id, "timeline", timeline.model_dump(mode="json"))
    ledger.append(inv.id, "finding", finding.model_dump(mode="json"))
    ledger.append(inv.id, "edge", edge_undirected.model_dump(mode="json"))
    ledger.append(inv.id, "edge", edge_directed.model_dump(mode="json"))

    report = fold_events(ledger.read(inv.id))
    assert report.investigation == inv
    assert report.sources == [src_a, src_b]
    assert report.evidence == [ev_match, ev_dir]
    assert report.correspondences == [corr]
    assert report.timeline == timeline
    assert report.findings == [finding]
    assert report.edges == [edge_undirected, edge_directed]


def test_superseding_findings_replaces_in_report_while_preserving_ledger_history(tmp_path):
    inv = make_investigation("inv_super", state="complete")
    ledger = make_ledger(tmp_path / "super.sqlite")

    ev1 = make_evidence("e1")
    ev2 = make_evidence("e2", summary="Skeptic counter-measurement")
    f1 = Finding(id="f1", statement="Claim A", status=Status.SUPPORTED, evidence_ids=["e1"])
    f_keep = Finding(id="f_keep", statement="Unrelated claim", status=Status.SUPPORTED, evidence_ids=["e1"])
    f2 = Finding(
        id="f2",
        statement="Claim A downgraded",
        status=Status.PARTIAL,
        evidence_ids=["e1", "e2"],
        supersedes="f1",
    )
    f3 = Finding(
        id="f3",
        statement="Claim A contradicted",
        status=Status.CONTRADICTED,
        evidence_ids=["e2"],
        supersedes="f2",
    )

    ledger.append(inv.id, "evidence", ev1.model_dump(mode="json"))
    ledger.append(inv.id, "evidence", ev2.model_dump(mode="json"))
    ledger.append(inv.id, "finding", f1.model_dump(mode="json"))
    ledger.append(inv.id, "finding", f_keep.model_dump(mode="json"))
    ledger.append(inv.id, "finding", f2.model_dump(mode="json"))
    ledger.append(inv.id, "finding", f3.model_dump(mode="json"))

    events = list(ledger.read(inv.id))
    # Append-only: all four finding events stay in the ledger.
    finding_events = [e for e in events if e.kind == "finding"]
    assert [e.payload["id"] for e in finding_events] == ["f1", "f_keep", "f2", "f3"]

    report = fold_events(events, investigation=inv)
    active_ids = [f.id for f in report.findings]
    assert "f1" not in active_ids
    assert "f2" not in active_ids
    assert set(active_ids) == {"f_keep", "f3"}
    by_id = {f.id: f for f in report.findings}
    assert by_id["f3"].status is Status.CONTRADICTED
    assert by_id["f_keep"] == f_keep


def test_latest_timeline_wins_while_earlier_timelines_remain_in_ledger(tmp_path):
    inv = make_investigation("inv_tl", state="complete", duration=10.0)
    ledger = make_ledger(tmp_path / "tl.sqlite")

    ev = make_evidence("e1")
    corr = Correspondence(
        id="c1",
        source_id="src_a",
        modality=Modality.VISUAL,
        query=Interval(start=0.0, end=10.0),
        reference=Interval(start=0.0, end=10.0),
        score=0.9,
        evidence_ids=["e1"],
    )
    tl_initial = Timeline(
        submission_asset_id=inv.submission.id,
        duration=10.0,
        blocks=[Block(query=Interval(start=0.0, end=10.0))],
    )
    tl_refined = Timeline(
        submission_asset_id=inv.submission.id,
        duration=10.0,
        blocks=[
            Block(
                query=Interval(start=0.0, end=10.0),
                source_id="src_a",
                reference=Interval(start=0.0, end=10.0),
                correspondence_ids=["c1"],
            )
        ],
        edits=[
            EditOperation(
                kind=EditKind.MIRRORED,
                query=Interval(start=0.0, end=10.0),
                source_id="src_a",
                evidence_ids=["e1"],
            )
        ],
    )

    ledger.append(inv.id, "evidence", ev.model_dump(mode="json"))
    ledger.append(inv.id, "correspondence", corr.model_dump(mode="json"))
    ledger.append(inv.id, "timeline", tl_initial.model_dump(mode="json"))
    ledger.append(inv.id, "timeline", tl_refined.model_dump(mode="json"))

    events = list(ledger.read(inv.id))
    assert sum(1 for e in events if e.kind == "timeline") == 2
    report = fold_events(events, investigation=inv)
    assert report.timeline == tl_refined


def test_failure_event_is_recorded_without_dropping_prior_evidence(tmp_path):
    inv = make_investigation("inv_fail", state="running")
    ledger = make_ledger(tmp_path / "fail.sqlite")

    src = make_source("src_1")
    ev = make_evidence("e1")
    ledger.append(inv.id, "stage", {"investigation": inv.model_dump(mode="json")})
    ledger.append(inv.id, "source", src.model_dump(mode="json"))
    ledger.append(inv.id, "evidence", ev.model_dump(mode="json"))
    ledger.append(
        inv.id,
        "failure",
        {"component": "connector:youtube", "message": "quota exceeded"},
    )

    report = fold_events(ledger.read(inv.id))
    assert report.sources == [src]
    assert report.evidence == [ev]
    assert report.investigation.state in ("partial", "failed")
    assert any("youtube" in item.lower() or "quota" in item.lower() for item in report.unresolved)


# ---------------------------------------------------------------------------
# Negative and adversarial contract invariants on fold_report
# ---------------------------------------------------------------------------


def test_fold_rejects_finding_citing_unknown_evidence(tmp_path):
    inv = make_investigation("inv_bad_ref", state="complete")
    ledger = make_ledger(tmp_path / "bad_ref.sqlite")
    bad_finding = Finding(id="f1", statement="Unsupported", status=Status.SUPPORTED, evidence_ids=["missing_ev"])
    ledger.append(inv.id, "finding", bad_finding.model_dump(mode="json"))

    with pytest.raises((ValueError, ValidationError)):
        fold_events(ledger.read(inv.id), investigation=inv)


def test_fold_rejects_model_claiming_measured_evidence():
    inv = make_investigation("inv_model_measured", state="complete")
    bad_event = LedgerEvent(
        seq=0,
        investigation_id=inv.id,
        kind="evidence",
        payload={
            "id": "e_fake",
            "tier": "measured",
            "producer": "gemini:helium",
            "summary": "Model claimed a measurement",
            "data": {},
            "created_at": NOW.isoformat(),
        },
        at=NOW,
    )

    with pytest.raises((ValueError, ValidationError)):
        fold_events([bad_event], investigation=inv)


def test_fold_rejects_timeline_with_gap_and_directed_edge_without_direction_evidence():
    inv = make_investigation("inv_bad_tl", state="complete", duration=20.0)
    bad_tl_event = LedgerEvent(
        seq=0,
        investigation_id=inv.id,
        kind="timeline",
        payload={
            "submission_asset_id": inv.submission.id,
            "duration": 20.0,
            "blocks": [
                {"query": {"start": 0.0, "end": 5.0}},
                {"query": {"start": 10.0, "end": 20.0}},
            ],
            "edits": [],
        },
        at=NOW,
    )
    with pytest.raises((ValueError, ValidationError)):
        fold_events([bad_tl_event], investigation=inv)

    inv_edge = make_investigation("inv_bad_edge", state="complete")
    ev_event = LedgerEvent(
        seq=0,
        investigation_id=inv_edge.id,
        kind="evidence",
        payload=make_evidence("e1").model_dump(mode="json"),
        at=NOW,
    )
    bad_edge_event = LedgerEvent(
        seq=1,
        investigation_id=inv_edge.id,
        kind="edge",
        payload={
            "from_source_id": "src_a",
            "to_source_id": "src_b",
            "directed": True,
            "relation": "derived_from",
            "evidence_ids": ["e1"],
            "direction_evidence_ids": [],
        },
        at=NOW,
    )
    with pytest.raises((ValueError, ValidationError)):
        fold_events([ev_event, bad_edge_event], investigation=inv_edge)


def test_fold_rejects_empty_events_without_investigation_and_mixed_investigations(tmp_path):
    with pytest.raises((ValueError, ValidationError)):
        fold_events([])

    ledger = make_ledger(tmp_path / "mixed.sqlite")
    inv_a = make_investigation("inv_a")
    inv_b = make_investigation("inv_b")
    e_a = ledger.append(inv_a.id, "stage", {"investigation": inv_a.model_dump(mode="json")})
    e_b = ledger.append(inv_b.id, "stage", {"investigation": inv_b.model_dump(mode="json")})

    with pytest.raises((ValueError, ValidationError)):
        fold_events([e_a, e_b])
