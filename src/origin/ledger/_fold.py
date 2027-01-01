"""Fold ledger events into a Report. Pure: the same events always give the same report.

A later entry with the same identity replaces the earlier one in the report; both stay in the ledger.
"""

from collections.abc import Iterable

from origin.contracts import (
    EPSILON,
    Block,
    Correspondence,
    EditKind,
    Evidence,
    Finding,
    Interval,
    Investigation,
    LedgerEvent,
    Modality,
    ProvenanceEdge,
    Report,
    Source,
    Status,
    Tier,
    Timeline,
)

# Only aligned media gives exact times, which is what a block or a detected edit states.
_EXACT = (Tier.MEASURED,)
# A model that watched a video can say what it shows, at approximate times.
_WATCHED = (Tier.MEASURED, Tier.OBSERVED)
# A hypothesis supports nothing; it only drives the next search.
_ANY_SUPPORT = (Tier.MEASURED, Tier.OBSERVED, Tier.REPORTED)


def _source_time(match: Correspondence, t: float) -> float:
    rate = (match.reference.end - match.reference.start) / (match.query.end - match.query.start)
    return max(match.reference.start + (t - match.query.start) * rate, 0.0)


def _shows(match: Correspondence, block: Block) -> bool:
    """The match spans the whole block and puts it at the block's source interval."""
    query, reference = block.query, block.reference
    return (
        match.query.start <= query.start + EPSILON
        and match.query.end >= query.end - EPSILON
        and abs(_source_time(match, query.start) - reference.start) <= EPSILON
        and abs(_source_time(match, query.end) - reference.end) <= EPSILON
    )


def _hears(match: Correspondence, query: Interval, reference: Interval) -> bool:
    """The source interval lies in what the match places inside the block; sound may fill only part."""
    start, end = max(query.start, match.query.start), min(query.end, match.query.end)
    if end <= start:
        return False
    first, last = _source_time(match, start), _source_time(match, end)
    return (
        reference.start >= first - EPSILON
        and reference.end <= last + EPSILON
        and min(reference.end, last) > max(reference.start, first)
    )


def _rests_on(report: Report, evidence_ids: list[str], tiers: tuple[Tier, ...]) -> bool:
    return any(e.id in evidence_ids and e.tier in tiers for e in report.evidence)


def _cited_matches(report: Report, block: Block, modality: Modality) -> list[Correspondence]:
    """The measured matches of this modality that the block cites."""
    return [
        match
        for match in report.correspondences
        if match.id in block.correspondence_ids
        and match.modality is modality
        and _rests_on(report, match.evidence_ids, _EXACT)
    ]


def sound_match(report: Report, block: Block) -> Correspondence | None:
    """The measured audio match that bears out the block's sound source, if it cites one."""
    if block.audio_source_id is None or block.audio_reference is None:
        return None
    for match in _cited_matches(report, block, Modality.AUDIO):
        if match.source_id == block.audio_source_id and _hears(match, block.query, block.audio_reference):
            return match
    return None


def _sound_was_matched(report: Report, block: Block) -> bool:
    """Some audio match, cited or not, covers part of the block."""
    return any(
        m.modality is Modality.AUDIO
        and min(m.query.end, block.query.end) - max(m.query.start, block.query.start) > EPSILON
        for m in report.correspondences
    )


def _check_blocks(report: Report, timeline: Timeline) -> None:
    """The timeline is of this submission, and its cited matches bear out what each block claims."""
    submission = report.investigation.submission
    if timeline.submission_asset_id != submission.id:
        raise ValueError("the timeline belongs to a different submission")
    if abs(timeline.duration - submission.duration) > EPSILON:
        raise ValueError("the timeline does not have the duration of the submission")
    known = {c.id for c in report.correspondences}
    for block in timeline.blocks:
        at = f"block at {block.query.start:.2f}s"
        if missing := [i for i in block.correspondence_ids if i not in known]:
            raise ValueError(f"{at} cites unknown correspondence ids: {missing}")
        if block.source_id is not None and not any(
            m.source_id == block.source_id and _shows(m, block)
            for m in _cited_matches(report, block, Modality.VISUAL)
        ):
            raise ValueError(f"{at}: no cited visual match measures its picture source")
        if block.audio_source_id is None or sound_match(report, block):
            continue
        # Sound said to run with its own picture is kept only where no sound was matched at all. That
        # does not measure the sound: `sound_match` is None for it, and the export leaves it out.
        with_picture = (block.audio_source_id, block.audio_reference) == (block.source_id, block.reference)
        if not with_picture or _sound_was_matched(report, block):
            raise ValueError(f"{at}: no cited audio match measures its sound source")


def _check_support(report: Report) -> None:
    """No claim is stronger than its best evidence."""
    for edit in report.timeline.edits if report.timeline else []:
        # Reading subtitles takes a model. Every other edit, and any place in a source, is arithmetic.
        read = edit.kind is EditKind.SUBTITLE_MISMATCH and edit.reference is None
        if not _rests_on(report, edit.evidence_ids, _WATCHED if read else _EXACT):
            raise ValueError(f"the {edit.kind.value} edit cites no evidence that can establish it")
    for finding in report.findings:
        if finding.status is not Status.INSUFFICIENT and not _rests_on(
            report, finding.evidence_ids, _ANY_SUPPORT
        ):
            raise ValueError(f"finding {finding.id!r} is {finding.status.value} on inferred evidence alone")
    for edge in report.edges:
        name = f"edge {edge.from_source_id!r} to {edge.to_source_id!r}"
        # Shared footage has to be seen; a publisher's word can place two videos at one event.
        tiers = _ANY_SUPPORT if edge.relation == "same_event" else _WATCHED
        if not _rests_on(report, edge.evidence_ids, tiers):
            raise ValueError(f"{name} cites no evidence that can establish {edge.relation}")
        directed = edge.directed or edge.relation == "derived_from"
        if directed and not _rests_on(report, edge.direction_evidence_ids, _ANY_SUPPORT):
            raise ValueError(f"{name} has its direction on inferred evidence alone")


def fold_report(events: Iterable[LedgerEvent], investigation: Investigation | None = None) -> Report:
    """Raises ValueError if the events break a contract, belong to more than one investigation, or
    end in a claim that its evidence cannot support. A claim that was replaced is not checked.

    `stage` payloads may carry `investigation`, `state`, `searched_scope`, `unresolved` and
    `stop_reason`. `failure` payloads carry `component` and `message`.
    """
    investigation_id = investigation.id if investigation else None
    state = investigation.state if investigation else None
    sources: dict[str, Source] = {}
    evidence: dict[str, Evidence] = {}
    correspondences: dict[str, Correspondence] = {}
    findings: dict[str, Finding] = {}
    edges: dict[tuple[str, str, str], ProvenanceEdge] = {}
    timeline: Timeline | None = None
    searched_scope: list[str] = []
    unresolved: list[str] = []
    stop_reason: str | None = None
    failures: list[str] = []

    for event in events:
        investigation_id = investigation_id or event.investigation_id
        if event.investigation_id != investigation_id:
            raise ValueError("events belong to more than one investigation")
        payload = event.payload
        match event.kind:
            case "stage":
                if "investigation" in payload:
                    investigation = Investigation.model_validate(payload["investigation"])
                    if investigation.id != investigation_id:
                        raise ValueError("stage event describes a different investigation")
                    state = investigation.state
                state = payload.get("state", state)
                searched_scope = payload.get("searched_scope", searched_scope)
                unresolved = payload.get("unresolved", unresolved)
                stop_reason = payload.get("stop_reason", stop_reason)
                # A run with a failed component never counts as complete.
                if failures and state == "complete":
                    state = "partial"
            case "source":
                source = Source.model_validate(payload)
                sources[source.id] = source
            case "evidence":
                item = Evidence.model_validate(payload)
                evidence[item.id] = item
            case "correspondence":
                correspondence = Correspondence.model_validate(payload)
                correspondences[correspondence.id] = correspondence
            case "timeline":
                timeline = Timeline.model_validate(payload)
            case "finding":
                finding = Finding.model_validate(payload)
                if finding.supersedes:
                    findings.pop(finding.supersedes, None)
                findings[finding.id] = finding
            case "edge":
                edge = ProvenanceEdge.model_validate(payload)
                edges[edge.from_source_id, edge.to_source_id, edge.relation] = edge
            case "failure":
                component = payload.get("component", "unknown component")
                failures.append(f"{component} failed: {payload.get('message', 'no message recorded')}")
                if state != "failed":
                    state = "partial"
            case "hypothesis" | "lead":
                pass  # working notes of the investigation; a Report has no field for them

    if investigation is None:
        raise ValueError("no event describes the investigation")
    report = Report(
        investigation=Investigation.model_validate({**investigation.model_dump(), "state": state}),
        timeline=timeline,
        sources=list(sources.values()),
        correspondences=list(correspondences.values()),
        evidence=list(evidence.values()),
        findings=list(findings.values()),
        edges=list(edges.values()),
        searched_scope=searched_scope,
        unresolved=unresolved + [f for f in dict.fromkeys(failures) if f not in unresolved],
        stop_reason=stop_reason,
    )
    if timeline is not None:
        _check_blocks(report, timeline)
    _check_support(report)
    return report
