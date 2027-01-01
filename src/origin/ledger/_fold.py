"""Fold ledger events into a Report. Pure: the same events always give the same report.

A later entry with the same identity replaces the earlier one in the report; both stay in the ledger.
"""

from collections.abc import Iterable

from origin.contracts import (
    EPSILON,
    Block,
    Correspondence,
    Evidence,
    Finding,
    Interval,
    Investigation,
    LedgerEvent,
    MediaAsset,
    Modality,
    ProvenanceEdge,
    Report,
    Source,
    Tier,
    Timeline,
)

# A publisher's words or a hypothesis cannot establish that footage matches.
_CAN_MATCH = (Tier.MEASURED, Tier.OBSERVED)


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
    return (
        end > start
        and reference.start >= _source_time(match, start) - EPSILON
        and reference.end <= _source_time(match, end) + EPSILON
    )


def _check_timeline(
    timeline: Timeline,
    submission: MediaAsset,
    correspondences: dict[str, Correspondence],
    evidence: dict[str, Evidence],
) -> None:
    """The timeline is of this submission, and its cited matches bear out what each block claims."""
    if timeline.submission_asset_id != submission.id:
        raise ValueError("the timeline belongs to a different submission")
    if abs(timeline.duration - submission.duration) > EPSILON:
        raise ValueError("the timeline does not have the duration of the submission")
    for block in timeline.blocks:
        at = f"block at {block.query.start:.2f}s"
        if missing := [i for i in block.correspondence_ids if i not in correspondences]:
            raise ValueError(f"{at} cites unknown correspondence ids: {missing}")
        matches = [
            match
            for match in (correspondences[i] for i in block.correspondence_ids)
            if any(e in evidence and evidence[e].tier in _CAN_MATCH for e in match.evidence_ids)
        ]
        if block.source_id is not None and not any(
            m.source_id == block.source_id and m.modality is Modality.VISUAL and _shows(m, block)
            for m in matches
        ):
            raise ValueError(f"{at}: no cited visual match supports its picture source")
        if block.audio_source_id is None:
            continue
        # Sound said to run with its own picture, on the same clock, rests on the picture's match.
        # Sound from anywhere else needs an audio match of its own.
        with_picture = (block.audio_source_id, block.audio_reference) == (block.source_id, block.reference)
        if block.audio_reference is None or not (
            with_picture
            or any(
                m.source_id == block.audio_source_id
                and m.modality is Modality.AUDIO
                and _hears(m, block.query, block.audio_reference)
                for m in matches
            )
        ):
            raise ValueError(f"{at}: no cited audio match supports its sound source")


def fold_report(events: Iterable[LedgerEvent], investigation: Investigation | None = None) -> Report:
    """Raises ValueError if the events break a contract or belong to more than one investigation.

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
    if timeline is not None:
        _check_timeline(timeline, investigation.submission, correspondences, evidence)
    return Report(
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
