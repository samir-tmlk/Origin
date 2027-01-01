"""What one match says: where in its source a moment of the submission lies."""

from collections.abc import Iterable

from origin.contracts import EPSILON, Correspondence, Interval, Report, Tier


def rate(match: Correspondence) -> float:
    return (match.reference.end - match.reference.start) / (match.query.end - match.query.start)


def source_time(match: Correspondence, t: float) -> float:
    return max(match.reference.start + (t - match.query.start) * rate(match), 0.0)


def shows(match: Correspondence, query: Interval | None, reference: Interval | None) -> bool:
    """The match spans the whole query and puts it at the reference. Either may be left unstated."""
    if query is None:
        return reference is None or (
            match.reference.start <= reference.start + EPSILON
            and match.reference.end >= reference.end - EPSILON
        )
    if match.query.start > query.start + EPSILON or match.query.end < query.end - EPSILON:
        return False
    return reference is None or (
        abs(source_time(match, query.start) - reference.start) <= EPSILON
        and abs(source_time(match, query.end) - reference.end) <= EPSILON
    )


def rests_on(report: Report, evidence_ids: Iterable[str], tiers: tuple[Tier, ...]) -> bool:
    return any(e.id in evidence_ids and e.tier in tiers for e in report.evidence)
