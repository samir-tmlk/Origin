"""Whether the matches an edit cites show that edit. Detection is arithmetic, so it can be checked.

An edit cites a match by citing the measured evidence behind it. The rules are necessary conditions:
they refuse an edit its matches do not show, and do not repeat the aligner's own judgement.
"""

from origin.contracts import (
    EPSILON,
    Correspondence,
    EditKind,
    EditOperation,
    Interval,
    Modality,
    Report,
    Tier,
)

from ._matches import rate, shows, source_time

_SAME_CLOCK = 0.5  # seconds; with sampled frames, clocks closer than this are not told apart


def _overlap(a: Interval, b: Interval) -> float:
    return min(a.end, b.end) - max(a.start, b.start)


def _same_track(a: Correspondence, b: Correspondence) -> bool:
    return (a.source_id, a.modality) == (b.source_id, b.modality)


def _covers(spans: list[tuple[float, float]], start: float, end: float) -> bool:
    for a, b in sorted(spans):
        if a > start + EPSILON:
            return False
        start = max(start, b)
    return start >= end - EPSILON


def _disagree(sound: Correspondence, picture: Correspondence) -> bool:
    """Where they overlap, they come from different sources or from different times of one source."""
    if sound.source_id != picture.source_id:
        return True
    ends = max(sound.query.start, picture.query.start), min(sound.query.end, picture.query.end)
    return any(abs(source_time(sound, t) - source_time(picture, t)) > _SAME_CLOCK for t in ends)


def _audio_replaced(edit: EditOperation, placed: list[Correspondence], cited: list[Correspondence]) -> bool:
    """A sound match, over picture that is matched to somewhere else for all that time."""
    for sound in placed:
        if sound.modality is not Modality.AUDIO:
            continue
        query = edit.query or sound.query
        elsewhere = [
            (p.query.start, p.query.end)
            for p in cited
            if p.modality is Modality.VISUAL and _overlap(p.query, sound.query) > 0 and _disagree(sound, p)
        ]
        if _covers(elsewhere, query.start, query.end):
            return True
    return False


def _reordered(edit: EditOperation, placed: list[Correspondence], own: list[Correspondence]) -> bool:
    """The source's clock runs backwards on the way into this passage."""
    for later in placed:
        start = (edit.query or later.query).start
        for earlier in own:
            if not _same_track(earlier, later) or earlier.query.start >= start:
                continue
            left = source_time(earlier, min(earlier.query.end, start))
            if left - source_time(later, start) > _SAME_CLOCK:
                return True
    return False


def _repeated(edit: EditOperation, placed: list[Correspondence], own: list[Correspondence]) -> bool:
    """Other matches put all of this source passage earlier in the submission as well."""

    def when(match: Correspondence, t: float) -> float:
        return match.query.start + (t - match.reference.start) / rate(match)

    for later in placed:
        query = edit.query or later.query
        start, end = source_time(later, query.start), source_time(later, query.end)
        if edit.reference:
            start, end = edit.reference.start, edit.reference.end
        before = []
        for earlier in own:
            a, b = max(start, earlier.reference.start), min(end, earlier.reference.end)
            if b > a and _same_track(earlier, later) and when(later, a) - when(earlier, a) > EPSILON:
                before.append((a, b))
        if _covers(before, start, end):
            return True
    return False


def _removed(report: Report, edit: EditOperation, own: list[Correspondence]) -> bool:
    """The source is used on both sides of the omitted span, and the timeline never uses the span."""
    omitted, cut = edit.reference, edit.query
    if omitted is None:
        return False
    beside = [m for m in own if cut is None or _overlap(m.query, cut) > 0]
    for before in beside:
        used = [
            reference
            for block in report.timeline.blocks
            for source_id, reference in (
                (block.source_id, block.reference),
                (block.audio_source_id, block.audio_reference),
            )
            if source_id == before.source_id and reference is not None
        ]
        if (
            before.reference.start < omitted.start
            and any(_same_track(before, m) and m.reference.end > omitted.end for m in beside)
            and all(_overlap(reference, omitted) <= EPSILON for reference in used)
        ):
            return True
    return False


def _inserted(edit: EditOperation, placed: list[Correspondence], cited: list[Correspondence]) -> bool:
    """Another passage stops where this one starts, and resumes after it where it had stopped."""
    query = edit.query
    if query is None or query.end - query.start <= _SAME_CLOCK or (edit.reference and not placed):
        return False
    return any(
        _same_track(before, after)
        and abs(before.query.end - query.start) <= EPSILON
        and abs(after.query.start - query.end) <= EPSILON
        and abs(after.reference.start - before.reference.end) <= _SAME_CLOCK
        for before in cited
        for after in cited
    )


def _cropped(report: Report, edit: EditOperation, placed: list[Correspondence]) -> bool:
    """A match says where the picture is from, not how it is framed: that takes its own measurement."""
    alignments = {i for m in report.correspondences for i in m.evidence_ids}
    return any(m.modality is Modality.VISUAL for m in placed) and any(
        e.tier is Tier.MEASURED and e.id in edit.evidence_ids and e.id not in alignments
        for e in report.evidence
    )


def shows_edit(report: Report, edit: EditOperation) -> bool:
    """`report.timeline` must be set."""
    measured = {e.id for e in report.evidence if e.tier is Tier.MEASURED and e.id in edit.evidence_ids}
    cited = [m for m in report.correspondences if measured.intersection(m.evidence_ids)]
    own = [m for m in cited if edit.source_id in (None, m.source_id)]
    placed = [m for m in own if shows(m, edit.query, edit.reference)]
    match edit.kind:
        case EditKind.AUDIO_REPLACED:
            return _audio_replaced(edit, placed, cited)
        case EditKind.REORDERED:
            return _reordered(edit, placed, own)
        case EditKind.REPEATED:
            return _repeated(edit, placed, own)
        case EditKind.REMOVED:
            return _removed(report, edit, own)
        case EditKind.INSERTED:
            return _inserted(edit, placed, cited)
        case EditKind.SPEED:
            return any(abs(rate(m) - 1) * (m.query.end - m.query.start) > EPSILON for m in placed)
        case EditKind.CROPPED:
            return _cropped(report, edit, placed)
        case EditKind.MIRRORED:
            # `Correspondence.mirrored` is not required: its default cannot be told from "not stated".
            return any(m.modality is Modality.VISUAL for m in placed)
        case EditKind.SUBTITLE_MISMATCH:
            # Reading subtitles takes a model; only a stated place in a source is measured.
            return edit.reference is None or bool(placed)
    return False
