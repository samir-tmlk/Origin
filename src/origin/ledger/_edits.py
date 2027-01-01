"""Whether the matches an edit cites show that edit. Detection is arithmetic, so it can be checked.

An edit cites a match by citing the measured evidence behind it. The rules are necessary conditions:
they refuse an edit its matches do not show, and do not repeat the aligner's own judgement.
"""

from typing import Any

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

from ._matches import rate, rests_on, shows, source_time

_SAME_CLOCK = 0.5  # seconds; with sampled frames, clocks closer than this are not told apart


def _overlap(a: Interval, b: Interval) -> float:
    return min(a.end, b.end) - max(a.start, b.start)


def _same_track(a: Correspondence, b: Correspondence) -> bool:
    return (a.source_id, a.modality) == (b.source_id, b.modality)


def _when(match: Correspondence, t: float) -> float:
    """The moment of the submission at which the match has this moment of its source."""
    return match.query.start + (t - match.reference.start) / rate(match)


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
    for later in placed:
        query = edit.query or later.query
        start, end = source_time(later, query.start), source_time(later, query.end)
        if edit.reference:
            start, end = edit.reference.start, edit.reference.end
        before = []
        for earlier in own:
            a, b = max(start, earlier.reference.start), min(end, earlier.reference.end)
            if b > a and _same_track(earlier, later) and _when(later, a) - _when(earlier, a) > EPSILON:
                before.append((a, b))
        if _covers(before, start, end):
            return True
    return False


def _plays(report: Report, match: Correspondence, omitted: Interval) -> bool:
    """The match puts some of this source span in the submission, at a moment the timeline does not
    give to a match with another source."""
    start, end = max(match.reference.start, omitted.start), min(match.reference.end, omitted.end)
    if end - start <= EPSILON:
        return False
    used = {i for block in report.timeline.blocks for i in block.correspondence_ids}
    elsewhere = [
        (m.query.start, m.query.end)
        for m in report.correspondences
        if m.id in used
        and m.modality is match.modality
        and m.source_id != match.source_id
        and rests_on(report, m.evidence_ids, (Tier.MEASURED,))
    ]
    return not _covers(elsewhere, _when(match, start), _when(match, end))


def _removed(report: Report, edit: EditOperation, own: list[Correspondence]) -> bool:
    """One match leaves the source at the omitted span, another takes it up after the span, and
    neither the timeline nor any cited match has the span in the submission."""
    omitted, cut = edit.reference, edit.query
    if omitted is None:
        return False
    beside = [m for m in own if cut is None or _overlap(m.query, cut) > 0]
    for before in beside:
        # A match that runs on past the span shows that nothing was left out, so it cannot be a side.
        if before.reference.start >= omitted.start or before.reference.end > omitted.end + EPSILON:
            continue
        resumes = any(
            _same_track(before, after)
            and after.reference.start >= omitted.start - EPSILON
            and after.reference.end > omitted.end
            for after in beside
        )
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
            resumes
            and all(_overlap(reference, omitted) <= EPSILON for reference in used)
            and not any(_plays(report, m, omitted) for m in own if m.source_id == before.source_id)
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


def _numbers(value: object, count: int) -> list[float] | None:
    """Evidence data is free-form, so its shape is checked before it is relied on."""
    if not isinstance(value, list | tuple) or len(value) != count:
        return None
    if any(isinstance(v, bool) or not isinstance(v, int | float) for v in value):
        return None
    return list(value)


def _measures_crop(data: dict[str, Any], match: Correspondence, query: Interval) -> bool:
    """The data states the part of the source frame that is left, for this match and all this time."""
    matches, seconds = data.get("from_correspondences"), _numbers(data.get("query_seconds"), 2)
    region = _numbers(data.get("crop_region"), 4)
    if not isinstance(matches, list | tuple) or match.id not in matches or not seconds or not region:
        return False
    left, top, right, bottom = region
    return (
        seconds[0] <= query.start + EPSILON
        and seconds[1] >= query.end - EPSILON
        and 0 <= left < right <= 1
        and 0 <= top < bottom <= 1
        and (right - left) * (bottom - top) < 1
    )


def _cropped(report: Report, edit: EditOperation, placed: list[Correspondence]) -> bool:
    """A match says where the picture is from, not how it is framed: that takes its own measurement.

    That evidence names its match and time as the aligner's edit evidence does, in
    `from_correspondences` and `query_seconds`, and gives `crop_region`: the left, top, right and
    bottom of what is left of the source frame, as fractions of its width and height.
    """
    return any(
        e.tier is Tier.MEASURED
        and e.id in edit.evidence_ids
        and m.modality is Modality.VISUAL
        and _measures_crop(e.data, m, edit.query or m.query)
        for e in report.evidence
        for m in placed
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
            return any(m.modality is Modality.VISUAL and m.mirrored for m in placed)
        case EditKind.SUBTITLE_MISMATCH:
            # Reading subtitles takes a model; only a stated place in a source is measured.
            return edit.reference is None or bool(placed)
    return False
