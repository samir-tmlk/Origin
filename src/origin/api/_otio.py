"""A report's timeline as OpenTimelineIO: a picture track and, if sound was attributed, a sound track.

Every clip's media is left missing, for the editor to link: `Source.url` says where something was
published, not where playable media is. A web address is kept as metadata only.
"""

from urllib.parse import urlsplit

import opentimelineio as otio

from origin.contracts import Block, Modality, Report, Source


def _publication_url(source: Source | None) -> str | None:
    if source is None or source.url is None:
        return None
    try:
        parts = urlsplit(source.url)
    except ValueError:
        return None
    return source.url if parts.scheme in ("http", "https") and parts.netloc else None


def _heard(report: Report, block: Block) -> tuple[float, float]:
    """The part of the block the attributed sound fills, which its audio match may show to be less
    than all of it. Without an audio match the sound runs with the picture, over the whole block."""
    start, end = block.query.start, block.query.end
    for match in report.correspondences:
        if (
            match.id in block.correspondence_ids
            and match.modality is Modality.AUDIO
            and match.source_id == block.audio_source_id
        ):
            speed = (match.reference.end - match.reference.start) / (match.query.end - match.query.start)
            first, last = (
                match.query.start + (t - match.reference.start) / speed
                for t in (block.audio_reference.start, block.audio_reference.end)
            )
            if max(first, start) < min(last, end):
                return max(first, start), min(last, end)
    return start, end


def _gap(ticks: int, rate: float) -> otio.schema.Gap:
    duration = otio.opentime.RationalTime(ticks, rate)
    gap = otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=duration))
    gap.name = "unattributed"
    return gap


def _track(report: Report, kind: str, audio: bool, rate: float) -> otio.schema.Track:
    sources = {s.id: s for s in report.sources}
    track = otio.schema.Track(name="sound" if audio else "picture", kind=kind)
    cursor = 0  # in units of 1/rate; rounding each boundary once means no drift accumulates
    for block in report.timeline.blocks:
        begin, end = cursor, round(block.query.end * rate)
        cursor = end
        source_id = block.audio_source_id if audio else block.source_id
        reference = block.audio_reference if audio else block.reference
        if source_id is None or reference is None:
            track.append(_gap(end - begin, rate))
            continue
        first, last = _heard(report, block) if audio else (block.query.start, block.query.end)
        lead = round((first - block.query.start) * rate)
        tail = round((block.query.end - last) * rate)
        duration = otio.opentime.RationalTime(end - begin - lead - tail, rate)
        source = sources.get(source_id)
        origin = {"source_id": source_id, "correspondence_ids": block.correspondence_ids}
        if url := _publication_url(source):
            origin["publication_url"] = url
        clip = otio.schema.Clip(
            name=(source.title if source else None) or source_id,
            media_reference=otio.schema.MissingReference(),
            source_range=otio.opentime.TimeRange(
                start_time=otio.opentime.RationalTime(round(reference.start * rate), rate),
                duration=duration,
            ),
            metadata={"origin": origin},
        )
        speed = (reference.end - reference.start) / (last - first)
        if abs(speed - 1) > 0.01:
            clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=speed))
        if lead > 0:
            track.append(_gap(lead, rate))
        track.append(clip)
        if tail > 0:
            track.append(_gap(tail, rate))
    return track


def to_otio(report: Report, fixture: bool) -> str:
    """`report.timeline` must be set."""
    rate = report.investigation.submission.fps or 1000.0
    label = "FIXTURE " if fixture else ""
    timeline = otio.schema.Timeline(
        name=f"{label}Origin {report.investigation.id}",
        metadata={"origin": {"investigation_id": report.investigation.id, "fixture": fixture}},
    )
    timeline.tracks.append(_track(report, otio.schema.TrackKind.Video, False, rate))
    if any(b.audio_source_id for b in report.timeline.blocks):
        timeline.tracks.append(_track(report, otio.schema.TrackKind.Audio, True, rate))
    return otio.adapters.write_to_string(timeline, adapter_name="otio_json")
