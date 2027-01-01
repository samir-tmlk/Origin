"""A report's timeline as OpenTimelineIO: a picture track and, if sound was attributed, a sound track.

Every clip's media is left missing, for the editor to link: `Source.url` says where something was
published, not where playable media is. A web address is kept as metadata only.
"""

from urllib.parse import urlsplit

import opentimelineio as otio

from origin.contracts import Report, Source


def _publication_url(source: Source | None) -> str | None:
    if source is None or source.url is None:
        return None
    try:
        parts = urlsplit(source.url)
    except ValueError:
        return None
    return source.url if parts.scheme in ("http", "https") and parts.netloc else None


def _track(report: Report, kind: str, audio: bool, rate: float) -> otio.schema.Track:
    sources = {s.id: s for s in report.sources}
    track = otio.schema.Track(name="sound" if audio else "picture", kind=kind)
    cursor = 0  # in units of 1/rate; rounding each boundary once means no drift accumulates
    for block in report.timeline.blocks:
        end = round(block.query.end * rate)
        duration = otio.opentime.RationalTime(end - cursor, rate)
        cursor = end
        source_id = block.audio_source_id if audio else block.source_id
        reference = block.audio_reference if audio else block.reference
        if source_id is None or reference is None:
            gap = otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=duration))
            gap.name = "unattributed"
            track.append(gap)
            continue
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
        speed = (reference.end - reference.start) / (block.query.end - block.query.start)
        if abs(speed - 1) > 0.01:
            clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=speed))
        track.append(clip)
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
