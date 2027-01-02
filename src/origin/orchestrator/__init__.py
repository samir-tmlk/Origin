"""Offline decompilation against an explicitly supplied local corpus."""

import hashlib
import json
from datetime import UTC, datetime
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from origin.align import Aligner
from origin.contracts import (
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Evidence,
    Fingerprint,
    Interval,
    Investigation,
    MediaAsset,
    Modality,
    Report,
    Source,
    Tier,
    Timeline,
    ports,
)
from origin.fingerprint import Fingerprinter, Index
from origin.media import Media

from .framing import FPS, SIDE, Framing, Stills, measure

_media: ports.Media = Media()
_printer: ports.Fingerprinter = Fingerprinter()


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=32)
def _reference(path: Path, version: tuple[int, ...]) -> tuple[MediaAsset, list[Fingerprint]]:
    """Reuse decoded references across searches, never source IDs or candidate lists."""
    asset = _media.ingest(path)
    prints = _printer.fingerprint(asset)
    if _version(path) != version:
        raise ValueError(f"source changed while fingerprinting: {path}")
    return asset, prints


@lru_cache(maxsize=32)
def _reference_stills(path: Path, version: tuple[int, ...]) -> Stills:
    """Frames of a source for local comparison, compressed: a corpus of raw frames would not fit in memory."""
    asset, _ = _reference(path, version)
    times, packed = [], []
    for time, frame in _media.frames(asset, fps=FPS, max_side=SIDE):
        done, data = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not done:
            raise ValueError(f"cannot keep a frame of {path}")
        times.append(time)
        packed.append(data)
    if _version(path) != version:
        raise ValueError(f"source changed while reading frames: {path}")
    return Stills(np.array(times), lambda i: cv2.imdecode(packed[i], cv2.IMREAD_GRAYSCALE))


def _submission_stills(asset: MediaAsset) -> Stills:
    sampled = [
        (time, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        for time, frame in _media.frames(asset, fps=FPS, max_side=SIDE)
    ]
    return Stills(np.array([time for time, _ in sampled]), lambda i: sampled[i][1])


def _content_id(prefix: str, *parts: object) -> str:
    return f"{prefix}_{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]}"


def _source_interval(framing: Framing, lead: Correspondence) -> Interval:
    rate = (lead.reference.end - lead.reference.start) / (lead.query.end - lead.query.start)
    start = max(lead.reference.start + (framing.start - lead.query.start) * rate, 0.0)
    return Interval(start=start, end=start + (framing.end - framing.start) * rate)


def _framing_evidence(
    framing: Framing, match_id: str, source: Source, submission: MediaAsset, lead: Correspondence
) -> Evidence:
    region = [round(v, 4) for v in framing.region]
    place = _source_interval(framing, lead)
    data = {
        "query_asset_id": submission.id,
        "reference_asset_id": source.asset_id,
        "from_correspondences": [match_id],
        "located_by": lead.id,
        "query_seconds": [round(framing.start, 4), round(framing.end, 4)],
        "reference_seconds": [round(place.start, 4), round(place.end, 4)],
        "mirrored": framing.mirrored,
        "crop_region": region,
        "crop_region_spread": round(framing.spread, 4),
        "registered_samples": framing.registered,
        "compared_samples": framing.compared,
        "matched_samples": framing.matched,
        "informative_samples": framing.informative,
        "mean_correlation": round(framing.correlation, 4),
        "mean_correlation_nearby": round(framing.correlation_nearby, 4),
    }
    return Evidence(
        id=_content_id("ev", source.id, data),
        tier=Tier.MEASURED,
        producer="orchestrator",
        summary=(
            f"picture {framing.start:.2f}-{framing.end:.2f}s registers with {source.id}: "
            f"{region[2] - region[0]:.0%} of its width and {region[3] - region[1]:.0%} of its height are visible "
            f"({framing.matched} of {framing.compared} samples)"
        ),
        data=data,
        created_at=datetime.now(UTC),
    )


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _reframed(
    submission: MediaAsset, paths: dict[str, Path], catalog: list[Source], matches: list[Correspondence]
) -> tuple[list[Correspondence], list[Evidence], dict[str, Framing]]:
    """Compare pictures locally wherever a match names a source and a time.

    Sound without a matching picture is only a lead: the picture is attributed if its own pixels
    agree, never because of the sound. Pictures that did match are measured to tell whether they are cropped.
    """
    seen = [m for m in matches if m.modality is Modality.VISUAL]
    leads = list(seen)
    for match in matches:
        length = match.query.end - match.query.start
        covered = sum(_overlap(match.query, other.query) for other in seen)
        if match.modality is Modality.AUDIO and covered < 0.8 * length:
            leads.append(match)
    if not leads:
        return [], [], {}

    stills = _submission_stills(submission)
    cuts = [shot.interval.start for shot in _media.shots(submission)][1:]
    sources = {source.id: source for source in catalog}
    added, evidence, framings = [], [], {}
    for lead in leads:
        path = Path(paths[lead.source_id]).resolve()
        try:
            reference = _reference_stills(path, _version(path))
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"source {lead.source_id!r}: {error}") from error
        framing = measure(lead, stills, reference, cuts, submission.duration)
        if framing is None:
            continue
        if lead.modality is Modality.VISUAL:
            match_id = lead.id
        elif framing.located and framing.end - framing.start >= 1.0:
            match_id = _content_id("corr", lead.id, framing.start, framing.end, framing.mirrored)
        else:
            continue
        proof = _framing_evidence(framing, match_id, sources[lead.source_id], submission, lead)
        evidence.append(proof)
        framings[match_id] = framing
        if lead.modality is Modality.VISUAL:
            lead.evidence_ids.append(proof.id)
            continue
        added.append(
            Correspondence(
                id=match_id,
                source_id=lead.source_id,
                modality=Modality.VISUAL,
                query=Interval(start=framing.start, end=framing.end),
                reference=_source_interval(framing, lead),
                speed=lead.speed,
                mirrored=framing.mirrored,
                score=round(min(framing.correlation * framing.matched / framing.compared, 1.0), 4),
                evidence_ids=[proof.id],
            )
        )
    return added, evidence, framings


def _crops(
    timeline: Timeline, matches: list[Correspondence], framings: dict[str, Framing]
) -> list[EditOperation]:
    """One edit for each cropped picture in the timeline, backed by its measured region."""
    by_id = {match.id: match for match in matches}

    def cropped(block: Block) -> str | None:
        return next((i for i in block.correspondence_ids if i in framings and framings[i].cropped), None)

    edits = []
    for match_id, run in groupby(timeline.blocks, cropped):
        if match_id is None:
            continue
        run = list(run)
        edits.append(
            EditOperation(
                kind=EditKind.CROPPED,
                source_id=by_id[match_id].source_id,
                query=Interval(start=run[0].query.start, end=run[-1].query.end),
                reference=Interval(start=run[0].reference.start, end=run[-1].reference.end),
                evidence_ids=by_id[match_id].evidence_ids,
            )
        )
    return edits


def _picture_blocks(timeline: Timeline, matches: list[Correspondence]) -> Timeline:
    """Keep short unmatched sound edges from splitting one continuous picture.

    Audio landmarks may end before the last frame. Preserve the exact measured
    sound reference and its citation, and never bridge two sound matches.
    """
    visual = {c.id for c in matches if c.modality is Modality.VISUAL}

    def picture(block: Block) -> set[str]:
        return visual.intersection(block.correspondence_ids)

    blocks = []
    for ids, run in groupby(timeline.blocks, picture):
        parts = list(run)
        heard = [b for b in parts if b.audio_source_id is not None]
        first, last = parts[0], parts[-1]
        if len(ids) == 1 and len(parts) > 1 and len(heard) == 1:
            sound = heard[0]
            before = sound.query.start - first.query.start
            after = last.query.end - sound.query.end
            if max(before, after) <= 0.5 and before + after < sound.query.end - sound.query.start:
                blocks.append(
                    Block(
                        query=Interval(start=first.query.start, end=last.query.end),
                        source_id=sound.source_id,
                        reference=Interval(start=first.reference.start, end=last.reference.end),
                        audio_source_id=sound.audio_source_id,
                        audio_reference=sound.audio_reference,
                        correspondence_ids=sound.correspondence_ids,
                    )
                )
                continue
        # Require a second of independent support for audio-only claims.
        # Shorter tails remain available in the raw correspondences.
        for block in parts:
            if (
                block.source_id is None
                and block.audio_source_id is not None
                and block.query.end - block.query.start < 1.0
            ):
                block = Block(query=block.query)
            blocks.append(block)
    return Timeline(
        submission_asset_id=timeline.submission_asset_id,
        duration=timeline.duration,
        blocks=blocks,
        edits=timeline.edits,
    )


def _search(
    query: list[Fingerprint], sources: dict[str, Path], index: ports.Index, aligner: ports.Aligner
) -> tuple[list[Source], list[Correspondence], list[Evidence]]:
    """Index every source, then align the submission with each candidate."""
    catalog = []
    matches = []
    evidence = []
    for source_id, path in sources.items():
        path = Path(path).resolve()
        try:
            asset, prints = _reference(path, _version(path))
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"source {source_id!r}: {error}") from error
        index.add(source_id, prints)
        catalog.append(
            Source(
                id=source_id,
                connector="local",
                asset_id=asset.id,
                first_observed_at=datetime.now(UTC),
            )
        )

    for source_id in index.candidates(query, limit=len(sources)):
        aligned, proofs = aligner.align(query, source_id, index.get(source_id))
        matches.extend(aligned)
        evidence.extend(proofs)
    return catalog, matches, evidence


def decompile(montage: Path, sources: dict[str, Path]) -> Report:
    """Search only the supplied files. Invalid media aborts the investigation."""
    started = datetime.now(UTC)
    submission = _media.ingest(montage)
    aligner: ports.Aligner = Aligner()
    catalog = []
    matches = []
    evidence = []
    framings = {}
    if sources:
        query = _printer.fingerprint(submission)
        # Mirroring changes only the picture. Keep one set of sound landmarks.
        query.extend(
            fp for fp in _printer.fingerprint(submission, mirrored=True) if fp.modality is Modality.VISUAL
        )
        with TemporaryDirectory(prefix="origin-index-") as folder:
            index: ports.Index = Index(folder)
            catalog, matches, evidence = _search(query, sources, index, aligner)
        added, measured, framings = _reframed(submission, sources, catalog, matches)
        matches.extend(added)
        evidence.extend(measured)

    timeline, derived = aligner.reconstruct(submission, matches)
    timeline = _picture_blocks(timeline, matches)
    timeline.edits.extend(_crops(timeline, matches, framings))
    timeline.edits.sort(key=lambda edit: edit.query.start)
    return Report(
        investigation=Investigation(
            id=str(uuid4()), submission=submission, created_at=started, state="complete"
        ),
        timeline=timeline,
        sources=catalog,
        correspondences=matches,
        evidence=evidence + derived,
        searched_scope=[f"Local corpus ({len(catalog)} sources)"],
        stop_reason="Local search complete",
    )
