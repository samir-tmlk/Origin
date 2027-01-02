"""Offline decompilation against an explicitly supplied local corpus."""

from datetime import UTC, datetime
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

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
    Modality,
    Report,
    Source,
    Tier,
    Timeline,
    ports,
)
from origin.fingerprint import Fingerprinter, Index
from origin.media import Media

from .crop import CROP, cropped_reference

_media: ports.Media = Media()
_printer: ports.Fingerprinter = Fingerprinter()


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=32)
def _reference(path: Path, version: tuple[int, ...]) -> tuple[str, list[Fingerprint], list[Fingerprint]]:
    """Reuse decoded references across searches, never source IDs or candidate lists."""
    asset = _media.ingest(path)
    prints = _printer.fingerprint(asset)
    crop = cropped_reference(asset, _media, _printer)
    if _version(path) != version:
        raise ValueError(f"source changed while fingerprinting: {path}")
    return asset.id, prints, crop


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
) -> tuple[list[Source], list[Correspondence], list[Evidence], dict[str, Correspondence]]:
    """Rank views separately, then compare both views in one alignment per candidate."""
    catalog = []
    matches = []
    evidence = []
    cropped = {}
    views = {}
    for source_id, path in sources.items():
        path = Path(path).resolve()
        try:
            asset_id, prints, crop = _reference(path, _version(path))
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"source {source_id!r}: {error}") from error
        views[source_id] = (asset_id, prints, crop)
        index.add("full:" + source_id, prints)
        if crop:
            index.add("crop:" + source_id, crop)
        catalog.append(
            Source(
                id=source_id,
                connector="local",
                asset_id=asset_id,
                first_observed_at=datetime.now(UTC),
            )
        )

    ranked = index.candidates(query, limit=2 * len(sources))
    for source_id in dict.fromkeys(key.partition(":")[2] for key in ranked):
        asset_id, prints, crop = views[source_id]
        aligned, proofs = aligner.align(query, source_id, prints + crop)
        crop_proofs = {}
        cited = {eid for match in aligned for eid in match.evidence_ids}
        for proof in proofs:
            if crop and proof.id in cited and proof.data.get("reference_asset_id") == crop[0].asset_id:
                provenance = Evidence(
                    id=f"crop_{proof.id}",
                    tier=Tier.MEASURED,
                    producer="orchestrator",
                    summary=f"Aligned against the centre {CROP:.0%} of each side of {source_id}",
                    data={
                        "original_asset_id": asset_id,
                        "proxy_asset_id": crop[0].asset_id,
                        "centre_crop_fraction": CROP,
                        "alignment_evidence_id": proof.id,
                    },
                    created_at=datetime.now(UTC),
                )
                evidence.append(provenance)
                crop_proofs[proof.id] = provenance.id
        # Cite proxy provenance on the match itself so every derived edit inherits it.
        for match in aligned:
            extra = [crop_proofs[eid] for eid in match.evidence_ids if eid in crop_proofs]
            if extra:
                match.evidence_ids.extend(extra)
                cropped[match.id] = match
        matches.extend(aligned)
        evidence.extend(proofs)

    return catalog, matches, evidence, cropped


def decompile(montage: Path, sources: dict[str, Path]) -> Report:
    """Search only the supplied files. Invalid media aborts the investigation."""
    started = datetime.now(UTC)
    submission = _media.ingest(montage)
    aligner: ports.Aligner = Aligner()
    catalog = []
    matches = []
    evidence = []
    cropped = {}
    if sources:
        query = _printer.fingerprint(submission)
        # Mirroring changes only the picture. Keep one set of sound landmarks.
        query.extend(
            fp for fp in _printer.fingerprint(submission, mirrored=True) if fp.modality is Modality.VISUAL
        )
        with TemporaryDirectory(prefix="origin-index-") as folder:
            index: ports.Index = Index(folder)
            catalog, matches, evidence, cropped = _search(query, sources, index, aligner)

    timeline, derived = aligner.reconstruct(submission, matches)
    timeline = _picture_blocks(timeline, matches)
    for block in timeline.blocks:
        for cid in block.correspondence_ids:
            if cid in cropped:
                timeline.edits.append(
                    EditOperation(
                        kind=EditKind.CROPPED,
                        source_id=block.source_id,
                        query=block.query,
                        reference=block.reference,
                        evidence_ids=cropped[cid].evidence_ids,
                    )
                )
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
