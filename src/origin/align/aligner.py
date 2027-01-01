"""The `ports.Aligner` adapter: contracts in, contracts out."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime

from origin.contracts import (
    Correspondence,
    Evidence,
    Fingerprint,
    Interval,
    MediaAsset,
    Modality,
    Tier,
    Timeline,
)

from ._lines import MIN_SCORE, Segment, find_segments
from ._reconstruct import reconstruct
from ._tracks import AudioTrack, VisualTrack

PRODUCER = "aligner"


def content_id(prefix: str, *parts: object) -> str:
    """The same measurement always gets the same id, so re-running an investigation is idempotent."""
    text = json.dumps(parts, sort_keys=True)
    return f"{prefix}_{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def measured(summary: str, data: dict, *identity: str) -> Evidence:
    return Evidence(
        id=content_id("ev", summary, data, identity),
        tier=Tier.MEASURED,
        producer=PRODUCER,
        summary=summary,
        data=data,
        created_at=datetime.now(UTC),
    )


class Aligner:
    def align(
        self, query: list[Fingerprint], source_id: str, reference: list[Fingerprint]
    ) -> tuple[list[Correspondence], list[Evidence]]:
        correspondences, evidence = [], []
        sounds: list[tuple[Segment, str]] = []
        for modality, track_type in ((Modality.AUDIO, AudioTrack), (Modality.VISUAL, VisualTrack)):
            queries = [f for f in query if f.modality is modality and f.times]
            references = [f for f in reference if f.modality is modality and f.times]
            # Mirroring the query is enough; a mirrored reference would only repeat the comparison.
            upright = {f.asset_id for f in references if not f.mirrored}
            references = [f for f in references if not (f.mirrored and f.asset_id in upright)]
            if not queries or not references:
                continue
            tracks = [track_type(q, r) for q in queries for r in references]
            for segment in find_segments(tracks):
                track = tracks[segment.line.track]
                if "candidate_offsets_seconds" in segment.measurement.data:
                    # Only independently located sound may resolve a repeated picture.
                    resolved = _resolve_loop(segment, track, sounds) if isinstance(track, VisualTrack) else None
                    if resolved is None:
                        kind = "picture" if modality is Modality.VISUAL else "audio"
                        evidence.append(
                            measured(
                                f"Repeated {kind} in {source_id} has no reliable source time",
                                {
                                    "source_id": source_id,
                                    "modality": modality.value,
                                    "mirrored": segment.mirrored,
                                    "query_asset_id": segment.query_asset,
                                    "reference_asset_id": segment.reference_asset,
                                    "query_seconds": list(segment.query),
                                    "speed": segment.line.speed,
                                    **segment.measurement.data,
                                },
                            )
                        )
                        continue
                    segment = resolved
                item, proof = _describe(segment, modality, source_id)
                if modality is Modality.AUDIO:
                    sounds.append((segment, proof.id))
                correspondences.append(item)
                evidence.append(proof)
        return correspondences, evidence

    def reconstruct(
        self, query: MediaAsset, correspondences: list[Correspondence]
    ) -> tuple[Timeline, list[Evidence]]:
        """Expects correspondences from `align`: derived edits are labelled `measured` on that basis."""
        return reconstruct(query, correspondences, measured)


def _resolve_loop(segment: Segment, track: VisualTrack, sounds: list[tuple[Segment, str]]) -> Segment | None:
    """Only choose a placement if independent sound covers the run and singles one out."""
    start, end = segment.query
    offsets = segment.measurement.data["candidate_offsets_seconds"]
    supported = {}
    for sound, proof_id in sounds:
        if sound.query_asset != segment.query_asset or sound.reference_asset != segment.reference_asset:
            continue
        if sound.query[0] > start + track.dt or sound.query[1] < end - track.dt:
            continue
        for offset in offsets:
            line = replace(segment.line, offset=offset)
            if all(abs(line.at(t) - sound.line.at(t)) <= track.tolerance for t in (start, end)):
                supported[line] = proof_id
    if len(supported) != 1:
        return None
    line, proof_id = supported.popitem()
    rows = (track.times >= start) & (track.times < end)
    measurement = track.measure(line, rows.nonzero()[0])
    if not measurement.accepted or measurement.score < MIN_SCORE:
        return None
    data = {**measurement.data, "candidate_offsets_seconds": offsets, "audio_evidence_ids": [proof_id]}
    return replace(
        segment,
        line=line,
        reference=(max(0.0, line.at(start)), min(line.at(end), float(track.ref_times[-1]) + track.ref_dt)),
        measurement=replace(measurement, data=data),
    )


def _describe(segment: Segment, modality: Modality, source_id: str) -> tuple[Correspondence, Evidence]:
    (q0, q1), (r0, r1) = segment.query, segment.reference
    score = round(min(max(segment.measurement.score, 0.0), 1.0), 4)
    speed = round(segment.line.speed, 4)
    numbers = segment.measurement.data
    data = {
        "modality": modality.value,
        "query_asset_id": segment.query_asset,
        "reference_asset_id": segment.reference_asset,
        "query_seconds": [round(q0, 4), round(q1, 4)],
        "reference_seconds": [round(r0, 4), round(r1, 4)],
        "speed": speed,
        "offset_seconds": round(segment.line.offset, 4),
        "mirrored": segment.mirrored,
        "boundary_uncertainty_seconds": round(segment.boundary_uncertainty, 4),
        "score": score,
        **numbers,
    }
    proof = measured(
        f"{modality.value} {q0:.2f}-{q1:.2f}s of the submission matches {r0:.2f}-{r1:.2f}s of {source_id} "
        f"at {speed:g}x ({numbers['matched_samples']} of {numbers['compared_samples']} samples)",
        data,
        source_id,
    )
    item = Correspondence(
        id=content_id("corr", proof.id),
        source_id=source_id,
        modality=modality,
        query=Interval(start=q0, end=q1),
        reference=Interval(start=r0, end=r1),
        speed=speed,
        mirrored=segment.mirrored,
        score=score,
        evidence_ids=[proof.id],
    )
    return item, proof
