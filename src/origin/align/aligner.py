"""The `ports.Aligner` adapter: contracts in, contracts out."""

import hashlib
import json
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

from ._lines import Segment, find_segments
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
        for modality, track_type in ((Modality.VISUAL, VisualTrack), (Modality.AUDIO, AudioTrack)):
            queries = [f for f in query if f.modality is modality and f.times]
            references = [f for f in reference if f.modality is modality and f.times]
            # Mirroring the query is enough; a mirrored reference would only repeat the comparison.
            references = [f for f in references if not f.mirrored] or references
            if not queries or not references:
                continue
            for segment in find_segments([track_type(q, r) for q in queries for r in references]):
                item, proof = _describe(
                    segment, modality, source_id, queries[0].asset_id, references[0].asset_id
                )
                correspondences.append(item)
                evidence.append(proof)
        return correspondences, evidence

    def reconstruct(
        self, query: MediaAsset, correspondences: list[Correspondence]
    ) -> tuple[Timeline, list[Evidence]]:
        """Expects correspondences from `align`: derived edits are labelled `measured` on that basis."""
        return reconstruct(query, correspondences, measured)


def _describe(
    segment: Segment, modality: Modality, source_id: str, query_asset: str, reference_asset: str
) -> tuple[Correspondence, Evidence]:
    (q0, q1), (r0, r1) = segment.query, segment.reference
    score = round(min(max(segment.measurement.score, 0.0), 1.0), 4)
    speed = round(segment.line.speed, 4)
    numbers = segment.measurement.data
    data = {
        "modality": modality.value,
        "query_asset_id": query_asset,
        "reference_asset_id": reference_asset,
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
