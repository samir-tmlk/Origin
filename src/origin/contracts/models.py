"""Shared data contracts. Every lane imports from here; only the integrator edits it.

Times are float seconds from the start of the file they refer to.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EPSILON = 0.05  # tolerated rounding between adjacent timeline blocks, in seconds


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Interval(Contract):
    start: float = Field(ge=0)
    end: float

    @model_validator(mode="after")
    def _ordered(self):
        if self.end <= self.start:
            raise ValueError("interval end must be after start")
        return self


class Tier(StrEnum):
    MEASURED = "measured"  # algorithm aligned media we hold
    OBSERVED = "observed"  # a model watched it; we hold no bytes
    REPORTED = "reported"  # publisher metadata or page text
    INFERRED = "inferred"  # hypothesis only


class Status(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partially_supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient_evidence"
    DISPUTED = "disputed"


class Modality(StrEnum):
    VISUAL = "visual"
    AUDIO = "audio"


class ConnectorPolicy(Contract):
    connector: str
    may_fetch_media: bool
    may_persist: bool
    daily_quota: int | None = None


class MediaAsset(Contract):
    id: str
    path: str
    duration: float = Field(gt=0)
    sha256: str
    has_audio: bool = True
    width: int | None = None
    height: int | None = None
    fps: float | None = None


class Shot(Contract):
    asset_id: str
    interval: Interval


class Fingerprint(Contract):
    """One modality of one asset. Visual: 64-char hex 256-bit frame hashes, compared by Hamming
    distance. Audio: landmark hash strings, compared for equality. times[i] belongs to hashes[i]."""

    asset_id: str
    modality: Modality
    mirrored: bool = False
    times: list[float]
    hashes: list[str]

    @model_validator(mode="after")
    def _parallel(self):
        if len(self.times) != len(self.hashes):
            raise ValueError("times and hashes must have the same length")
        return self


class Source(Contract):
    """A publication or recovered video that may be a source."""

    id: str
    connector: str
    url: str | None = None
    title: str | None = None
    publisher: str | None = None
    published_at: datetime | None = None
    published_at_basis: str | None = None  # who says so, e.g. "youtube_api"
    first_observed_at: datetime
    licence: str | None = None
    asset_id: str | None = None  # set only if the media was fetched


class Evidence(Contract):
    id: str
    tier: Tier
    producer: str  # "aligner", "gemini:<model>", "connector:<name>"
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    @model_validator(mode="after")
    def _models_do_not_measure(self):
        if self.tier is Tier.MEASURED and self.producer.startswith("gemini"):
            raise ValueError("a model cannot produce measured evidence")
        return self


class Correspondence(Contract):
    """This part of the submission matches that part of a source."""

    id: str
    source_id: str
    modality: Modality
    query: Interval
    reference: Interval
    speed: float = Field(default=1.0, gt=0)  # reference seconds per query second
    mirrored: bool = False
    score: float = Field(ge=0, le=1)  # match strength, NOT a probability
    evidence_ids: list[str] = Field(min_length=1)


class Block(Contract):
    """One block of the reconstructed edit. source_id None means unattributed."""

    query: Interval
    source_id: str | None = None
    reference: Interval | None = None
    audio_source_id: str | None = None
    audio_reference: Interval | None = None
    correspondence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _attribution_is_backed(self):
        if self.source_id and (self.reference is None or not self.correspondence_ids):
            raise ValueError("an attributed block needs a reference and correspondences")
        return self


class EditKind(StrEnum):
    REMOVED = "removed"
    REORDERED = "reordered"
    REPEATED = "repeated"
    INSERTED = "inserted"
    SPEED = "speed_change"
    MIRRORED = "mirrored"
    CROPPED = "cropped"
    AUDIO_REPLACED = "audio_replaced"
    SUBTITLE_MISMATCH = "subtitle_mismatch"


class EditOperation(Contract):
    kind: EditKind
    query: Interval | None = None
    source_id: str | None = None
    reference: Interval | None = None  # for REMOVED: the omitted span
    evidence_ids: list[str] = Field(min_length=1)


class Timeline(Contract):
    submission_asset_id: str
    duration: float = Field(gt=0)
    blocks: list[Block] = Field(min_length=1)
    edits: list[EditOperation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _covers_submission(self):
        cursor = 0.0
        for block in self.blocks:
            if abs(block.query.start - cursor) > EPSILON:
                raise ValueError(f"gap or overlap at {cursor:.2f}s; add an unattributed block")
            cursor = block.query.end
        if abs(cursor - self.duration) > EPSILON:
            raise ValueError("blocks must reach the end of the submission")
        return self


class Finding(Contract):
    id: str
    statement: str
    status: Status
    evidence_ids: list[str] = Field(min_length=1)
    interpretation: bool = False  # True when it is a model's reading of the evidence
    supersedes: str | None = None


class Lead(Contract):
    """Something worth searching for."""

    id: str
    kind: Literal["speech_quote", "on_screen_text", "event", "entity", "keyframe", "url"]
    value: str
    hypothesis_id: str | None = None
    priority: float = 0.0


class Hypothesis(Contract):
    id: str
    statement: str
    state: Literal["open", "supported", "rejected"] = "open"
    evidence_ids: list[str] = Field(default_factory=list)


class Observation(Contract):
    asset_or_source_id: str
    interval: Interval
    kind: Literal["speech", "on_screen_text", "subtitle", "scene", "sound", "entity", "event"]
    text: str
    producer: str


class ProvenanceEdge(Contract):
    from_source_id: str
    to_source_id: str
    directed: bool
    relation: Literal["shares_footage", "derived_from", "same_event"]
    evidence_ids: list[str] = Field(min_length=1)
    direction_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _direction_is_backed(self):
        if (self.directed or self.relation == "derived_from") and not self.direction_evidence_ids:
            raise ValueError("a direction needs its own evidence")
        return self


class Investigation(Contract):
    id: str
    submission: MediaAsset
    state: Literal["queued", "running", "complete", "partial", "failed"]
    created_at: datetime


class LedgerEvent(Contract):
    """Append-only record, and the progress event sent to the UI."""

    seq: int = Field(ge=0)
    investigation_id: str
    kind: Literal[
        "stage", "source", "evidence", "correspondence", "hypothesis",
        "lead", "timeline", "finding", "edge", "failure",
    ]
    payload: dict[str, Any]
    at: datetime


class Report(Contract):
    investigation: Investigation
    timeline: Timeline | None = None
    sources: list[Source] = Field(default_factory=list)
    correspondences: list[Correspondence] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    edges: list[ProvenanceEdge] = Field(default_factory=list)
    searched_scope: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    stop_reason: str | None = None

    @model_validator(mode="after")
    def _references_resolve(self):
        evidence = {e.id for e in self.evidence}
        cited = [i for f in self.findings for i in f.evidence_ids]
        cited += [i for c in self.correspondences for i in c.evidence_ids]
        cited += [i for e in self.edges for i in e.evidence_ids + e.direction_evidence_ids]
        if self.timeline:
            cited += [i for op in self.timeline.edits for i in op.evidence_ids]
        if missing := sorted(set(cited) - evidence):
            raise ValueError(f"unknown evidence ids: {missing}")
        return self
