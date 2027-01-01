"""Interfaces between lanes. Each lane implements one or more; nobody imports another lane directly."""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from .models import (
    ConnectorPolicy,
    Correspondence,
    EditOperation,
    Evidence,
    Finding,
    Fingerprint,
    Lead,
    LedgerEvent,
    MediaAsset,
    Observation,
    Shot,
    Source,
    Timeline,
)


class Media(Protocol):  # lane: media
    def ingest(self, path: Path) -> MediaAsset: ...
    def shots(self, asset: MediaAsset) -> list[Shot]: ...


class Fingerprinter(Protocol):  # lane: fingerprint
    def fingerprint(self, asset: MediaAsset, mirrored: bool = False) -> list[Fingerprint]:
        """One entry per modality present in the asset."""
        ...


class Index(Protocol):  # lane: fingerprint
    def add(self, source_id: str, fingerprints: list[Fingerprint]) -> None: ...
    def get(self, source_id: str) -> list[Fingerprint]: ...
    def candidates(self, query: list[Fingerprint], limit: int = 20) -> list[str]:
        """Source ids worth aligning, best first. Recall matters more than precision."""
        ...


class Aligner(Protocol):  # lane: align
    def align(
        self, query: list[Fingerprint], source_id: str, reference: list[Fingerprint]
    ) -> tuple[list[Correspondence], list[Evidence]]:
        """Visual and audio are aligned independently and returned separately."""
        ...

    def reconstruct(
        self, query: MediaAsset, correspondences: list[Correspondence]
    ) -> tuple[Timeline, list[Evidence]]: ...


class Perceiver(Protocol):  # lane: perception
    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]: ...
    def leads(self, observations: list[Observation]) -> list[Lead]: ...


class Skeptic(Protocol):  # lane: perception
    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        """May keep or lower the status, never raise it."""
        ...


class Interpreter(Protocol):  # lane: perception
    def explain(
        self, edit: EditOperation, submitted: list[Observation], source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        """What the edit changes in meaning. Returns interpretation=True and cites the measured evidence."""
        ...


class Connector(Protocol):  # lane: discovery
    policy: ConnectorPolicy

    def search(self, lead: Lead) -> list[Source]: ...
    def fetch(self, source: Source) -> Path | None:
        """Must return None when policy.may_fetch_media is False."""
        ...


class Ledger(Protocol):  # lane: ledger
    def append(self, investigation_id: str, kind: str, payload: dict) -> LedgerEvent: ...
    def read(self, investigation_id: str, after_seq: int = -1) -> Iterator[LedgerEvent]: ...
