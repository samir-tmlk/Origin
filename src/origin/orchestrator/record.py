"""Everything an investigation did, in order. The report is folded from it, so it can claim nothing else."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from origin.contracts import Evidence, Investigation, LedgerEvent, Report, Source, ports
from origin.ledger import fold_report

# What a connector told us about a source, as opposed to where the source is.
METADATA = ("title", "publisher", "published_at", "published_at_basis", "licence")


class Record:
    """Writes to the ledger as things happen, and keeps the events for the report."""

    def __init__(self, investigation: Investigation, ledger: ports.Ledger | None):
        self.evidence: dict[str, Evidence] = {}
        self.failed = False
        self._id = investigation.id
        self._ledger = ledger
        self._events: list[LedgerEvent] = []
        self._append("stage", {"investigation": investigation.model_dump(mode="json")})

    def _append(self, kind: str, payload: dict[str, Any], stored: dict[str, Any] | None = None) -> None:
        event = LedgerEvent(
            seq=len(self._events),
            investigation_id=self._id,
            kind=kind,
            payload=payload,
            at=datetime.now(UTC),
        )
        if self._ledger is not None:
            self._ledger.append(self._id, kind, payload if stored is None else stored)
        self._events.append(event)

    def stage(self, **payload: Any) -> None:
        self._append("stage", payload)

    def failure(self, component: str, message: str) -> None:
        """Makes the report partial, and is repeated in it."""
        self.failed = True
        self._append("failure", {"component": component, "message": message})

    def add(self, kind: str, *items: BaseModel) -> None:
        for item in items:
            if isinstance(item, Evidence):
                if item.id in self.evidence:  # IDs come from content: the same measurement, made again
                    continue
                self.evidence[item.id] = item
            self._append(kind, item.model_dump(mode="json"))

    def source(self, source: Source, may_persist: bool = True) -> None:
        """Metadata that may not be kept is in the returned report only. The ledger gets the ID and link."""
        payload = source.model_dump(mode="json")
        stored = payload if may_persist else payload | dict.fromkeys(METADATA)
        self._append("source", payload, stored)

    def report(self) -> Report:
        return fold_report(self._events)
