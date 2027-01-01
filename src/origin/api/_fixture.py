"""The fake pipeline: replays a recorded report into the ledger. It never looks at the submission.

Every investigation it creates carries `fixture: true` in its first event, which is how responses
stay labelled after a restart. The submission it reports is the fixture's, not the user's upload.
"""

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

from origin.contracts import Investigation, Report, ports

FIXTURE_REPORT = Path(__file__).parents[3] / "tests" / "fixtures" / "report.json"
_log = logging.getLogger(__name__)


def load(path: Path = FIXTURE_REPORT) -> Report:
    return Report.model_validate_json(path.read_text())


def start(ledger: ports.Ledger, recorded: Report) -> Investigation:
    investigation = Investigation(
        id=f"inv_{uuid.uuid4().hex}",
        submission=recorded.investigation.submission,
        state="queued",
        created_at=datetime.now(UTC),
    )
    ledger.append(
        investigation.id,
        "stage",
        {"investigation": investigation.model_dump(mode="json"), "fixture": True},
    )
    return investigation


def replay(ledger: ports.Ledger, investigation_id: str, recorded: Report) -> None:
    def append(kind: str, payload: dict) -> None:
        ledger.append(investigation_id, kind, payload)

    try:
        append("stage", {"state": "running"})
        for kind, items in (
            ("source", recorded.sources),
            ("evidence", recorded.evidence),
            ("correspondence", recorded.correspondences),
            ("timeline", [recorded.timeline] if recorded.timeline else []),
            ("finding", recorded.findings),
            ("edge", recorded.edges),
        ):
            for item in items:
                append(kind, item.model_dump(mode="json"))
        append(
            "stage",
            {
                "state": recorded.investigation.state,
                "searched_scope": recorded.searched_scope,
                "unresolved": recorded.unresolved,
                "stop_reason": recorded.stop_reason,
            },
        )
    except Exception as error:  # noqa: BLE001 - whatever broke must be recorded as a failure
        _log.exception("fixture replay failed for %s", investigation_id)
        append("failure", {"component": "fixture_pipeline", "message": type(error).__name__})
        append("stage", {"state": "failed"})
