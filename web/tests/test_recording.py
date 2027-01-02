"""Check the recorded web example against the shared report and ledger contracts."""

import json
from pathlib import Path

from origin.contracts import LedgerEvent, Report

WEB = Path(__file__).resolve().parents[1]


def test_recording_matches_fixture():
    recording = json.loads((WEB / "app/fixture.json").read_text())
    report = Report.model_validate(recording["report"])
    fixture = Report.model_validate_json((WEB.parent / "tests/fixtures/report.json").read_text())
    # The API assigns a new ID and creation time when it replays the fixture.
    exclude = {"investigation": {"id", "created_at"}}
    assert report.model_dump(exclude=exclude) == fixture.model_dump(exclude=exclude)
    events = [LedgerEvent.model_validate(item) for item in recording["events"]]
    assert all(item.investigation_id == report.investigation.id for item in events)
    assert events[0].payload["fixture"] is True
    assert events[-1].payload["state"] == report.investigation.state
    assert [item.seq for item in events] == sorted({item.seq for item in events})
