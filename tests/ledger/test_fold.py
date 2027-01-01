import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from origin.contracts import Investigation, MediaAsset
from origin.ledger import Ledger, fold_report

INVESTIGATION = Investigation(
    id="inv",
    submission=MediaAsset(id="sub", path="uploads/sub", duration=1.0, sha256="0"),
    state="running",
    created_at=datetime(2027, 1, 1, tzinfo=UTC),
)


def test_a_failure_survives_a_later_completion_and_a_replaced_unresolved_list(tmp_path):
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.append("inv", "failure", {"component": "connector:x", "message": "timeout"})
    ledger.append("inv", "stage", {"state": "complete", "unresolved": ["0-1 s"]})

    report = fold_report(ledger.read("inv"), investigation=INVESTIGATION)

    assert report.investigation.state == "partial"
    assert report.unresolved == ["0-1 s", "connector:x failed: timeout"]


def test_stored_entries_cannot_be_rewritten(tmp_path):
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.append("inv", "stage", {"state": "queued"})
    with closing(sqlite3.connect(tmp_path / "l.sqlite")) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE events SET payload = '{}'")


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM events",
        "INSERT OR REPLACE INTO events VALUES ('inv', 0, 'stage', '[]', 'x')",
        "REPLACE INTO events VALUES ('inv', 0, 'stage', '[]', 'x')",
        "UPDATE OR REPLACE events SET seq = 0 WHERE seq = 1",
        "INSERT INTO events VALUES ('inv', -1, 'stage', '[]', 'x')",
    ],
)
def test_stored_entries_cannot_be_removed_or_replaced(tmp_path, statement):
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.append("inv", "stage", {"state": "queued"})
    ledger.append("inv", "stage", {"state": "running"})
    before = list(ledger.read("inv"))

    autocommit = sqlite3.connect(tmp_path / "l.sqlite", isolation_level=None)
    with closing(autocommit) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute(statement)

    assert list(ledger.read("inv")) == before


def test_non_finite_numbers_are_not_recorded(tmp_path):
    ledger = Ledger(tmp_path / "l.sqlite")
    with pytest.raises(ValueError):
        ledger.append("inv", "stage", {"score": float("nan")})
    assert list(ledger.read("inv")) == []
