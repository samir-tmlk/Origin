"""`ports.Ledger` on SQLite. There is no way to change or remove an entry; corrections are new entries."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from origin.contracts import LedgerEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    investigation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    at TEXT NOT NULL,
    PRIMARY KEY (investigation_id, seq)
) WITHOUT ROWID;  -- no hidden second key for INSERT OR REPLACE to collide on
CREATE TRIGGER IF NOT EXISTS events_are_immutable BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'the ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_are_permanent BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'the ledger is append-only'); END;
-- REPLACE removes the old row without firing the delete trigger, so inserts must go at the end.
CREATE TRIGGER IF NOT EXISTS events_only_grow BEFORE INSERT ON events
WHEN NEW.seq IS NOT (
    SELECT COALESCE(MAX(seq) + 1, 0) FROM events WHERE investigation_id = NEW.investigation_id
)
BEGIN SELECT RAISE(ABORT, 'the ledger is append-only'); END;
"""
_MAX_SEQ = 2**62  # SQLite integers are 64-bit; a larger cursor would overflow


class Ledger:
    """Safe to share between threads and processes: every call uses its own connection.

    `seq` counts from 0 within one investigation.
    """

    def __init__(self, db_path: Path | str):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30, isolation_level=None)

    def append(self, investigation_id: str, kind: str, payload: dict) -> LedgerEvent:
        if not investigation_id:
            raise ValueError("investigation_id must not be empty")
        encoded = json.dumps(payload, allow_nan=False)
        at = datetime.now(UTC)
        # Validate kind and payload shape before anything is written.
        event = LedgerEvent(
            seq=0, investigation_id=investigation_id, kind=kind, payload=json.loads(encoded), at=at
        )
        with closing(self._connect()) as db:
            # IMMEDIATE takes the write lock first, so two writers cannot pick the same seq.
            db.execute("BEGIN IMMEDIATE")
            (seq,) = db.execute(
                "SELECT COALESCE(MAX(seq) + 1, 0) FROM events WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                (investigation_id, seq, event.kind, encoded, at.isoformat()),
            )
            db.execute("COMMIT")
        return event.model_copy(update={"seq": seq})

    def read(self, investigation_id: str, after_seq: int = -1) -> Iterator[LedgerEvent]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT seq, kind, payload, at FROM events"
                " WHERE investigation_id = ? AND seq > ? ORDER BY seq",
                (investigation_id, max(-1, min(after_seq, _MAX_SEQ))),
            ).fetchall()
        return (
            LedgerEvent(
                seq=seq,
                investigation_id=investigation_id,
                kind=kind,
                payload=json.loads(payload),
                at=datetime.fromisoformat(at),
            )
            for seq, kind, payload, at in rows
        )
