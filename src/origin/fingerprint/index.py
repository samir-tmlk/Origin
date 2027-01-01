"""Implements ports.Index on one SQLite file in ORIGIN_DATA_DIR."""

import os
import sqlite3
import zlib
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from origin.contracts import Fingerprint, Modality

MAX_DISTANCE = 72  # of 256 bits. PDQ calls 31 a match; the aligner can be that strict, this cannot
VISUAL_SLOT = 1.0  # seconds of offset that count as the same alignment
AUDIO_SLOT = 0.1
MIN_LANDMARKS = 5  # fewer is no lead at all; chance can reach more, but ranks below a real match

SCHEMA = """
CREATE TABLE IF NOT EXISTS prints (
    id INTEGER PRIMARY KEY, source_id TEXT NOT NULL, asset_id TEXT NOT NULL, modality TEXT NOT NULL,
    mirrored INTEGER NOT NULL, body BLOB NOT NULL, UNIQUE (source_id, modality, mirrored)
);
CREATE TABLE IF NOT EXISTS frames (print_id INTEGER PRIMARY KEY, times BLOB NOT NULL, hashes BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS landmarks (
    hash TEXT, print_id INTEGER, time REAL, PRIMARY KEY (hash, print_id, time)
) WITHOUT ROWID;
"""


class Index:
    def __init__(self, data_dir: Path | str | None = None):
        folder = Path(data_dir or os.environ.get("ORIGIN_DATA_DIR") or "data")
        folder.mkdir(parents=True, exist_ok=True)
        self._path = folder / "fingerprints.sqlite"
        with self._open() as db:
            db.executescript(SCHEMA)

    def add(self, source_id: str, fingerprints: list[Fingerprint]) -> None:
        """Replaces what the source had for the same modality, and everything from a different asset."""
        slots = {(fp.modality, fp.mirrored) for fp in fingerprints}
        if len(slots) < len(fingerprints) or len({fp.asset_id for fp in fingerprints}) > 1:
            raise ValueError("a source takes one fingerprint per modality, all from one asset")
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            for fp in fingerprints:
                _remove_replaced(db, source_id, fp)
                print_id = db.execute(
                    "INSERT INTO prints (source_id, asset_id, modality, mirrored, body) VALUES (?, ?, ?, ?, ?)",
                    (source_id, fp.asset_id, fp.modality, fp.mirrored, zlib.compress(fp.model_dump_json().encode())),
                ).lastrowid
                if fp.modality is Modality.VISUAL:
                    row = (print_id, np.array(fp.times, "<f8").tobytes(), _pack(fp.hashes).tobytes())
                    db.execute("INSERT INTO frames VALUES (?, ?, ?)", row)
                else:
                    rows = ((h, print_id, t) for h, t in zip(fp.hashes, fp.times))
                    db.executemany("INSERT OR IGNORE INTO landmarks VALUES (?, ?, ?)", rows)

    def get(self, source_id: str) -> list[Fingerprint]:
        """Empty if the source is not indexed."""
        with self._open() as db:
            rows = db.execute("SELECT body FROM prints WHERE source_id = ? ORDER BY id", (source_id,)).fetchall()
        return [Fingerprint.model_validate_json(zlib.decompress(body)) for (body,) in rows]

    def candidates(self, query: list[Fingerprint], limit: int = 20) -> list[str]:
        """Each modality scores a source by the share of the query that agrees on one time offset.

        The two shares are added. Several prints of one modality (plain and mirrored) count as their best.
        """
        scores: dict[str, dict[Modality, float]] = defaultdict(dict)
        with self._open() as db:
            for fp in query:
                if not fp.hashes:
                    continue
                votes = _visual_votes if fp.modality is Modality.VISUAL else _audio_votes
                for source_id, count in votes(db, fp):
                    share = min(1.0, count / len(fp.hashes))
                    scores[source_id][fp.modality] = max(share, scores[source_id].get(fp.modality, 0.0))
        ranked = sorted(scores, key=lambda source_id: (-sum(scores[source_id].values()), source_id))
        return ranked[: max(limit, 0)]

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection per call, so an index can be shared between threads and processes."""
        db = sqlite3.connect(self._path, timeout=60)
        try:
            with db:
                yield db
        finally:
            db.close()


def _remove_replaced(db: sqlite3.Connection, source_id: str, new: Fingerprint) -> None:
    old = db.execute(
        "SELECT id FROM prints WHERE source_id = ? AND (asset_id != ? OR (modality = ? AND mirrored = ?))",
        (source_id, new.asset_id, new.modality, new.mirrored),
    ).fetchall()
    for print_id in old:
        db.execute("DELETE FROM landmarks WHERE print_id = ?", print_id)
        db.execute("DELETE FROM frames WHERE print_id = ?", print_id)
        db.execute("DELETE FROM prints WHERE id = ?", print_id)


def _pack(hashes: list[str]) -> np.ndarray:
    if any(len(h) != 64 for h in hashes):
        raise ValueError("a visual hash must be 64 hex characters")
    return np.frombuffer(bytes.fromhex("".join(hashes)), np.uint64).reshape(-1, 4)


def _visual_votes(db: sqlite3.Connection, query: Fingerprint) -> Iterator[tuple[str, int]]:
    """For each source, the query frames that look like one of its frames at the best offset."""
    hashes, times = _pack(query.hashes), np.array(query.times)
    rows = db.execute("SELECT source_id, times, hashes FROM prints JOIN frames ON print_id = id")
    for source_id, its_times, its_hashes in rows:
        its_times = np.frombuffer(its_times, "<f8")
        its_hashes = np.frombuffer(its_hashes, np.uint64).reshape(-1, 4)
        if not len(its_times):
            continue
        votes: dict[int, int] = defaultdict(int)
        step = max(1, 2_000_000 // len(its_times))  # bounds memory on long videos
        for low in range(0, len(times), step):
            different = np.bitwise_count(hashes[low : low + step, None] ^ its_hashes[None]).sum(axis=2)
            mine, its = np.nonzero(different <= MAX_DISTANCE)
            slots = np.floor((its_times[its] - times[low + mine]) / VISUAL_SLOT).astype(np.int64)
            # Slots overlap by half, since a true offset often falls on an edge. A frame votes once per
            # slot, however many similar frames a static source has there.
            pairs = np.stack([np.concatenate([slots, slots - 1]), np.concatenate([mine, mine])])
            slots = np.unique(pairs, axis=1)[0]
            for slot, count in zip(*np.unique(slots, return_counts=True)):
                votes[int(slot)] += int(count)
        if votes:
            yield source_id, max(votes.values())


def _audio_votes(db: sqlite3.Connection, query: Fingerprint) -> Iterator[tuple[str, int]]:
    """For each source, the query landmarks it shares at the best offset."""
    db.execute("CREATE TEMP TABLE IF NOT EXISTS wanted (n INTEGER PRIMARY KEY, hash TEXT, time REAL)")
    db.execute("DELETE FROM wanted")
    db.executemany("INSERT INTO wanted (hash, time) VALUES (?, ?)", zip(query.hashes, query.times))
    # The cast truncates towards zero, so offsets are shifted to be positive first.
    rows = db.execute(
        """SELECT print_id, CAST((l.time - w.time) / ? + 1e9 AS INTEGER) AS slot, COUNT(DISTINCT w.n)
           FROM wanted w CROSS JOIN landmarks l ON l.hash = w.hash GROUP BY print_id, slot""",
        (AUDIO_SLOT,),
    )
    votes: dict[int, dict[int, int]] = defaultdict(dict)
    for print_id, slot, count in rows:
        votes[print_id][slot] = count
    for print_id, its_votes in votes.items():
        # Two neighbouring slots together, for the same reason as above.
        best = max(count + its_votes.get(slot + 1, 0) for slot, count in its_votes.items())
        if best >= MIN_LANDMARKS:
            source_id, = db.execute("SELECT source_id FROM prints WHERE id = ?", (print_id,)).fetchone()
            yield source_id, best
