"""Synthetic clips shared by this folder's tests."""

import subprocess
import wave

import numpy as np
import pytest

from origin.contracts import LedgerEvent
from origin.ledger import fold_report

WIDTH, HEIGHT, RATE, SECONDS = 480, 270, 30, 10


def ffmpeg(*args, raw=None):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], input=raw, check=True, timeout=60)


def source(folder, name, seed):
    """Textured shapes drifting over a fixed background, with tones that differ from moment to moment."""
    rng = np.random.default_rng(seed)
    texture = np.kron(rng.integers(0, 90, (HEIGHT // 15, WIDTH // 15)), np.ones((15, 15))).astype(np.uint8)
    tiles = [np.kron(rng.integers(40, 255, (5, 6)), np.ones((8, 8))).astype(np.uint8) for _ in range(24)]
    start = rng.uniform((0, 0), (HEIGHT, WIDTH), (len(tiles), 2))
    drift = rng.uniform(-45, 45, (len(tiles), 2))
    frames = []
    for i in range(SECONDS * RATE):
        frame = texture.copy()
        for tile, (y, x) in zip(tiles, (start + drift * i / RATE) % (HEIGHT - 40, WIDTH - 48), strict=True):
            frame[int(y) : int(y) + 40, int(x) : int(x) + 48] = tile
        frames.append(frame.tobytes())
    t = np.arange(8820) / 44100
    notes = [
        sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(300, 3500, 4)) * np.exp(-4 * t)
        for _ in range(SECONDS * 5)
    ]
    sound = folder / f"{name}.wav"
    with wave.open(str(sound), "wb") as out:
        out.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        out.writeframes((np.concatenate(notes) * 5000).astype("<i2").tobytes())
    path = folder / f"{name}.mp4"
    ffmpeg(
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", RATE, "-i", "-", "-i", sound,
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-shortest", path, raw=b"".join(frames),
    )  # fmt: skip
    return path


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    """With a key, `decompile` asks Gemini. Only a test that sets one itself may do that."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture(scope="session")
def sources(tmp_path_factory):
    folder = tmp_path_factory.mktemp("orchestrator")
    return {name: source(folder, name, seed) for seed, name in enumerate(("one", "two"))}


def through_ledger(report):
    """What a consumer does with the report: every claim has to survive the ledger's own checks."""
    items = [
        *(("source", s) for s in report.sources),
        *(("evidence", e) for e in report.evidence),
        *(("correspondence", c) for c in report.correspondences),
        ("timeline", report.timeline),
        *(("finding", f) for f in report.findings),
    ]
    events = [
        LedgerEvent(
            seq=seq,
            investigation_id=report.investigation.id,
            kind=kind,
            payload=item.model_dump(mode="json"),
            at=report.investigation.created_at,
        )
        for seq, (kind, item) in enumerate(items)
    ]
    return fold_report(events, investigation=report.investigation)
