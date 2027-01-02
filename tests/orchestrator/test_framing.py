"""Cropped and letterboxed pictures, on synthetic clips. The regions deliberately differ from the benchmark's."""

import subprocess
import wave

import numpy as np
import pytest

from origin.contracts import EditKind, LedgerEvent, Modality, Tier
from origin.ledger import fold_report
from origin.orchestrator import decompile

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


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    folder = tmp_path_factory.mktemp("framing")
    return {name: source(folder, name, seed) for seed, name in enumerate(("one", "two"))}


def edited(path, out, filters, sound=None):
    """Seconds 2 to 7 of the picture, with its own sound or the same seconds of another file's."""
    ffmpeg(
        "-ss", 2, "-i", path, "-ss", 2, "-i", sound or path, "-map", "0:v", "-map", "1:a", "-t", 5,
        "-vf", filters, out,
    )  # fmt: skip
    return out


def crops(report):
    return [edit for edit in report.timeline.edits if edit.kind is EditKind.CROPPED]


def through_ledger(report):
    """What a consumer does with the report: every claim has to survive the ledger's own checks."""
    items = [
        *(("source", s) for s in report.sources),
        *(("evidence", e) for e in report.evidence),
        *(("correspondence", c) for c in report.correspondences),
        ("timeline", report.timeline),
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


@pytest.mark.parametrize(
    ("region", "mirrored"),
    [
        ((0.0, 0.0, 0.7, 0.7), False),
        ((0.35, 0.3, 0.95, 0.9), False),
        ((0.05, 0.05, 0.95, 0.95), False),
        ((0.2, 0.0, 0.8, 1.0), False),
        ((0.1, 0.25, 0.75, 0.9), True),
    ],
)
def test_crop_region_is_measured(sources, tmp_path, region, mirrored):
    left, top, right, bottom = region
    filters = f"crop=iw*{right - left:.2f}:ih*{bottom - top:.2f}:iw*{left}:ih*{top},scale={WIDTH}:{HEIGHT}"
    if mirrored:
        filters += ",hflip"
    report = decompile(edited(sources["one"], tmp_path / "query.mp4", filters), sources)

    assert {b.source_id for b in report.timeline.blocks} == {"one"}
    assert abs(report.timeline.blocks[0].reference.start - 2) < 0.3
    (edit,) = crops(report)
    (proof,) = [e for e in report.evidence if e.id in edit.evidence_ids and "crop_region" in e.data]
    assert proof.tier is Tier.MEASURED
    assert proof.data["crop_region"] == pytest.approx(region, abs=0.03)
    assert any(e.kind is EditKind.MIRRORED for e in report.timeline.edits) == mirrored
    assert through_ledger(report).timeline == report.timeline


@pytest.mark.parametrize(
    "filters",
    [
        f"scale={WIDTH}:{HEIGHT}",
        f"scale=iw*0.7:ih*0.7,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
    ],
)
def test_whole_picture_is_not_called_cropped(sources, tmp_path, filters):
    report = decompile(edited(sources["one"], tmp_path / "query.mp4", filters), sources)
    assert {b.source_id for b in report.timeline.blocks} == {"one"}
    assert not crops(report)
    through_ledger(report)


def test_sound_does_not_attribute_another_picture(sources, tmp_path):
    """The cropped picture of an unsearched source, over sound that is in the corpus."""
    filters = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
    query = edited(sources["one"], tmp_path / "query.mp4", filters, sound=sources["two"])
    report = decompile(query, {"two": sources["two"]})
    assert any(m.modality is Modality.AUDIO for m in report.correspondences)
    assert all(block.source_id is None for block in report.timeline.blocks)
    assert not crops(report)


def test_still_picture_is_not_placed_by_its_sound(sources, tmp_path):
    """A frozen frame fits every moment of a still source, so its pixels cannot say when it is from."""
    still = tmp_path / "still.mp4"
    freeze = f"[0:v]trim=end_frame=1,loop=loop=-1:size=1,setpts=N/{RATE}/TB[v]"
    ffmpeg(
        "-ss", 3, "-i", sources["one"], "-i", sources["one"], "-filter_complex", freeze,
        "-map", "[v]", "-map", "1:a", "-r", RATE, "-t", SECONDS, still,
    )  # fmt: skip
    filters = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
    report = decompile(edited(still, tmp_path / "query.mp4", filters), {"still": still})
    assert any(m.modality is Modality.AUDIO for m in report.correspondences)
    assert all(block.source_id is None for block in report.timeline.blocks)
