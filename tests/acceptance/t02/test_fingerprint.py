"""Offline T02 acceptance tests. All media and source IDs are synthetic fixtures."""

import hashlib
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pdqhash
import pytest

from origin.contracts import Fingerprint, MediaAsset, Modality, ports

VISUAL, AUDIO = Modality.VISUAL, Modality.AUDIO
TRANSFORMS = ("half-resolution", "audio-only", "mirrored")
TARGETS = (7, 11, 14)


def new_index() -> ports.Index:
    from origin.fingerprint import Index

    return Index()


def new_printer() -> ports.Fingerprinter:
    from origin.fingerprint import Fingerprinter

    return Fingerprinter()


@pytest.fixture(autouse=True, scope="module")
def data_dir(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ORIGIN_DATA_DIR", str(tmp_path_factory.mktemp("t02-data")))
        yield


def ffmpeg(*args, raw=None):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", *args],
        input=raw,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    ).stdout


def asset(path, duration, size=(320, 256), audio=True):
    return MediaAsset(
        id=path.stem,
        path=str(path),
        duration=duration,
        has_audio=audio,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        width=size[0],
        height=size[1],
        fps=8 if size[0] else None,
    )


def clip(folder: Path, seed: int, blank=False):
    rng = np.random.default_rng(seed)
    # Independent asymmetric scenes and changing chords. Each scene lasts one second.
    scenes = rng.integers(16, 236, (8, 16, 20), dtype=np.uint8)
    if blank:
        scenes = 126 + scenes % 2
    frames = scenes.repeat(16, axis=1).repeat(16, axis=2)
    frequencies = rng.integers(250, 4800, (40, 4, 1))
    t = np.arange(9600) / 48000
    samples = np.sin(2 * np.pi * frequencies * t).sum(axis=1) * np.hanning(t.size) * 7500
    if blank:
        samples.fill(0)
    wav = folder / f"sound-{seed}.wav"
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.astype("<i2").repeat(2).tobytes())
    path = folder / f"generated-{seed}.mp4"
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        "320x256",
        "-r",
        "1",
        "-i",
        "-",
        "-i",
        wav,
        "-vf",
        "fps=8,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-c:a",
        "aac",
        path,
        raw=frames.tobytes(),
    )
    return asset(path, 8)


def excerpt(source, folder, transform):
    path = folder / "query"
    args = ("-i", source.path, "-ss", "2", "-t", "5")
    if transform == "audio-only":
        path = path.with_suffix(".wav")
        ffmpeg(*args, "-vn", "-ar", "16000", "-ac", "1", path)
        return asset(path, 5, (None, None))
    path = path.with_suffix(".mp4")
    half = transform == "half-resolution"
    ffmpeg(
        *args,
        "-an",
        "-vf",
        "scale=160:128" if half else "hflip",
        "-c:v",
        "libx264",
        "-crf",
        "26",
        path,
    )
    return asset(path, 5, (160, 128) if half else (320, 256), audio=False)


def checked(printer, media, expected, mirrored=False):
    prints = printer.fingerprint(media, mirrored=mirrored)
    assert len(prints) == len(expected)
    assert {fp.modality for fp in prints} == expected
    for fp in prints:
        assert isinstance(fp, Fingerprint)
        assert fp.asset_id == media.id
        assert len(fp.times) == len(fp.hashes) > 0
        assert all(0 <= t < media.duration for t in fp.times)
        assert len(set(fp.times)) > 1
        assert len(set(fp.hashes)) > 1
        assert all(fp.hashes)
        if fp.modality == VISUAL:
            assert fp.mirrored == mirrored
            assert all(re.fullmatch("[0-9a-fA-F]{64}", h) for h in fp.hashes)
    return prints


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    printer = new_printer()
    index = new_index()
    folder = tmp_path_factory.mktemp("generated")
    sources = {}
    for i in range(21):
        media = clip(folder, 301 + i)
        source_id = f"fixture-{i:02}"
        prints = checked(printer, media, {VISUAL, AUDIO})
        index.add(source_id, prints)
        sources[i] = (source_id, media, prints)
    return sources


@pytest.fixture(scope="module")
def recall(request):
    scores = {name: [] for name in TRANSFORMS}
    yield scores
    terminal = request.config.pluginmanager.getplugin("terminalreporter")
    if terminal:
        terminal.write_sep("-", "T02 generated clips, source recall@5")
        for name, hits in scores.items():
            value = f"{sum(hits)}/{len(hits)}" if hits else "unavailable"
            terminal.write_line(f"{name}  {value}  ({len(TARGETS) - len(hits)} unscored)")


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("target", TARGETS)
def test_recall_at_five(recall, corpus, target, transform, tmp_path):
    source_id, media, reference = corpus[target]
    query = excerpt(media, tmp_path, transform)
    modality = AUDIO if transform == "audio-only" else VISUAL
    prints = checked(new_printer(), query, {modality}, mirrored=transform == "mirrored")
    ranked = new_index().candidates(prints, limit=5)
    recall[transform].append(source_id in ranked[:5])
    assert len(ranked) <= 5
    assert len(set(ranked)) == len(ranked)
    assert set(ranked) <= {entry[0] for entry in corpus.values()}
    assert source_id in ranked, (transform, source_id, ranked)
    if modality == AUDIO:
        original = next(fp for fp in reference if fp.modality == AUDIO)
        assert set(prints[0].hashes).intersection(original.hashes)


def test_pdq_distances_follow_sampled_frames(tmp_path):
    media = clip(tmp_path, 82)
    prints = checked(new_printer(), media, {VISUAL, AUDIO})
    visual = next(fp for fp in prints if fp.modality == VISUAL)
    raw = ffmpeg("-i", media.path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 256, 320, 3)
    # Distances are independent of the bit order chosen for hex serialization.
    expected = [pdqhash.compute(frames[int(t * media.fps)].copy())[0] for t in visual.times]
    for i in range(1, len(expected)):
        distance = (int(visual.hashes[0], 16) ^ int(visual.hashes[i], 16)).bit_count()
        assert abs(distance - np.count_nonzero(expected[0] != expected[i])) <= 8


def test_near_uniform_video_and_silence_give_no_votes(tmp_path):
    media = clip(tmp_path, 91, blank=True)
    for mirrored in (False, True):
        prints = new_printer().fingerprint(media, mirrored=mirrored)
        assert all(not fp.hashes and not fp.times for fp in prints)
        assert new_index().candidates(prints) == []


def test_corrupt_media_reports_failure(tmp_path):
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"synthetic invalid media")
    printer = new_printer()
    with pytest.raises((RuntimeError, ValueError, OSError, subprocess.SubprocessError)):
        printer.fingerprint(asset(path, 1))


def test_persistence_in_fresh_process_and_directory_isolation(corpus, monkeypatch, tmp_path):
    source_id, _, reference = corpus[8]
    code = """
import json, sys
from origin.fingerprint import Index
print(json.dumps([fp.model_dump(mode="json") for fp in Index().get(sys.argv[1])]))
"""
    result = subprocess.check_output([sys.executable, "-c", code, source_id], timeout=30)
    restored = [Fingerprint.model_validate(fp) for fp in json.loads(result)]
    assert sorted(restored, key=lambda fp: fp.modality) == sorted(reference, key=lambda fp: fp.modality)
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    isolated = new_index()
    assert isolated.candidates(reference) == []
    isolated.add("other-directory", reference)
    assert isolated.candidates(reference, limit=1) == ["other-directory"]


def test_both_modalities_contribute_against_partial_matches(monkeypatch, tmp_path):
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    index = new_index()
    media = clip(tmp_path, 99)
    prints = checked(new_printer(), media, {VISUAL, AUDIO})
    query = [fp.model_copy(update={"asset_id": "different-query"}) for fp in prints]
    for i, fp in enumerate(prints):
        index.add(f"partial-{i}", [fp])
    index.add("together", prints)
    assert index.candidates(query, limit=1) == ["together"]
    assert index.candidates([]) == []
    empty = [fp.model_copy(update={"times": [], "hashes": []}) for fp in query]
    assert index.candidates(empty) == []
