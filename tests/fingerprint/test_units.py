"""Index and fingerprint behaviour the acceptance tests do not cover. All data is synthetic."""

import subprocess
from itertools import pairwise

import numpy as np
import pytest

from origin.contracts import Fingerprint, MediaAsset, Modality
from origin.fingerprint import Fingerprinter, Index, printer
from origin.fingerprint.index import _audio_votes


def visual(seed, n=8, asset_id="a", mirrored=False):
    hashes = [row.tobytes().hex() for row in np.random.default_rng(seed).integers(0, 256, (n, 32), np.uint8)]
    return Fingerprint(asset_id=asset_id, modality=Modality.VISUAL, mirrored=mirrored,
                       times=[i / 4 for i in range(n)], hashes=hashes)


def audio(seed, n=40, asset_id="a"):
    hashes = [f"{v:07x}" for v in np.random.default_rng(seed).integers(0, 2**26, n)]
    return Fingerprint(asset_id=asset_id, modality=Modality.AUDIO, times=[i / 10 for i in range(n)], hashes=hashes)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)], check=True, timeout=30)


def asset(path, duration):
    return MediaAsset(id="clip", path=str(path), duration=duration, sha256="0" * 64)


def tones(seconds):
    rng = np.random.default_rng(3)
    t = np.arange(1600) / 16000
    notes = [np.sin(2 * np.pi * f * t) * np.hanning(1600) for f in rng.integers(200, 6000, seconds * 10)]
    return (np.concatenate(notes) * 32767).astype(np.int16)


def test_adding_again_replaces(tmp_path):
    index = Index(tmp_path)
    index.add("s", [visual(1), audio(1)])
    index.add("s", [visual(2)])
    assert index.get("s") == [audio(1), visual(2)]
    assert index.candidates([visual(1)]) == []
    assert index.candidates([visual(2)]) == index.candidates([audio(1)]) == ["s"]


def test_a_new_asset_drops_the_old_one(tmp_path):
    index = Index(tmp_path)
    index.add("s", [visual(1), audio(1)])
    index.add("s", [visual(2, asset_id="b")])
    assert index.get("s") == [visual(2, asset_id="b")]
    assert index.candidates([audio(1)]) == []


def test_a_rejected_add_changes_nothing(tmp_path):
    index = Index(tmp_path)
    index.add("s", [visual(1)])
    broken = visual(2).model_copy(update={"hashes": ["not hex"] * 8})
    for bad in ([audio(1), broken], [visual(1), visual(2)], [visual(1), audio(1, asset_id="b")]):
        with pytest.raises(ValueError):
            index.add("s", bad)
    assert index.get("s") == [visual(1)]
    assert index.candidates([audio(1)]) == []


def test_unknown_source_and_zero_limit(tmp_path):
    index = Index(tmp_path)
    index.add("s", [visual(1)])
    assert index.get("other") == []
    assert index.candidates([visual(1)], limit=0) == []


def test_agreement_on_one_offset_beats_scattered_matches(tmp_path):
    index, query = Index(tmp_path), audio(1)
    shuffled = query.model_copy(update={"times": [t * 7 for t in query.times]})
    later = query.model_copy(update={"times": [t + 100 for t in query.times]})
    index.add("a-scattered", [shuffled])
    index.add("b-shifted", [later])
    assert index.candidates([query], limit=1) == ["b-shifted"]


def test_plain_and_mirrored_queries_are_not_added_up(tmp_path):
    index = Index(tmp_path)
    plain, flipped = visual(1), visual(1, mirrored=True)
    index.add("a-half-the-frames", [visual(1, n=4)])
    index.add("b-all-sound", [audio(1)])
    assert index.candidates([plain, flipped, audio(1)], limit=1) == ["b-all-sound"]


def test_a_static_source_gets_one_vote_per_frame(tmp_path):
    """A frozen shot matches one query frame many times over. That must not outweigh two matching frames."""
    index, query = Index(tmp_path), visual(1, n=4)
    index.add("a-frozen", [visual(1).model_copy(update={"hashes": query.hashes[:1] * 8})])
    index.add("b-two-frames", [visual(1, n=2)])
    assert index.candidates([query]) == ["b-two-frames", "a-frozen"]


def test_a_repeating_landmark_counts_once_across_neighbouring_slots(tmp_path):
    """One hash every 0.05 s lines up in both slots of a window. Half a query must still score as half."""
    index, n = Index(tmp_path), 40
    times = [i / 20 for i in range(n)]
    query = Fingerprint(asset_id="a", modality=Modality.AUDIO, times=times, hashes=["1"] * 20 + ["2"] * 20)
    index.add("a-half", [query.model_copy(update={"hashes": ["1"] * 20 + ["3"] * 20})])
    index.add("b-whole", [query])
    with index._open() as db:
        assert dict(_audio_votes(db, query)) == {"a-half": 20, "b-whole": 40}
    assert index.candidates([query]) == ["b-whole", "a-half"]


def test_sources_sharing_part_of_a_steady_sound_rank_below_the_whole(tmp_path):
    """The query is 3 s of 500 Hz, then 2 s of 1000 Hz. Five of the 20 distractors share only the first tone."""
    def prints(name, first, second):
        path = tmp_path / f"{name}.flac"  # FFmpeg takes a WAV this regular for MPEG-TS
        ffmpeg("-f", "lavfi", "-i", f"aevalsrc='sin(2*PI*t*if(lt(t,3),{first},{second}))/2':d=5:s=16000", path)
        return Fingerprinter().fingerprint(asset(path, 5))

    index = Index(tmp_path / "index")
    for i in range(20):
        index.add(f"distractor-{i:02}", prints(i, 500 if i < 5 else 1400 + 200 * i, 1500 + 200 * i))
    index.add("source", prints("source", 500, 1000))
    found = index.candidates(prints("query", 500, 1000))
    assert found[0] == "source"
    assert set(found[1:6]) == {f"distractor-{i:02}" for i in range(5)}


@pytest.mark.parametrize("mirrored", [False, True])
def test_faint_checkerboard_is_ignored_even_with_many_edges(mirrored):
    y, x = np.indices((320, 320))
    cells = (x // 5 + y // 5) % 2
    rgb = np.repeat(cells[:, :, None], 3, axis=2).astype(np.uint8)
    assert printer._pdq(125 + 3 * rgb, mirrored) is None
    assert printer._pdq(255 * rgb, mirrored) is not None


def test_landmarks_do_not_depend_on_block_size(monkeypatch):
    sound = tones(20)
    whole = printer.landmarks(sound)
    monkeypatch.setattr(printer, "BLOCK", 100)
    assert printer.landmarks(sound) == whole


def test_times_are_measured_from_the_start_of_the_file(tmp_path):
    """Picture changes at 2 s and sound starts at 3 s; 30 fps does not divide evenly into the sampling rate."""
    path = tmp_path / "late.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x240:r=30:d=2", "-f", "lavfi", "-i", "mandelbrot=s=320x240:r=30",
           "-itsoffset", 3, "-f", "lavfi", "-i", "aevalsrc='sin(2*PI*t*(500+900*floor(t*5)))':d=2:s=48000",
           "-filter_complex", "[0:v][1:v]concat=n=2[v]", "-map", "[v]", "-map", "2:a", "-t", 5, path)
    picture, sound = Fingerprinter().fingerprint(asset(path, 5))
    assert np.allclose(np.diff(picture.times), 0.25, atol=0.035)
    values = [int(h, 16) for h in picture.hashes]
    jumps = [(a ^ b).bit_count() for a, b in pairwise(values)]
    assert abs(picture.times[int(np.argmax(jumps)) + 1] - 2) <= 0.035
    assert 2.9 < min(sound.times) < 3.3


def test_cover_art_is_not_a_video(tmp_path):
    cover, path = tmp_path / "cover.png", tmp_path / "song.m4a"
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x240", "-frames:v", 1, cover)
    ffmpeg("-f", "lavfi", "-i", "aevalsrc='sin(2*PI*t*(500+900*floor(t*5)))':d=2", "-i", cover, "-map", 0, "-map", 1,
           "-c:v", "copy", "-disposition:v", "attached_pic", path)
    assert [fp.modality for fp in Fingerprinter().fingerprint(asset(path, 2))] == [Modality.AUDIO]


@pytest.mark.parametrize("name, text", [
    ("remote.m3u8", "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:9/a.ts\n#EXT-X-ENDLIST\n"),
    ("empty.mp4", ""),
])
def test_remote_playlist_and_empty_file_are_failures(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    with pytest.raises((RuntimeError, ValueError)):
        Fingerprinter().fingerprint(asset(tmp_path / name, 5))
