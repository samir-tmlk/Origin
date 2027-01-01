"""Limits on what a submitted file can make FFmpeg read, decode or hold. All media is synthetic."""

import subprocess
import sys

import numpy as np
import pytest

from origin.contracts import MediaAsset, Modality
from origin.fingerprint import Fingerprinter, decode

PICTURE = ("-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=2")
SOUND = ("-f", "lavfi", "-i", "sine=d=2:r=44100")
OPUS = ("-c:a", "libopus", "-ar", 48000)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)], check=True, timeout=30)


def asset(path, duration):
    return MediaAsset(id="clip", path=str(path), duration=duration, sha256="0" * 64)


PEAK_MEMORY = """
import contextlib, resource, sys
from origin.fingerprint import decode
with contextlib.suppress(RuntimeError):
    decode.samples(sys.argv[1], 1, 1)
print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
"""
MANIFEST = (
    '<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
    'mediaPresentationDuration="PT2S" profiles="urn:mpeg:dash:profile:isoff-main:2011"><Period><AdaptationSet '
    'contentType="video"><Representation id="0" bandwidth="1" mimeType="video/mp2t">'
    "<BaseURL>private/other.ts</BaseURL></Representation></AdaptationSet></Period></MPD>"
)


@pytest.mark.parametrize("name, text", [
    ("absolute.m3u8", "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\nfile://{path}\n#EXT-X-ENDLIST\n"),
    ("playlist.mp4", "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\nprivate/other.ts\n#EXT-X-ENDLIST\n"),
    ("script.mp4", "ffconcat version 1.0\nfile private/other.ts\n"),
    ("manifest.mpd", MANIFEST),
])
def test_an_upload_cannot_name_other_local_files(tmp_path, name, text):
    other, path = tmp_path / "private" / "other.ts", tmp_path / name
    other.parent.mkdir()
    ffmpeg(*PICTURE, *SOUND, other)
    assert len(Fingerprinter().fingerprint(asset(other, 2))) == 2  # readable when it is the submitted file
    path.write_text(text.format(path=other))
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        decode.streams(str(path))
    with pytest.raises(RuntimeError, match="ffmpeg failed"):  # the decoders refuse too, not only the probe
        decode.map_frames(str(path), 0, 2, np.mean)
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        decode.samples(str(path), 0, 2)


def test_a_huge_timestamp_gap_is_not_filled_with_silence(tmp_path):
    path = tmp_path / "gap.mkv"
    ffmpeg(*PICTURE, "-itsoffset", 20000, *SOUND, *OPUS, path)
    with pytest.raises(RuntimeError, match="no audio"):
        decode.samples(str(path), 1, 1)
    # The peak covers every child so far, so it is measured in a process whose only child is this FFmpeg.
    done = subprocess.run([sys.executable, "-c", PEAK_MEMORY, str(path)], check=True, capture_output=True, timeout=60)
    unit = 1 if sys.platform == "darwin" else 1024
    assert int(done.stdout) * unit < 400e6  # filling the gap took 1.5 GB


def test_truncated_pcm_after_valid_samples_reports_failure(tmp_path):
    path = tmp_path / "truncated.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=d=5:r=16000", "-c:a", "pcm_s16le", path)
    assert len(decode.samples(str(path), 0, 5)) == 5 * decode.SAMPLE_RATE
    # Keep several seconds of valid audio and half of a final 16-bit sample.
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 40001)
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        decode.samples(str(path), 0, 5)


def test_decoding_stops_at_the_declared_duration(tmp_path):
    path = tmp_path / "long.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x240:d=30", "-f", "lavfi", "-i", "sine=d=30", path)
    assert len(decode.samples(str(path), 1, 1.5)) == 1.5 * decode.SAMPLE_RATE
    times = [t for t, _ in decode.map_frames(str(path), 0, 1.5, np.mean)]
    assert len(times) == 6
    assert max(times) < 1.5


def test_media_over_a_limit_is_refused_before_ffmpeg_runs(tmp_path, monkeypatch):
    path = tmp_path / "big.mp4"
    with path.open("wb") as stream:
        stream.truncate(decode.MAX_BYTES + 1)  # sparse, so it takes no disk space
    monkeypatch.setattr(subprocess, "run", None)
    monkeypatch.setattr(subprocess, "Popen", None)
    with pytest.raises(ValueError, match="bytes"):
        Fingerprinter().fingerprint(asset(path, 1))
    path.write_bytes(b"small")
    for duration in (decode.MAX_DURATION + 1, float("inf")):
        with pytest.raises(ValueError, match="lasts"):
            Fingerprinter().fingerprint(asset(path, duration))
    with pytest.raises(ValueError, match="regular file"):
        Fingerprinter().fingerprint(asset(tmp_path, 1))


def test_a_frame_over_the_pixel_limit_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "clip.mkv"
    ffmpeg(*PICTURE, path)
    assert decode.map_frames(str(path), 0, 1, np.mean)
    small = ["1000" if arg == str(decode.MAX_PIXELS) else arg for arg in decode._SAFE_INPUT]
    monkeypatch.setattr(decode, "_SAFE_INPUT", small)
    with pytest.raises(RuntimeError):
        decode.map_frames(str(path), 0, 1, np.mean)


@pytest.mark.parametrize("suffix", ["mp4", "mov", "mkv", "webm", "avi", "flv", "ts", "mpg", "wmv"])
def test_common_video_containers_are_accepted(tmp_path, suffix):
    path = tmp_path / f"clip.{suffix}"
    ffmpeg(*PICTURE, *SOUND, *(OPUS if suffix == "webm" else ()), path)
    assert len(Fingerprinter().fingerprint(asset(path, 2))) == 2


@pytest.mark.parametrize("suffix", ["mp3", "m4a", "aac", "flac", "wav", "opus", "aiff"])
def test_common_audio_containers_are_accepted(tmp_path, suffix):
    path = tmp_path / f"sound.{suffix}"
    ffmpeg(*SOUND, *(OPUS if suffix == "opus" else ()), path)
    assert [fp.modality for fp in Fingerprinter().fingerprint(asset(path, 2))] == [Modality.AUDIO]
