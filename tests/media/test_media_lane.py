"""Lane tests for origin.media. Every clip is generated here with FFmpeg (synthetic fixtures)."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from origin.media import AUDIO_RATE, Media, MediaError
from origin.media._ffmpeg import stream


def ffmpeg(path: Path, *args: str) -> Path:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args, str(path)], check=True, timeout=30)
    return path


def lavfi(source: str) -> list[str]:
    return ["-f", "lavfi", "-i", source]


@pytest.fixture
def two_colours(tmp_path):
    """Black until 1.2 s, then white; 25 fps."""
    graph = "color=black:s=320x180:r=25:d=1.2[a];color=white:s=320x180:r=25:d=1.8[b];[a][b]concat"
    return ffmpeg(tmp_path / "two.mp4", *lavfi(graph), "-c:v", "mpeg4", "-movflags", "+faststart")


def test_frames_show_what_is_on_screen_at_their_timestamp(two_colours):
    media = Media()
    frames = list(media.frames(media.ingest(two_colours), fps=2, max_side=64))
    assert [time for time, _ in frames] == [0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert [frame.mean() > 128 for _, frame in frames] == [False, False, False, True, True, True]
    assert frames[0][1].shape == (36, 64, 3)


def test_audio_is_mono_16k_on_the_file_clock(tmp_path):
    # The tone starts 1 s into the file; the picture starts at 0.
    clip = ffmpeg(
        tmp_path / "late.mkv",
        *lavfi("color=blue:s=64x64:r=25:d=2"),
        "-itsoffset", "1", *lavfi("sine=frequency=440:duration=1:sample_rate=48000"),
        "-ac", "2", "-c:v", "mpeg4", "-c:a", "pcm_s16le",
    )  # fmt: skip
    media = Media()
    samples = media.audio(media.ingest(clip))
    assert samples.dtype == np.float32 and samples.ndim == 1
    assert len(samples) / AUDIO_RATE == pytest.approx(2, abs=0.05)
    assert np.abs(samples[: int(0.95 * AUDIO_RATE)]).max() < 0.01
    assert np.abs(samples[int(1.05 * AUDIO_RATE) : int(1.95 * AUDIO_RATE)]).max() > 0.05


def test_audio_of_silent_file_is_refused(two_colours):
    media = Media()
    with pytest.raises(MediaError, match="no audio"):
        media.audio(media.ingest(two_colours))


def test_truncated_file_is_refused(two_colours):
    data = two_colours.read_bytes()
    two_colours.write_bytes(data[: len(data) * 2 // 3])
    with pytest.raises(MediaError):
        Media().ingest(two_colours)


@pytest.mark.parametrize(
    "script",
    ["ffconcat version 1.0\nfile '{clip}'\n", "#EXTM3U\n#EXTINF:3,\n{clip}\n#EXT-X-ENDLIST\n"],
    ids=["concat", "playlist"],
)
def test_script_pointing_at_a_local_file_is_refused(tmp_path, two_colours, script):
    path = tmp_path / "disguised.mp4"
    path.write_text(script.format(clip=two_colours))
    with pytest.raises(MediaError):
        Media().ingest(path)


def test_configured_limits(two_colours):
    with pytest.raises(MediaError, match="limit"):
        Media(max_duration=2).ingest(two_colours)
    with pytest.raises(MediaError, match="size"):
        Media(max_bytes=100).ingest(two_colours)


@pytest.mark.parametrize("name", ["concat:a.mkv", "-y %03d.mkv"])
def test_file_names_are_never_read_as_options_or_protocols(tmp_path, monkeypatch, name):
    source = ffmpeg(tmp_path / "plain.mkv", *lavfi("color=red:s=64x64:r=10:d=1"), "-c:v", "mpeg4")
    source.rename(tmp_path / name)
    monkeypatch.chdir(tmp_path)
    assert Media().ingest(Path(name)).duration == pytest.approx(1, abs=0.1)


def test_rotated_video_reports_and_decodes_displayed_size(tmp_path, two_colours):
    rotated = ffmpeg(tmp_path / "rotated.mp4", "-display_rotation", "90", "-i", str(two_colours), "-c", "copy")
    media = Media()
    asset = media.ingest(rotated)
    assert (asset.width, asset.height) == (180, 320)
    _, frame = next(iter(media.frames(asset)))
    assert frame.shape == (320, 180, 3)


def test_cover_art_does_not_make_audio_a_video(tmp_path):
    cover = ffmpeg(tmp_path / "cover.png", *lavfi("color=red:s=64x64"), "-frames:v", "1")
    song = ffmpeg(
        tmp_path / "song.m4a",
        *lavfi("sine=duration=1"), "-i", str(cover),
        "-map", "0:a", "-map", "1:v", "-c:a", "aac", "-c:v", "png", "-disposition:v:0", "attached_pic",
    )  # fmt: skip
    with pytest.raises(MediaError, match="no video"):
        Media().ingest(song)


def test_stream_times_out_and_stops_the_process():
    # -re paces the source in real time, so 30 s of video cannot finish within the timeout.
    args = ["ffmpeg", "-nostdin", "-v", "error", "-re", *lavfi("color=s=16x16:r=1:d=30"),
            "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]  # fmt: skip
    with pytest.raises(TimeoutError):
        list(stream(args, 256, timeout=0.5))
