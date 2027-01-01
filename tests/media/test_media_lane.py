"""Lane tests for origin.media. Every clip is generated here with FFmpeg (synthetic fixtures)."""

import struct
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


def damage(path: Path) -> None:
    """Overwrite a stretch of media data, leaving the container's index and the first frames intact."""
    data = bytearray(path.read_bytes())
    start = len(data) * 6 // 10
    data[start : start + 400] = b"\xff" * 400
    path.write_bytes(data)


def test_header_understating_the_duration_is_overruled_by_the_packets(tmp_path):
    clip = ffmpeg(tmp_path / "short.mkv", *lavfi("color=red:s=64x64:r=25:d=3"), "-c:v", "mpeg4")
    data = bytearray(clip.read_bytes())
    at = data.index(b"\x44\x89\x88") + 3  # Matroska Duration, a double in milliseconds
    data[at : at + 8] = struct.pack(">d", 2000.0)
    clip.write_bytes(data)
    assert Media().ingest(clip).duration == pytest.approx(3, abs=0.1)
    with pytest.raises(MediaError, match="limit"):
        Media(max_duration=2.5).ingest(clip)


def test_damage_after_the_first_frame_is_refused(tmp_path):
    clip = ffmpeg(
        tmp_path / "damaged.mov",
        *lavfi("testsrc2=s=160x120:r=10:d=3"), "-c:v", "png", "-movflags", "+faststart",
    )  # fmt: skip
    media = Media()
    asset = media.ingest(clip)
    damage(clip)
    with pytest.raises(MediaError):
        media.ingest(clip)
    with pytest.raises(MediaError):
        list(media.frames(asset))


def test_damaged_audio_is_not_returned_as_partial_samples(tmp_path):
    clip = ffmpeg(
        tmp_path / "damaged.mkv",
        *lavfi("color=blue:s=16x16:r=1:d=3"), *lavfi("anoisesrc=d=3:r=16000:seed=1"),
        "-c:v", "mpeg4", "-c:a", "flac",
    )  # fmt: skip
    media = Media()
    asset = media.ingest(clip)
    damage(clip)
    with pytest.raises(MediaError):
        media.audio(asset)


def test_no_frames_are_reported_before_the_picture_starts(tmp_path):
    clip = ffmpeg(
        tmp_path / "late-video.mkv",
        "-itsoffset", "1", *lavfi("color=white:s=64x64:r=25:d=2"),
        *lavfi("sine=duration=3"), "-c:v", "mpeg4", "-c:a", "pcm_s16le",
    )  # fmt: skip
    media = Media()
    asset = media.ingest(clip)
    assert [time for time, _ in media.frames(asset, fps=2)] == [1.0, 1.5, 2.0, 2.5]
    (shot,) = media.shots(asset)
    assert (shot.interval.start, shot.interval.end) == (0, asset.duration)


@pytest.mark.parametrize(
    ("name", "codecs"),
    [
        ("a.mp4", ["-c:v", "libx264", "-c:a", "aac"]),
        ("a.mov", ["-c:v", "libx264", "-c:a", "aac"]),
        ("a.mkv", ["-c:v", "libx264", "-c:a", "libopus"]),
        ("a.webm", ["-c:v", "libvpx-vp9", "-c:a", "libopus"]),
        ("a.ts", ["-c:v", "libx264", "-c:a", "aac"]),
        ("a.mpg", ["-c:v", "mpeg2video", "-c:a", "mp2"]),
        ("a.avi", ["-c:v", "mpeg4", "-c:a", "libmp3lame"]),
        ("a.flv", ["-c:v", "flv", "-c:a", "libmp3lame"]),
        ("a.ogv", ["-c:v", "libtheora", "-c:a", "libvorbis"]),
        ("a.wmv", ["-c:v", "wmv2", "-c:a", "wmav2"]),
    ],
)
def test_strict_decoding_accepts_intact_files(tmp_path, name, codecs):
    clip = ffmpeg(
        tmp_path / name,
        *lavfi("testsrc2=s=160x120:r=25:d=2"), *lavfi("sine=duration=2:sample_rate=48000"), *codecs,
    )  # fmt: skip
    media = Media()
    asset = media.ingest(clip)
    assert asset.duration == pytest.approx(2, abs=0.1)
    times = [time for time, _ in media.frames(asset)]
    # Some muxers start the picture a few tens of ms in, which also leaves a sample at 2.0.
    assert times[:4] == pytest.approx([0, 0.5, 1.0, 1.5], abs=0.05)
    assert len(media.audio(asset)) / AUDIO_RATE == pytest.approx(2, abs=0.1)
    assert len(media.shots(asset)) == 1


H264 = ["-c:v", "libx264", "-c:a", "aac"]
WMV = ["-c:v", "wmv2", "-c:a", "wmav2"]


def black_then_white(path: Path, codecs: list[str], video_at=0, audio_at=0, output=()) -> Path:
    """4 s of picture (black, white after 2 s) and a 3 s tone, each starting when asked."""
    graph = "color=black:s=160x120:r=25:d=2[a];color=white:s=160x120:r=25:d=2[b];[a][b]concat"
    return ffmpeg(
        path,
        "-itsoffset", str(video_at), *lavfi(graph),
        "-itsoffset", str(audio_at), *lavfi("sine=duration=3:sample_rate=48000"),
        *codecs, *output,
    )  # fmt: skip


def onset(samples: np.ndarray) -> float:
    return np.argmax(np.abs(samples) > 0.02) / AUDIO_RATE


def test_late_picture_in_a_transport_stream_keeps_its_delay(tmp_path):
    media = Media()
    asset = media.ingest(black_then_white(tmp_path / "late.ts", H264, video_at=1))
    frames = list(media.frames(asset, fps=10, max_side=32))
    assert frames[0][0] == pytest.approx(1, abs=0.1)
    assert next(time for time, frame in frames if frame.mean() > 128) == pytest.approx(3, abs=0.2)
    assert [shot.interval.start for shot in media.shots(asset)] == pytest.approx([0, 3], abs=0.2)


@pytest.mark.parametrize(
    ("name", "codecs"),
    [
        ("late.ts", H264),
        ("late.mpg", ["-c:v", "mpeg2video", "-c:a", "mp2"]),
        ("late.ogv", ["-c:v", "libtheora", "-c:a", "libvorbis"]),
    ],
)
def test_late_audio_keeps_its_delay(tmp_path, name, codecs):
    media = Media()
    asset = media.ingest(black_then_white(tmp_path / name, codecs, audio_at=1))
    assert onset(media.audio(asset)) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize(
    ("name", "codecs"),
    [("offset.mkv", H264), ("offset.webm", ["-c:v", "libvpx-vp9", "-c:a", "libopus"]), ("offset.wmv", WMV)],
)
@pytest.mark.parametrize("offset", [0.3, 5])
def test_timestamp_offset_is_not_counted_as_duration(tmp_path, name, codecs, offset):
    clip = black_then_white(tmp_path / name, codecs, output=["-output_ts_offset", str(offset)])
    media = Media(max_duration=4.5)
    asset = media.ingest(clip)
    assert asset.duration == pytest.approx(4, abs=0.1)
    assert [shot.interval.start for shot in media.shots(asset)] == pytest.approx([0, 2], abs=0.2)


def test_late_audio_in_asf_does_not_look_truncated(tmp_path):
    clip = black_then_white(tmp_path / "late.wmv", WMV, audio_at=1)
    assert Media().ingest(clip).duration == pytest.approx(4, abs=0.1)


def test_truncated_file_with_a_timestamp_offset_is_still_refused(tmp_path):
    clip = black_then_white(tmp_path / "cut.mkv", H264, output=["-output_ts_offset", "5"])
    data = clip.read_bytes()
    clip.write_bytes(data[: len(data) // 2])
    with pytest.raises(MediaError):
        Media().ingest(clip)


@pytest.mark.parametrize(
    "audio", [[], [*lavfi("sine=duration=1"), "-c:a", "libmp3lame"]], ids=["silent", "short-audio"]
)
def test_avi_packets_without_presentation_times_are_measured(tmp_path, audio):
    clip = ffmpeg(tmp_path / "b.avi", *lavfi("testsrc2=s=160x120:r=25:d=5"), *audio, "-c:v", "libx264")
    assert Media().ingest(clip).duration == pytest.approx(5, abs=0.1)

    # Understate the header's frame counts: the packets must still enforce the limit.
    data = bytearray(clip.read_bytes())
    for at in (data.index(b"avih") + 24, data.index(b"strh") + 40):  # the first stream is the video
        data[at : at + 4] = struct.pack("<I", 25)
    clip.write_bytes(data)
    with pytest.raises(MediaError, match="limit"):
        Media(max_duration=2.5).ingest(clip)
