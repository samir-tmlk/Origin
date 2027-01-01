"""Offline acceptance tests for the Media port using generated fixtures."""

import hashlib
import math
import subprocess
from pathlib import Path

import pytest

from origin.contracts import EPSILON, MediaAsset, Shot, ports


def make_media() -> ports.Media:
    # The port specifies behavior but leaves construction to the adapter.
    from origin.media import Media

    return Media()


def render(path: Path, *args: str) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "lavfi",
            *args,
            "-c:v",
            "mpeg4",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
        timeout=20,
    )
    return path


@pytest.fixture
def montage(tmp_path):
    # At 25 fps the three scenes contain 30, 45 and 35 frames.
    return render(
        tmp_path / "fixture $(echo injected) & cuts.mp4",
        "-i",
        "color=black:s=320x180:r=25:d=1.2[a];"
        "color=white:s=320x180:r=25:d=1.8[b];"
        "color=black:s=320x180:r=25:d=1.4[c];"
        "[a][b][c]concat=n=3:v=1:a=0",
        "-f",
        "lavfi",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        "sine=frequency=440:duration=4.4",
        "-c:a",
        "aac",
    )


def test_ingest_probes_and_hashes_file(montage):
    media = make_media()
    digest = hashlib.sha256(montage.read_bytes()).hexdigest()
    asset = media.ingest(montage)
    assert isinstance(asset, MediaAsset)
    assert asset.id
    assert asset.sha256 == digest
    assert hashlib.sha256(Path(asset.path).read_bytes()).hexdigest() == digest
    assert asset.duration == pytest.approx(4.4, abs=0.1)
    assert asset.has_audio
    assert (asset.width, asset.height) == (320, 180)
    assert asset.fps == pytest.approx(25)


def test_hard_cuts_partition_the_clip(montage):
    media = make_media()
    asset = media.ingest(montage)
    shots = media.shots(asset)
    assert len(shots) == 3
    for shot in shots:
        assert isinstance(shot, Shot)
        assert shot.asset_id == asset.id
    assert shots[0].interval.start == pytest.approx(0, abs=EPSILON)
    for left, right, cut in zip(shots[:-1], shots[1:], [1.2, 3.0], strict=True):
        assert left.interval.end == pytest.approx(cut, abs=0.2)
        assert right.interval.start == pytest.approx(cut, abs=0.2)
        assert left.interval.end == pytest.approx(right.interval.start, abs=EPSILON)
    assert shots[-1].interval.end == pytest.approx(4.4, abs=0.1)


def test_silent_continuous_clip_is_one_shot(tmp_path):
    media = make_media()
    clip = render(tmp_path / "silent.mp4", "-i", "color=blue:s=160x120:r=24:d=2.5")
    asset = media.ingest(clip)
    assert asset.has_audio is False
    assert asset.duration == pytest.approx(2.5, abs=0.1)
    (shot,) = media.shots(asset)
    assert shot.asset_id == asset.id
    assert shot.interval.start == pytest.approx(0, abs=EPSILON)
    assert shot.interval.end == pytest.approx(2.5, abs=0.1)


def assert_refused(media: ports.Media, path: Path):
    # The port has no error type. Unimplemented methods and timeouts are not refusals.
    try:
        media.ingest(path)
    except (NotImplementedError, subprocess.TimeoutExpired, TimeoutError):
        raise
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        assert str(error).strip()
    else:
        pytest.fail(f"ingest returned normally for {path.name}")


def test_corrupt_video(tmp_path):
    media = make_media()
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"\x00\x00\x00\x20ftypisom")
    assert_refused(media, path)


@pytest.mark.parametrize("suffix", [".m3u8", ".mp4"])
@pytest.mark.usefixtures("guard_processes")
def test_remote_playlist_even_when_disguised(tmp_path, suffix):
    media = make_media()
    path = tmp_path / ("playlist" + suffix)
    path.write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:1/segment.ts\n#EXT-X-ENDLIST\n"
    )
    assert_refused(media, path)


def test_excessive_duration_with_few_frames(tmp_path):
    media = make_media()
    clip = render(tmp_path / "long.mp4", "-i", "color=blue:s=64x64:r=1/600", "-frames:v", "144")
    assert_refused(media, clip)


def test_excessive_size_with_short_video(montage):
    media = make_media()
    # Sparse padding keeps the fast-start header and the video stream intact.
    with montage.open("r+b") as stream:
        stream.truncate(16 * 1024**3)
    assert_refused(media, montage)


@pytest.fixture
def guard_processes(monkeypatch):
    # Observe real launches and waits, including subprocess.run's communicate().
    processes = []
    bounded = set()
    original_init = subprocess.Popen.__init__
    original_wait = subprocess.Popen.wait
    original_communicate = subprocess.Popen.communicate

    def launch(self, args, *positional, **kwargs):
        assert isinstance(args, (list, tuple))
        assert not kwargs.get("shell")
        if Path(args[0]).name in {"ffmpeg", "ffprobe"}:
            processes.append(self)
            assert "-protocol_whitelist" in args
            flag = args.index("-protocol_whitelist")
            protocols = set(args[flag + 1].split(","))
            assert "file" in protocols
            assert protocols.isdisjoint({"http", "https", "tcp", "udp", "tls", "*"})
        original_init(self, args, *positional, **kwargs)

    def wait(self, timeout=None):
        if timeout is not None and math.isfinite(timeout) and timeout > 0:
            bounded.add(self)
        return original_wait(self, timeout=timeout)

    def communicate(self, input=None, timeout=None):
        if timeout is not None and math.isfinite(timeout) and timeout > 0:
            bounded.add(self)
        return original_communicate(self, input=input, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "__init__", launch)
    monkeypatch.setattr(subprocess.Popen, "wait", wait)
    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    yield processes
    for process in processes:
        assert process in bounded, f"No finite timeout for {process.args}"


def test_ffmpeg_process_safeguards(montage, guard_processes):
    media = make_media()
    asset = media.ingest(montage)
    assert any(Path(process.args[0]).name == "ffprobe" for process in guard_processes)
    media.shots(asset)


def test_audio_only_container_is_not_video(tmp_path):
    path = render(tmp_path / "audio.mp4", "-i", "sine=duration=1", "-c:a", "aac")
    assert_refused(make_media(), path)
