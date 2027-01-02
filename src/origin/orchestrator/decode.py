"""Small grey stills and plain sound of a media file, for comparing both at known times.

`ports.Media` offers neither, so this reads the file itself and asks nothing more of the media lane.
Times follow the contract: seconds from the start of the file.
"""

import json
import math
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 4.0  # stills per second
SIDE = 320  # longer side of a still, in pixels; smaller pictures are not enlarged
SOUND_RATE = 16_000  # mono samples per second

# Files are untrusted: only local files, only containers that hold their own media (no playlists), and any
# decoding error is a failure.
_INPUT = [
    "-protocol_whitelist", "file",
    "-format_whitelist", "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf",
]  # fmt: skip


@dataclass(frozen=True)
class Stills:
    """Grey frames of one file by time. `load` returns the frame at an index."""

    times: np.ndarray
    load: Callable[[int], np.ndarray]

    def at(self, t: float) -> np.ndarray | None:
        """The still nearest to `t`, if one was sampled there."""
        if not len(self.times):
            return None
        i = int(np.abs(self.times - t).argmin())
        return self.load(i) if abs(self.times[i] - t) <= 0.5 / FPS + 1e-6 else None


def _clock(path: Path) -> tuple[float, float]:
    """The file's first timestamp, and the seconds from there to the first picture."""
    command = [
        "ffprobe", "-v", "error", *_INPUT, "-select_streams", "V:0",
        "-show_entries", "stream=start_time:format=start_time", "-of", "json", f"file:{path}",
    ]  # fmt: skip
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False)
    if done.returncode:
        raise RuntimeError(f"ffprobe failed on {path.name}: {_tail(done.stderr)}")
    info = json.loads(done.stdout)

    def seconds(entry: dict) -> float | None:
        try:
            value = float(entry["start_time"])
        except (KeyError, ValueError):  # ffprobe leaves it out or writes "N/A"
            return None
        return value if math.isfinite(value) else None

    start = seconds(info.get("format", {})) or 0.0
    picture = seconds((info.get("streams") or [{}])[0])
    return start, 0.0 if picture is None else max(0.0, picture - start)


def read_stills(path: Path, duration: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield the picture on screen every 1/FPS seconds, none earlier than the first picture."""
    start, delay = _clock(path)
    filters = (
        # Count from the file's first timestamp, whichever stream holds it; slot i then shows the last
        # frame at or before i/FPS.
        f"setpts=PTS-({start:.6f})/TB,fps=fps={FPS!r}:start_time=0:round=up,"
        f"scale='min({SIDE},iw)':'min({SIDE},ih)':force_original_aspect_ratio=decrease,format=gray"
    )
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", *_INPUT, "-i", f"file:{path}",
        "-map", "0:V:0", "-vf", filters, "-c:v", "pgm", "-f", "image2pipe", "pipe:1",
    ]  # fmt: skip
    limit = 60 + 4 * duration
    overran = threading.Event()
    count = 0
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log) as process,
    ):
        timer = threading.Timer(limit, lambda: (overran.set(), process.kill()))
        timer.start()
        try:
            while process.stdout.readline():  # "P5"
                width, height = map(int, process.stdout.readline().split())
                process.stdout.readline()  # the largest value, 255
                data = process.stdout.read(width * height)
                if len(data) < width * height:
                    raise RuntimeError(f"ffmpeg stopped in the middle of a frame of {path.name}")
                count += 1
                # Slots before the first picture are filled with copies of it. Keep only the one during
                # which it appears, at the time it appears.
                if count / FPS > delay:
                    yield max((count - 1) / FPS, delay), np.frombuffer(data, np.uint8).reshape(height, width)
            status = process.wait()
        finally:
            timer.cancel()
            process.kill()
        if overran.is_set():
            raise RuntimeError(f"reading frames of {path.name} was stopped after {limit:.0f} s")
        log.seek(0)
        message = log.read()
        if status or message:  # ffmpeg can report damage and still exit with 0
            raise RuntimeError(f"ffmpeg failed on {path.name} (exit {status}): {_tail(message)}")
    if not count:
        raise RuntimeError(f"no video frame could be decoded from {path.name}")


def read_sound(path: Path, duration: float) -> np.ndarray:
    """The first audio stream; sample i is at i/SOUND_RATE. Gaps and a late start are silence."""
    start, _ = _clock(path)
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", *_INPUT, "-i", f"file:{path}",
        "-map", "0:a:0", "-af", f"asetpts=PTS-({start:.6f})/TB,aresample={SOUND_RATE}:async=1:first_pts=0",
        "-ac", "1", "-t", f"{duration:.6f}", "-f", "s16le", "pipe:1",
    ]  # fmt: skip
    done = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60 + 4 * duration, check=False
    )
    if done.returncode or done.stderr.strip():
        raise RuntimeError(f"ffmpeg failed on {path.name} (exit {done.returncode}): {_tail(done.stderr)}")
    if not done.stdout:
        raise RuntimeError(f"no sound could be decoded from {path.name}")
    return np.frombuffer(done.stdout, "<i2").astype(np.float32) / 32768


def cut(path: Path, start: float, end: float, out: Path) -> None:
    """Write these seconds of a file as a small MP4, for a model that samples about one frame per second."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", *_INPUT, "-ss", f"{start:.6f}", "-i", f"file:{path}",
        "-t", f"{end - start:.6f}", "-map", "0:V:0", "-map", "0:a:0?",
        "-vf", "scale='min(640,iw)':'min(640,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1",
        "-movflags", "+faststart", f"file:{out}",
    ]  # fmt: skip
    done = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60 + 4 * (end - start), check=False
    )
    if done.returncode:
        raise RuntimeError(f"ffmpeg could not cut {path.name} (exit {done.returncode}): {_tail(done.stderr)}")


def _tail(message: bytes) -> str:
    return message.decode(errors="replace").strip()[-500:] or "no error message"
