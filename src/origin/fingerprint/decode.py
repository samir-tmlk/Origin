"""Small FFmpeg calls. Temporary: replace with the media lane's helpers at integration."""

import json
import re
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import BinaryIO

import numpy as np

FRAME_RATE = 4  # sampled frames per second
LONG_SIDE = 320  # every frame is scaled to this, because a PDQ hash depends on the input resolution
SAMPLE_RATE = 16000

_SAFE_INPUT = ["-protocol_whitelist", "file"]
_PTS = re.compile(rb"^\[Parsed_showinfo[^\]]*\] n: *\d+ pts: *(-?\d+) ", re.MULTILINE)


def streams(path: str) -> dict[str, int]:
    """Index of the first real video stream and the first audio stream, keyed 'video' and 'audio'."""
    args = ["ffprobe", "-v", "error", *_SAFE_INPUT, "-of", "json", "-show_entries",
            "stream=index,codec_type:stream_disposition=attached_pic", f"file:{path}"]
    done = subprocess.run(args, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    if done.returncode:
        raise RuntimeError(f"ffprobe failed: {_tail(done.stderr)}")
    found: dict[str, int] = {}
    for stream in json.loads(done.stdout).get("streams", []):
        cover_art = stream.get("disposition", {}).get("attached_pic")
        if stream.get("codec_type") in ("video", "audio") and not cover_art:
            found.setdefault(stream["codec_type"], stream["index"])
    return found


def map_frames[T](
    path: str, stream: int, duration: float, function: Callable[[np.ndarray], T]
) -> list[tuple[float, T]]:
    """Apply function to each sampled RGB frame; pair the results with the frames' own times in seconds."""
    # One real frame per 1/FRAME_RATE slot, with its own timestamp: nothing is duplicated or retimed.
    filters = (
        f"select='isnan(prev_selected_t)+gt(floor(t*{FRAME_RATE}),floor(prev_selected_t*{FRAME_RATE}))',"
        f"scale='if(gte(iw,ih),{LONG_SIDE},-1)':'if(gte(iw,ih),-1,{LONG_SIDE})':flags=area,"
        "format=rgb24,settb=1/1000000,showinfo=checksum=0"
    )
    args = ["-v", "info", "-i", f"file:{path}", "-map", f"0:{stream}", "-vf", filters,
            "-fps_mode", "passthrough", "-c:v", "ppm", "-f", "image2pipe", "pipe:1"]
    results = []
    with tempfile.TemporaryFile() as log:
        with _ffmpeg(args, duration, log) as out:
            while out.readline():  # "P6"
                width, height = map(int, out.readline().split())
                out.readline()  # maximum value, always 255 for rgb24
                data = out.read(width * height * 3)
                if len(data) < width * height * 3:
                    raise RuntimeError("ffmpeg stopped in the middle of a frame")
                results.append(function(np.frombuffer(data, np.uint8).reshape(height, width, 3)))
        log.seek(0)
        times = [int(pts) / 1e6 for pts in _PTS.findall(log.read())]
    if not results:
        raise RuntimeError("no video frame could be decoded")
    if len(times) != len(results):
        raise RuntimeError(f"ffmpeg returned {len(results)} frames but {len(times)} timestamps")
    return list(zip(times, results))


def samples(path: str, stream: int, duration: float) -> np.ndarray:
    """Mono 16 kHz samples in [-1, 1]. Sample 0 is the start of the file; timestamp gaps are silence."""
    args = ["-v", "error", "-i", f"file:{path}", "-map", f"0:{stream}",
            "-af", f"aresample={SAMPLE_RATE}:async=1:first_pts=0", "-ac", "1", "-f", "s16le", "pipe:1"]
    with tempfile.TemporaryFile() as log, _ffmpeg(args, duration, log) as out:
        data = out.read()
    if not data:
        raise RuntimeError("no audio could be decoded")
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


@contextmanager
def _ffmpeg(args: list[str], duration: float, log: BinaryIO) -> Iterator[BinaryIO]:
    """Yield FFmpeg's output. Raises if it fails or takes far longer than the media lasts."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", *_SAFE_INPUT, *args]
    limit = 60 + 4 * duration
    overran = threading.Event()
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log) as process:
        timer = threading.Timer(limit, lambda: (overran.set(), process.kill()))
        timer.start()
        try:
            yield process.stdout
            status = process.wait()
        except BaseException:
            process.kill()
            if overran.is_set():
                raise RuntimeError(f"ffmpeg was stopped after {limit:.0f} s") from None
            raise
        finally:
            timer.cancel()
    if overran.is_set():
        raise RuntimeError(f"ffmpeg was stopped after {limit:.0f} s")
    if status:
        log.seek(0)
        raise RuntimeError(f"ffmpeg failed: {_tail(log.read())}")


def _tail(message: bytes) -> str:
    return message.decode(errors="replace").strip()[-500:]
