"""Small FFmpeg calls. Temporary: replace with the media lane's helpers at integration."""

import json
import os
import re
import stat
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

MAX_BYTES = 4 * 1024**3
MAX_DURATION = 2 * 3600  # seconds
MAX_PIXELS = 8192 * 4320  # per frame, before scaling

# Containers that hold their own media. Playlists, manifests, concat scripts and image sequences are left out:
# they make FFmpeg open other local files, which the protocol list does not prevent.
_CONTAINERS = "mov,matroska,avi,flv,asf,mpeg,mpegts,ogg,gif,mp3,aac,ac3,flac,wav,w64,aiff,caf,amr"
_SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", _CONTAINERS, "-max_pixels", str(MAX_PIXELS)]
_PTS = re.compile(rb"\[Parsed_showinfo[^\]]*\] n: *\d+ pts: *(-?\d+) ")


def check_limits(path: str, duration: float) -> None:
    """Call before decoding. Raises if the media is too large or too long to process."""
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("the media path is not a regular file")
    if info.st_size > MAX_BYTES:
        raise ValueError(f"the media file has {info.st_size} bytes; the limit is {MAX_BYTES}")
    if duration > MAX_DURATION:
        raise ValueError(f"the media lasts {duration:.0f} s; the limit is {MAX_DURATION} s")


def streams(path: str) -> dict[str, int]:
    """Index of the first real video stream and the first audio stream, keyed 'video' and 'audio'."""
    args = ["ffprobe", "-v", "error", *_SAFE_INPUT, "-of", "json", "-show_entries",
            "stream=index,codec_type:stream_disposition=attached_pic", f"file:{path}"]
    with tempfile.TemporaryFile() as log:
        done = subprocess.run(
            args, check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, timeout=60
        )
        if done.returncode:
            raise RuntimeError(f"ffprobe failed: {_tail(log)}")
    found: dict[str, int] = {}
    for stream in json.loads(done.stdout).get("streams", []):
        cover_art = stream.get("disposition", {}).get("attached_pic")
        if stream.get("codec_type") in ("video", "audio") and not cover_art:
            found.setdefault(stream["codec_type"], stream["index"])
    return found


def map_frames[T](
    path: str, stream: int, duration: float, function: Callable[[np.ndarray], T]
) -> list[tuple[float, T]]:
    """Apply function to each sampled RGB frame; pair the results with the frames' own times in seconds.

    Only the first `duration` seconds are decoded.
    """
    # One real frame per 1/FRAME_RATE slot, with its own timestamp: nothing is duplicated or retimed.
    # Frames before 0 are dropped, so the number of slots bounds the number of frames.
    new_slot = f"gt(floor(t*{FRAME_RATE}),floor(prev_selected_t*{FRAME_RATE}))"
    filters = (
        f"trim=end={duration:.6f},select='gte(t,0)*(isnan(prev_selected_t)+{new_slot})',"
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
        times = [int(match[1]) / 1e6 for line in log if (match := _PTS.match(line))]
    if not results:
        raise RuntimeError("no video frame could be decoded")
    if len(times) != len(results):
        raise RuntimeError(f"ffmpeg returned {len(results)} frames but {len(times)} timestamps")
    return list(zip(times, results))


def samples(path: str, stream: int, duration: float) -> np.ndarray:
    """The first `duration` seconds as mono 16 kHz 16-bit samples.

    Sample 0 is the start of the file; timestamp gaps are silence.
    """
    # atrim has to come first: aresample fills the gap up to a late timestamp, and FFmpeg itself would hold all
    # that silence. An input -t does not cut such frames. The output -t only makes the length exact.
    args = ["-v", "error", "-i", f"file:{path}", "-map", f"0:{stream}",
            "-af", f"atrim=end={duration:.6f},aresample={SAMPLE_RATE}:async=1:first_pts=0",
            "-t", f"{duration:.6f}", "-ac", "1", "-f", "s16le", "pipe:1"]
    with tempfile.TemporaryFile() as log, _ffmpeg(args, duration, log) as out:
        data = out.read(2 * (int(duration * SAMPLE_RATE) + 1))
        if out.read(1):
            raise RuntimeError("ffmpeg returned more audio than it was asked for")
    if not data:
        raise RuntimeError("no audio could be decoded")
    return np.frombuffer(data, "<i2")


@contextmanager
def _ffmpeg(args: list[str], duration: float, log: BinaryIO) -> Iterator[BinaryIO]:
    """Yield FFmpeg's output. Raises if it fails or takes far longer than the media lasts."""
    # Without -xerror FFmpeg can report a decoding error and still exit successfully with partial output.
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror", *_SAFE_INPUT, *args]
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
        raise RuntimeError(f"ffmpeg failed: {_tail(log)}")


def _tail(log: BinaryIO) -> str:
    log.seek(max(0, log.seek(0, os.SEEK_END) - 500))
    return log.read().decode(errors="replace").strip()
