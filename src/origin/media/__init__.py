"""Media lane: ingest, shot detection, frame sampling and audio extraction (`ports.Media`).

All times are seconds from the start of the file, on the same clock for frames, audio and shots.
"""

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import closing
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from scenedetect import ContentDetector, FrameTimecode
from scenedetect.detector import FlashFilter

from origin.contracts import Interval, MediaAsset, Shot

from ._ffmpeg import CONTAINERS, PROTOCOLS, MediaError, input_args, lines, run, stream

__all__ = ["AUDIO_RATE", "Media", "MediaError"]

AUDIO_RATE = 16_000
MAX_PIXELS = 8192 * 4320
DETECT_SIDE = 256  # shot detection does not need full resolution


class Media:
    def __init__(
        self,
        max_bytes: int = 4 * 1024**3,
        max_duration: float = 3 * 3600,
        timeout: float = 1800,
        shot_threshold: float = 27.0,
        min_shot: float = 0.4,
    ):
        self.max_bytes = max_bytes
        self.max_duration = max_duration
        self.timeout = timeout
        self.shot_threshold = shot_threshold
        self.min_shot = min_shot

    # ports.Media

    def ingest(self, path: Path) -> MediaAsset:
        path = Path(path).resolve()
        if not path.is_file():
            raise MediaError(f"not a file: {path.name}")
        size = path.stat().st_size
        if not 0 < size <= self.max_bytes:
            raise MediaError(f"file is {size} bytes; accepted size is 1 to {self.max_bytes}")

        info = self._probe(path, "-show_format", "-show_streams")
        streams = info.get("streams", [])
        # A cover image in an audio file is a "video stream" too; it does not count.
        video = next(
            (
                s
                for s in streams
                if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
            ),
            None,
        )
        if video is None:
            raise MediaError("no video stream")
        width, height = video.get("width") or 0, video.get("height") or 0
        if not (width > 0 and height > 0 and width * height <= MAX_PIXELS):
            raise MediaError(f"unsupported frame size {width}x{height}")
        if _quarter_turned(video):  # FFmpeg rotates on decode, so report the displayed size
            width, height = height, width

        container = info.get("format", {})
        start = _number(container.get("start_time")) or 0.0
        declared = _declared_duration(container, streams, start)
        self._check_duration(declared)
        measured = self._packet_span(path, start)
        self._check_duration(measured)
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        tolerance = max(0.5, 2 / fps) if fps else 0.5
        if declared and measured < declared - tolerance:
            raise MediaError(f"truncated file: header says {declared:.2f} s, data ends at {measured:.2f} s")
        duration = max(declared or 0.0, measured)  # a header can understate what the file holds
        if duration <= 0:
            raise MediaError("could not determine a duration")

        # Decode the whole picture: a readable header and first frame do not prove the rest is intact.
        run(
            ["ffmpeg", "-nostdin", "-v", "error", *input_args(path), "-map", "0:V:0",
             "-fps_mode", "passthrough", "-f", "null", "-"],
            self.timeout,
        )  # fmt: skip

        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return MediaAsset(
            id=f"asset-{digest[:16]}",
            path=str(path),
            duration=duration,
            sha256=digest,
            has_audio=any(s.get("codec_type") == "audio" for s in streams),
            width=width,
            height=height,
            fps=fps,
        )

    def shots(self, asset: MediaAsset) -> list[Shot]:
        """Consecutive shots covering [0, duration]. A file without hard cuts is one shot."""
        rate = min(max(asset.fps or 30.0, 10.0), 30.0)
        detector = ContentDetector(
            threshold=self.shot_threshold,
            min_scene_len=float(self.min_shot),
            filter_mode=FlashFilter.Mode.SUPPRESS,
        )
        cuts: list[FrameTimecode] = []
        timecode = None
        for time, frame in self.frames(asset, fps=rate, max_side=DETECT_SIDE):
            timecode = FrameTimecode(math.floor(time * rate + 1e-6), fps=rate)  # the sample's slot
            cuts += detector.process_frame(timecode, frame)
        if timecode is not None:
            cuts += detector.post_process(timecode)

        times = sorted({c.frame_num / rate for c in cuts})
        edges = [0.0, *(t for t in times if 0 < t < asset.duration), asset.duration]
        return [
            Shot(asset_id=asset.id, interval=Interval(start=start, end=end))
            for start, end in pairwise(edges)
        ]

    # Helpers

    def frames(
        self, asset: MediaAsset, fps: float = 2.0, max_side: int | None = None
    ) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time, BGR uint8 image) every 1/fps seconds: the picture on screen at that time.

        No time is earlier than the first picture (video can start after the file does).
        `max_side` shrinks (never enlarges) the longer side.
        """
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError("fps must be a positive number")
        if max_side is not None and max_side < 2:
            raise ValueError("max_side must be at least 2")
        if not (asset.width and asset.height):
            raise MediaError("asset has no frame size; ingest it first")
        scale = min(1.0, max_side / max(asset.width, asset.height)) if max_side else 1.0
        width, height = (max(1, round(side * scale)) for side in (asset.width, asset.height))
        start, delay = self._clock(Path(asset.path))
        args = [
            # -copyts and setpts: see _clock.
            "ffmpeg", "-nostdin", "-v", "error", "-copyts", *input_args(Path(asset.path)), "-map", "0:V:0",
            # round=up makes output slot i hold the last source frame at or before i/fps.
            "-vf", f"setpts=PTS-({start:.6f})/TB,fps=fps={fps!r}:start_time=0:round=up,scale={width}:{height}",
            "-t", str(self.max_duration), "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]  # fmt: skip
        count = 0
        for count, data in enumerate(stream(args, width * height * 3, self.timeout), start=1):
            # The fps filter fills the slots before the first picture with copies of it. Drop them,
            # except the one during which the picture appears: report that at the time it appears.
            if count / fps > delay:
                time = max((count - 1) / fps, delay)
                yield time, np.frombuffer(data, np.uint8).reshape(height, width, 3)
        if not count:
            raise MediaError("no video frames decoded")

    def audio(self, asset: MediaAsset) -> np.ndarray:
        """The first audio stream as mono float32 samples at AUDIO_RATE; sample i is at i/AUDIO_RATE."""
        if not asset.has_audio:
            raise MediaError("asset has no audio stream")
        start, _ = self._clock(Path(asset.path))
        args = [
            "ffmpeg", "-nostdin", "-v", "error", "-copyts", *input_args(Path(asset.path)), "-map", "0:a:0",
            # Pad a late start and fill gaps with silence so sample positions stay true to the file.
            "-af", f"asetpts=PTS-({start:.6f})/TB,aresample={AUDIO_RATE}:async=1:first_pts=0",
            "-ac", "1", "-t", str(self.max_duration), "-f", "f32le", "pipe:1",
        ]  # fmt: skip
        samples = np.frombuffer(run(args, self.timeout), np.dtype("<f4"))
        if not samples.size:
            raise MediaError("no audio samples decoded")
        return samples.astype(np.float32)

    # Internals

    def _probe_args(self, path: Path, *show: str) -> list[str]:
        return [
            "ffprobe", "-v", "error", "-protocol_whitelist", PROTOCOLS, "-format_whitelist", CONTAINERS,
            *show, f"file:{path}",
        ]  # fmt: skip

    def _probe(self, path: Path, *show: str) -> dict:
        return json.loads(run(self._probe_args(path, *show, "-of", "json"), self.timeout))

    def _clock(self, path: Path) -> tuple[float, float]:
        """The file's first timestamp, and the seconds from there to the first picture.

        Decoding keeps the file's raw timestamps (-copyts) and subtracts the first one itself. Left to
        do that, FFmpeg starts MPEG-TS, MPEG and Ogg at the first packet of only the streams being
        read, which drops the delay of a late stream.
        """
        info = self._probe(
            path, "-select_streams", "V:0", "-show_entries", "stream=start_time:format=start_time"
        )
        streams = info.get("streams") or [{}]
        video = _number(streams[0].get("start_time"))
        start = _number(info.get("format", {}).get("start_time")) or 0.0
        return start, 0.0 if video is None else max(0.0, video - start)

    def _packet_span(self, path: Path, start: float) -> float:
        """Seconds of media actually present, from packet timestamps (nothing is decoded).

        Catches truncated files and headers that understate or omit the duration. Packets are read
        one at a time: the size and duration limits do not usefully bound how many there are.
        """
        args = self._probe_args(
            path, "-show_entries", "packet=pts_time,dts_time,duration_time,flags", "-of", "compact=p=0"
        )
        span = None
        with closing(lines(args, self.timeout)) as rows:
            for row in rows:
                packet = dict(field.partition("=")[::2] for field in row.split("|"))
                pts = _number(packet.get("pts_time"))
                if pts is None:  # AVI stores no presentation times for video with B-frames
                    pts = _number(packet.get("dts_time"))
                # "D" marks packets an edit list discards; they are not part of playback.
                if pts is None or "D" in packet.get("flags", ""):
                    continue
                end = pts + (_number(packet.get("duration_time")) or 0.0) - start
                span = end if span is None else max(span, end)
                self._check_duration(span)
        if span is None:
            raise MediaError("file holds no media data")
        return span

    def _check_duration(self, seconds: float | None) -> None:
        if seconds is not None and seconds > self.max_duration:
            raise MediaError(f"video is {seconds:.0f} s long; the limit is {self.max_duration:.0f} s")


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _declared_duration(container: dict, streams: list[dict], start: float) -> float | None:
    """The header's duration, counted from the start of the file like every other time here.

    Matroska and ASF headers give the timestamp at which the file ends, not how long it lasts.
    """
    declared = _number(container.get("duration"))
    name = container.get("format_name", "")
    if name == "asf":  # format.duration also adds the gap between stream starts; streams do not
        ends = [_number(stream.get("duration")) for stream in streams]
        declared = max((end for end in ends if end is not None), default=declared)
    if declared is None or not (name == "asf" or name.startswith("matroska")):
        return declared
    return declared - start


def _rate(value: str | None) -> float | None:
    try:
        rate = float(Fraction(value))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def _quarter_turned(video: dict) -> bool:
    return any(
        round(_number(side.get("rotation")) or 0) % 180 == 90 for side in video.get("side_data_list", [])
    )
