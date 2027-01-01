"""Cut a montage from known sources and write the ground truth as an `origin.contracts.Timeline`.

    python -m eval.montage --split tune --seed 7 --out DIR      # from the downloaded corpus
    python -m eval.montage --split tune --recipe r.json --out DIR

Pictures are resampled to whole output frames and sound to whole samples, so the truth is exact to one
frame by construction rather than measured afterwards. The same input gives the same bytes on the same
FFmpeg build. What each ground-truth edit means is written down in eval/README.md.
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from origin.contracts import Block, EditKind, EditOperation, Interval, Timeline

FPS = 30
WIDTH, HEIGHT = 640, 360
RATE = 48_000
SAMPLES_PER_FRAME = RATE // FPS
CROP = 0.8  # the centre 80% of each side is kept, then enlarged to fill the frame
PREROLL = 1  # seconds decoded before a cut so the picture already on screen is known
END_TOLERANCE = 0.1  # seconds by which a source's picture may stop short of its stated duration
MIN_GAP = 0.1  # a smaller jump in source time is not reported as removed material
MAX_CLIPS = 100
MAX_SECONDS = 600  # length of a montage
MAX_SOURCE_BYTES = 5 * 10**9
PROBE_TIMEOUT = 60
RENDER_TIMEOUT = (120, 10)  # seconds for a whole montage: a fixed part, and per second of its length
INPUT = (
    "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf",
    "-max_pixels", str(8192 * 4320),
)  # fmt: skip
CAPTION = (
    "drawbox=x=0:y=ih*0.80:w=iw:h=ih*0.14:color=black@0.65:t=fill,"
    "drawbox=x=iw*0.05:y=ih*0.84:w=iw*0.55:h=ih*0.02:color=white:t=fill,"
    "drawbox=x=iw*0.05:y=ih*0.88:w=iw*0.35:h=ih*0.02:color=white:t=fill,"
    "drawbox=x=iw*0.86:y=ih*0.06:w=iw*0.09:h=ih*0.10:color=yellow:t=fill"
)


class MontageError(RuntimeError):
    """FFmpeg could not read a source or write the montage, or took too long."""


class Clip(BaseModel):
    """One recipe entry. Times are seconds in the source. Replacement sound plays at normal speed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    source_id: str
    start: float = Field(ge=0)
    end: float
    crop: bool = False
    mirror: bool = False
    speed: float = Field(default=1.0, ge=0.5, le=4)  # source seconds per montage second; atempo stops at 0.5
    overlay: bool = False
    audio_source_id: str | None = None
    audio_start: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _consistent(self):
        if self.end <= self.start:
            raise ValueError("clip end must be after its start")
        if self.audio_start is not None and self.audio_source_id is None:
            raise ValueError("audio_start needs audio_source_id")
        return self

    @property
    def frames(self) -> int:
        return max(1, round((self.end - self.start) / self.speed * FPS))

    @property
    def seconds(self) -> float:
        """Length in the montage."""
        return self.frames / FPS

    @property
    def sound_start(self) -> float:
        return self.audio_start or 0.0


@dataclass(frozen=True)
class SourceInfo:
    path: Path
    duration: float
    clock: float  # the file's first timestamp; all times count from it
    sound: tuple[tuple[float, float], ...]  # the stretches that have sound; a file can lose it part way
    letterboxed: bool  # its shape differs from the montage, so it gets black bars

    def sounds(self, start: float, seconds: float) -> bool | None:
        """Is there sound all through this stretch? None if only for part of it."""
        heard = sum(max(0.0, min(b, start + seconds) - max(a, start)) for a, b in self.sound)
        slack = min(END_TOLERANCE, seconds / 4)
        if heard >= seconds - slack:
            return True
        return None if heard > slack else False


@dataclass(frozen=True)
class Montage:
    video_path: Path
    timeline_path: Path
    timeline: Timeline
    clips: list[Clip]  # one per timeline block
    treatments: list[list[str]]  # what was done to each block; empty for a plain cut


# Recipes


def random_recipe(infos: dict[str, SourceInfo], seed: int) -> list[Clip]:
    """Clips from up to four sources, with jump cuts, reordering and a random mix of treatments."""
    rng = random.Random(seed)
    usable = {}
    for source_id, info in sorted(infos.items()):
        margin = min(10.0, info.duration * 0.15)  # related videos share title and end cards
        if info.duration - 2 * margin >= 1.0:
            usable[source_id] = (margin, info.duration - margin)
    if not usable:
        raise ValueError("no source is long enough to cut from")

    groups = []
    for source_id in rng.sample(list(usable), min(len(usable), rng.randint(2, 4))):
        low, high = usable[source_id]
        length = min(rng.uniform(3, 8), high - low)
        start, group = rng.uniform(low, high - length), []
        for _ in range(rng.randint(1, 3)):
            group.append({"source_id": source_id, "start": round(start, 3), "end": round(start + length, 3)})
            start += length + rng.uniform(1, 12)  # leave something out, close enough to change the meaning
            length = rng.uniform(3, 8)
            if start + length > high:
                break
        if rng.random() < 0.35:
            rng.shuffle(group)
        groups.append(group)

    turns = [i for i, group in enumerate(groups) for _ in group]
    if rng.random() < 0.5:
        rng.shuffle(turns)  # cut back and forth between sources
    queues = [iter(group) for group in groups]
    clips = [next(queues[i]) for i in turns]

    for clip in clips:
        clip["mirror"] = rng.random() < 0.2
        clip["crop"] = rng.random() < 0.2
        clip["overlay"] = rng.random() < 0.2
        if rng.random() < 0.2:
            clip["speed"] = rng.choice([0.5, 0.75, 1.25, 1.5, 2.0])
        if rng.random() < 0.2:
            seconds = Clip(**clip).seconds
            voices = [
                s for s, (low, high) in usable.items()
                if s != clip["source_id"] and infos[s].sound and high - low > seconds
            ]  # fmt: skip
            if voices:
                voice = rng.choice(voices)
                low, high = usable[voice]
                start = round(rng.uniform(low, high - seconds), 3)
                if infos[voice].sounds(start, seconds):
                    clip |= {"audio_source_id": voice, "audio_start": start}
    chosen = [c for c in (Clip(**clip) for clip in clips) if _own_sound(c, infos) is not None]
    if not chosen:
        raise ValueError("every clip chosen loses its sound part way")
    return chosen


def _own_sound(clip: Clip, infos: dict[str, SourceInfo]) -> bool | None:
    """Does the clip's own source have sound all through it? None if only for part. Unused sound is fine."""
    if clip.audio_source_id is not None:
        return False
    return infos[clip.source_id].sounds(clip.start, clip.seconds * clip.speed)


def _check(clips: list[Clip], infos: dict[str, SourceInfo]) -> None:
    if (length := sum(c.seconds for c in clips)) > MAX_SECONDS:
        raise ValueError(f"the montage would last {length:.0f} s; the limit is {MAX_SECONDS} s")
    for clip in clips:
        duration = infos[clip.source_id].duration
        if clip.end > duration + END_TOLERANCE:
            raise ValueError(f"{clip.source_id} is {duration:.2f} s long; the clip ends at {clip.end:.2f} s")
        if clip.audio_source_id is not None:
            if not infos[clip.audio_source_id].sounds(clip.sound_start, clip.seconds):
                raise ValueError(
                    f"{clip.audio_source_id} does not have sound for all of the {clip.seconds:.2f} s "
                    f"from {clip.sound_start:.2f} s"
                )
        elif _own_sound(clip, infos) is None:
            raise ValueError(
                f"{clip.source_id} has sound for only part of {clip.start:.2f} to {clip.end:.2f} s, "
                "so the truth about that clip's sound cannot be written down"
            )


def _join(clips: list[Clip]) -> list[Clip]:
    """Merge neighbours that continue each other: there is no cut to find between them."""
    joined = clips[:1]
    for clip in clips[1:]:
        last = joined[-1]
        treatment = {"start", "end", "audio_start"}
        same = last.model_dump(exclude=treatment) == clip.model_dump(exclude=treatment)
        continues = abs(clip.start - last.end) < 0.5 / FPS
        if clip.audio_source_id is not None:
            continues &= abs(clip.sound_start - last.sound_start - last.seconds) < 0.5 / FPS
        if same and continues:
            joined[-1] = last.model_copy(update={"end": clip.end})
        else:
            joined.append(clip)
    return joined


# Ground truth


def _interval(start: float, end: float) -> Interval:
    return Interval(start=round(start, 6), end=round(end, 6))


def _blocks(clips: list[Clip], infos: dict[str, SourceInfo]) -> list[Block]:
    blocks, frame = [], 0
    for i, clip in enumerate(clips):
        reference = _interval(clip.start, clip.start + clip.seconds * clip.speed)
        sound_id, sound = None, None  # where the source is silent, the sound stays unattributed
        if clip.audio_source_id is not None:
            sound_id = clip.audio_source_id
            sound = _interval(clip.sound_start, clip.sound_start + clip.seconds)
        elif _own_sound(clip, infos):
            sound_id, sound = clip.source_id, reference
        blocks.append(
            Block(
                query=_interval(frame / FPS, (frame + clip.frames) / FPS),
                source_id=clip.source_id,
                reference=reference,
                audio_source_id=sound_id,
                audio_reference=sound,
                correspondence_ids=[f"truth-{i}"],
            )
        )
        frame += clip.frames
    return blocks


def _unused(gap: Interval, used: list[Interval]) -> list[Interval]:
    """The parts of a skipped span that the montage shows nowhere else."""
    spans, cursor = [], gap.start
    for span in [*sorted(used, key=lambda s: s.start), Interval(start=gap.end, end=gap.end + 1)]:
        if min(span.start, gap.end) - cursor > MIN_GAP:
            spans.append(Interval(start=cursor, end=min(span.start, gap.end)))
        cursor = max(cursor, span.end)
    return spans


def _edits(clips: list[Clip], blocks: list[Block]) -> list[EditOperation]:
    edits = []

    def add(kind, query, source_id, reference):
        evidence = [f"truth-edit-{len(edits)}"]
        edits.append(
            EditOperation(kind=kind, query=query, source_id=source_id, reference=reference, evidence_ids=evidence)
        )

    for clip, block in zip(clips, blocks, strict=True):
        if clip.crop:
            add(EditKind.CROPPED, block.query, block.source_id, block.reference)
        if clip.mirror:
            add(EditKind.MIRRORED, block.query, block.source_id, block.reference)
        if clip.speed != 1:
            add(EditKind.SPEED, block.query, block.source_id, block.reference)
        if clip.audio_source_id is not None:
            add(EditKind.AUDIO_REPLACED, block.query, block.audio_source_id, block.audio_reference)

    for source_id in dict.fromkeys(b.source_id for b in blocks):
        uses = [b for b in blocks if b.source_id == source_id]
        spans = [b.reference for b in uses]
        removed = []
        for i, (before, now) in enumerate(pairwise(uses), start=1):
            repeated = any(
                min(now.reference.end, s.end) - max(now.reference.start, s.start) > MIN_GAP for s in spans[:i]
            )
            if repeated:
                add(EditKind.REPEATED, now.query, source_id, now.reference)
            elif now.reference.start < before.reference.start:
                add(EditKind.REORDERED, now.query, source_id, now.reference)
            if now.reference.start - before.reference.end > MIN_GAP:
                skipped = Interval(start=before.reference.end, end=now.reference.start)
                for span in _unused(skipped, [*spans, *removed]):
                    removed.append(span)
                    add(EditKind.REMOVED, None, source_id, span)
    return edits


def _treatments(clip: Clip, info: SourceInfo) -> list[str]:
    applied = {
        "crop": clip.crop,
        "mirror": clip.mirror,
        "speed": clip.speed != 1,
        "overlay": clip.overlay,
        "audio_swap": clip.audio_source_id is not None,
        "letterbox": info.letterboxed,
    }
    return [name for name, on in applied.items() if on]


# FFmpeg


def _run(args: list[str], timeout: float) -> bytes:
    try:
        done = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=max(timeout, 0), check=False
        )
    except subprocess.TimeoutExpired:
        raise MontageError(f"{args[0]} was stopped: out of time") from None
    if done.returncode:
        raise MontageError(f"{args[0]} failed: {done.stderr.decode(errors='replace').strip()[-600:]}")
    return done.stdout


@contextmanager
def _stopped_at(deadline: float, process: subprocess.Popen) -> Iterator[threading.Event]:
    """Kill the process at the deadline, which also ends any read or write that is waiting for it.

    The event says whether that happened. The process never outlives the block.
    """
    late = threading.Event()
    timer = threading.Timer(max(0.0, deadline - time.monotonic()), lambda: (late.set(), process.kill()))
    timer.start()
    try:
        yield late
    finally:
        timer.cancel()
        process.kill()  # does nothing if it has already been waited for
        process.wait()


@lru_cache(maxsize=256)
def _sound_stretches(path: Path, clock: float, size: int, modified: int) -> tuple[tuple[float, float], ...]:
    """Where the first sound stream has packets. Size and time of change only keep the cache honest."""
    rows = _run(["ffprobe", "-v", "error", *INPUT, "-select_streams", "a:0", "-show_entries",
                 "packet=pts_time,duration_time", "-of", "compact=p=0:nk=1", f"file:{path}"], PROBE_TIMEOUT)
    stretches: list[list[float]] = []
    for row in rows.decode().split():
        start, seconds = (None if value == "N/A" else float(value) for value in row.split("|")[:2])
        if start is None:
            continue
        start, end = start - clock, start - clock + (seconds or 0.0)
        if stretches and start <= stretches[-1][1] + 0.02:  # timestamps are rounded in some containers
            stretches[-1][1] = max(stretches[-1][1], end)
        else:
            stretches.append([start, end])
    return tuple((a, b) for a, b in stretches)


def probe(path: Path) -> SourceInfo:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    if stat.st_size > MAX_SOURCE_BYTES:
        raise ValueError(f"{path.name} has {stat.st_size} bytes; the limit is {MAX_SOURCE_BYTES}")
    info = json.loads(
        _run(["ffprobe", "-v", "error", *INPUT, "-show_format", "-show_streams", "-of", "json",
              f"file:{path}"], PROBE_TIMEOUT)
    )  # fmt: skip
    streams, container = info.get("streams", []), info.get("format", {})
    video = next(
        (s for s in streams
         if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )  # fmt: skip
    if video is None or "duration" not in container:
        raise MontageError(f"{path.name} has no video stream or no duration")
    num, _, den = video.get("sample_aspect_ratio", "1:1").partition(":")
    pixel = int(num) / int(den) if int(num or 0) and int(den or 0) else 1.0
    shape = video["width"] * pixel / video["height"]
    clock = float(container.get("start_time") or 0)
    has_sound = any(s.get("codec_type") == "audio" for s in streams)
    return SourceInfo(
        path=path,
        duration=float(container["duration"]),
        clock=clock,
        sound=_sound_stretches(path, clock, stat.st_size, stat.st_mtime_ns) if has_sound else (),
        letterboxed=abs(shape / (WIDTH / HEIGHT) - 1) > 0.02,
    )


def _decode_args(info: SourceInfo, lead: int) -> list[str]:
    # -copyts keeps the file's own timestamps, so a cut never depends on how exact the seek was.
    # -xerror prevents fps and aresample from concealing decode failures.
    return ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-copyts", *INPUT,
            "-ss", str(lead), "-i", f"file:{info.path}"]  # fmt: skip


def _lead(start: float) -> int:
    return max(0, math.floor(start) - PREROLL)


def _sound(info: SourceInfo | None, start: float, clip: Clip, speed: float, deadline: float) -> bytes:
    """Exactly `clip.frames` of stereo 16-bit sound. Without a source, silence."""
    wanted = clip.frames * SAMPLES_PER_FRAME * 4
    if info is None:
        return bytes(wanted)
    lead = _lead(start)
    filters = [
        f"asetpts=PTS-({info.clock:.6f})/TB",
        f"aresample={RATE}",  # on its own first: first_pts counts samples at the rate that comes in
        f"aresample={RATE}:async=1:first_pts={lead * RATE}",  # silence for a late start or a gap
        "aformat=sample_fmts=s16:channel_layouts=stereo",
        f"atrim=start={start:.6f}:end={start + clip.seconds * speed:.6f}",
        "asetpts=PTS-STARTPTS",
    ]
    if speed != 1:
        filters.append(f"atempo={speed!r}")
    data = _run([*_decode_args(info, lead), "-map", "0:a:0", "-af", ",".join(filters),
                 "-ar", str(RATE), "-ac", "2", "-f", "s16le", "pipe:1"],
                deadline - time.monotonic())  # fmt: skip
    missing = (wanted - len(data)) / (RATE * 4)
    if missing > min(END_TOLERANCE, clip.seconds / 4):
        raise MontageError(f"{info.path.name}: {missing:.2f} s of sound from {start:.2f} s did not decode")
    return data[:wanted].ljust(wanted, b"\0")


def _picture_args(info: SourceInfo, clip: Clip) -> list[str]:
    # Output frame i shows what the source had on screen at start + i * speed / FPS. The 2 ms absorb
    # containers that round timestamps to milliseconds.
    filters = [
        "settb=AVTB",
        f"setpts=(PTS-({info.clock + clip.start + 0.002:.6f})/TB)/{clip.speed!r}",
        f"fps=fps={FPS}:start_time=0:round=up",
    ]
    if clip.crop:
        filters.append(f"crop=iw*{CROP}:ih*{CROP}")
    filters += [
        "scale=iw*sar:ih,setsar=1",
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=bicubic:out_range=tv",
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
    ]
    if clip.mirror:
        filters.append("hflip")
    if clip.overlay:
        filters.append(CAPTION)
    return [*_decode_args(info, _lead(clip.start)), "-map", "0:V:0", "-vf", ",".join(filters),
            "-frames:v", str(clip.frames), "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
            "-f", "rawvideo", "pipe:1"]  # fmt: skip


def _copy_picture(info: SourceInfo, clip: Clip, sink, deadline: float) -> None:
    """Stream exactly `clip.frames` raw frames into the encoder."""
    size = WIDTH * HEIGHT * 3 // 2
    count, frame = 0, b""
    with tempfile.TemporaryFile() as errors:
        decoder = subprocess.Popen(
            _picture_args(info, clip), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors
        )
        with _stopped_at(deadline, decoder) as late, decoder.stdout:
            while len(data := decoder.stdout.read(size)) == size:
                count, frame = count + 1, data
                sink.write(data)
            code = decoder.wait()
        if late.is_set():
            raise MontageError(f"{clip.source_id}: decoding was stopped: out of time")
        errors.seek(0)
        detail = errors.read().decode(errors="replace").strip()[-600:]
    missing = clip.frames - count
    if code or not count or missing > math.ceil(END_TOLERANCE / clip.speed * FPS) + 1:
        raise MontageError(
            f"{clip.source_id}: got {count} of {clip.frames} frames from {clip.start:.2f} s. {detail}"
        )
    sink.write(frame * missing)


def _render(clips: list[Clip], infos: dict[str, SourceInfo], target: Path) -> None:
    fixed, per_second = RENDER_TIMEOUT
    deadline = time.monotonic() + fixed + per_second * sum(c.seconds for c in clips)
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as errors:
        sound = Path(folder) / "sound.wav"
        with wave.open(str(sound), "wb") as out:
            out.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            for clip in clips:
                if clip.audio_source_id is not None:
                    data = _sound(infos[clip.audio_source_id], clip.sound_start, clip, 1.0, deadline)
                else:
                    own = infos[clip.source_id] if _own_sound(clip, infos) else None
                    data = _sound(own, clip.start, clip, clip.speed, deadline)
                out.writeframes(data)
        encoder = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
             "-i", f"file:{sound}", "-map", "0:v", "-map", "1:a",
             # A fixed thread count and bitexact output make the bytes repeatable.
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2", "-flags:v", "+bitexact",
             "-c:a", "aac", "-b:a", "128k", "-flags:a", "+bitexact", "-fflags", "+bitexact",
             "-movflags", "+faststart", f"file:{target}"],
            stdin=subprocess.PIPE, stderr=errors,
        )  # fmt: skip
        with _stopped_at(deadline, encoder) as late:
            try:
                for clip in clips:
                    _copy_picture(infos[clip.source_id], clip, encoder.stdin, deadline)
                encoder.stdin.close()
                code = encoder.wait()
            except BrokenPipeError:
                code = encoder.wait() or 1
            finally:
                with suppress(BrokenPipeError):
                    encoder.stdin.close()
        if late.is_set():
            raise MontageError("encoding was stopped: out of time")
        if code:
            errors.seek(0)
            raise MontageError(f"encoding failed: {errors.read().decode(errors='replace').strip()[-600:]}")


def build_montage(
    sources: dict[str, Path],
    output_dir: Path,
    *,
    seed: int | None = None,
    recipe: list[dict] | None = None,
) -> Montage:
    """Render montage.mp4 and its truth into `output_dir`, from a seed or from a recipe."""
    if (seed is None) == (recipe is None):
        raise ValueError("give either a seed or a recipe")
    if recipe is not None:
        if not 0 < len(recipe) <= MAX_CLIPS:
            raise ValueError(f"a recipe has 1 to {MAX_CLIPS} clips, not {len(recipe)}")
        clips = [Clip.model_validate(item) for item in recipe]
        used = {c.source_id for c in clips} | {c.audio_source_id for c in clips if c.audio_source_id}
        if unknown := sorted(used - set(sources)):
            raise ValueError(f"unknown sources: {unknown}")
        infos = {source_id: probe(sources[source_id]) for source_id in sorted(used)}
    else:
        infos = {source_id: probe(path) for source_id, path in sorted(sources.items())}
        clips = random_recipe(infos, seed)
    clips = _join(clips)
    _check(clips, infos)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "montage.mp4"
    _render(clips, infos, video_path)

    blocks = _blocks(clips, infos)
    timeline = Timeline(
        submission_asset_id=f"asset-{hashlib.sha256(video_path.read_bytes()).hexdigest()[:16]}",
        duration=blocks[-1].query.end,
        blocks=blocks,
        edits=_edits(clips, blocks),
    )
    timeline_path = output_dir / "montage.truth.json"
    timeline_path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")
    return Montage(
        video_path, timeline_path, timeline, clips, [_treatments(c, infos[c.source_id]) for c in clips]
    )


def main() -> None:
    from corpus.fetch import SPLITS, corpus_dir, local_sources

    parser = argparse.ArgumentParser(description="Build one montage from the downloaded corpus.")
    parser.add_argument("--split", choices=SPLITS, default="tune")
    parser.add_argument("--out", type=Path, required=True)
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--seed", type=int)
    how.add_argument("--recipe", type=Path, help="JSON list of clips")
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8")) if args.recipe else None
    result = build_montage(local_sources(args.split, corpus_dir()), args.out, seed=args.seed, recipe=recipe)
    print(result.video_path)
    print(result.timeline_path)


if __name__ == "__main__":
    main()
