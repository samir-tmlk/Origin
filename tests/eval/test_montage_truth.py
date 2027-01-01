"""Is the ground truth true? Sources here are generated: every frame carries its own number, and the
sound is noise, so a montage can be checked against the truth it claims."""

import json
import subprocess
import time
import wave
from itertools import pairwise

import numpy as np
import pytest

from eval import montage
from eval.montage import FPS, HEIGHT, WIDTH, SourceInfo, _edits, _join, build_montage, random_recipe
from origin.contracts import Block, EditKind, Interval

SOURCE_FPS, SECONDS, BITS, RATE = 24, 12, 9, 48_000
FORMATS = {
    "mp4": ("-c:v", "libx264", "-g", "100", "-c:a", "aac"),
    "webm": ("-c:v", "libvpx", "-b:v", "1M", "-g", "100", "-c:a", "libopus"),
    "ogv": ("-c:v", "libtheora", "-q:v", "7", "-c:a", "libvorbis", "-ar", "22050"),  # sound not at the output rate
    "ts": ("-c:v", "libx264", "-g", "100", "-c:a", "aac"),  # its clock does not start at zero
}


def ffmpeg(*args, data=None):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *map(str, args)], input=data, capture_output=True, check=True, timeout=60
    ).stdout


def noise(seed):
    return np.random.default_rng(seed).normal(0, 6000, SECONDS * RATE).clip(-30000, 30000).astype("<i2")


def make_source(folder, name, kind, seed, sound=True, heard=(0, SECONDS)):
    """Frame n shows n in binary, as light and dark vertical bars. The sound can start late or stop early."""
    numbers = np.arange(SECONDS * SOURCE_FPS)
    bits = (numbers[:, None] >> np.arange(BITS)) & 1
    frames = np.where(bits, 220, 30).astype(np.uint8).repeat(320 // BITS + 1, axis=1)[:, None, :320]
    wav = folder / f"{name}.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(noise(seed)[heard[0] * RATE : heard[1] * RATE].tobytes())
    path = folder / f"{name}.{kind}"
    audio = ("-itsoffset", heard[0], "-i", wav) if sound else ()
    ffmpeg("-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180", "-r", SOURCE_FPS, "-i", "-", *audio,
           "-pix_fmt", "yuv420p", *(FORMATS[kind] if sound else ("-c:v", "libx264")), path,
           data=frames.repeat(180, axis=1).tobytes())  # fmt: skip
    return path


def picture_delay(path):
    """Seconds from the start of the file to its first picture (MPEG-TS sound starts a little earlier)."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time:format=start_time",
         "-of", "json", str(path)]
    )  # fmt: skip
    info = json.loads(out)
    return float(info["streams"][0]["start_time"]) - float(info["format"]["start_time"])


def read_numbers(path):
    raw = ffmpeg("-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-")
    rows = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)[:, HEIGHT // 2]
    bar = 2 * (320 // BITS + 1)
    centres = np.minimum(np.arange(BITS) * bar + bar // 2, WIDTH - 8)
    return ((rows[:, centres] > 125) << np.arange(BITS)).sum(axis=1)


def read_sound(path):
    return np.frombuffer(ffmpeg("-i", path, "-ac", "1", "-ar", RATE, "-f", "s16le", "-"), "<i2").astype(float)


def sound_offset(heard, source):
    """Seconds into `source` at which `heard` starts, by cross-correlation."""
    size = len(source) + len(heard)
    product = np.fft.irfft(np.fft.rfft(source, size) * np.conj(np.fft.rfft(heard, size)), size)
    return int(np.argmax(product)) / RATE


@pytest.fixture(scope="module")
def numbered(tmp_path_factory):
    folder = tmp_path_factory.mktemp("numbered")
    paths = {kind: make_source(folder, kind, kind, seed) for seed, kind in enumerate(FORMATS)}
    return {
        **paths,
        "silent": make_source(folder, "silent", "mp4", 9, sound=False),
        "short": make_source(folder, "short", "mp4", 10, heard=(3, 7)),  # silent before 3 s and after 7 s
    }


@pytest.mark.parametrize("kind", FORMATS)
def test_picture_and_sound_come_from_exactly_where_the_truth_says(numbered, tmp_path, kind):
    other = "webm" if kind == "mp4" else "mp4"
    made = build_montage(
        numbered,
        tmp_path,
        recipe=[
            {"source_id": kind, "start": 7.31, "end": 9.5},
            {"source_id": kind, "start": 0.0, "end": 2.0, "speed": 0.5},
            {"source_id": kind, "start": 2.77, "end": 6.1, "speed": 1.5,
             "audio_source_id": other, "audio_start": 4.123},
        ],
    )  # fmt: skip
    shown = read_numbers(made.video_path)
    delay = picture_delay(numbered[kind])
    assert len(shown) == round(made.timeline.duration * FPS)
    for clip, block in zip(made.clips, made.timeline.blocks, strict=True):
        first = round(block.query.start * FPS)
        times = block.reference.start + np.arange(clip.frames) * clip.speed / FPS
        expected = np.floor((times - delay + 0.002) * SOURCE_FPS + 1e-6).clip(0)
        off = np.abs(shown[first : first + clip.frames] - expected)
        assert off.max() <= 1 and off.mean() < 0.1, f"{kind} at {clip.start}: {off}"

    heard = read_sound(made.video_path)
    for block, name in ((made.timeline.blocks[0], kind), (made.timeline.blocks[2], other)):
        part = heard[round(block.query.start * RATE) : round(block.query.end * RATE)]
        source = noise(list(FORMATS).index(name)).astype(float)
        lag = picture_delay(numbered[name])  # AAC in MPEG-TS starts with encoder padding of this length
        assert sound_offset(part, source) + lag == pytest.approx(block.audio_reference.start, abs=0.01)


def test_a_silent_source_stays_silent_and_unattributed(numbered, tmp_path):
    made = build_montage(numbered, tmp_path, recipe=[{"source_id": "silent", "start": 1, "end": 2}])
    block = made.timeline.blocks[0]
    assert block.source_id == "silent" and block.audio_source_id is None
    assert np.abs(read_sound(made.video_path)).max() < 10


def test_sound_is_attributed_only_where_the_source_has_it(numbered, tmp_path):
    def build(**clip):
        return build_montage(numbered, tmp_path, recipe=[clip])

    made = build(source_id="short", start=8, end=10)  # after the sound has ended
    assert made.timeline.blocks[0].audio_source_id is None
    assert np.abs(read_sound(made.video_path)).max() < 10

    made = build(source_id="mp4", start=1, end=3, audio_source_id="short", audio_start=4)
    assert made.timeline.blocks[0].audio_source_id == "short"
    assert sound_offset(read_sound(made.video_path), noise(10)[3 * RATE :].astype(float)) == pytest.approx(1, abs=0.01)

    for start in (0, 2, 6, 8):  # no sound, late start, early end, no sound
        with pytest.raises(ValueError, match="does not have sound"):
            build(source_id="mp4", start=1, end=3, audio_source_id="short", audio_start=start)
    for start in (2, 6):
        with pytest.raises(ValueError, match="only part"):
            build(source_id="short", start=start, end=start + 2)


def test_sound_that_does_not_decode_is_an_error_not_silence(numbered, tmp_path, monkeypatch):
    run = montage._run
    monkeypatch.setattr(montage, "_run", lambda args, timeout: b"" if "s16le" in args else run(args, timeout))
    with pytest.raises(montage.MontageError, match="did not decode"):
        build_montage(numbered, tmp_path, recipe=[{"source_id": "mp4", "start": 1, "end": 3}])


@pytest.mark.parametrize("stream", ["a:0", "v:0"])
def test_damaged_packets_in_the_middle_of_a_file_are_an_error(numbered, tmp_path, stream):
    packets = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "packet=pts_time,pos,size",
         "-of", "csv=p=0", str(numbered["mp4"])], text=True,
    )  # fmt: skip
    data = bytearray(numbered["mp4"].read_bytes())
    for row in packets.split():
        at, size, position = row.split(",")[:3]
        if 3 < float(at) < 4:
            data[int(position) : int(position) + int(size)] = b"\xff" * int(size)
    damaged = tmp_path / "damaged.mp4"
    damaged.write_bytes(data)
    with pytest.raises(montage.MontageError):
        build_montage({"a": damaged}, tmp_path / "out", recipe=[{"source_id": "a", "start": 2, "end": 5}])
    build_montage({"a": damaged}, tmp_path / "out", recipe=[{"source_id": "a", "start": 7, "end": 8}])


@pytest.mark.parametrize("stalls", ["pipe:1", "pipe:0"])  # the picture decoder, then the encoder
def test_a_stalled_ffmpeg_is_stopped_at_the_deadline(numbered, tmp_path, monkeypatch, stalls):
    start = subprocess.Popen

    def popen(args, **kwargs):
        stuck = stalls in args and ("rawvideo" in args)
        return start(["sleep", "60"] if stuck else args, **kwargs)

    monkeypatch.setattr(montage.subprocess, "Popen", popen)
    monkeypatch.setattr(montage, "RENDER_TIMEOUT", (2, 0))
    began = time.monotonic()
    with pytest.raises(montage.MontageError, match="out of time"):
        build_montage(numbered, tmp_path, recipe=[{"source_id": "mp4", "start": 1, "end": 5}])
    assert time.monotonic() - began < 15


def test_recipes_have_a_limited_length(numbered, tmp_path, monkeypatch):
    monkeypatch.setattr(montage, "_render", lambda *_: pytest.fail("nothing may be rendered"))
    clip = {"source_id": "mp4", "start": 0, "end": 12, "speed": 0.5}
    for recipe in ([clip] * 30, [clip | {"end": 0.1}] * 101):  # 720 s, and too many clips
        with pytest.raises(ValueError, match="limit|clips"):
            build_montage(numbered, tmp_path, recipe=recipe)


def test_bad_sound_swaps_and_unknown_options_are_refused(numbered, tmp_path):
    clip = {"source_id": "mp4", "start": 1, "end": 4}
    for extra in (
        {"audio_source_id": "webm", "audio_start": 10},  # runs past the end
        {"audio_source_id": "silent"},
        {"audio_source_id": "nowhere"},
        {"audio_start": 1},
        {"mirrored": True},  # the option is called mirror
        {"speed": float("nan")},
    ):
        with pytest.raises(ValueError):
            build_montage(numbered, tmp_path, recipe=[clip | extra])
    with pytest.raises(ValueError):
        build_montage(numbered, tmp_path, seed=1, recipe=[clip])


def test_clips_that_continue_each_other_are_one_block(numbered, tmp_path):
    made = build_montage(
        numbered,
        tmp_path,
        recipe=[{"source_id": "mp4", "start": 1, "end": 2}, {"source_id": "mp4", "start": 2, "end": 3}],
    )
    assert [(b.reference.start, b.reference.end) for b in made.timeline.blocks] == [(1, 3)]
    assert not made.timeline.edits


def sequence_edits(*spans):
    """Edits implied by showing these source spans one after another."""
    from eval.montage import Clip

    clips, blocks, cursor = [], [], 0.0
    for start, end in spans:
        clips.append(Clip(source_id="a", start=start, end=end))
        query = Interval(start=cursor, end=cursor + end - start)
        reference = Interval(start=start, end=end)
        blocks.append(Block(query=query, source_id="a", reference=reference, correspondence_ids=["c"]))
        cursor = query.end
    assert len(_join(clips)) == len(clips)
    return [(e.kind, e.reference.start, e.reference.end) for e in _edits(clips, blocks)]


def test_removed_material_is_only_what_the_montage_never_shows():
    assert sequence_edits((0, 2), (5, 7)) == [(EditKind.REMOVED, 2, 5)]
    # 3 to 4 is skipped at first but shown later, so it was moved, not removed.
    assert sequence_edits((0, 2), (5, 7), (3, 4)) == [
        (EditKind.REMOVED, 2, 3),
        (EditKind.REMOVED, 4, 5),
        (EditKind.REORDERED, 3, 4),
    ]
    assert sequence_edits((0, 2), (5, 7), (0, 2)) == [(EditKind.REMOVED, 2, 5), (EditKind.REPEATED, 0, 2)]


def test_random_recipes_are_valid_varied_and_independent_of_source_order(tmp_path):
    infos = {f"s{i}": SourceInfo(tmp_path, 20.0 + 30 * i, 0.0, ((0.0, 20.0 + 30 * i),) if i != 2 else (), False)
             for i in range(6)}  # fmt: skip
    seen = {"mirror": 0, "crop": 0, "overlay": 0, "speed": 0, "swap": 0, "jump": 0}
    for seed in range(200):
        clips = random_recipe(infos, seed)
        assert clips == random_recipe(dict(reversed(infos.items())), seed)
        for clip in clips:
            assert clip.end <= infos[clip.source_id].duration
            seen["mirror"] += clip.mirror
            seen["crop"] += clip.crop
            seen["overlay"] += clip.overlay
            seen["speed"] += clip.speed != 1
            if clip.audio_source_id:
                seen["swap"] += 1
                sound = infos[clip.audio_source_id]
                assert sound.sound and clip.sound_start + clip.seconds <= sound.duration
        seen["jump"] += any(a.source_id == b.source_id for a, b in pairwise(clips))
    assert min(seen.values()) > 20, seen


def test_random_recipes_never_use_sound_that_stops_part_way(tmp_path):
    infos = {f"s{i}": SourceInfo(tmp_path, 60.0, 0.0, ((0.0, 25.0), (35.0, 60.0)), False) for i in range(4)}
    own = swapped = silent = 0
    for seed in range(100):
        for clip in random_recipe(infos, seed):
            if clip.audio_source_id:
                swapped += 1
                assert infos[clip.audio_source_id].sounds(clip.sound_start, clip.seconds) is True
            else:
                heard = infos[clip.source_id].sounds(clip.start, clip.seconds * clip.speed)
                assert heard is not None
                own, silent = own + heard, silent + (not heard)
    assert own and swapped and silent


def test_overlapping_jumps_count_each_omission_once():
    edits = sequence_edits((0, 1), (6, 7), (2, 3), (8, 9))
    assert [(start, end) for kind, start, end in edits if kind == EditKind.REMOVED] == [
        (1, 2), (3, 6), (7, 8)
    ]
