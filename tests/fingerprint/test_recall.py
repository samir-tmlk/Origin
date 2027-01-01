"""Source recall per transformation on generated clips. Synthetic media, not real footage.

Only the transformations the brief requires are asserted. The rest are measured and printed, failures included.
"""

import hashlib
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from origin.contracts import MediaAsset, Modality
from origin.fingerprint import Fingerprinter, Index

SOURCES, SECONDS, FPS, SIZE = 21, 12, 24, (480, 270)
QUERIED = range(0, SOURCES, 3)
START, LENGTH = 3.37, 5  # the cut falls between sampled frames and between audio windows

# name: (video filter or None, audio filter or None, codec arguments, mirrored query)
H264 = ("-c:v", "libx264", "-preset", "veryfast", "-threads", "2")
TRANSFORMS = {
    "half resolution": ("scale=iw/2:-2", None, (*H264, "-crf", "28"), False),
    "mirrored": ("hflip", None, (*H264, "-crf", "28"), True),
    "audio alone": (None, "anull", ("-c:a", "aac", "-b:a", "96k"), False),
    "heavy compression": ("scale=iw/2:-2", None, (*H264, "-crf", "40"), False),
    "brightness and contrast": ("eq=brightness=0.1:contrast=0.7", None, H264, False),
    "caption bar": ("drawbox=y=ih*0.8:h=ih*0.2:color=black:t=fill", None, H264, False),
    "letterboxed": ("pad=iw:iw:0:(oh-ih)/2", None, H264, False),
    "crop to 90%": ("crop=iw*0.9:ih*0.9", None, H264, False),
    "crop to 75%": ("crop=iw*0.75:ih*0.75", None, H264, False),
    "crop to 50%": ("crop=iw*0.5:ih*0.5", None, H264, False),
    "picture in picture": ("scale=iw/2:-2,pad=iw*2:ih*2:20:20:gray", None, H264, False),
    "picture at 1.5x": ("setpts=PTS/1.5", None, H264, False),
    "picture at 0.5x": ("setpts=PTS*2", None, H264, False),
    "audio 24 kbit/s": (None, "anull", ("-c:a", "aac", "-b:a", "24k"), False),
    "audio at -20 dB": (None, "volume=-20dB", ("-c:a", "aac", "-b:a", "96k"), False),
    "audio under equal noise": (None, "NOISE", ("-c:a", "aac", "-b:a", "96k"), False),
    "audio tempo 1.05x": (None, "atempo=1.05", ("-c:a", "aac", "-b:a", "96k"), False),
    "audio tempo 1.5x": (None, "atempo=1.5", ("-c:a", "aac", "-b:a", "96k"), False),
    "audio pitch +6%": (None, "asetrate=48000*1.06,aresample=48000", ("-c:a", "aac", "-b:a", "96k"), False),
}
WORKERS = 4
REQUIRED = {"half resolution", "mirrored", "audio alone"}


def run(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], check=True, timeout=60)


def asset(path, duration):
    return MediaAsset(id=path.stem, path=str(path), duration=duration,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def picture(rng):
    """Shots of 1.5 to 4 s, each panning over its own soft texture with two moving shapes."""
    width, height = SIZE
    total, frames = SECONDS * FPS, []
    while len(frames) < total:
        cells = int(rng.integers(4, 14))
        scene = cv2.resize(rng.integers(0, 255, (cells, cells * 2, 3), dtype=np.uint8),
                           (width + 160, height + 90), interpolation=cv2.INTER_CUBIC)
        pan, spots = rng.integers(-1, 2, 2), rng.integers(40, 200, (2, 2))
        speeds, colours = rng.integers(-3, 4, (2, 2)), rng.integers(0, 255, (2, 3))
        for i in range(int(rng.uniform(1.5, 4) * FPS)):
            x, y = np.clip(np.array([80, 45]) + pan * i, 0, [160, 90])
            frame = scene[y : y + height, x : x + width].copy()
            for spot, speed, colour in zip(spots, speeds, colours):
                cv2.circle(frame, tuple(map(int, spot + speed * i)), 30, tuple(map(int, colour)), -1)
            frames.append(frame)
    return np.stack(frames[:total])


def sound(rng):
    """Notes with harmonics that start at irregular times and decay, over quiet noise."""
    rate = 48000
    out = rng.normal(0, 0.002, SECONDS * rate)
    for start in np.cumsum(rng.uniform(0.05, 0.25, SECONDS * 8)):
        t = np.arange(int(rng.uniform(0.15, 0.6) * rate)) / rate
        base = 110 * 2 ** (rng.integers(0, 40) / 12)
        note = sum(np.sin(2 * np.pi * base * k * t) / k for k in range(1, 7)) * np.exp(-5 * t)
        low = int(start * rate)
        note = note[: max(0, len(out) - low)]
        out[low : low + len(note)] += 0.12 * note
    return (np.clip(out, -1, 1) * 32767).astype("<i2")


def generate(folder, seed):
    rng = np.random.default_rng(seed)
    wav, raw, path = folder / f"{seed}.wav", folder / f"{seed}.raw", folder / f"clip-{seed}.mp4"
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(sound(rng).tobytes())
    picture(rng).tofile(raw)  # a file, because piping this much to several encoders at once is very slow
    run("-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "{}x{}".format(*SIZE), "-r", FPS, "-i", raw, "-i", wav,
        *H264, "-crf", 20, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", path)
    raw.unlink()
    return asset(path, SECONDS)


def transformed(source, folder, name):
    picture_filter, sound_filter, codec, _ = TRANSFORMS[name]
    path = folder / ("query.mp4" if picture_filter else "query.m4a")
    cut = ("-ss", START, "-t", LENGTH, "-i", source.path)
    if picture_filter:
        run(*cut, "-an", "-vf", picture_filter, *codec, path)
    elif sound_filter == "NOISE":
        # The clips have an RMS of about 0.083, which is also that of white noise with amplitude 0.144.
        graph = f"anoisesrc=d={LENGTH}:r=48000:a=0.144:seed=1[n];[0:a][n]amix=inputs=2:normalize=0"
        run(*cut, "-vn", "-filter_complex", graph, *codec, path)
    else:
        run(*cut, "-vn", "-af", sound_filter, *codec, path)
    probe = ["ffprobe", "-v", "error", "-of", "csv=p=0", "-show_entries", "format=duration", str(path)]
    return asset(path, float(subprocess.check_output(probe)))


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("recall")
    index = Index(folder / "index")

    def prepare(i):
        clip = generate(folder, 1000 + i)
        index.add(f"generated-{i:02}", Fingerprinter().fingerprint(clip))
        return clip

    with ThreadPoolExecutor(WORKERS) as pool:
        clips = list(pool.map(prepare, range(SOURCES)))
    return index, {f"generated-{i:02}": clip for i, clip in enumerate(clips)}


@pytest.fixture(scope="module")
def report(request):
    rows = {}
    yield rows
    with request.config.pluginmanager.getplugin("capturemanager").global_and_fixture_disabled():
        print(f"\n\nGenerated clips, {LENGTH} s excerpt, {SOURCES - 1} distractors")
        for name, ranks in rows.items():
            first, five = sum(r == 1 for r in ranks), sum(r is not None and r <= 5 for r in ranks)
            print(f"{name:26} recall@5 {five}/{len(ranks)}   first {first}/{len(ranks)}")


@pytest.mark.parametrize("name", TRANSFORMS)
def test_recall(indexed, report, tmp_path, name):
    index, clips = indexed

    def rank(i):
        source_id, folder = f"generated-{i:02}", tmp_path / str(i)
        folder.mkdir()
        prints = Fingerprinter().fingerprint(transformed(clips[source_id], folder, name), TRANSFORMS[name][3])
        assert {fp.modality for fp in prints} == {Modality.VISUAL if TRANSFORMS[name][0] else Modality.AUDIO}
        found = index.candidates(prints)
        return found.index(source_id) + 1 if source_id in found else None

    with ThreadPoolExecutor(WORKERS) as pool:
        ranks = report[name] = list(pool.map(rank, QUERIED))
    if name in REQUIRED:
        assert all(rank is not None and rank <= 5 for rank in ranks), ranks
