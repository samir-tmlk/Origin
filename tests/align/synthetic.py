"""Synthetic, video-like fingerprints for the align lane. Nothing here comes from real footage.

Frames are signs of a 256-dimensional signal that drifts smoothly within a shot and jumps at cuts, so
neighbouring frames have similar hashes, as they do in video. Audio is a stream of landmark hashes of
which a montage keeps only some, mixed with unrelated ones.
"""

from dataclasses import dataclass

import numpy as np

from origin.contracts import Fingerprint, MediaAsset, Modality

RATE = 20  # internal samples per second
LANDMARKS_PER_SECOND = 30
HASH_SPACE = 1 << 18


def to_hex(signal: np.ndarray) -> list[str]:
    return [bytes(row).hex() for row in np.packbits(signal > 0, axis=1)]


class Footage:
    def __init__(self, seed: int, duration: float, motion: float = 1.0, shot: float = 6.0):
        """`motion` is how far frames drift within a shot; `shot` is the mean shot length."""
        rng = np.random.default_rng(seed)
        n = int(duration * RATE) + 1
        self.duration = duration
        keep = np.exp(-1 / (1.5 * RATE))
        drift, x = np.zeros((n, 256)), rng.normal(size=256)
        for i in range(n):
            x = keep * x + np.sqrt(1 - keep * keep) * rng.normal(size=256)
            drift[i] = x
        scene, at = np.zeros((n, 256)), 0
        while at < n:
            length = int(rng.uniform(0.5, 1.5) * shot * RATE)
            scene[at : at + length] = rng.normal(size=256)
            at += length
        self.signal = scene + motion * drift
        count = int(duration * LANDMARKS_PER_SECOND)
        self.landmark_times = np.sort(rng.uniform(0, duration, count))
        self.landmarks = rng.integers(0, HASH_SPACE, count)

    def frames(self, times: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
        position = np.clip(times * RATE, 0, len(self.signal) - 1.001)
        i = position.astype(int)
        part = (position - i)[:, None]
        frame = self.signal[i] * (1 - part) + self.signal[i + 1] * part
        return frame + noise * rng.normal(size=frame.shape)

    def fingerprints(self, asset_id: str, fps: float = 4.0) -> list[Fingerprint]:
        times = np.arange(0, self.duration, 1 / fps)
        frames = self.frames(times, 0.02, np.random.default_rng(1))
        return [
            Fingerprint(
                asset_id=asset_id, modality=Modality.VISUAL, times=list(times), hashes=to_hex(frames)
            ),
            Fingerprint(
                asset_id=asset_id,
                modality=Modality.AUDIO,
                times=list(self.landmark_times),
                hashes=[str(h) for h in self.landmarks],
            ),
        ]


@dataclass
class Cut:
    source: str
    start: float
    seconds: float  # in the montage
    speed: float = 1.0
    audio: tuple[str, float] | None = None  # foreign sound: source and start


def montage(
    footage: dict[str, Footage], cuts: list[Cut], seed: int = 0, noise: float = 0.1, kept: float = 0.35
) -> tuple[MediaAsset, list[Fingerprint]]:
    """`noise` disturbs the picture as re-encoding would; `kept` is the share of landmarks that survive."""
    rng = np.random.default_rng(seed)
    duration = sum(c.seconds for c in cuts)
    times = np.arange(0, duration, 0.25)
    signal = np.zeros((len(times), 256))
    audio_times, audio_hashes = [rng.uniform(0, duration, int(duration * 20))], []
    audio_hashes.append(rng.integers(0, HASH_SPACE, len(audio_times[0])))
    at = 0.0
    for cut in cuts:
        here = (times >= at - 1e-9) & (times < at + cut.seconds - 1e-9)
        signal[here] = footage[cut.source].frames(cut.start + (times[here] - at) * cut.speed, noise, rng)
        name, start = cut.audio or (cut.source, cut.start)
        sound = footage[name]
        t = sound.landmark_times
        heard = (t >= start) & (t < start + cut.seconds) & (rng.random(len(t)) < kept)
        audio_times.append(np.maximum(t[heard] - start + at + rng.normal(scale=0.01, size=heard.sum()), 0))
        audio_hashes.append(sound.landmarks[heard])
        at += cut.seconds
    asset = MediaAsset(id="submission", path="synthetic", duration=duration, sha256="0" * 64)
    return asset, [
        Fingerprint(
            asset_id=asset.id, modality=Modality.VISUAL, times=list(times), hashes=to_hex(signal)
        ),
        Fingerprint(
            asset_id=asset.id,
            modality=Modality.AUDIO,
            times=list(np.concatenate(audio_times)),
            hashes=[str(h) for h in np.concatenate(audio_hashes)],
        ),
    ]
