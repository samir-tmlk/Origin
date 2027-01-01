"""Implements ports.Fingerprinter: PDQ frame hashes and audio landmarks."""

import cv2
import numpy as np
import pdqhash
from scipy.ndimage import maximum_filter

from origin.contracts import Fingerprint, MediaAsset, Modality

from . import decode

MIN_LUMA_STD = 3.0  # standard deviation in 8-bit luma levels
MIN_QUALITY = 50  # PDQ's own 0-100 detail score; below it the hash mostly describes noise

WINDOW = 1024  # 64 ms, 15.6 Hz per bin
HOP = 256  # 16 ms
PEAK_FRAMES = 8  # a peak is the loudest point within this many frames...
PEAK_BINS = 12  # ...and this many frequency bins, either way
PEAK_FLOOR = 1e-3  # -60 dB from a full-scale tone
FAN_OUT = 10  # each peak is paired with up to this many of the next ones
MAX_GAP = 63  # frames between the two peaks of a pair, about 1 s
BLOCK = 4096  # spectrogram frames held in memory at once


class Fingerprinter:
    def fingerprint(self, asset: MediaAsset, mirrored: bool = False) -> list[Fingerprint]:
        """mirrored=True hashes the flipped picture, so that a flipped copy matches its source.

        Sound has no mirror image, so the audio entry is the same either way and never marked mirrored.
        """
        decode.check_limits(asset.path, asset.duration)
        found = decode.streams(asset.path)
        if not found:
            raise ValueError(f"asset {asset.id} has neither video nor audio")
        prints = []
        if "video" in found:
            sampled = decode.map_frames(
                asset.path, found["video"], asset.duration, lambda frame: _pdq(frame, mirrored)
            )
            kept = [(t, h) for t, h in sampled if h and 0 <= t < asset.duration]
            prints.append(Fingerprint(asset_id=asset.id, modality=Modality.VISUAL, mirrored=mirrored,
                                      times=[t for t, _ in kept], hashes=[h for _, h in kept]))
        if "audio" in found:
            sound = decode.samples(asset.path, found["audio"], asset.duration)
            times, hashes = landmarks(sound[: int(asset.duration * decode.SAMPLE_RATE)])
            prints.append(Fingerprint(asset_id=asset.id, modality=Modality.AUDIO, times=times, hashes=hashes))
        return prints


def _pdq(frame: np.ndarray, mirrored: bool) -> str | None:
    """None for a near-uniform frame."""
    # Many faint edges can give a nearly flat frame a high PDQ detail score.
    if cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).std() < MIN_LUMA_STD:
        return None
    bits, quality = pdqhash.compute(np.ascontiguousarray(frame[:, ::-1] if mirrored else frame))
    return np.packbits(bits).tobytes().hex() if quality >= MIN_QUALITY else None


def landmarks(sound: np.ndarray) -> tuple[list[float], list[str]]:
    """Pairs of spectral peaks in 16-bit samples.

    A hash is (frequency 1, frequency 2, gap); its time is the first peak's.
    """
    frame, bin_ = _peaks(sound)
    times, hashes = [], []
    for step in range(1, FAN_OUT + 1):
        gap = frame[step:] - frame[:-step]
        first = np.flatnonzero((gap >= 1) & (gap <= MAX_GAP))
        times.append(frame[first])
        hashes.append(bin_[first] << 16 | bin_[first + step] << 6 | gap[first])
    times, hashes = np.concatenate(times), np.concatenate(hashes)
    order = np.lexsort((hashes, times))
    seconds = (times[order] * HOP + WINDOW / 2) / decode.SAMPLE_RATE
    return seconds.tolist(), [f"{value:07x}" for value in hashes[order].tolist()]


def _peaks(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectrogram peaks as (frame, bin), ordered by frame then bin."""
    none = np.zeros(0, np.int64)
    if len(sound) < WINDOW:
        return none, none
    windows = np.lib.stride_tricks.sliding_window_view(sound, WINDOW)[::HOP]
    taper = np.hanning(WINDOW).astype(np.float32)
    frames, bins = [none], [none]
    for start in range(0, len(windows), BLOCK):
        # Overlap the blocks by the peak neighbourhood, so a peak does not depend on where blocks fall.
        low = max(0, start - PEAK_FRAMES)
        block = windows[low : start + BLOCK + PEAK_FRAMES]
        level = np.abs(np.fft.rfft(block * taper, axis=1)) / (32768 * taper.sum() / 2)
        loudest = maximum_filter(level, size=(2 * PEAK_FRAMES + 1, 2 * PEAK_BINS + 1), mode="constant")
        frame, bin_ = np.nonzero((level == loudest) & (level > PEAK_FLOOR))
        frame += low
        mine = (frame >= start) & (frame < start + BLOCK)
        frames.append(frame[mine])
        bins.append(bin_[mine])
    return np.concatenate(frames), np.concatenate(bins)
