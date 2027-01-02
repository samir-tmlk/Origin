"""Measure how far a sound match really reaches.

Sound landmarks come at peaks, so a match found with them ends at its last clear peak, often well before the
sound itself does. Whether the source's sound goes on from there is not assumed: the two spectra are compared in
short windows outwards from each end, and the match grows only over windows that agree.
"""

from dataclasses import dataclass
from itertools import count

import numpy as np

from origin.contracts import Correspondence

from .decode import SOUND_RATE

WINDOW = 512  # samples in one spectrum, 32 ms
HOP = 128  # samples between spectra, 8 ms
LOW, HIGH = 250, 4000  # Hz; what survives speech codecs
FLOOR = 1e-3  # of full scale, per spectral line; quieter than this is silence
STEP = 0.1  # seconds of sound compared at a time
SLACK = 0.03  # seconds by which landmark clocks may be off
NEARBY = (0.2, 0.3, 0.45, 0.6, 0.8, 1.0)  # seconds either side at which the sound should fit worse
MIN_LIKENESS = 0.6  # correlation of the two spectra
MIN_GAIN = 0.25  # correlation by which they fit better here than nearby


@dataclass(frozen=True)
class Spectrum:
    """Level over time and pitch, relative to what is usual for the file at that pitch."""

    levels: np.ndarray  # one row per HOP; row i covers WINDOW samples from i * HOP
    audible: np.ndarray  # per row

    @classmethod
    def of(cls, samples: np.ndarray) -> "Spectrum":
        lines = np.arange(int(LOW * WINDOW / SOUND_RATE), int(HIGH * WINDOW / SOUND_RATE))
        samples = np.pad(samples, (0, max(0, WINDOW - len(samples))))
        frames = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
        shape = np.hanning(WINDOW).astype(np.float32)
        parts = [
            np.abs(np.fft.rfft(frames[i : i + 4096] * shape, axis=1)[:, lines]) / (WINDOW / 4)
            for i in range(0, len(frames), 4096)
        ]
        size = np.concatenate(parts)
        audible = size.max(axis=1) > FLOOR
        levels = np.log(np.maximum(size, FLOOR / 10))
        if audible.any():
            levels = levels - levels[audible].mean(axis=0)
        return cls(levels.astype(np.float16), audible)

    def rows(self, times: np.ndarray) -> np.ndarray | None:
        """The rows centred on these times, if the file reaches that far."""
        rows = np.rint((times * SOUND_RATE - WINDOW / 2) / HOP).astype(int)
        return rows if rows[0] >= 0 and rows[-1] < len(self.levels) else None


@dataclass(frozen=True)
class Reach:
    """A sound match with the ends its spectra support."""

    start: float
    end: float
    windows: int  # compared and found alike, beyond the original ends
    likeness: float  # mean over those
    likeness_nearby: float


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    size = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / size if size else 0.0


def compare(query: Spectrum, reference: Spectrum, t: float, clock: float, rate: float) -> tuple[float, float] | None:
    """Likeness of STEP seconds of sound from `t` to the source from `clock`, and to the source around it.

    None where either is silent or ends: silence is like any other silence and shows nothing.
    """
    half = WINDOW / SOUND_RATE / 2
    offsets = np.arange(half, STEP - half + 1e-9, HOP / SOUND_RATE)
    rows = query.rows(t + offsets)
    if rows is None or query.audible[rows].mean() < 0.5:
        return None
    heard = query.levels[rows]

    def best(shift: float) -> float | None:
        scores = []
        for slack in np.arange(-SLACK, SLACK + 1e-9, HOP / SOUND_RATE):
            other = reference.rows(clock + shift + slack + offsets * rate)
            if other is not None and reference.audible[other].mean() >= 0.5:
                scores.append(_alike(heard, reference.levels[other]))
        return max(scores, default=None)

    here = best(0.0)
    if here is None:
        return None
    around = [score for shift in NEARBY for sign in (-1, 1) if (score := best(sign * shift)) is not None]
    return (here, float(np.median(around))) if around else None


def reach(
    match: Correspondence, query: Spectrum, reference: Spectrum, duration: float, source_duration: float
) -> Reach | None:
    """Move the ends of a sound match outwards for as long as the source's sound demonstrably goes on."""
    rate = (match.reference.end - match.reference.start) / (match.query.end - match.query.start)
    found: list[tuple[float, float]] = []

    def follow(edge: float, direction: int) -> float:
        for k in count():
            t = edge + k * STEP if direction > 0 else edge - (k + 1) * STEP
            clock = match.reference.start + (t - match.query.start) * rate
            result = None
            if t >= 0 and t + STEP <= duration and clock >= 0 and clock + STEP * rate <= source_duration:
                result = compare(query, reference, t, clock, rate)
            if result is None or result[0] < MIN_LIKENESS or result[0] - result[1] < MIN_GAIN:
                return edge + direction * k * STEP
            found.append(result)

    start, end = follow(match.query.start, -1), follow(match.query.end, 1)
    if not found:
        return None
    return Reach(
        start=max(start, 0.0),
        end=end,
        windows=len(found),
        likeness=float(np.mean([here for here, _ in found])),
        likeness_nearby=float(np.mean([nearby for _, nearby in found])),
    )
