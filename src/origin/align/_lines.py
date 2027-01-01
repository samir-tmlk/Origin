"""Find the straight lines `reference = offset + speed * query` that explain a query.

1. Vote: in short query windows, pairs of matching samples vote for an offset at each speed.
2. Refine: fit speed and offset to the pairs near each winner, over growing spans.
3. Segment: a Viterbi pass picks which line, if any, explains each query sample. Changing line has a
   cost, so cuts land where the evidence changes and isolated coincidences never pay for themselves.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ._tracks import Line, Measurement, Track

SPEEDS = 2.0 ** (np.arange(-12, 13) / 12)  # 0.5 to 2.0, about 6 % apart; refinement does the rest
SPEED_RANGE = (0.48, 2.1)
HALF_WINDOW, HOP = 2.0, 2.0
PEAKS_PER_WINDOW = 8
MAX_SEEDS = 500
ODD_LINE_COST = 0.5  # extra evidence needed for a changed speed or a mirrored picture
SAME_LINE_SECONDS = 0.25
MIN_SCORE = 0.5
MIN_SECONDS = 1.0
ROUNDS = 4

Run = tuple[Line, float, float]  # a line, and the first and last query time it explains


@dataclass(frozen=True)
class Segment:
    line: Line
    query_asset: str
    reference_asset: str
    mirrored: bool
    query: tuple[float, float]
    reference: tuple[float, float]
    boundary_uncertainty: float
    measurement: Measurement


def _window(track: Track, centre: float, half: float) -> slice:
    return slice(
        int(np.searchsorted(track.pair_q, centre - half, "left")),
        int(np.searchsorted(track.pair_q, centre + half, "right")),
    )


def _seeds(k: int, track: Track) -> list[tuple[float, float, Line]]:
    """(votes, window centre, line) for the best offsets of every window."""
    if len(track.pair_q) < 2:
        return []
    found = []
    width = 2 * track.tolerance
    for centre in np.arange(track.pair_q[0], track.pair_q[-1] + HOP, HOP):
        part = _window(track, centre, HALF_WINDOW)
        tq, tr, w = track.pair_q[part] - centre, track.pair_r[part], track.pair_w[part]
        if len(tq) < 2:
            continue
        peaks = []
        for speed in SPEEDS:
            offsets = tr - speed * tq
            order = np.argsort(offsets, kind="stable")
            offsets, total = offsets[order], np.concatenate([[0.0], np.cumsum(w[order])])
            stop = np.searchsorted(offsets, offsets + width, "right")
            votes = total[stop] - total[:-1]
            for i in np.argsort(-votes, kind="stable")[: 4 * PEAKS_PER_WINDOW]:
                middle = (offsets[i] + offsets[stop[i] - 1]) / 2
                # At equal support, unchanged speed is the simpler explanation.
                peaks.append((votes[i] * (1.02 if speed == 1.0 else 1.0), middle, float(speed)))
        peaks.sort(key=lambda p: -p[0])
        kept: list[tuple[float, float, float]] = []
        for peak in peaks:
            if all(abs(peak[1] - other[1]) > width for other in kept):
                kept.append(peak)
                if len(kept) == PEAKS_PER_WINDOW:
                    break
        found += [(v, float(centre), Line(k, s, float(o - s * centre))) for v, o, s in kept]
    return found


def _fit(
    track: Track, line: Line, part: slice, speed: float | None = None, slack: float = 1.0
) -> Line | None:
    """Weighted least squares on the pairs near the line; with `speed` given, only the offset moves."""
    tq, tr, w = track.pair_q[part], track.pair_r[part], track.pair_w[part]
    near = np.abs(tr - line.at(tq)) <= slack * track.tolerance
    tq, tr, w = tq[near], tr[near], w[near]
    if len(tq) < 2 or not w.sum():
        return None
    if speed is None:
        mean_q, mean_r = np.average(tq, weights=w), np.average(tr, weights=w)
        spread = np.sum(w * (tq - mean_q) ** 2)
        if np.ptp(tq) < MIN_SECONDS / 2 or not spread:
            return None
        speed = float(np.sum(w * (tq - mean_q) * (tr - mean_r)) / spread)
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            return None
    return Line(line.track, speed, float(np.average(tr - speed * tq, weights=w)))


def _candidates(tracks: list[Track]) -> list[Line]:
    seeds = [seed for k, track in enumerate(tracks) for seed in _seeds(k, track)]
    seeds.sort(key=lambda s: -s[0])
    lines: dict[tuple, Line] = {}

    def keep(line: Line):
        lines.setdefault((line.track, round(line.speed, 3), round(line.offset, 2)), line)

    for _, centre, seed in seeds[:MAX_SEEDS]:
        track = tracks[seed.track]
        keep(seed)
        line, half = seed, HALF_WINDOW
        reach = max(centre - track.times[0], track.times[-1] - centre)
        while True:
            part = _window(track, centre, half)
            if abs(line.speed - 1) < 0.06 and (plain := _fit(track, line, part, speed=1.0)):
                keep(plain)
            fitted = _fit(track, line, part)
            if fitted is None:
                break
            line = fitted
            keep(line)
            if half >= reach:
                break
            half *= 2
    return list(lines.values())


def _viterbi(gains: np.ndarray, entry: np.ndarray) -> list[tuple[int, int, int]]:
    """Best path through (sample, line). Returns (line, first sample, last sample) runs."""
    steps = len(gains)
    stayed = np.zeros(gains.shape, dtype=bool)
    came_from = np.full(steps, -1)  # best state before this sample; -1 is "no line"
    total = np.full(gains.shape[1], -np.inf)
    idle = 0.0
    for t in range(steps):
        top = int(np.argmax(total))
        best, came_from[t] = (total[top], top) if total[top] > idle else (idle, -1)
        enter = best - entry
        stayed[t] = total >= enter
        total = np.where(stayed[t], total, enter) + gains[t]
        idle = best
    state = int(np.argmax(total)) if total.max() > idle else -1
    runs, last = [], steps - 1
    for t in range(steps - 1, -1, -1):
        if state >= 0 and stayed[t, state]:
            continue
        if state >= 0:
            runs.append((state, t, last))
        state, last = int(came_from[t]), t - 1
    return runs[::-1]


def _assign(tracks: list[Track], lines: list[Line]) -> list[Run]:
    """Assign query samples to lines, then offer better-fitting lines and assign again."""
    times = np.unique(np.concatenate([t.times for t in tracks]))
    # Samples sharing a timestamp are one step, so a path cannot switch lines inside an instant.
    step_of = [np.searchsorted(times, t.times) for t in tracks]

    def table(some: list[Line]) -> np.ndarray:
        gains = np.zeros((len(times), len(some)), dtype=np.float32)
        for j, line in enumerate(some):
            np.add.at(gains[:, j], step_of[line.track], tracks[line.track].emissions(line))
        return gains

    gains = table(lines)
    for attempt in range(ROUNDS):
        entry = np.array(
            [
                tracks[line.track].ENTRY_COST
                + ODD_LINE_COST * ((line.speed != 1.0) + tracks[line.track].mirrored)
                for line in lines
            ]
        )
        runs = [(lines[k], float(times[a]), float(times[b])) for k, a, b in _viterbi(gains, entry)]
        better = [line for line in _refits(tracks, runs) if line not in lines]
        if not better or attempt == ROUNDS - 1:
            break
        lines = [*lines, *better]
        gains = np.hstack([gains, table(better)])
    return runs


def _refits(tracks: list[Track], runs: list[Run]) -> list[Line]:
    """A line fitted to each run, and one spanning each pair of neighbours, which may be one clip."""
    guesses = list(runs)
    for (a, start, until), (b, since, end) in pairwise(runs):
        if a.track == b.track and since - until <= tracks[a.track].MERGE_GAP + tracks[a.track].dt:
            speed = (b.at(end) - a.at(start)) / (end - start)
            if SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
                guesses.append((Line(a.track, speed, a.at(start) - speed * start), start, end))
    out = []
    for line, start, end in guesses:
        track = tracks[line.track]
        part = _window(track, (start + end) / 2, (end - start) / 2 + 1e-6)
        out.append(line)
        # The guess may be off by more than the tolerance at its ends, so look wider first.
        for slack in (3.0, 2.0, 1.0):
            if not (fitted := _fit(track, line, part, slack=slack)):
                break
            line = fitted
            out.append(line)
    return list(dict.fromkeys(out))


def find_segments(tracks: list[Track]) -> list[Segment]:
    """Segments of the query explained by the reference, in query order and without overlap."""
    lines = _candidates(tracks)
    if not lines:
        return []
    runs: list[Run] = []
    for line, start, end in _assign(tracks, lines):
        if runs and _continues(tracks, runs[-1], line, start):
            runs[-1] = (runs[-1][0], runs[-1][1], end)
        else:
            runs.append((line, start, end))

    pieces = [piece for run in runs for piece in _settle(tracks[run[0].track], *run)]
    pieces = _reach_out(tracks, pieces)
    segments = []
    for i, (line, first, last) in enumerate(pieces):
        following = pieces[i + 1][1] if i + 1 < len(pieces) else np.inf
        if segment := _segment(tracks[line.track], line, first, last, following):
            segments.append(segment)
    return segments


def _continues(tracks: list[Track], run: Run, line: Line, start: float) -> bool:
    previous, _, end = run
    joint = (end + start) / 2
    return (
        previous.track == line.track
        and start - end <= tracks[line.track].MERGE_GAP + tracks[line.track].dt
        and abs(previous.at(joint) - line.at(joint)) < SAME_LINE_SECONDS
        and abs(previous.speed - line.speed) < 0.04
    )


def _settle(track: Track, line: Line, start: float, end: float) -> list[Run]:
    """Final fit over the whole run, then first and last matching sample; split at unsupported intervals."""
    rows = np.flatnonzero((track.times >= start) & (track.times <= end))
    middle = (start + end) / 2
    part = _window(track, middle, (end - start) / 2 + 1e-6)

    def gain(candidate: Line) -> float:
        return float(track.emissions(candidate)[rows].sum())

    best = max((o for o in (line, _fit(track, line, part)) if o), key=gain)
    # When query samples fall halfway between reference samples, a line can wander from one neighbour to
    # the other. Within that drift unchanged speed gets the benefit of the doubt; beyond it, unchanged
    # speed has to explain the samples as well as the tilted line does.
    unresolved = abs(best.speed - 1) * (end - start) <= 1.5 * track.ref_dt
    if best.speed != 1.0 and (unresolved or abs(best.speed - 1) < 0.06):
        level = Line(best.track, 1.0, best.at(middle) - middle)
        plain = _fit(track, level, part, speed=1.0)
        if plain and gain(plain) >= (0.8 if unresolved else 0.98) * gain(best):
            best = plain
    polished = track.polish(best, rows[track.emissions(best)[rows] > 0])
    if gain(polished) >= 0.98 * gain(best):
        best = polished

    matched = rows[track.emissions(best)[rows] > 0]
    hits = track.times[matched]
    if not len(hits):
        return []
    split = np.diff(hits) > max(track.MAX_GAP, 4 * track.dt)
    split |= track.breaks(best, matched)
    groups = np.split(hits, np.flatnonzero(split) + 1)
    return [(best, float(g[0]), float(g[-1])) for g in groups]


def _reach_out(tracks: list[Track], pieces: list[Run]) -> list[Run]:
    """Take in unambiguous matches just outside a segment that were too sparse to pay their own way."""
    out: list[Run] = []
    for i, (line, first, last) in enumerate(pieces):
        track = tracks[line.track]
        floor = out[-1][2] if out else -np.inf
        ceiling = pieces[i + 1][1] if i + 1 < len(pieces) else np.inf
        sure = track.times[track.emissions(line) >= 1]
        for t in sure[(sure > floor) & (sure < first)][::-1]:
            if first - t <= track.EDGE_REACH:
                first = float(t)
        for t in sure[(sure > last) & (sure < ceiling)]:
            if t - last <= track.EDGE_REACH:
                last = float(t)
        out.append((line, first, last))
    return out


def _segment(track: Track, line: Line, first: float, last: float, following: float) -> Segment | None:
    """A sample stands for the time until the next one, so a segment ends one step after its last match."""
    end = min(last + track.dt, following)
    if end - first < MIN_SECONDS - 1e-6:
        return None
    rows = np.flatnonzero((track.times >= first) & (track.times <= last))
    measurement = track.measure(line, rows)
    if not measurement.accepted or measurement.score < MIN_SCORE:
        return None
    ref_start = max(line.at(first), 0.0)
    ref_end = min(line.at(end), float(track.ref_times[-1]) + track.ref_dt)
    if ref_end <= ref_start:
        return None
    return Segment(
        line=line,
        query_asset=track.query_asset,
        reference_asset=track.reference_asset,
        mirrored=track.mirrored,
        query=(first, end),
        reference=(ref_start, ref_end),
        boundary_uncertainty=track.dt,
        measurement=measurement,
    )
