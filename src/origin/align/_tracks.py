"""One query fingerprint against one reference fingerprint of the same modality.

Both track types answer the same questions about a line `reference = offset + speed * query`, so
the line search in `_lines` does not care whether it is looking at picture or sound.
"""

from dataclasses import dataclass

import numpy as np

from origin.contracts import Fingerprint

NEIGHBOURHOOD = 3.0  # seconds either side of a match in which the same content must not recur


@dataclass(frozen=True)
class Line:
    track: int
    speed: float
    offset: float

    def at(self, t):
        return self.offset + self.speed * t


@dataclass(frozen=True)
class Measurement:
    score: float
    accepted: bool
    data: dict


def _step(times: np.ndarray, default: float) -> float:
    """Typical spacing of distinct sample times."""
    gaps = np.diff(np.unique(times))
    return float(np.median(gaps)) if len(gaps) else default


def _sorted(fp: Fingerprint) -> tuple[np.ndarray, list[str]]:
    times = np.asarray(fp.times, dtype=float)
    order = np.argsort(times, kind="stable")
    return times[order], [fp.hashes[i] for i in order]


def _held_frames(times: np.ndarray, hashes: list[str], dt: float) -> np.ndarray:
    """A sustained hold cannot locate a cut, even beside distinctive footage."""
    values = np.asarray([h.lower() for h in hashes])
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    lengths = np.diff(edges)
    durations = times[edges[1:] - 1] - times[edges[:-1]] + dt
    return np.repeat((lengths >= 4) & (durations >= 1.0 - 1e-6), lengths)


class VisualTrack:
    """Frame hashes compared by Hamming distance."""

    MATCH_BITS = 48  # of 256; unrelated hashes differ in about 128
    MISS = -0.7
    RIVAL = 2.0  # cost of matching worse than the frame's best match anywhere in the reference
    ENTRY_COST = 2.0  # accumulated similarity a segment must earn before it exists
    MERGE_GAP = 0.75
    MAX_GAP = 2.0  # longest stretch without a matching frame that one segment may span
    EDGE_REACH = 0.0
    PAIRS_PER_FRAME = 40
    MIN_INFORMATIVE = 4
    # Mean gain over nearby content, relative to mean distance. Chosen on synthetic footage: static runs
    # with noise mostly stayed below 0.26 (0.39 seen over six frames), an almost still camera began at 0.37.
    MIN_GAIN = 0.25
    SHORT_MATCH_GAIN = 1.5

    def __init__(self, query: Fingerprint, reference: Fingerprint):
        self.query_asset, self.reference_asset = query.asset_id, reference.asset_id
        self.mirrored = query.mirrored != reference.mirrored
        self.times, q_hashes = _sorted(query)
        self.ref_times, r_hashes = _sorted(reference)
        self.dt = _step(self.times, 0.25)
        self.ref_dt = _step(self.ref_times, 0.25)
        self.tolerance = 0.6 * self.ref_dt + 0.02
        self.distance = self._distances(q_hashes, r_hashes)
        # Exclude holds before voting so their many interchangeable offsets cannot crowd out motion.
        self.held = _held_frames(self.times, q_hashes, self.dt)
        self.ref_held = _held_frames(self.ref_times, r_hashes, self.ref_dt)
        self.closest = self.distance.min(axis=1).astype(float)
        self.pair_q, self.pair_r, self.pair_w = self._pairs()

    @staticmethod
    def _distances(q_hashes: list[str], r_hashes: list[str]) -> np.ndarray:
        def words(hashes):
            frames = [bytes.fromhex(h) for h in hashes]
            for i, (text, frame) in enumerate(zip(hashes, frames, strict=True)):
                # Checked one by one: joined, a short and a long hash could cancel out and shift every frame.
                if len(text) != 64 or len(frame) != 32:
                    raise ValueError(f"visual hash {i} is not 64 hex characters")
            return np.frombuffer(b"".join(frames), dtype=np.uint64).reshape(len(frames), 4)

        q, r = words(q_hashes), words(r_hashes)
        out = np.empty((len(q), len(r)), dtype=np.uint8)
        for i, row in enumerate(q):
            out[i] = np.minimum(np.bitwise_count(r ^ row).sum(axis=1), 255)
        return out

    def _pairs(self):
        qs, rs, ws = [], [], []
        for i, row in enumerate(self.distance):
            if self.held[i]:
                continue
            near = np.flatnonzero((row < self.MATCH_BITS) & ~self.ref_held)
            if not len(near):
                continue
            rarity = 1 / np.sqrt(len(near))  # a frame that looks like many others says little about where
            if len(near) > self.PAIRS_PER_FRAME:
                near = near[np.argsort(row[near], kind="stable")[: self.PAIRS_PER_FRAME]]
            qs.append(np.full(len(near), self.times[i]))
            rs.append(self.ref_times[near])
            ws.append(np.maximum(self._gain(row[near].astype(float), self.closest[i]), 0) * rarity)
        if not qs:
            return np.empty(0), np.empty(0), np.empty(0)
        return np.concatenate(qs), np.concatenate(rs), np.concatenate(ws)

    def _nearest(self, predicted: np.ndarray) -> np.ndarray:
        right = np.clip(np.searchsorted(self.ref_times, predicted), 0, len(self.ref_times) - 1)
        left = np.maximum(right - 1, 0)
        closer_left = predicted - self.ref_times[left] <= self.ref_times[right] - predicted
        return np.where(closer_left, left, right)

    def _along(self, line: Line, rows: np.ndarray, shift: float = 0.0) -> np.ndarray:
        """Hamming distance of each query frame to the reference frame the line predicts."""
        predicted = line.at(self.times[rows]) + shift
        nearest = self._nearest(predicted)
        distance = self.distance[rows, nearest].astype(float)
        outside = np.abs(self.ref_times[nearest] - predicted) > self.tolerance
        distance[outside | self.held[rows] | self.ref_held[nearest]] = np.inf
        return distance

    def breaks(self, line: Line, matched: np.ndarray) -> np.ndarray:
        """A hold on either side interrupts support, even when shorter than the usual gap limit."""
        refs = self._nearest(line.at(self.times[matched]))
        return (np.diff(np.cumsum(self.held)[matched]) > 0) | (np.diff(np.cumsum(self.ref_held)[refs]) > 0)

    def emissions(self, line: Line) -> np.ndarray:
        distance = self._along(line, np.arange(len(self.times)))
        return np.maximum(self._gain(distance, self.closest), self.MISS)

    def _gain(self, distance, closest):
        """In a nearly still shot every offset passes the threshold; only the gap to the best one tells."""
        return 1 - (distance + self.RIVAL * (distance - closest)) / self.MATCH_BITS

    def polish(self, line: Line, rows: np.ndarray) -> Line:
        """Sub-sample offset: distance grows either side of the true offset, so find the tip of the V."""
        if line.speed != 1.0 or not len(rows):
            return line
        nearest = self._nearest(line.at(self.times[rows]))
        offset = float(np.mean(self.ref_times[nearest] - self.times[rows]))
        base = Line(line.track, 1.0, offset)
        before, here, after = (
            float(np.minimum(self._along(base, rows, k * self.ref_dt), self.MATCH_BITS).mean())
            for k in (-1, 0, 1)
        )
        rise = max(before, after) - here
        shift = (before - after) / (2 * rise) if rise > 2 else 0.0
        return Line(line.track, 1.0, offset + float(np.clip(shift, -0.5, 0.5)) * self.ref_dt)

    def _matching(self, line: Line, rows: np.ndarray) -> np.ndarray:
        return rows[self._along(line, rows) < self.MATCH_BITS]

    def _locating(self, line: Line, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(distance, distance to nearby content, informative) for each of the matching `rows`.

        A frame is informative when it fits this offset clearly better than it fits both the reference
        around it and the rest of the matched footage. The second comparison is what exposes a static run
        between unrelated shots: its surroundings differ, but its own frames are interchangeable.
        """
        times = line.at(self.times[rows])
        matched = self._nearest(times)
        distance = self.distance[rows, matched].astype(float)
        nearby = []
        inner = max(0.75, 1.5 * self.ref_dt)
        # A short match has no frames that far apart, so there closer ones have to do.
        inner_matched = min(inner, max(float(np.ptp(times)) / 2, 1.5 * self.ref_dt))
        for row, d, t in zip(rows, distance, times, strict=True):
            away = np.abs(self.ref_times - t)
            around = self.distance[row, (away >= inner) & (away <= NEIGHBOURHOOD)]
            within = away[matched]
            others = self.distance[row, matched[(within >= inner_matched) & (within <= NEIGHBOURHOOD)]]
            # With nothing to compare against, the frame cannot show that this offset is special.
            nearby.append(min(float(np.median(x)) if len(x) else d for x in (around, others)))
        nearby = np.asarray(nearby)
        return distance, nearby, nearby - distance >= np.maximum(4, 0.4 * distance)

    def _rivals(self, line: Line, rows: np.ndarray, distance: np.ndarray) -> dict:
        """Check for shifts that reproduce the sequence anywhere in the reference.

        Vote beyond the pair cap used for fitting. A loop can even fill the whole reference,
        leaving no second full placement, so also count frames shared by partial repeats.
        """
        matched = self._nearest(line.at(self.times[rows]))
        shifts = []
        for row, ref, d in zip(rows, matched, distance, strict=True):
            similar = np.flatnonzero((self.distance[row] <= d + 3) & ~self.ref_held)
            delta = self.ref_times[similar] - self.ref_times[ref]
            bins = np.rint(delta / self.ref_dt).astype(int)
            shifts.append(np.unique(bins[np.abs(bins) >= 2]))
        if sum(not len(v) for v in shifts) >= self.MIN_INFORMATIVE:
            return {}

        bins, votes = np.unique(np.concatenate(shifts), return_counts=True)
        candidates = [line.offset]
        partial = []
        shared = np.zeros(len(rows), dtype=bool)
        for k in bins[votes >= len(rows) / 2]:
            shift = float(k * self.ref_dt)
            other = self._along(line, rows, shift)
            fits = (other < self.MATCH_BITS) & (other <= distance + 3)
            count = int(fits.sum())
            overlap = np.isfinite(other)
            # A slow pan can have many close frames. The competing sequence must
            # also fit as well on average over the entire overlapping stretch.
            if count < len(rows) / 2 or count < 0.9 * overlap.sum():
                continue
            if (other[overlap] - distance[overlap]).mean() > 0.5:
                continue
            shared |= fits
            offset = line.offset + shift
            if count == len(rows):
                candidates.append(offset)
            else:
                partial.append({"offset_seconds": round(offset, 4), "matching_samples": count})
        if len(candidates) == 1 and (not partial or (~shared).sum() >= self.MIN_INFORMATIVE):
            return {}
        return {
            "candidate_offsets_seconds": sorted(round(o, 4) for o in candidates),
            "partial_repeats": partial,
            "unique_samples": int((~shared).sum()),
        }

    def measure(self, line: Line, rows: np.ndarray) -> Measurement:
        """In a static run every offset fits equally well, so nothing is informative.

        With re-encoding noise the line search can still pick lucky frames out of a static run. Luck does not
        raise the average much, except over few frames, so short matches need a clearer average gain.
        """
        matching = self._matching(line, rows)
        hits = len(matching)
        if not hits:
            return Measurement(0.0, False, {})
        distance, nearby, flags = self._locating(line, matching)
        informative, mean = int(flags.sum()), float(distance.mean())
        needed = mean * (self.MIN_GAIN + self.SHORT_MATCH_GAIN / hits)
        distinct = min(1.0, informative / 6, informative / hits / 0.5)
        score = hits / len(rows) * (1 - mean / 128) * distinct
        accepted = informative >= self.MIN_INFORMATIVE and float((nearby - distance).mean()) >= needed
        rivals = self._rivals(line, matching, distance) if accepted else {}
        return Measurement(
            score,
            accepted,
            {
                "compared_samples": len(rows),
                "matched_samples": hits,
                "informative_samples": informative,
                "mean_hamming_bits": round(mean, 2),
                "mean_hamming_bits_nearby": round(float(nearby.mean()), 2),
                "match_threshold_bits": self.MATCH_BITS,
                **rivals,
            },
        )


class AudioTrack:
    """Landmark hashes compared for equality."""

    mirrored = False
    MISS = -0.1  # many landmarks do not survive re-encoding or mixing, so a miss says little
    COMMON = 0.2  # a hit on a hash that recurs nearby
    ENTRY_COST = 3.0
    MERGE_GAP = 1.5
    MAX_GAP = 5.0  # speech pauses leave no landmarks
    EDGE_REACH = 1.0  # a lone unambiguous landmark this close to a segment still belongs to it
    MIN_INFORMATIVE = 5
    MAX_PAIRS_PER_HASH = 10_000  # beyond this a hash is a hum, not a landmark
    RETURNS_WITHIN = 60.0  # seconds within which a recurring hash says nothing about the offset

    def __init__(self, query: Fingerprint, reference: Fingerprint):
        self.query_asset, self.reference_asset = query.asset_id, reference.asset_id
        self.times, q_hashes = _sorted(query)
        self.ref_times, r_hashes = _sorted(reference)
        self.hashes = np.asarray(q_hashes)
        self.dt = min(_step(self.times, 0.25), 0.5)
        self.ref_dt = min(_step(self.ref_times, 0.25), 0.5)
        self.tolerance = 0.1
        where_q: dict[str, list[int]] = {}
        where_r: dict[str, list[int]] = {}
        for where, hashes in ((where_q, q_hashes), (where_r, r_hashes)):
            for i, h in enumerate(hashes):
                where.setdefault(h, []).append(i)
        rows, refs, weights = [np.empty(0, dtype=int)], [np.empty(0)], [np.empty(0)]
        self.ignored = np.zeros(len(self.times), dtype=bool)
        for h, q_rows in where_q.items():
            r_rows = where_r.get(h, [])
            n = len(q_rows) * len(r_rows)
            if n > self.MAX_PAIRS_PER_HASH:
                self.ignored[q_rows] = True
            elif n:
                rows.append(np.repeat(q_rows, len(r_rows)))
                refs.append(np.tile(self.ref_times[r_rows], len(q_rows)))
                weights.append(np.full(n, 1 / np.sqrt(n)))
        self.observed = np.unique(self.times[~self.ignored])
        pair_row = np.concatenate(rows)
        order = np.argsort(pair_row, kind="stable")
        self.pair_row = pair_row[order]
        self.pair_q = self.times[self.pair_row]
        self.pair_r = np.concatenate(refs)[order]
        self.pair_w = np.concatenate(weights)[order]

    def breaks(self, line: Line, matched: np.ndarray) -> np.ndarray:
        """Allow pauses, but split after a second with unmatched landmarks at three distinct times."""
        hits = self.times[matched]
        first = np.searchsorted(self.observed, hits[:-1], side="right")
        stop = np.searchsorted(self.observed, hits[1:])
        return (stop - first >= 3) & (np.diff(hits) - self.dt >= 1.0 - 1e-6)

    def _hits(self, line: Line) -> tuple[np.ndarray, np.ndarray]:
        """Which landmarks the line explains, and which of those recur close by in the reference."""
        away = np.abs(self.pair_r - line.at(self.pair_q))
        hit = np.zeros(len(self.times), dtype=bool)
        recurs = np.zeros(len(self.times), dtype=bool)
        hit[self.pair_row[away <= self.tolerance]] = True
        recurs[self.pair_row[(away > self.tolerance) & (away <= NEIGHBOURHOOD)]] = True
        return hit, recurs

    def emissions(self, line: Line) -> np.ndarray:
        hit, recurs = self._hits(line)
        out = np.where(hit, np.where(recurs, self.COMMON, 1.0), self.MISS)
        out[self.ignored] = 0.0
        return out

    def polish(self, line: Line, rows: np.ndarray) -> Line:
        return line

    def _rivals(self, line: Line, matching: np.ndarray, informative: np.ndarray) -> dict:
        """Look for coherent repeats across the entire reference, including offsets lost in seeding.

        At the fitted speed, each matching pair votes for an interval of possible offsets.
        Slide a tolerance-wide radius over those votes, counting each query row only once.
        """
        pairs = np.isin(self.pair_row, matching)
        offsets = self.pair_r[pairs] - line.speed * self.pair_q[pairs]
        rows = self.pair_row[pairs]
        width = 2 * self.tolerance
        other = np.flatnonzero(np.abs(offsets - line.offset) > self.tolerance)
        if len(other) < len(matching) / 2:
            return {}
        order = other[np.argsort(offsets[other])]
        offsets, rows = offsets[order], rows[order]
        starts = np.flatnonzero(np.r_[True, np.diff(offsets) > 0])
        stops = np.searchsorted(offsets, offsets[starts] + width, side="right")
        counts = stops - starts
        peaks = np.flatnonzero(counts >= len(matching) / 2)
        candidates = [line.offset]
        checked = [line.offset]
        partial = []
        shared = np.zeros(len(matching), dtype=bool)
        for peak in peaks[np.argsort(-counts[peaks], kind="stable")]:
            start, stop = starts[peak], stops[peak]
            offset = float((offsets[start] + offsets[stop - 1]) / 2)
            if any(abs(offset - o) <= width for o in checked):
                continue
            fits = np.isin(matching, rows[start:stop])
            count = int(fits.sum())
            if count < len(matching) / 2:
                continue
            predicted = line.speed * self.times[matching] + offset
            overlap = (predicted >= self.ref_times[0] - self.tolerance) & (
                predicted <= self.ref_times[-1] + self.tolerance
            )
            if count < 0.9 * overlap.sum():
                continue
            checked.append(offset)
            shared |= fits
            if count >= 0.9 * len(matching):
                candidates.append(offset)
            else:
                partial.append({"offset_seconds": round(offset, 4), "matching_samples": count})

        # A distinctive ending can locate even a long loop. Apply the same minimum
        # of independent hashes to the landmarks that distinguish the placement.
        distinguishing = informative[~np.isin(informative, matching[shared])]
        unique = len(np.unique(self.hashes[distinguishing]))
        if unique >= self.MIN_INFORMATIVE:
            return {}
        return {
            "candidate_offsets_seconds": sorted(round(o, 4) for o in candidates),
            "partial_repeats": partial,
            "unique_samples": unique,
        }

    def measure(self, line: Line, rows: np.ndarray) -> Measurement:
        """A landmark is informative when its hash does not recur in the matched stretch or right beside it.

        A sound that keeps returning fits this offset and others alike. The search is bounded because over
        an hour of sound hashes recur by chance; a hash returning at longer intervals still counts only once.
        """
        hit = self._hits(line)[0][rows]
        hits = int(hit.sum())
        if not hits:
            return Measurement(0.0, False, {})
        matched = line.at(self.times[rows[hit]])
        away = np.abs(self.pair_r - line.at(self.pair_q))
        elsewhere = (
            (away > self.tolerance)
            & (away <= self.RETURNS_WITHIN)
            & (self.pair_r >= matched.min() - NEIGHBOURHOOD)
            & (self.pair_r <= matched.max() + NEIGHBOURHOOD)
        )
        once = rows[hit & ~np.isin(rows, self.pair_row[elsewhere])]
        informative = len(np.unique(self.hashes[once]))
        pairs = int(np.isin(self.pair_row, rows).sum())
        span = max(float(self.ref_times[-1] - self.ref_times[0]), 2 * self.tolerance)
        chance = pairs * 2 * self.tolerance / span
        score = (1 - np.exp(-informative / 5)) * (0.7 + 0.3 * hits / len(rows))
        score *= min(1.0, len(once) / hits / 0.3)
        enough = informative >= max(self.MIN_INFORMATIVE, chance + 4 * np.sqrt(chance))
        return Measurement(
            float(score),
            bool(enough),
            {
                "compared_samples": len(rows),
                "matched_samples": hits,
                "informative_samples": informative,
                "matches_expected_by_chance": round(chance, 3),
                **(self._rivals(line, rows[hit], once) if enough else {}),
            },
        )


Track = VisualTrack | AudioTrack
