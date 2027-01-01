"""From correspondences to a timeline, and from the timeline's arithmetic to edits."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import pairwise

from origin.contracts import (
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Evidence,
    Interval,
    MediaAsset,
    Modality,
    Timeline,
)

from ._lines import MIN_SCORE

SWITCH_COST = 0.3  # score-seconds a new piece must earn
SAME_CLOCK = 0.5  # picture and sound closer than this are in sync, given frame sampling
SNAP_PICTURE = 0.3  # gaps this small are sampling error, not missing footage
SNAP_SOUND = 0.75  # landmarks are irregular, so sound edges are less certain than picture edges
MIN_SWAP = 1.0  # shorter sound overlaps are boundary error or a cross-fade
MIN_JUMP = 0.5  # smallest source-clock jump reported as an edit
CONTINUOUS = 0.25  # a source clock this close to unbroken ran on underneath a cutaway
MIN_SPEED_CHANGE = 0.03

Measure = Callable[..., Evidence]
Span = tuple[float, float]


@dataclass(frozen=True)
class Piece:
    """The part of a correspondence used in the timeline."""

    corr: Correspondence
    start: float
    end: float

    def ref(self, t: float) -> float:
        return _ref(self.corr, t)

    @property
    def span(self) -> Span:
        return self.start, self.end

    @property
    def ref_span(self) -> Span:
        return self.ref(self.start), self.ref(self.end)

    @property
    def rate(self) -> float:
        return _rate(self.corr)


def _rate(c: Correspondence) -> float:
    return (c.reference.end - c.reference.start) / (c.query.end - c.query.start)


def _ref(c: Correspondence, t: float) -> float:
    return c.reference.start + (t - c.query.start) * _rate(c)


def _overlap(a: Span, b: Span) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _union(spans: Iterable[Span]) -> list[Span]:
    out: list[Span] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _subtract(span: Span, used: list[Span]) -> list[Span]:
    """What is left of `span` outside `used`, which must be sorted and disjoint."""
    out, cursor = [], span[0]
    for start, end in used:
        if cursor < min(start, span[1]):
            out.append((cursor, min(start, span[1])))
        cursor = max(cursor, end)
    if cursor < span[1]:
        out.append((cursor, span[1]))
    return out


def _in_sync(a: Correspondence, b: Correspondence, span: Span) -> bool:
    """Same source, same source clock throughout the span."""
    return a.source_id == b.source_id and all(abs(_ref(a, t) - _ref(b, t)) <= SAME_CLOCK for t in span)


def _backed(corr: Correspondence, others: Iterable[Correspondence], span: Span) -> bool:
    """Does any correspondence of the other modality put the same source at the same clock here?"""
    return any(
        _overlap((o.query.start, o.query.end), span) >= (span[1] - span[0]) / 2 and _in_sync(corr, o, span)
        for o in others
    )


def _choose(
    corrs: list[Correspondence],
    duration: float,
    bonus: Callable[[Correspondence, Span], float],
    extra_cuts: Iterable[float] = (),
) -> list[Piece]:
    """Best non-overlapping cover: score per second, less a cost for each piece."""
    ends = {t for c in corrs for t in (c.query.start, min(c.query.end, duration))}
    cuts = sorted(t for t in ends | set(extra_cuts) if 0 <= t <= duration)
    # idle: value and pieces when nothing is active; best[i]: when corrs[i] is.
    idle: tuple[float, tuple[Piece, ...]] = (0.0, ())
    best: dict[int, tuple[float, tuple[Piece, ...]]] = {}
    for a, b in pairwise(cuts):
        top = max([idle, *best.values()], key=lambda v: v[0])
        following = {}
        for i, c in enumerate(corrs):
            if c.query.start > a or c.query.end < b:
                continue
            gain = (c.score + bonus(c, (a, b))) * (b - a)
            if i in best and best[i][0] >= top[0] - SWITCH_COST:
                value, pieces = best[i]
                following[i] = (value + gain, (*pieces[:-1], replace(pieces[-1], end=b)))
            else:
                following[i] = (top[0] - SWITCH_COST + gain, (*top[1], Piece(c, a, b)))
        idle, best = top, following
    return list(max([idle, *best.values()], key=lambda v: v[0])[1])


def _close_gaps(pieces: list[Piece], limit: float, duration: float) -> list[Piece]:
    out = list(pieces)
    for i, piece in enumerate(out):
        following = out[i + 1].start if i + 1 < len(out) else duration
        if 0 < following - piece.end <= limit:
            piece = replace(piece, end=following)
        if i == 0 and 0 < piece.start <= limit and piece.ref(0.0) >= 0:
            piece = replace(piece, start=0.0)
        out[i] = piece
    return out


def _snap(sound: list[Piece], picture: list[Piece], duration: float) -> list[Piece]:
    """Put sound boundaries on picture cuts when they differ by no more than sampling error."""
    cuts = [0.0, duration, *(t for p in picture for t in p.span)]

    def snapped(t: float) -> float:
        near = min(cuts, key=lambda c: abs(c - t))
        return near if abs(near - t) <= SNAP_SOUND else t

    out: list[Piece] = []
    for piece in _close_gaps(sound, SNAP_SOUND, duration):
        start, end = snapped(piece.start), snapped(piece.end)
        if piece.ref(start) < 0:
            start = piece.start
        if out:
            start = max(start, out[-1].end)
        if end > start:
            out.append(replace(piece, start=start, end=end))
    return out


class _Reconstruction:
    def __init__(self, asset: MediaAsset, corrs: list[Correspondence], measure: Measure):
        self.asset, self.measure = asset, measure
        self.evidence: dict[str, Evidence] = {}
        self.edits: list[EditOperation] = []
        # A weak match is a lead, not an attribution.
        usable = [c for c in corrs if c.score >= MIN_SCORE and c.query.start < asset.duration]
        usable.sort(key=lambda c: (c.query.start, -c.score, c.id))
        self.visual = [c for c in usable if c.modality is Modality.VISUAL]
        self.audio = [c for c in usable if c.modality is Modality.AUDIO]
        self.picture = self._choose_picture()
        self.sound = self._choose_sound()

    def _choose_picture(self) -> list[Piece]:
        """Between near-equal sources, prefer the one the sound agrees with, then the one used most."""
        seconds: dict[str, float] = {}
        for c in self.visual:
            seconds[c.source_id] = seconds.get(c.source_id, 0.0) + c.query.end - c.query.start
        duration = self.asset.duration

        def bonus(c: Correspondence, span: Span) -> float:
            return 0.15 * _backed(c, self.audio, span) + 0.05 * min(seconds[c.source_id] / duration, 1.0)

        return _close_gaps(_choose(self.visual, duration, bonus), SNAP_PICTURE, duration)

    def _choose_sound(self) -> list[Piece]:
        """Sound that fits the picture needs no edit to explain it, so it wins over a rival match."""

        def bonus(c: Correspondence, span: Span) -> float:
            return 0.5 * any(_overlap(p.span, span) > 0 and _in_sync(p.corr, c, span) for p in self.picture)

        cuts = [t for p in self.picture for t in p.span]
        chosen = _choose(self.audio, self.asset.duration, bonus, cuts)
        return _snap(chosen, self.picture, self.asset.duration)

    def _replaced(self, picture: Piece, sound: Piece) -> Span | None:
        """The span over which the sound demonstrably comes from somewhere other than the picture."""
        span = max(picture.start, sound.start), min(picture.end, sound.end)
        if span[1] - span[0] < MIN_SWAP or _in_sync(picture.corr, sound.corr, span):
            return None
        # Two indexed copies of one video: the sound's source shows this very picture too.
        if _backed(sound.corr, self.visual, span):
            return None
        return span

    def _regions(self) -> list[tuple[float, float, Piece | None]]:
        """The whole submission, cut wherever the picture changes or the sound stops belonging to it."""
        regions: list[tuple[float, float, Piece | None]] = []
        cursor = 0.0
        for piece in self.picture:
            if piece.start > cursor:
                regions.append((cursor, piece.start, None))
            regions.append((piece.start, piece.end, piece))
            cursor = piece.end
        if cursor < self.asset.duration:
            regions.append((cursor, self.asset.duration, None))

        out = []
        for start, end, piece in regions:
            cuts = {start, end}
            for sound in self.sound:
                span = max(start, sound.start), min(end, sound.end)
                separate = self._replaced(piece, sound) if piece else span[1] - span[0] >= MIN_SWAP
                if separate:
                    cuts.update(span)
            edges = sorted(cuts)
            out += [(a, b, piece) for a, b in pairwise(edges)]
        return out

    def blocks(self) -> list[Block]:
        return [self._block(*region) for region in self._regions()]

    def _block(self, start: float, end: float, piece: Piece | None) -> Block:
        source = reference = audio_source = audio_reference = None
        used = []
        if piece:
            source = piece.corr.source_id
            reference = Interval(start=max(piece.ref(start), 0.0), end=piece.ref(end))
            used.append(piece.corr.id)
        heard = max(self.sound, key=lambda s: _overlap(s.span, (start, end)), default=None)
        if heard:
            a, b = max(start, heard.start), min(end, heard.end)
            if b - a >= min(MIN_SWAP, (end - start) / 2):
                audio_source = heard.corr.source_id
                audio_reference = Interval(start=max(heard.ref(a), 0.0), end=heard.ref(b))
                used.append(heard.corr.id)
        return Block(
            query=Interval(start=start, end=end),
            source_id=source,
            reference=reference,
            audio_source_id=audio_source,
            audio_reference=audio_reference,
            correspondence_ids=used,
        )

    def _edit(
        self,
        kind: EditKind,
        summary: str,
        data: dict,
        pieces: list[Piece],
        query: Span,
        source_id: str,
        reference: Span,
    ) -> None:
        query = max(query[0], 0.0), min(query[1], self.asset.duration)
        reference = max(reference[0], 0.0), reference[1]
        numbers = {k: round(v, 4) if isinstance(v, float) else v for k, v in data.items()}
        numbers["query_seconds"] = [round(t, 4) for t in query]
        numbers["reference_seconds"] = [round(t, 4) for t in reference]
        numbers["from_correspondences"] = [p.corr.id for p in pieces]
        proof = self.measure(summary, numbers, kind.value, self.asset.id, source_id)
        self.evidence[proof.id] = proof
        cited = dict.fromkeys(i for p in pieces for i in p.corr.evidence_ids)
        self.edits.append(
            EditOperation(
                kind=kind,
                query=Interval(start=query[0], end=query[1]),
                source_id=source_id,
                reference=Interval(start=reference[0], end=reference[1]),
                evidence_ids=[proof.id, *cited],
            )
        )

    def derive_edits(self) -> None:
        for piece in self.picture:
            self._treatment(piece)
        self._order(self.picture, "picture")
        # Where the picture is unknown, the sound alone can still show a cut in its source.
        unseen = [
            s
            for s in self.sound
            if sum(max(0.0, _overlap(p.span, s.span)) for p in self.picture) < (s.end - s.start) / 2
        ]
        self._order(unseen, "sound")
        for sound in self.sound:
            self._swap(sound)
        self.edits.sort(key=lambda e: e.query.start)

    def _treatment(self, piece: Piece) -> None:
        source, speed = piece.corr.source_id, piece.corr.speed
        change = abs(speed - 1)
        if change >= MIN_SPEED_CHANGE and change * (piece.end - piece.start) >= CONTINUOUS:
            self._edit(
                EditKind.SPEED,
                f"{source} plays at {speed:g}x",
                {"speed": speed},
                [piece],
                piece.span,
                source,
                piece.ref_span,
            )
        if piece.corr.mirrored:
            self._edit(
                EditKind.MIRRORED,
                f"{source} matches when flipped left to right",
                {"match_score": piece.corr.score},
                [piece],
                piece.span,
                source,
                piece.ref_span,
            )

    def _order(self, pieces: list[Piece], what: str) -> None:
        """Follow each source's clock through the submission and report where it does not run on."""
        by_source: dict[str, list[Piece]] = {}
        for piece in pieces:
            by_source.setdefault(piece.corr.source_id, []).append(piece)
        for source, used in by_source.items():
            for i in range(1, len(used)):
                self._repeats(source, used[:i], used[i], what)
                self._jump(source, used[:i], used[i], what)

    def _repeats(self, source: str, earlier: list[Piece], piece: Piece, what: str) -> None:
        start, end = piece.ref_span
        for shown in _union(p.ref_span for p in earlier):
            a, b = max(shown[0], start), min(shown[1], end)
            if b - a < MIN_JUMP:
                continue
            first = max(earlier, key=lambda p: _overlap(p.ref_span, (a, b)))
            again = piece.start + (a - start) / piece.rate, piece.start + (b - start) / piece.rate
            self._edit(
                EditKind.REPEATED,
                f"{what} {a:.2f}-{b:.2f}s of {source} was already used",
                {"repeated_seconds": b - a, "first_use_starts_at": first.start},
                [first, piece],
                again,
                source,
                (a, b),
            )

    def _jump(self, source: str, earlier: list[Piece], piece: Piece, what: str) -> None:
        previous = earlier[-1]
        left, resumed = previous.ref_span[1], piece.ref_span[0]
        if resumed < previous.ref_span[0] - MIN_JUMP:
            new = _subtract(piece.ref_span, _union(p.ref_span for p in earlier))
            if sum(b - a for a, b in new) >= MIN_JUMP:  # otherwise it is only a repeat
                self._edit(
                    EditKind.REORDERED,
                    f"the clock of {source} runs backwards here ({what})",
                    {"source_left_at": left, "source_resumes_at": resumed, "jump_seconds": resumed - left},
                    [previous, piece],
                    piece.span,
                    source,
                    piece.ref_span,
                )
            return

        between = previous.end, piece.start
        elapsed = between[1] - between[0]
        if abs(resumed - left - elapsed * previous.rate) <= CONTINUOUS:
            return
        track = self.picture if what == "picture" else self.sound
        unknown = max(0.0, elapsed - sum(max(0.0, _overlap(p.span, between)) for p in track))
        # Not removed: whatever the submission shows or plays elsewhere.
        kept = _union(p.ref_span for p in (*self.picture, *self.sound) if p.corr.source_id == source)
        for a, b in _subtract((left, resumed), kept):
            # Unattributed time in between might hold some of it, so the gap has to exceed that time.
            if b - a - unknown * previous.rate < MIN_JUMP:
                continue
            self._edit(
                EditKind.REMOVED,
                f"{a:.2f}-{b:.2f}s of {source} is skipped ({what})",
                {
                    "source_left_at": left,
                    "source_resumes_at": resumed,
                    "omitted_seconds": b - a,
                    "unattributed_seconds_between": unknown,
                },
                [previous, piece],
                (between[0] - 0.05, between[1] + 0.05),  # a cut has no length; this brackets it
                source,
                (a, b),
            )

    def _swap(self, sound: Piece) -> None:
        """One edit per stretch of foreign sound, even when several shots play over it."""
        stretches: list[tuple[Span, list[Piece]]] = []
        for picture in self.picture:
            if not (span := self._replaced(picture, sound)):
                continue
            if stretches and span[0] - stretches[-1][0][1] < 1e-6:
                (start, _), shots = stretches[-1]
                stretches[-1] = ((start, span[1]), [*shots, picture])
            else:
                stretches.append((span, [picture]))
        source = sound.corr.source_id
        for span, shots in stretches:
            heard = sound.ref(span[0]), sound.ref(span[1])
            self._edit(
                EditKind.AUDIO_REPLACED,
                f"sound from {source} at {heard[0]:.2f}s plays over picture from elsewhere",
                {
                    "picture": [
                        {
                            "source_id": p.corr.source_id,
                            "query_start": round(max(p.start, span[0]), 4),
                            "picture_clock": round(p.ref(max(p.start, span[0])), 4),
                            "sound_clock": round(sound.ref(max(p.start, span[0])), 4),
                        }
                        for p in shots
                    ],
                },
                [*shots, sound],
                span,
                source,
                heard,
            )


def reconstruct(
    asset: MediaAsset, correspondences: list[Correspondence], measure: Measure
) -> tuple[Timeline, list[Evidence]]:
    work = _Reconstruction(asset, correspondences, measure)
    blocks = work.blocks()
    work.derive_edits()
    timeline = Timeline(submission_asset_id=asset.id, duration=asset.duration, blocks=blocks, edits=work.edits)
    return timeline, list(work.evidence.values())
