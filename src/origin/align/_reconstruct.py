"""From correspondences to a timeline, and from the timeline's arithmetic to edits."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import pairwise

from origin.contracts import (
    EPSILON,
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
EDGE = 0.25  # a boundary is known no better than the spacing of samples and landmarks
FASTEST = 2.0  # highest playback speed considered
MIN_SWAP = 1.0  # shorter sound overlaps are boundary error or a cross-fade
SAME_CUT = 1.0  # picture and sound of one edit may be cut this far apart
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

    def when(self, ref: float) -> float:
        """The submission time at which this piece uses that moment of the source."""
        return self.start + (ref - self.ref(self.start)) / self.rate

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


def _by_source(pieces: Iterable[Piece]) -> dict[str, list[Piece]]:
    out: dict[str, list[Piece]] = {}
    for piece in pieces:
        out.setdefault(piece.corr.source_id, []).append(piece)
    return out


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


def _agreement(corr: Correspondence, others: Iterable[tuple[Correspondence, Span]], span: Span) -> list[Span]:
    """Where in `span` one of `others`, within its own span, puts the same source at the same clock."""
    shared = [(other, (max(span[0], s[0]), min(span[1], s[1]))) for other, s in others]
    return _union(s for other, s in shared if s[1] > s[0] and _in_sync(corr, other, s))


def _whole(corrs: Iterable[Correspondence]) -> list[tuple[Correspondence, Span]]:
    return [(c, (c.query.start, c.query.end)) for c in corrs]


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
        self.swaps = [(sound, *swap) for sound in self.sound for swap in self._foreign(sound)]

    def _choose_picture(self) -> list[Piece]:
        """Between near-equal sources, prefer the one the sound agrees with, then the one used most."""
        seconds: dict[str, float] = {}
        for c in self.visual:
            seconds[c.source_id] = seconds.get(c.source_id, 0.0) + c.query.end - c.query.start
        duration = self.asset.duration

        def bonus(c: Correspondence, span: Span) -> float:
            heard = sum(b - a for a, b in _agreement(c, _whole(self.audio), span)) / (span[1] - span[0])
            return 0.15 * heard + 0.05 * min(seconds[c.source_id] / duration, 1.0)

        return _choose(self.visual, duration, bonus)

    def _choose_sound(self) -> list[Piece]:
        """Sound that fits the picture needs no edit to explain it, so it wins over a rival match."""

        def bonus(c: Correspondence, span: Span) -> float:
            return 0.5 * any(_overlap(p.span, span) > 0 and _in_sync(p.corr, c, span) for p in self.picture)

        cuts = [t for p in self.picture for t in p.span]
        return _choose(self.audio, self.asset.duration, bonus, cuts)

    def _replaced(self, picture: Piece, sound: Piece) -> list[Span]:
        """Where the sound demonstrably comes from somewhere other than the picture."""
        span = max(picture.start, sound.start), min(picture.end, sound.end)
        if span[1] <= span[0] or _in_sync(picture.corr, sound.corr, span):
            return []
        # Two indexed copies of one video: where the sound's source shows this very picture too, nothing
        # is replaced. That holds only for as long as the second copy was actually matched.
        copies = _agreement(sound.corr, _whole(self.visual), span)
        return _subtract(span, copies)

    def _foreign(self, sound: Piece) -> list[tuple[Span, list[Piece]]]:
        """Stretches of foreign sound, each with the shots it plays over.

        Shots are joined before the minimum applies: under fast cutting no single shot may reach it.
        """
        stretches: list[tuple[Span, list[Piece]]] = []
        for picture in self.picture:
            for span in self._replaced(picture, sound):
                if stretches and span[0] - stretches[-1][0][1] <= EPSILON:
                    (start, _), shots = stretches[-1]
                    stretches[-1] = ((start, span[1]), [*shots, picture])
                else:
                    stretches.append((span, [picture]))
        return [(span, shots) for span, shots in stretches if span[1] - span[0] >= MIN_SWAP]

    def _regions(self) -> list[tuple[float, float, Piece | None]]:
        """The whole submission, cut wherever the picture changes and wherever sound starts or stops.

        Pieces keep their measured boundaries and holes stay holes. Only differences within EPSILON,
        which the contract allows as rounding, do not become blocks.
        """
        regions: list[tuple[float, float, Piece | None]] = []
        cursor = 0.0
        for piece in self.picture:
            if piece.start - cursor > EPSILON - 1e-6:
                regions.append((cursor, piece.start, None))
            regions.append((piece.start, piece.end, piece))
            cursor = piece.end
        if self.asset.duration - cursor > EPSILON - 1e-6 or not regions:
            regions.append((cursor, self.asset.duration, None))

        edges = sorted(t for sound in self.sound for t in sound.span)
        out = []
        for start, end, piece in regions:
            cuts = [start, end]
            # A sound edge this close to another cut cannot be told apart from it. The block's audio
            # reference still covers only the measured part of the sound.
            for t in edges:
                if start < t < end and all(abs(t - c) > EDGE - 1e-6 for c in cuts):
                    cuts.append(t)
            out += [(a, b, piece) for a, b in pairwise(sorted(cuts))]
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
            if b - a >= (end - start) / 2:  # less is only the tail of a neighbour's sound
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
        numbers["from_correspondences"] = list(dict.fromkeys(p.corr.id for p in pieces))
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
        shown = [(p.corr, p.span) for p in self.picture]
        for sound in self.sound:
            # Where sound runs along with its own picture, the picture already reports the speed.
            for a, b in _subtract(sound.span, _agreement(sound.corr, shown, sound.span)):
                if b - a >= MIN_SWAP:
                    self._speed(replace(sound, start=a, end=b), "sound")
        self._picture_order()
        self.picture_edits = self.edits.copy()
        self._sound_order()
        for swap in self.swaps:
            self._swap(*swap)
        self.edits.sort(key=lambda e: e.query.start)

    def _speed(self, piece: Piece, what: str) -> None:
        source, speed, query = piece.corr.source_id, piece.corr.speed, piece.corr.query
        if abs(speed - piece.rate) * (query.end - query.start) > CONTINUOUS:
            speed = piece.rate  # the stated speed contradicts the intervals, which all arithmetic here uses
        change = abs(speed - 1)
        if change >= MIN_SPEED_CHANGE and change * (piece.end - piece.start) >= CONTINUOUS:
            self._edit(
                EditKind.SPEED,
                f"{what} of {source} plays at {speed:g}x",
                {"speed": speed},
                [piece],
                piece.span,
                source,
                piece.ref_span,
            )

    def _treatment(self, piece: Piece) -> None:
        source = piece.corr.source_id
        self._speed(piece, "picture")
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

    def _picture_order(self) -> None:
        """Follow each source's clock through the submission and report where it does not run on."""
        for source, used in _by_source(self.picture).items():
            for i in range(1, len(used)):
                self._repeats(source, used[:i], used[i], "picture")
                self._jump(source, used[:i], used[i - 1], used[i], "picture")

    def _sound_order(self) -> None:
        """Compare consecutive sound uses, even when only one accompanies its picture."""
        for source, used in _by_source(self.sound).items():
            accompanying: list[Piece] = []
            alone: list[Piece] = []
            for i, sound in enumerate(used):
                if i:
                    self._jump(source, used[:i], used[i - 1], sound, "sound")
                # Only repeats need subdivision where the picture changes within one sound use.
                own = self._alone(sound)
                for start, end in _subtract(sound.span, own):
                    piece = replace(sound, start=start, end=end)
                    # The picture cannot know what was heard without it earlier.
                    told = _union(p.ref_span for p in accompanying)
                    self._repeats(source, alone, piece, "sound", told)
                    accompanying.append(piece)
                for start, end in own:
                    piece = replace(sound, start=start, end=end)
                    earlier = [p for p in (*accompanying, *alone) if p.start < start]
                    self._repeats(source, earlier, piece, "sound")
                    alone.append(piece)

    def _alone(self, sound: Piece) -> list[Span]:
        foreign = [span for other, span, _ in self.swaps if other is sound]
        unseen = [
            (a, b)
            for a, b in _subtract(sound.span, _union(p.span for p in self.picture))
            if b - a >= MIN_SWAP or (a, b) == sound.span
        ]
        return _union([*foreign, *unseen])

    def _repeats(
        self, source: str, earlier: list[Piece], piece: Piece, what: str, told: Iterable[Span] = ()
    ) -> None:
        """Report what `piece` uses again, except the (sorted, disjoint) source spans already `told`."""
        start, end = piece.ref_span
        told = list(told)
        for shown in [s for span in _union(p.ref_span for p in earlier) for s in _subtract(span, told)]:
            a, b = max(shown[0], start), min(shown[1], end)
            if b - a < MIN_JUMP:
                continue
            # The earlier use may be spread over several matches, and the claim rests on all of them.
            uses = [
                (p, max(p.ref_span[0], a), min(p.ref_span[1], b))
                for p in earlier
                if _overlap(p.ref_span, (a, b)) > 0
            ]
            self._edit(
                EditKind.REPEATED,
                f"{what} {a:.2f}-{b:.2f}s of {source} was already used",
                {
                    "repeated_seconds": b - a,
                    "first_use_starts_at": min(p.when(c) for p, c, _ in uses),
                    "earlier_uses": [
                        {
                            "correspondence": p.corr.id,
                            "query_seconds": [round(p.when(c), 4), round(p.when(d), 4)],
                            "reference_seconds": [round(c, 4), round(d, 4)],
                        }
                        for p, c, d in uses
                    ],
                },
                [*(p for p, _, _ in uses), piece],
                (piece.when(a), piece.when(b)),
                source,
                (a, b),
            )

    def _told(self, kind: EditKind, source: str, cut: Span) -> list[EditOperation]:
        """Picture edits of this source at the cut which the sound is about to report."""
        return [
            e
            for e in self.picture_edits
            if e.kind is kind
            and e.source_id == source
            and e.query.start < cut[1] + SAME_CUT
            # A reorder spans the whole clip after its cut; a removal only brackets the cut.
            and (e.query.start if kind is EditKind.REORDERED else e.query.end) > cut[0] - SAME_CUT
        ]

    def _jump(self, source: str, earlier: list[Piece], previous: Piece, piece: Piece, what: str) -> None:
        left, resumed = previous.ref_span[1], piece.ref_span[0]
        cut = previous.end, piece.start
        if resumed < previous.ref_span[0] - MIN_JUMP:
            if what == "sound" and self._told(EditKind.REORDERED, source, cut):
                return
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
        # Unattributed time in between might hold any part of the gap: what was left out is not established.
        if unknown > EDGE + 1e-6:
            return
        # Not removed: whatever the submission shows or plays elsewhere.
        kept = [p.ref_span for p in (*self.picture, *self.sound) if p.corr.source_id == source]
        if what == "sound":
            told = self._told(EditKind.REMOVED, source, cut)
            kept += [(e.reference.start, e.reference.end) for e in told]
        for a, b in _subtract((left, resumed), _union(kept)):
            # Even a hole as small as the sampling error could hide a little of it.
            least = b - a - unknown * FASTEST
            if least < MIN_JUMP:
                continue
            bound = f", at least {least:.2f}s of it" if unknown > EPSILON else ""
            self._edit(
                EditKind.REMOVED,
                f"{a:.2f}-{b:.2f}s of {source} is skipped ({what}){bound}",
                {
                    "source_left_at": left,
                    "source_resumes_at": resumed,
                    "omitted_seconds_at_least": least,
                    "omitted_seconds_at_most": b - a,
                    "unattributed_seconds_between": unknown,
                },
                [previous, piece],
                (between[0] - 0.05, between[1] + 0.05),  # a cut has no length; this brackets it
                source,
                (a, b),
            )

    def _swap(self, sound: Piece, span: Span, shots: list[Piece]) -> None:
        """One edit per stretch of foreign sound, even when several shots play over it."""
        source = sound.corr.source_id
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
