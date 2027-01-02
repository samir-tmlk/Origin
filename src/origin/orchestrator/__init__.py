"""Measures a submission against source files. `decompile` stops at the files it is given; `investigate` goes on
to look for what is missing. Both have models interpret what was measured."""

import os
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from uuid import uuid4

import cv2
import numpy as np

from origin.align import Aligner
from origin.contracts import (
    EPSILON,
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Evidence,
    Fingerprint,
    Interval,
    Investigation,
    MediaAsset,
    Modality,
    Report,
    Source,
    Tier,
    Timeline,
    ports,
)
from origin.fingerprint import Fingerprinter, Index
from origin.media import Media

from .budget import Budget, BudgetSpent, Meter, MeteredInterpreter, MeteredPerceiver, MeteredSkeptic
from .decode import FPS, Stills, cut, read_sound, read_stills
from .framing import Framing, Part, clock, measure, parts
from .ids import content_id
from .interpret import Interpretation, Roles, failure_reason, interpret, not_interpreted
from .loop import Search, attributions
from .record import Record
from .sound import Reach, Spectrum, reach

__all__ = ["Budget", "decompile", "investigate"]

SAME_PICTURE_BITS = 48  # of 256; frame hashes this close show the same picture, unrelated ones differ in about 128
GEMINI_SETTINGS = ("GEMINI_API_KEY", "ORIGIN_MODEL_PERCEPTION", "ORIGIN_MODEL_REASONING")

_media: ports.Media = Media()
_printer: ports.Fingerprinter = Fingerprinter()

# Asked before each step, with the sources it is about. True if time has run out and the step must be skipped.
_RanOut = Callable[..., bool]


class _Indexed(NamedTuple):
    """The file a source ID stood for when it was indexed. Everything later must read that same file."""

    path: Path
    version: tuple[int, ...]
    duration: float


class _Framed(NamedTuple):
    """A measured stretch of one picture match, and the evidence for it."""

    framing: Framing
    evidence_ids: list[str]


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=32)
def _reference(path: Path, version: tuple[int, ...]) -> tuple[MediaAsset, list[Fingerprint]]:
    """Reuse decoded references across searches, never source IDs or candidate lists."""
    asset = _media.ingest(path)
    prints = _printer.fingerprint(asset)
    if _version(path) != version:
        raise ValueError(f"source changed while fingerprinting: {path}")
    return asset, prints


def _require_same_file(source: _Indexed) -> None:
    """Call after reading. Without this, another file's content could be cited under the indexed asset ID."""
    if _version(source.path) != source.version:
        raise ValueError(f"source changed after it was indexed: {source.path}")


@lru_cache(maxsize=32)
def _reference_sound(source: _Indexed) -> Spectrum:
    spectrum = Spectrum.of(read_sound(source.path, source.duration))
    _require_same_file(source)
    return spectrum


@lru_cache(maxsize=32)
def _reference_stills(source: _Indexed) -> Stills:
    """Frames of a source for local comparison, compressed: a corpus of raw frames would not fit in memory."""
    times, packed = [], []
    for time, frame in read_stills(source.path, source.duration):
        done, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not done:
            raise ValueError(f"cannot keep a frame of {source.path}")
        times.append(time)
        packed.append(data)
    _require_same_file(source)
    return Stills(np.array(times), lambda i: cv2.imdecode(packed[i], cv2.IMREAD_GRAYSCALE))


def _submission_stills(asset: MediaAsset) -> Stills:
    sampled = list(read_stills(Path(asset.path), asset.duration))
    return Stills(np.array([time for time, _ in sampled]), lambda i: sampled[i][1])


def _source_interval(start: float, end: float, lead: Correspondence) -> Interval:
    """Where the source is, by the clock of `lead`, over this stretch of the submission."""
    at = clock(lead)
    return Interval(start=max(at(start), 0.0), end=at(end))


def _framing_evidence(
    framing: Framing, match_id: str, source: Source, submission: MediaAsset, lead: Correspondence
) -> Evidence:
    region = [round(v, 4) for v in framing.region]
    place = _source_interval(framing.start, framing.end, lead)
    data = {
        "query_asset_id": submission.id,
        "reference_asset_id": source.asset_id,
        "from_correspondences": [match_id],
        "located_by": lead.id,
        "query_seconds": [round(framing.start, 4), round(framing.end, 4)],
        "reference_seconds": [round(place.start, 4), round(place.end, 4)],
        "mirrored": framing.mirrored,
        "crop_region": region,
        "crop_region_spread": round(framing.spread, 4),
        "registered_samples": framing.registered,
        "compared_samples": framing.compared,
        "matched_samples": framing.matched,
        "informative_samples": framing.informative,
        "mean_correlation": round(framing.correlation, 4),
        "mean_correlation_nearby": round(framing.correlation_nearby, 4),
        "mean_correlation_half_a_second_away": round(framing.correlation_beside, 4),
    }
    return Evidence(
        id=content_id("ev", source.id, data),
        tier=Tier.MEASURED,
        producer="orchestrator",
        summary=(
            f"picture {framing.start:.2f}-{framing.end:.2f}s registers with {source.id}: "
            f"{region[2] - region[0]:.0%} of its width and {region[3] - region[1]:.0%} of its height are visible "
            f"({framing.matched} of {framing.compared} samples)"
        ),
        data=data,
        created_at=datetime.now(UTC),
    )


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _extended(
    match: Correspondence, found: Reach, source: Source, submission: MediaAsset
) -> tuple[Correspondence, Evidence]:
    """The sound match with its measured ends, citing both the landmarks and the comparison beyond them."""
    match_id = content_id("corr", match.id, found.start, found.end)
    place = _source_interval(found.start, found.end, match)
    data = {
        "query_asset_id": submission.id,
        "reference_asset_id": source.asset_id,
        "from_correspondences": [match_id],
        "query_seconds": [round(found.start, 4), round(found.end, 4)],
        "reference_seconds": [round(place.start, 4), round(place.end, 4)],
        "query_seconds_from_landmarks": [round(match.query.start, 4), round(match.query.end, 4)],
        "matched_windows": found.windows,
        "mean_correlation": round(found.likeness, 4),
        "mean_correlation_nearby": round(found.likeness_nearby, 4),
    }
    proof = Evidence(
        id=content_id("ev", source.id, data),
        tier=Tier.MEASURED,
        producer="orchestrator",
        summary=(
            f"sound of {source.id} goes on to {found.start:.2f}-{found.end:.2f}s, beyond its landmarks "
            f"at {match.query.start:.2f}-{match.query.end:.2f}s"
        ),
        data=data,
        created_at=datetime.now(UTC),
    )
    changes = {
        "id": match_id,
        "query": Interval(start=found.start, end=found.end),
        "reference": place,
        "evidence_ids": [*match.evidence_ids, proof.id],
    }
    return match.model_copy(update=changes), proof


def _heard_out(
    submission: MediaAsset,
    indexed: dict[str, _Indexed],
    catalog: list[Source],
    matches: list[Correspondence],
    ran_out: _RanOut,
) -> tuple[list[Correspondence], list[Evidence]]:
    """Take sound matches as far as the source's sound measurably goes on, and no further.

    Once time has run out they keep the ends that their landmarks show.
    """
    audible = [match.source_id for match in matches if match.modality is Modality.AUDIO]
    if not audible or ran_out(*audible):
        return matches, []
    heard = Spectrum.of(read_sound(Path(submission.path), submission.duration))
    sources = {source.id: source for source in catalog}
    out, evidence = [], []
    for match in matches:
        if match.modality is Modality.AUDIO and not ran_out(match.source_id):
            try:
                reference = _reference_sound(indexed[match.source_id])
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f"source {match.source_id!r}: {error}") from error
            if found := reach(
                match, heard, reference, submission.duration, indexed[match.source_id].duration
            ):
                match, proof = _extended(match, found, sources[match.source_id], submission)
                evidence.append(proof)
        out.append(match)
    return out, evidence


def _recognised(
    lead: Correspondence, query: list[Fingerprint], reference: list[Fingerprint]
) -> Callable[[float], bool]:
    """Tells whether the frame hashes of both files agree at a submission time, by the clock of `lead`."""

    def hashes(prints: list[Fingerprint], mirrored: bool) -> tuple[np.ndarray, list[int]]:
        found = [f for f in prints if f.modality is Modality.VISUAL and f.mirrored == mirrored]
        return np.array([t for f in found for t in f.times]), [int(h, 16) for f in found for h in f.hashes]

    times, ours = hashes(query, lead.mirrored)
    reference_times, theirs = hashes(reference, False)
    at = clock(lead)

    def agree(t: float) -> bool:
        if not len(times):
            return False
        i = int(np.abs(times - t).argmin())
        # Fingerprints carry frame timestamps in microseconds. A neighbouring
        # hash says nothing about a still omitted by the hash quality filter.
        if abs(times[i] - t) > 1e-6:
            return False
        near = np.flatnonzero(np.abs(reference_times - at(times[i])) <= 1.5 / FPS)
        return any((ours[i] ^ theirs[k]).bit_count() < SAME_PICTURE_BITS for k in near)

    return agree


def _narrowed(
    match: Correspondence, part: Part, unverified: list[float], source: Source, submission: MediaAsset
) -> tuple[Correspondence, Evidence]:
    """One part of an interrupted picture match, citing the match and the comparison that interrupted it."""
    match_id = content_id("corr", match.id, part.start, part.end)
    place = _source_interval(part.start, part.end, match)
    data = {
        "query_asset_id": submission.id,
        "reference_asset_id": source.asset_id,
        "from_correspondences": [match_id],
        "query_seconds": [round(part.start, 4), round(part.end, 4)],
        "reference_seconds": [round(place.start, 4), round(place.end, 4)],
        "query_seconds_from_hashes": [round(match.query.start, 4), round(match.query.end, 4)],
        "matched_samples": part.stills,
        "unverified_query_seconds": [round(t, 4) for t in unverified],
    }
    proof = Evidence(
        id=content_id("ev", source.id, data),
        tier=Tier.MEASURED,
        producer="orchestrator",
        summary=(
            f"picture {part.start:.2f}-{part.end:.2f}s matches {source.id}. In the original interval "
            f"{match.query.start:.2f}-{match.query.end:.2f}s, {len(unverified)} samples could not be verified against this source"
        ),
        data=data,
        created_at=datetime.now(UTC),
    )
    changes = {
        "id": match_id,
        "query": Interval(start=part.start, end=part.end),
        "reference": place,
        "evidence_ids": [*match.evidence_ids, proof.id],
    }
    return match.model_copy(update=changes), proof


def _reframed(
    submission: MediaAsset,
    query: list[Fingerprint],
    prints: dict[str, list[Fingerprint]],
    indexed: dict[str, _Indexed],
    catalog: list[Source],
    matches: list[Correspondence],
    earlier: list[Correspondence],
    ran_out: _RanOut,
) -> tuple[list[Correspondence], list[Evidence], dict[str, list[_Framed]]]:
    """Compare pictures locally wherever a match names a source and a time. Returns the matches that hold.

    A picture match is split wherever it contains unverified samples, and what is left is measured to tell
    whether it is cropped. Sound without a matching picture is only a lead: the picture is attributed if
    its own pixels agree, never because of the sound, and only for as long as they do. `earlier` matches,
    with sources added before, count as matching pictures but are not measured again.

    Once time has run out, picture matches not yet compared locally are left out, and cropping is not measured.
    """
    if not matches:
        return [], [], {}
    seen = [m for m in matches if m.modality is Modality.VISUAL]
    heard = [m for m in matches if m.modality is Modality.AUDIO]
    named = [match.source_id for match in matches]
    if ran_out(*named):
        return heard, [], {}
    stills = _submission_stills(submission)
    if ran_out(*named):
        return heard, [], {}
    cuts = [shot.interval.start for shot in _media.shots(submission)][1:]
    sources = {source.id: source for source in catalog}

    def pictures(source_id: str) -> Stills:
        try:
            return _reference_stills(indexed[source_id])
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"source {source_id!r}: {error}") from error

    leads, evidence = [], []
    for match in seen:
        if ran_out(match.source_id):
            continue
        recognised = _recognised(match, query, prints[match.source_id])
        kept, unverified = parts(
            match, stills, pictures(match.source_id), cuts, submission.duration, recognised
        )
        if not unverified:
            leads.append(match)
            continue
        for part in kept:
            narrowed, proof = _narrowed(match, part, unverified, sources[match.source_id], submission)
            leads.append(narrowed)
            evidence.append(proof)
    standing = [*heard, *leads]

    pictured = [*seen, *(m for m in earlier if m.modality is Modality.VISUAL)]
    for match in heard:
        covered = sum(_overlap(match.query, other.query) for other in pictured)
        if covered < 0.8 * (match.query.end - match.query.start):
            leads.append(match)

    added, framed = [], {}
    for lead in leads:
        if ran_out(lead.source_id):
            continue
        reference = pictures(lead.source_id)
        aligned = list(lead.evidence_ids)
        for framing in measure(
            lead, stills, reference, cuts, submission.duration, indexed[lead.source_id].duration
        ):
            if lead.modality is Modality.VISUAL:
                match_id = lead.id
            elif framing.located and framing.end - framing.start >= 1.0:
                match_id = content_id("corr", lead.id, framing.start, framing.end, framing.mirrored)
            else:
                continue
            proof = _framing_evidence(framing, match_id, sources[lead.source_id], submission, lead)
            evidence.append(proof)
            if lead.modality is Modality.VISUAL:
                lead.evidence_ids.append(proof.id)
                framed.setdefault(match_id, []).append(_Framed(framing, [*aligned, proof.id]))
                continue
            framed[match_id] = [_Framed(framing, [proof.id])]
            added.append(
                Correspondence(
                    id=match_id,
                    source_id=lead.source_id,
                    modality=Modality.VISUAL,
                    query=Interval(start=framing.start, end=framing.end),
                    reference=_source_interval(framing.start, framing.end, lead),
                    speed=lead.speed,
                    mirrored=framing.mirrored,
                    score=round(min(framing.correlation * framing.matched / framing.compared, 1.0), 4),
                    evidence_ids=[proof.id],
                )
            )
    return standing + added, evidence, framed


def _crops(
    timeline: Timeline, matches: list[Correspondence], framed: dict[str, list[_Framed]]
) -> list[EditOperation]:
    """One edit for each stretch of the timeline measured as cropped, reaching no further than the measurement."""
    by_id = {match.id: match for match in matches}

    def picture(block: Block) -> str | None:
        return next((i for i in block.correspondence_ids if i in framed), None)

    edits = []
    for match_id, run in groupby(timeline.blocks, picture):
        if match_id is None:
            continue
        run = list(run)
        for framing, evidence_ids in framed[match_id]:
            start = max(run[0].query.start, framing.start)
            end = min(run[-1].query.end, framing.end)
            if not framing.cropped or end - start <= EPSILON:
                continue
            edits.append(
                EditOperation(
                    kind=EditKind.CROPPED,
                    source_id=by_id[match_id].source_id,
                    query=Interval(start=start, end=end),
                    reference=_source_interval(start, end, by_id[match_id]),
                    evidence_ids=evidence_ids,
                )
            )
    return edits


def _without_sound_tails(blocks: list[Block]) -> list[Block]:
    """Require a second of support for sound without a picture. Shorter tails stay in the correspondences."""
    return [
        Block(query=block.query)
        if block.source_id is None
        and block.audio_source_id is not None
        and block.query.end - block.query.start < 1.0
        else block
        for block in blocks
    ]


def _search(
    query: list[Fingerprint],
    sources: dict[str, Path],
    index: ports.Index,
    aligner: ports.Aligner,
    refused: dict[str, str] | None,
    ran_out: _RanOut,
) -> tuple[
    dict[str, _Indexed], dict[str, list[Fingerprint]], list[Source], list[Correspondence], list[Evidence]
]:
    """Index every source, then align the submission with each candidate. Keeps the prints of those that match.

    A source that cannot be read goes into `refused` with the reason. Without `refused` it ends the search.
    """
    indexed = {}
    matched = {}
    catalog = []
    matches = []
    evidence = []
    for source_id, path in sources.items():
        if ran_out(source_id):
            continue
        path = Path(path).resolve()
        try:
            version = _version(path)
            asset, prints = _reference(path, version)
        except (OSError, ValueError, RuntimeError) as error:
            if refused is None:
                raise ValueError(f"source {source_id!r}: {error}") from error
            refused[source_id] = failure_reason(error)
            continue
        index.add(source_id, prints)
        indexed[source_id] = _Indexed(path, version, asset.duration)
        catalog.append(
            Source(
                id=source_id,
                connector="local",
                asset_id=asset.id,
                first_observed_at=datetime.now(UTC),
            )
        )

    if ran_out(*indexed):
        return indexed, matched, catalog, matches, evidence
    for source_id in index.candidates(query, limit=len(sources)):
        if ran_out(source_id):
            continue
        prints = index.get(source_id)
        aligned, proofs = aligner.align(query, source_id, prints)
        if aligned:
            matched[source_id] = prints
        matches.extend(aligned)
        evidence.extend(proofs)
    return indexed, matched, catalog, matches, evidence


def _unset() -> list[str]:
    """Settings that Gemini needs and does not have. Lacking one is not a failure: no model is asked."""
    return [name for name in GEMINI_SETTINGS if not os.environ.get(name, "").strip()]


def _gemini_roles() -> Roles | None:
    """Gemini in every model role, or None unless all its settings are there."""
    if _unset():
        return None
    # Imported here because measuring must work without the Gemini SDK.
    from origin.perception import GeminiInterpreter, GeminiPerceiver, GeminiSkeptic

    return Roles(perceiver=GeminiPerceiver(), interpreter=GeminiInterpreter(), skeptic=GeminiSkeptic())


def _provided_roles(**given: object) -> Roles | None:
    """Validate injected roles before starting measurement."""
    missing = [name for name, role in given.items() if role is None]
    if len(missing) == len(given):
        return None
    if missing:
        raise ValueError(f"interpretation also needs: {', '.join(missing)}")
    return Roles(**given)


def _default_roles() -> tuple[Roles | None, str, bool]:
    """Gemini if it is configured. Otherwise why there is no model, and whether that is a failure."""
    try:
        roles = _gemini_roles()
    except Exception as error:  # noqa: BLE001 - SDK imports and constructors can both fail
        return None, f"Gemini initialization failed: {failure_reason(error)}", True
    unset = ", ".join(f"{name} is not set" for name in _unset())
    return roles, f"no model was asked ({unset})", False


class _Bench:
    """Holds the submission and measures files against it. Sources can be added at any time.

    `out_of_time` gives the reason once no step may start. Sources that this cuts short are in `unfinished`.
    """

    def __init__(self, submission: MediaAsset, out_of_time: Callable[[], str | None] = lambda: None):
        self.submission = submission
        self.unfinished: set[str] = set()
        self._out_of_time = out_of_time
        self._aligner: ports.Aligner = Aligner()
        self._query: list[Fingerprint] = []
        self._indexed: dict[str, _Indexed] = {}
        self._matches: list[Correspondence] = []
        self._framed: dict[str, list[_Framed]] = {}
        self._assets = {submission.id}

    def _ran_out(self, *source_ids: str) -> bool:
        if self._out_of_time() is None:
            return False
        self.unfinished.update(source_ids)
        return True

    def add(
        self, sources: dict[str, Path], refused: dict[str, str] | None = None
    ) -> tuple[list[Source], list[Correspondence], list[Evidence]]:
        """The sources as `local` ones, and what was measured about them. Changes nothing if it raises.

        An unreadable source goes into `refused` with the reason, if that is given. If time runs out, what was
        measured by then is returned.
        """
        if not sources or self._ran_out(*sources):
            return [], [], []
        submission = self.submission
        if not self._query:
            plain = _printer.fingerprint(submission)
            if self._ran_out(*sources):
                return [], [], []
            # Mirroring changes only the picture. Keep one set of sound landmarks.
            mirrored = _printer.fingerprint(submission, mirrored=True)
            self._query = plain + [fp for fp in mirrored if fp.modality is Modality.VISUAL]
        query = self._query
        with TemporaryDirectory(prefix="origin-index-") as folder:
            index: ports.Index = Index(folder)
            indexed, prints, catalog, matches, evidence = _search(
                query, sources, index, self._aligner, refused, self._ran_out
            )
        matches, measured = _heard_out(submission, indexed, catalog, matches, self._ran_out)
        evidence.extend(measured)
        matches, measured, framed = _reframed(
            submission, query, prints, indexed, catalog, matches, self._matches, self._ran_out
        )
        evidence.extend(measured)
        self._indexed |= indexed
        self._matches += matches
        self._framed |= framed
        self._assets.update(source.asset_id for source in catalog)
        return catalog, matches, evidence

    def holds(self, path: Path) -> str | None:
        """The asset ID of this file if it is the submission or a source that was added."""
        path = path.resolve()
        asset, _ = _reference(path, _version(path))
        return asset.id if asset.id in self._assets else None

    def timeline(self) -> tuple[Timeline, list[Evidence]]:
        timeline, derived = self._aligner.reconstruct(self.submission, self._matches)
        timeline.blocks = _without_sound_tails(timeline.blocks)
        timeline.edits.extend(_crops(timeline, self._matches, self._framed))
        timeline.edits.sort(key=lambda edit: edit.query.start)
        return timeline, derived

    def passage(self, source_id: str, wanted: Interval, folder: Path) -> tuple[MediaAsset, Interval]:
        if reason := self._out_of_time():
            raise BudgetSpent(reason)
        source = self._indexed[source_id]
        held = Interval(start=wanted.start, end=min(wanted.end, source.duration))
        clip = folder / "passage.mp4"
        cut(source.path, held.start, held.end, clip)
        _require_same_file(source)
        return _media.ingest(clip), held


def _interpreted(
    bench: _Bench, version: tuple[int, ...], timeline: Timeline, evidence: list[Evidence], roles: Roles
) -> Interpretation:
    result = interpret(bench.submission, timeline, evidence, roles, bench.passage)
    if _version(Path(bench.submission.path)) != version:
        return not_interpreted(timeline, "the submission changed while it was being watched", failed=True)
    return result


def decompile(
    montage: Path,
    sources: dict[str, Path],
    *,
    perceiver: ports.Perceiver | None = None,
    interpreter: ports.Interpreter | None = None,
    skeptic: ports.Skeptic | None = None,
) -> Report:
    """Search only the supplied files, then have models interpret the edits that were measured.

    Invalid media aborts the investigation. The models are the ones passed in, or else Gemini if
    GEMINI_API_KEY and both model names are set; leave the key unset to only measure, as a benchmark should.
    Without models, or when one fails, the measured report is returned and says what was not interpreted.
    Only a failure makes it partial.
    """
    roles = _provided_roles(perceiver=perceiver, interpreter=interpreter, skeptic=skeptic)
    started = datetime.now(UTC)
    montage = Path(montage).resolve()
    version = _version(montage)
    submission = _media.ingest(montage)
    bench = _Bench(submission)
    catalog, matches, evidence = bench.add(sources)
    if _version(montage) != version:
        raise ValueError(f"submission changed while it was being examined: {montage}")

    timeline, derived = bench.timeline()
    evidence.extend(derived)
    reason, failed = "", False
    if roles is None:
        roles, reason, failed = _default_roles()
    if roles is None:
        reading = not_interpreted(timeline, reason, failed)
    else:
        reading = _interpreted(bench, version, timeline, evidence, roles)
    return Report(
        investigation=Investigation(
            id=str(uuid4()),
            submission=submission,
            created_at=started,
            state="partial" if reading.failed else "complete",
        ),
        timeline=timeline,
        sources=catalog,
        correspondences=matches,
        evidence=evidence + reading.evidence,
        findings=reading.findings,
        searched_scope=[f"Local corpus ({len(catalog)} sources)"],
        unresolved=reading.unresolved,
        stop_reason="Local search complete",
    )


def investigate(
    montage: Path,
    sources: dict[str, Path] | None = None,
    *,
    connectors: Sequence[ports.Connector] = (),
    perceiver: ports.Perceiver | None = None,
    interpreter: ports.Interpreter | None = None,
    skeptic: ports.Skeptic | None = None,
    ledger: ports.Ledger | None = None,
    budget: Budget | None = None,
    investigation_id: str | None = None,
) -> Report:
    """Search the supplied files, then look for whatever they leave unattributed through the connectors.

    Everything is appended to `ledger` as it happens, and the report is folded from the same events. They
    differ only where a connector's policy forbids keeping its metadata: the ledger then goes without.

    An invalid submission raises. Any other component that fails makes the report partial. If no model is
    passed in, Gemini is used if it is configured; a role that is missing leaves its part undone, and the
    report says so. Without a perceiver there are no leads, so nothing beyond the local files is searched.
    """
    meter = Meter(budget or Budget())
    reason, failed = "not every model it takes was available", False
    if perceiver is None and interpreter is None and skeptic is None:
        roles, reason, failed = _default_roles()
        if roles:
            perceiver, interpreter, skeptic = roles
    perceiver = MeteredPerceiver(perceiver, meter) if perceiver else None
    interpreter = MeteredInterpreter(interpreter, meter) if interpreter else None
    skeptic = MeteredSkeptic(skeptic, meter) if skeptic else None

    started = datetime.now(UTC)
    montage = Path(montage).resolve()
    version = _version(montage)
    submission = _media.ingest(montage)
    bench = _Bench(submission, meter.out_of_time)
    record = Record(
        Investigation(
            id=investigation_id or str(uuid4()), submission=submission, created_at=started, state="running"
        ),
        ledger,
    )
    search = Search(bench, record, meter, connectors, perceiver)
    try:
        if failed:
            record.failure("gemini", reason)
        stop = search.run(sources or {})
        if _version(montage) != version:
            raise ValueError(f"submission changed while it was being examined: {montage}")

        if perceiver and interpreter and skeptic:
            roles = Roles(perceiver, interpreter, skeptic)
            reading = _interpreted(bench, version, search.timeline, list(record.evidence.values()), roles)
        else:
            reading = not_interpreted(search.timeline, reason)
        for message in dict.fromkeys(reading.failures):
            record.failure("interpretation", message)
        record.add("evidence", *reading.evidence)
        record.add("finding", *reading.findings)
        unchallenged = attributions(search, record, skeptic, submission)

        record.stage(
            stage="spent",
            model_tokens=meter.tokens,
            model_tokens_estimated=meter.estimated,
            downloaded_bytes=meter.downloaded,
            failed_downloads=meter.failed_downloads,
            searches=dict(meter.searches),
        )
        record.stage(
            state="partial" if record.failed else "complete",
            searched_scope=search.scope(),
            unresolved=search.unresolved() + reading.unresolved + unchallenged,
            stop_reason="; ".join([stop, *(refusal for refusal in meter.refused if refusal not in stop)]),
        )
        return record.report()
    except Exception as error:
        record.failure("investigation", failure_reason(error))
        record.stage(state="failed")
        raise
    finally:
        search.close()
