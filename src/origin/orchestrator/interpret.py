"""What the measured edits do to the meaning: Gemini watches, explains, and is challenged.

The timeline is finished before this runs and nothing here can change it. Code picks what is watched and
what is cited; an explanation is published only after the Skeptic has challenged it. Whatever could not be
interpreted is listed with the reason, so a missing explanation never looks like a harmless edit.
"""

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from origin.contracts import (
    EPSILON,
    EditKind,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    MediaAsset,
    Observation,
    Status,
    Tier,
    Timeline,
    ports,
)

from .budget import BudgetSpent
from .ids import content_id

CONTEXT = 5.0  # seconds around a passage that show what it stood next to
NEAR = 1.0  # seconds by which the times a model gives may be off
MAX_REASON = 300  # characters of an error repeated in the report

_MEANING = {
    EditKind.REMOVED: "removed passage",
    EditKind.REORDERED: "reordered passage",
    EditKind.AUDIO_REPLACED: "replaced sound",
}

# What a challenge may turn each status into. Nothing in it is a raise.
_LOWER = {
    Status.SUPPORTED: {Status.PARTIAL, Status.CONTRADICTED, Status.DISPUTED, Status.INSUFFICIENT},
    Status.PARTIAL: {Status.CONTRADICTED, Status.DISPUTED, Status.INSUFFICIENT},
    Status.CONTRADICTED: {Status.DISPUTED, Status.INSUFFICIENT},
    Status.DISPUTED: {Status.INSUFFICIENT},
    Status.INSUFFICIENT: set(),
}

# Writes this stretch of a source to a file in the folder. Returns the file and the stretch it holds.
Passage = Callable[[str, Interval, Path], tuple[MediaAsset, Interval]]


class Roles(NamedTuple):
    perceiver: ports.Perceiver
    interpreter: ports.Interpreter
    skeptic: ports.Skeptic


@dataclass
class Interpretation:
    findings: list[Finding] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)  # as opposed to there being nothing to go on

    @property
    def failed(self) -> bool:
        return bool(self.failures)

    def fail(self, error: Exception) -> None:
        """A call that the budget refused is left undone, but nothing failed."""
        if not isinstance(error, BudgetSpent):
            self.failures.append(failure_reason(error))

    def publish(self, finding: Finding, readings: list[Evidence]) -> None:
        self.findings.append(finding)
        self.keep(readings)

    def keep(self, readings: list[Evidence]) -> None:
        known = {e.id for e in self.evidence}
        self.evidence.extend(e for e in readings if e.id not in known)


def not_interpreted(timeline: Timeline, reason: str, failed: bool = False) -> Interpretation:
    """Every edit that would have been explained, and the subtitle check, with why there is none."""
    unresolved = [_skipped(edit, reason) for edit in timeline.edits if edit.kind in _MEANING]
    unresolved.append(f"Subtitles were not checked against speech: {reason}")
    return Interpretation(unresolved=unresolved, failures=[reason] if failed else [])


def interpret(
    submission: MediaAsset, timeline: Timeline, evidence: list[Evidence], roles: Roles, passage: Passage
) -> Interpretation:
    """A failing model call costs only the explanation that needed it."""
    try:
        submitted = roles.perceiver.observe(submission, submission.id)
    except Exception as error:  # noqa: BLE001 - whatever a component raises, the measured report stands
        failed = not isinstance(error, BudgetSpent)
        what = "watching the submission failed" if failed else "the submission was not watched"
        return not_interpreted(timeline, f"{what}: {failure_reason(error)}", failed=failed)

    out = Interpretation()
    for edit in timeline.edits:
        if edit.kind not in _MEANING:
            continue
        views, unseen = _against_original(edit, timeline)
        for part in unseen:
            out.unresolved.append(_skipped(edit, "no attributed picture shows what the original sound was", part))
        for view in views:
            part = view.query if unseen or len(views) > 1 else None
            try:
                source = _watch_source(view, roles.perceiver, passage)
                if not source:
                    reason = "the model reported nothing in the source passage"
                    out.unresolved.append(_skipped(edit, reason, part))
                    continue
                near = [o for o in submitted if apart(o.interval, view.query) <= CONTEXT]
                readings = [reading_of(seen) for seen in (near, source) if seen]
                measured = [e for e in evidence if e.id in edit.evidence_ids]
                out.publish(_explained(view, submitted, source, measured, readings, roles, part), readings)
            except Exception as error:  # noqa: BLE001 - as above
                out.unresolved.append(_skipped(edit, failure_reason(error), part))
                out.fail(error)

    differing, unpaired = _compare_subtitles(submitted)
    for group in unpaired:
        reading = reading_of(group)
        out.keep([reading])
        out.unresolved.append(
            f"Subtitles at {seconds(_span(group))} could not be checked against speech "
            f"because no nearby speech was transcribed (observed text in {reading.id})."
        )
    if differing:
        reading = reading_of(differing)
        check = EditOperation(
            kind=EditKind.SUBTITLE_MISMATCH, query=_span(differing), evidence_ids=[reading.id]
        )
        try:
            out.publish(_explained(check, differing, [], [reading], [], roles), [reading])
        except Exception as error:  # noqa: BLE001 - as above
            # Unequal transcripts only prompted the check. Without its result they do not show a mismatch.
            out.keep([reading])
            out.unresolved.append(
                f"Whether the subtitles at {seconds(check.query)} match the speech was not interpreted "
                f"(what the model transcribed there is in {reading.id}): {failure_reason(error)}"
            )
            out.fail(error)
    return out


def failure_reason(error: Exception) -> str:
    return " ".join(str(error).split())[:MAX_REASON] or type(error).__name__


def seconds(span: Interval) -> str:
    return f"{span.start:.2f}-{span.end:.2f}s"


def _skipped(edit: EditOperation, reason: str, part: Interval | None = None) -> str:
    """Says that an edit, or only the part of it under one shot, has no explanation."""
    under = f" under the picture at {seconds(part)}" if part else ""
    place = f"{edit.source_id} {seconds(edit.reference)}"
    return f"The {_MEANING[edit.kind]} at {edit.query.start:.2f}s ({place}) was not interpreted{under}: {reason}"


def _against_original(edit: EditOperation, timeline: Timeline) -> tuple[list[EditOperation], list[Interval]]:
    """For replaced sound, the same edit seen from each shot under it, and the parts without a known shot.

    The measured edit names where the new sound is from. The submission already plays that; what a viewer
    misses is what was said with the picture. One replacement can run under several shots, each with its own
    original sound, and an explanation compares a single source passage, so every shot is a view of its own.
    """
    if edit.kind is not EditKind.AUDIO_REPLACED:
        return [edit], []
    views: list[EditOperation] = []
    unseen: list[Interval] = []
    for block in timeline.blocks:
        start, end = max(block.query.start, edit.query.start), min(block.query.end, edit.query.end)
        if end - start <= EPSILON:  # rounding between neighbours
            continue
        query = Interval(start=start, end=end)
        if block.source_id is None:
            unseen.append(query)
            continue
        rate = (block.reference.end - block.reference.start) / (block.query.end - block.query.start)
        reference = Interval(
            start=block.reference.start + (start - block.query.start) * rate,
            end=block.reference.start + (end - block.query.start) * rate,
        )
        last = views[-1] if views else None
        if (
            last
            and last.source_id == block.source_id
            and abs(start - last.query.end) <= EPSILON
            and abs(reference.start - last.reference.end) <= EPSILON
        ):  # one shot, which the timeline divides where a sound starts or stops
            query = Interval(start=last.query.start, end=end)
            reference = Interval(start=last.reference.start, end=reference.end)
            views.pop()
        update = {"source_id": block.source_id, "query": query, "reference": reference}
        views.append(edit.model_copy(update=update))
    return views, unseen if views or unseen else [edit.query]


def _watch_source(edit: EditOperation, perceiver: ports.Perceiver, passage: Passage) -> list[Observation]:
    """Observations of the source passage an edit is about, on the clock of the whole source.

    Only that passage is shown to the model: for a removal nothing but what was left out, so that speech
    beside it cannot be mistaken for it. An order needs its surroundings.
    """
    wanted = edit.reference
    if edit.kind is EditKind.REORDERED:
        wanted = Interval(start=max(wanted.start - CONTEXT, 0.0), end=wanted.end + CONTEXT)
    return watch(edit.source_id, wanted, perceiver, passage)


def watch(
    source_id: str, wanted: Interval, perceiver: ports.Perceiver, passage: Passage
) -> list[Observation]:
    """Observations of one passage of a source that we hold, on the clock of the whole source."""
    with TemporaryDirectory(prefix="origin-passage-") as folder:
        clip, held = passage(source_id, wanted, Path(folder))
        seen = perceiver.observe(clip, source_id)
    placed = []
    for observation in seen:
        # The file can run a frame longer than the passage.
        start = held.start + observation.interval.start
        end = min(held.start + observation.interval.end, held.end)
        if end > start:
            placed.append(observation.model_copy(update={"interval": Interval(start=start, end=end)}))
    return placed


def _explained(
    edit: EditOperation,
    submitted: list[Observation],
    source: list[Observation],
    evidence: list[Evidence],
    readings: list[Evidence],
    roles: Roles,
    part: Interval | None = None,
) -> Finding:
    """An explanation that has been challenged. Raises if either model oversteps its role.

    Nobody challenges what the Skeptic adds, so it is never part of the claim: it stands in brackets, as the
    Skeptic's own words, and is said not to have been checked.

    `part` is given when only that much of the cited edit was compared, and the explanation then says so.
    """
    proposed = roles.interpreter.explain(edit, submitted, source, evidence)
    if not set(proposed.evidence_ids) <= {e.id for e in evidence}:
        raise ValueError("the explanation cites evidence that it was not given")
    # The readings hold the words the explanation rests on. Without them the Skeptic could not check it.
    cited = [*evidence, *readings]
    scope = f"Under the picture at {seconds(part)}: " if part else ""
    finding = proposed.model_copy(
        update={
            "statement": scope + proposed.statement,
            "evidence_ids": [e.id for e in cited],
            "interpretation": True,
            "supersedes": None,
        }
    )
    status, said = challenged(finding, cited, roles.skeptic)
    remarks = []
    if status is not finding.status:
        remarks.append(f"status lowered to {status.value.replace('_', ' ')}")
    if said:
        remarks.append(f"in its own words, which were not checked against the evidence: {said}")
    note = f" [Skeptic: {'; '.join(remarks)}]" if remarks else ""
    return finding.model_copy(update={"statement": finding.statement + note, "status": status})


def challenged(finding: Finding, cited: list[Evidence], skeptic: ports.Skeptic) -> tuple[Status, str]:
    """The status after the Skeptic, and the words it added. Raises if it did more than keep or lower the status.

    Nothing else in its answer is used. The words are unchecked. They hold no square bracket, so they cannot
    end a note that quotes them.
    """
    verdict = skeptic.challenge(
        finding.model_copy(deep=True), [item.model_copy(deep=True) for item in cited]
    )
    if verdict.status is not finding.status and verdict.status not in _LOWER[finding.status]:
        raise ValueError("the challenge tried to raise the status of the finding")
    if not verdict.statement.startswith(finding.statement):
        raise ValueError("the challenge rewrote the finding")
    said = " ".join(verdict.statement.removeprefix(finding.statement).split())
    if said.startswith("[") and said.endswith("]"):
        said = said[1:-1]
    return verdict.status, said.replace("[", "(").replace("]", ")")[:MAX_REASON]


def reading_of(observations: list[Observation]) -> Evidence:
    """What a model reported about one video, as evidence that the explanation can be checked against."""
    first, span = observations[0], _span(observations)
    data = {
        "watched": first.asset_or_source_id,
        "seconds": [round(span.start, 2), round(span.end, 2)],
        "times_are_approximate": True,
        "observations": [
            {
                "start": round(o.interval.start, 2),
                "end": round(o.interval.end, 2),
                "kind": o.kind,
                "text": o.text,
            }
            for o in observations
        ],
    }
    return Evidence(
        id=content_id("ev", first.producer, data),
        tier=Tier.OBSERVED,
        producer=first.producer,
        summary=(
            f"{first.producer} watched {first.asset_or_source_id} and reported {len(observations)} "
            f"observations at about {span.start:.1f}-{span.end:.1f}s"
        ),
        data=data,
        created_at=datetime.now(UTC),
    )


def _span(observations: list[Observation]) -> Interval:
    return Interval(
        start=min(o.interval.start for o in observations), end=max(o.interval.end for o in observations)
    )


def apart(a: Interval, b: Interval) -> float:
    return max(0.0, a.start - b.end, b.start - a.end)


def _words(observations: list[Observation], kind: str) -> list[str]:
    """Wording without the punctuation around words. Signs, symbols and question marks can carry meaning."""
    text = " ".join(o.text for o in observations if o.kind == kind)
    words = (word.lstrip("\"'“”‘’([").rstrip("\"'“”‘’)].,!;:…") for word in text.casefold().split())
    return [word for word in words if word]


def _compare_subtitles(submitted: list[Observation]) -> tuple[list[Observation], list[list[Observation]]]:
    """Return differing pairs for review and separate subtitle groups that lack speech.

    Equal wording needs no model. Whether a difference matters, or is a fair translation, does.
    """
    groups: list[list[Observation]] = []
    for observation in sorted(submitted, key=lambda o: (o.interval.start, o.interval.end)):
        if observation.kind not in ("speech", "subtitle"):
            continue
        if groups and observation.interval.start < _span(groups[-1]).end:
            groups[-1].append(observation)
        else:
            groups.append([observation])

    # Attach a fragment lacking a counterpart to the nearest actual speech or
    # subtitle, even when that counterpart already overlaps another fragment.
    # Measure from the opposite kind only so captions cannot extend NEAR in a chain.
    spans = [
        {kind: _span([o for o in group if o.kind == kind]) for kind in {o.kind for o in group}}
        for group in groups
    ]
    positions = {kind: [i for i, span in enumerate(spans) if kind in span] for kind in ("speech", "subtitle")}
    ends = list(range(len(groups)))
    for i, span in enumerate(spans):
        if len(span) == 2:
            continue
        other = "speech" if "subtitle" in span else "subtitle"
        candidates = positions[other]
        at = bisect_left(candidates, i)
        nearby = candidates[max(0, at - 1) : at + 1]
        if not nearby:
            continue
        fragment = next(iter(span.values()))
        gap, j = min((apart(fragment, spans[j][other]), j) for j in nearby)
        if gap <= NEAR:
            left, right = sorted((i, j))
            ends[left] = max(ends[left], right)

    paired: list[list[Observation]] = []
    end = -1
    for i, group in enumerate(groups):
        if i > end:
            paired.append([])
        paired[-1].extend(group)
        end = max(end, ends[i])
    differing = []
    unpaired = []
    for group in paired:
        kinds = {o.kind for o in group}
        if kinds == {"subtitle"}:
            unpaired.append(group)
        elif kinds == {"speech", "subtitle"} and _words(group, "speech") != _words(group, "subtitle"):
            differing.extend(group)
    return differing, unpaired
