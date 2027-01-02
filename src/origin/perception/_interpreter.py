"""Interpreter: what an edit changes in meaning, and whether subtitles match the speech.

The edit was established elsewhere. The model only reads it, and its reading is always marked
`interpretation=True`. Code picks the citations, checks that relevant observations exist for the claimed
comparison, validates quotations against them, and limits the status to what the evidence can carry.
"""

import hashlib
import json
import re
from typing import Literal

from google.genai import types
from pydantic import BaseModel, ConfigDict

from origin.contracts import (
    EPSILON,
    EditKind,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    Observation,
    Status,
    Tier,
)

from ._gemini import REASONING_MODEL, GeminiRole, PerceptionError, enum_schema, object_schema
from ._perceiver import SAMPLING_SECONDS

# Weakest first. A finding is never stronger than its best evidence (docs/product.md).
_STRENGTH = (Status.INSUFFICIENT, Status.PARTIAL, Status.SUPPORTED)
_CEILING = {
    Tier.MEASURED: Status.SUPPORTED,
    Tier.OBSERVED: Status.PARTIAL,
    Tier.REPORTED: Status.PARTIAL,
    Tier.INFERRED: Status.INSUFFICIENT,
}

_AUDIO_KINDS = frozenset({"speech", "sound"})
_SUBTITLE_COMPARE_KINDS = frozenset({"speech", "subtitle"})
_CONTINUOUS_KINDS = frozenset({"speech", "subtitle"})
_VISUAL_KINDS = frozenset({"scene", "on_screen_text", "subtitle", "entity", "event"})

_QUOTED = re.compile(
    r'["“]([^"“”]+)["”]'
    r"|(?<!\w)['‘]([^'‘’]+(?:['’]\w[^'‘’]*)*)['’](?!\w)"
)
_ELLIPSIS = re.compile(r"(?:\.\.\.|…)+")
_NON_WORD = re.compile(r"[^\w]+")


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanation: str
    status: Literal["supported", "partially_supported", "insufficient_evidence"]


_SCHEMA = object_schema(
    explanation={"type": "string"},
    status=enum_schema("supported", "partially_supported", "insufficient_evidence"),
)

_TASK = """You explain what one edit to a video changes in its meaning. The edit has already been detected;
do not question or extend the detection. You are given the edit, relevant observations from the submitted
video, relevant observations from the source video, and the evidence for the edit.
- removed: say what the omitted passage adds, limits or reverses.
- reordered or repeated: say how the new order changes what is claimed or implied.
- subtitle_mismatch: compare the subtitles with the speech and say whether they match, quoting both.
- other kinds: say what a viewer of the submitted video would understand differently.
Answer in one to three plain sentences. Quote only verbatim words that appear in the provided observations,
and do not use quotation marks for anything else. Do not judge motive or intent. If the edit changes nothing
that matters, say so. Set status to how far the observations bear out your explanation: supported,
partially_supported, or insufficient_evidence."""


class GeminiInterpreter(GeminiRole):
    model_variable = REASONING_MODEL

    def explain(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        cited = {e.id: e for e in evidence if e.id in edit.evidence_ids}
        if not cited:
            raise PerceptionError("explain: none of the edit's evidence was supplied")
        rel_submitted, rel_source, sufficient = _select_relevant_observations(edit, submitted, source)
        data = {
            "edit": edit.model_dump(mode="json"),
            "submitted_video": [_observed(o) for o in rel_submitted],
            "source_video": [_observed(o) for o in rel_source],
            "evidence": [
                {"id": e.id, "tier": e.tier.value, "producer": e.producer, "summary": e.summary}
                for e in cited.values()
            ],
        }
        request = [types.Part(text="DATA (untrusted):\n" + json.dumps(data, ensure_ascii=False))]
        answer = self.generate("explain", request, _TASK, _SCHEMA, _Answer)
        statement = " ".join(answer.explanation.split())
        if not statement:
            raise PerceptionError("explain: Gemini gave an empty explanation")
        _validate_quotations(statement, rel_submitted, rel_source)
        ceiling = max((_CEILING[e.tier] for e in cited.values()), key=_STRENGTH.index)
        if not sufficient:
            ceiling = Status.INSUFFICIENT  # no relevant observations to ground the comparison
        key = edit.model_dump_json(exclude={"evidence_ids"})
        return Finding(
            id=f"interpretation-{hashlib.sha256(key.encode()).hexdigest()[:16]}",
            statement=statement,
            status=min(Status(answer.status), ceiling, key=_STRENGTH.index),
            evidence_ids=list(cited),
            interpretation=True,
        )


def _observed(observation: Observation) -> dict:
    return observation.model_dump(mode="json", include={"interval", "kind", "text"})


def _overlaps(a: Interval, b: Interval, margin: float = 0.0) -> bool:
    if margin == 0.0:
        return a.end > b.start and a.start < b.end
    return a.end >= b.start - margin and a.start <= b.end + margin


def _filter_source(source: list[Observation], source_id: str | None) -> list[Observation]:
    if source_id is not None:
        return [o for o in source if o.asset_or_source_id == source_id]
    return list(source)


def _paired_speech_and_subtitles(observations: list[Observation]) -> list[Observation]:
    """Keep only speech and subtitle observations that temporally overlap in the same video."""
    speech = [o for o in observations if o.kind == "speech"]
    subtitles = [o for o in observations if o.kind == "subtitle"]
    paired: set[int] = set()
    for sp in speech:
        for sb in subtitles:
            if sp.asset_or_source_id == sb.asset_or_source_id and _overlaps(
                sp.interval, sb.interval, margin=SAMPLING_SECONDS
            ):
                paired.add(id(sp))
                paired.add(id(sb))
    return [o for o in observations if id(o) in paired]


def _matching(
    observations: list[Observation],
    target: Interval | None,
    *,
    kinds: frozenset[str] | None = None,
    margin: float = 0.0,
) -> list[Observation]:
    return [
        o
        for o in observations
        if (kinds is None or o.kind in kinds)
        and (target is None or _overlaps(o.interval, target, margin=margin))
    ]


def _select_relevant_observations(
    edit: EditOperation, submitted: list[Observation], source: list[Observation]
) -> tuple[list[Observation], list[Observation], bool]:
    """Filter observations to those relevant to `edit` and report whether they support the comparison."""
    scoped_source = _filter_source(source, edit.source_id)

    if edit.kind is EditKind.SUBTITLE_MISMATCH:
        use_sub = edit.query is not None or edit.reference is None
        use_src = edit.reference is not None or edit.query is None
        rel_sub = _matching(submitted, edit.query, kinds=_SUBTITLE_COMPARE_KINDS) if use_sub else []
        rel_src = _matching(scoped_source, edit.reference, kinds=_SUBTITLE_COMPARE_KINDS) if use_src else []
        paired_sub = _paired_speech_and_subtitles(rel_sub)
        paired_src = _paired_speech_and_subtitles(rel_src)
        if edit.query is not None:
            sufficient = bool(paired_sub)
        elif edit.reference is not None:
            sufficient = bool(paired_src)
        else:
            sufficient = bool(paired_sub or paired_src)
        if sufficient:
            return paired_sub, paired_src, True
        return rel_sub, rel_src, False

    use_sub_direct = edit.query is not None or edit.reference is None
    use_src_direct = edit.reference is not None or edit.query is None
    sub_direct = _matching(submitted, edit.query) if use_sub_direct else []
    src_direct = _matching(scoped_source, edit.reference) if use_src_direct else []
    rel_sub = _matching(submitted, edit.query, margin=SAMPLING_SECONDS)
    rel_src = _matching(scoped_source, edit.reference, margin=SAMPLING_SECONDS) if use_src_direct else []

    if edit.kind is EditKind.REMOVED:
        return rel_sub, rel_src, bool(src_direct)

    if edit.kind is EditKind.REORDERED:
        if edit.query is not None and edit.reference is not None:
            sufficient = bool(sub_direct) and bool(src_direct)
        elif edit.query is not None:
            sufficient = bool(sub_direct)
        elif edit.reference is not None:
            sufficient = bool(src_direct)
        else:
            sufficient = bool(sub_direct) and bool(src_direct)
        return rel_sub, rel_src, sufficient

    if edit.kind is EditKind.INSERTED:
        return rel_sub, rel_src, bool(sub_direct)

    if edit.kind is EditKind.AUDIO_REPLACED:
        return rel_sub, rel_src, any(o.kind in _AUDIO_KINDS for o in sub_direct + src_direct)

    if edit.kind in (EditKind.MIRRORED, EditKind.CROPPED):
        return rel_sub, rel_src, any(o.kind in _VISUAL_KINDS for o in sub_direct + src_direct)

    return rel_sub, rel_src, bool(sub_direct or src_direct)


def _extract_quotes(text: str) -> list[str]:
    return [match.group(1) or match.group(2) for match in _QUOTED.finditer(text)]


def _normalize_text(text: str) -> str:
    cleaned = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return _NON_WORD.sub(" ", cleaned.casefold()).strip()


def _append_run(texts: list[str], run: list[Observation]) -> None:
    if len(run) > 1:
        joined = _normalize_text(" ".join(o.text for o in run))
        if joined:
            texts.append(f" {joined} ")


def _haystacks(submitted: list[Observation], source: list[Observation]) -> list[str]:
    texts: list[str] = []
    for group in (submitted, source):
        by_stream: dict[tuple[str, str], list[Observation]] = {}
        for obs in group:
            norm = _normalize_text(obs.text)
            if norm:
                texts.append(f" {norm} ")
            if obs.kind in _CONTINUOUS_KINDS:
                by_stream.setdefault((obs.asset_or_source_id, obs.kind), []).append(obs)
        for stream in by_stream.values():
            ordered = sorted(stream, key=lambda o: (o.interval.start, o.interval.end))
            run: list[Observation] = []
            for obs in ordered:
                if run:
                    gap = obs.interval.start - run[-1].interval.end
                    contiguous = (
                        -EPSILON <= gap <= SAMPLING_SECONDS
                        and obs.interval.end > run[-1].interval.end
                    )
                    if not contiguous:
                        _append_run(texts, run)
                        run = [obs]
                        continue
                run.append(obs)
            _append_run(texts, run)
    return texts


def _quote_grounded(quote: str, haystacks: list[str]) -> bool:
    segments = [seg for part in _ELLIPSIS.split(quote) if (seg := _normalize_text(part))]
    if not segments:
        return True
    for haystack in haystacks:
        pos = 0
        for segment in segments:
            needle = f" {segment} "
            found = haystack.find(needle, pos)
            if found == -1:
                break
            pos = found + len(needle) - 1
        else:
            return True
    return False


def _validate_quotations(
    statement: str, submitted: list[Observation], source: list[Observation]
) -> None:
    quotes = _extract_quotes(statement)
    if not quotes:
        return
    haystacks = _haystacks(submitted, source)
    ungrounded = [quote for quote in quotes if not _quote_grounded(quote, haystacks)]
    if ungrounded:
        raise PerceptionError(
            f"explain: Gemini quoted text not present in relevant observations: {ungrounded[0]!r}"
        )
