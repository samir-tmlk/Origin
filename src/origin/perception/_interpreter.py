"""Interpreter: what an edit changes in meaning, and whether subtitles match the speech.

The edit was established elsewhere. The model only reads it, and its reading is always marked
`interpretation=True`. Code picks the citations, checks that relevant observations exist for the claimed
comparison, validates quotations against the right temporal pair or omitted passage, and limits the status
to what the evidence can carry.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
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
_VERBATIM_KINDS = frozenset({"speech", "subtitle", "on_screen_text"})
_VISUAL_KINDS = frozenset({"scene", "on_screen_text", "subtitle", "entity", "event"})

# Paired quotation marks across ASCII, typographic, guillemet, CJK, and backtick styles.
# Single-quote variants require non-word boundaries so contractions (don't) and possessives
# (speaker's, viewers') are not mistaken for quotation marks.
_QUOTED = re.compile(
    r'"([^"]+)"'
    r"|“([^“”]+)”"
    r"|“([^“”]+)“"
    r"|”([^“”]+)”"
    r"|„([^„“”]+)[“”]"
    r"|‟([^‟“”]+)[“”]"
    r"|«([^«»]+)»"
    r"|»([^«»]+)«"
    r"|‹([^‹›]+)›"
    r"|›([^‹›]+)‹"
    r"|「([^「」]+)」"
    r"|『([^『』]+)』"
    r"|｢([^｢｣]+)｣"
    r"|《([^《》]+)》"
    r"|〝([^〝〞〟]+)[〞〟]"
    r"|＂([^＂]+)＂"
    r"|″([^″]+)″"
    r"|❝([^❝❞]+)❞"
    r"|`([^`]+)`"
    r"|＇([^＇]+)＇"
    r"|(?<!\w)['‘‛]([^'‘’‛]+(?:['’]\w[^'‘’‛]*)*)['’](?!\w)"
    r"|(?<!\w)‚([^‚‘’]+(?:['’]\w[^‚‘’]*)*)[‘’](?!\w)"
    r"|(?<!\w)’([^’‘']+(?:['’]\w[^’‘']*)*)’(?!\w)"
)
_STRICT_QUOTE_CHARS = frozenset('"“”„‟«»‹›「」『』｢｣《》〝〞〟＂″❝❞`＇‘‚‛')
_ELLIPSIS = re.compile(r"(?:\.\.\.|…)+")

# Comparing wording ignores punctuation that only sets words apart. Everything else stays, because it can
# carry the meaning: signs, percent and currency symbols, operators, decimal points, question marks.
_FOLD = str.maketrans(
    {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}  # fullwidth forms of ASCII
    | {ord(dash): "-" for dash in "\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63"}
    | {ord("؟"): "?", ord("。"): ".", ord("、"): ",", ord("،"): ","}
)
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufe0e\ufe0f\ufeff]")
_LETTER_BEFORE = r"(?<=[^\W\d_])"
_SEPARATORS = re.compile(
    r"\.{2,}|…"
    rf"|\.(?!\d)|{_LETTER_BEFORE}\."  # not the point in 1.5 or .5
    r"|(?<!\d)[,:]|[,:](?!\d)"  # not 1,000 or 10:30
    r"|!(?!=)"
    rf"|-(?!\s*[.$€£¥]*\d)|{_LETTER_BEFORE}-"  # not a minus sign or a range of numbers
    r"|[\"'`;¡¿؛।•·()\[\]{}‘’‚‛“”„‟«»‹›「」『』｢｣《》〈〉【】〝〞〟″❝❞]"
)
_SPACED_PERCENT = re.compile(r"(?<=\d)\s+(?=[%‰°])")

# How far around a moved passage to look for what came before and after it.
_SEQUENCE_CONTEXT = 5.0


@dataclass(frozen=True)
class _SubtitlePair:
    pair_id: str
    asset_or_source_id: str
    speech: tuple[Observation, ...]
    subtitle: tuple[Observation, ...]


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanation: str
    status: Literal["supported", "partially_supported", "insufficient_evidence"]


class _SubtitleComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pair_id: str
    speech_quote: str
    subtitle_quote: str
    matches: bool


class _SubtitleAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    comparisons: list[_SubtitleComparison]
    explanation: str
    status: Literal["supported", "partially_supported", "insufficient_evidence"]


_SCHEMA = object_schema(
    explanation={"type": "string"},
    status=enum_schema("supported", "partially_supported", "insufficient_evidence"),
)

_SUBTITLE_SCHEMA = object_schema(
    comparisons={
        "type": "array",
        "items": object_schema(
            pair_id={"type": "string"},
            speech_quote={"type": "string"},
            subtitle_quote={"type": "string"},
            matches={"type": "boolean"},
        ),
    },
    explanation={
        "type": "string",
        "description": (
            "One to three plain sentences explaining whether the subtitles match the speech and what "
            "any difference changes in meaning, without quotation marks (put all verbatim quotes only "
            "in comparisons)."
        ),
    },
    status=enum_schema("supported", "partially_supported", "insufficient_evidence"),
)

_TASK = """You explain what one edit to a video changes in its meaning. The edit has already been detected;
do not question or extend the detection. You are given the edit, relevant observations from the submitted
video, relevant observations from the source video, and the evidence for the edit.
- reordered or repeated: say how the new order changes what is claimed or implied. For reordered, describe
  the original order only from source video observations; if they do not show it, set insufficient_evidence.
- inserted: say what the inserted passage adds or changes, quoting only verbatim words from speech,
  subtitle, or on_screen_text observations inside the inserted submitted passage.
- other kinds: say what a viewer of the submitted video would understand differently.
Answer in one to three plain sentences. Quote only verbatim words that appear in speech, subtitle, or
on_screen_text observations (never place words from scene, sound, entity, or event descriptions inside
quotation marks), and do not use quotation marks for anything else. Do not judge motive or intent. If the
edit changes nothing that matters, say so. Set status to how far the observations bear out your
explanation: supported, partially_supported, or insufficient_evidence."""

_REMOVED_TASK = """You explain what one removed passage changes in a video's meaning. The edit has already
been detected; do not question or extend the detection. You are given the edit, observations contained in
omitted_source_passage, optional nearby submitted_context, and the evidence for the edit.
Say what the omitted passage adds, limits or reverses in one to three plain sentences. Quote only verbatim
words from speech, subtitle, or on_screen_text observations in omitted_source_passage (never quote scene,
sound, entity, or event descriptions, and do not place words from submitted_context inside quotation
marks). Do not judge motive or intent. If the removal changes nothing that matters, say so. Set status to
how far the omitted_source_passage observations bear out your explanation: supported, partially_supported,
or insufficient_evidence."""

_SUBTITLE_TASK = """You compare subtitles with spoken words for one video edit. You are given the edit,
temporally paired speech and subtitle observations in subtitle_pairs, and the evidence for the edit.
For each relevant pair in subtitle_pairs, add one entry to comparisons with its pair_id, a verbatim
speech_quote copied only from that pair's speech observations, a verbatim subtitle_quote copied only from
that pair's subtitle observations, and matches (true if the subtitle matches the speech, false if it
disagrees). When matches is true, quote the whole speech and the whole subtitle. Never mix quotes across
different pairs or swap speech and subtitle quotes.
In explanation, state in one to three plain sentences whether the subtitles match the speech and what any
difference changes in meaning. Put all verbatim quotes only in comparisons and do not use quotation marks
in explanation. Do not judge motive or intent. If subtitle_pairs is empty, return an empty comparisons list
and set status to insufficient_evidence. Otherwise set status to how far the pairs bear out your
explanation: supported, partially_supported, or insufficient_evidence."""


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
        ceiling = max((_CEILING[e.tier] for e in cited.values()), key=_STRENGTH.index)
        evidence_payload = [
            {"id": e.id, "tier": e.tier.value, "producer": e.producer, "summary": e.summary}
            for e in cited.values()
        ]
        if edit.kind is EditKind.SUBTITLE_MISMATCH:
            statement, proposed, sufficient = self._explain_subtitle_mismatch(
                edit, submitted, source, evidence_payload
            )
        elif edit.kind is EditKind.REMOVED:
            statement, proposed, sufficient = self._explain_removed(
                edit, submitted, source, evidence_payload
            )
        else:
            statement, proposed, sufficient = self._explain_general(
                edit, submitted, source, evidence_payload
            )
        if not sufficient:
            ceiling = Status.INSUFFICIENT  # no relevant observations to ground the comparison
        key = edit.model_dump_json(exclude={"evidence_ids"})
        return Finding(
            id=f"interpretation-{hashlib.sha256(key.encode()).hexdigest()[:16]}",
            statement=statement,
            status=min(proposed, ceiling, key=_STRENGTH.index),
            evidence_ids=list(cited),
            interpretation=True,
        )

    def _explain_subtitle_mismatch(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence_payload: list[dict],
    ) -> tuple[str, Status, bool]:
        pairs = _select_subtitle_pairs(edit, submitted, source)
        data = {
            "edit": edit.model_dump(mode="json"),
            "subtitle_pairs": [
                {
                    "pair_id": pair.pair_id,
                    "speech": [_observed(o) for o in pair.speech],
                    "subtitle": [_observed(o) for o in pair.subtitle],
                }
                for pair in pairs
            ],
            "evidence": evidence_payload,
        }
        request = [types.Part(text="DATA (untrusted):\n" + json.dumps(data, ensure_ascii=False))]
        answer = self.generate("explain", request, _SUBTITLE_TASK, _SUBTITLE_SCHEMA, _SubtitleAnswer)
        explanation = " ".join(answer.explanation.split())
        if not explanation:
            raise PerceptionError("explain: Gemini gave an empty explanation")
        pairs_by_id = {pair.pair_id: pair for pair in pairs}
        _validate_subtitle_answer(explanation, answer.comparisons, pairs_by_id)
        # A match is a claim code can check, so one it cannot confirm establishes nothing.
        sufficient = bool(answer.comparisons) and all(
            not comp.matches or _same_wording(comp, pairs_by_id[comp.pair_id])
            for comp in answer.comparisons
        )
        statement = _format_subtitle_statement(explanation, answer.comparisons, pairs_by_id)
        return statement, Status(answer.status), sufficient

    def _explain_removed(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence_payload: list[dict],
    ) -> tuple[str, Status, bool]:
        scoped_source = _filter_source(source, edit.source_id)
        omitted_source = (
            _contained(scoped_source, edit.reference) if edit.reference is not None else []
        )
        submitted_context = (
            _matching(submitted, edit.query, margin=SAMPLING_SECONDS)
            if edit.query is not None
            else []
        )
        data = {
            "edit": edit.model_dump(mode="json"),
            "omitted_source_passage": [_observed(o) for o in omitted_source],
            "submitted_context": [_observed(o) for o in submitted_context],
            "evidence": evidence_payload,
        }
        request = [types.Part(text="DATA (untrusted):\n" + json.dumps(data, ensure_ascii=False))]
        answer = self.generate("explain", request, _REMOVED_TASK, _SCHEMA, _Answer)
        statement = " ".join(answer.explanation.split())
        if not statement:
            raise PerceptionError("explain: Gemini gave an empty explanation")
        _validate_quotations(statement, [], omitted_source)
        return statement, Status(answer.status), bool(omitted_source)

    def _explain_general(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence_payload: list[dict],
    ) -> tuple[str, Status, bool]:
        rel_submitted, rel_source, quote_submitted, quote_source, sufficient = (
            _select_relevant_observations(edit, submitted, source)
        )
        data = {
            "edit": edit.model_dump(mode="json"),
            "submitted_video": [_observed(o) for o in rel_submitted],
            "source_video": [_observed(o) for o in rel_source],
            "evidence": evidence_payload,
        }
        request = [types.Part(text="DATA (untrusted):\n" + json.dumps(data, ensure_ascii=False))]
        answer = self.generate("explain", request, _TASK, _SCHEMA, _Answer)
        statement = " ".join(answer.explanation.split())
        if not statement:
            raise PerceptionError("explain: Gemini gave an empty explanation")
        _validate_quotations(statement, quote_submitted, quote_source)
        return statement, Status(answer.status), sufficient


def _observed(observation: Observation) -> dict:
    return observation.model_dump(mode="json", include={"interval", "kind", "text"})


def _overlaps(a: Interval, b: Interval, margin: float = 0.0) -> bool:
    if margin == 0.0:
        return a.end > b.start and a.start < b.end
    return a.end >= b.start - margin and a.start <= b.end + margin


def _contained_in(inner: Interval, outer: Interval, margin: float = EPSILON) -> bool:
    return (
        _overlaps(inner, outer, margin=0.0)
        and inner.start >= outer.start - margin
        and inner.end <= outer.end + margin
    )


def _interval_gap(a: Interval, b: Interval) -> float:
    return max(0.0, max(a.start - b.end, b.start - a.end))


def _shows(observation: Observation, span: Interval) -> bool:
    """Whether an observation is of `span`, rather than of a neighbour whose rough times run into it."""
    a = observation.interval
    shared = min(a.end, span.end) - max(a.start, span.start)
    return shared > 0 and shared >= 0.5 * min(a.end - a.start, span.end - span.start)


def _filter_source(source: list[Observation], source_id: str | None) -> list[Observation]:
    if source_id is not None:
        return [o for o in source if o.asset_or_source_id == source_id]
    return list(source)


def _build_subtitle_pairs(observations: list[Observation], start_index: int = 1) -> list[_SubtitlePair]:
    """Group temporally overlapping speech and subtitle observations from the same video into pairs."""
    by_video: dict[str, list[Observation]] = {}
    for obs in observations:
        if obs.kind in _SUBTITLE_COMPARE_KINDS:
            by_video.setdefault(obs.asset_or_source_id, []).append(obs)

    raw_pairs: list[tuple[str, tuple[Observation, ...], tuple[Observation, ...]]] = []
    for asset_id, group in by_video.items():
        speeches = sorted(
            (o for o in group if o.kind == "speech"),
            key=lambda o: (o.interval.start, o.interval.end),
        )
        subtitles = sorted(
            (o for o in group if o.kind == "subtitle"),
            key=lambda o: (o.interval.start, o.interval.end),
        )
        if not speeches or not subtitles:
            continue

        sp_to_sbs: dict[int, list[int]] = {i: [] for i in range(len(speeches))}
        sb_to_sps: dict[int, list[int]] = {j: [] for j in range(len(subtitles))}

        # Prefer strict temporal overlap first so adjacent pairs do not cross-link.
        for i, sp in enumerate(speeches):
            for j, sb in enumerate(subtitles):
                if _overlaps(sp.interval, sb.interval, margin=0.0):
                    sp_to_sbs[i].append(j)
                    sb_to_sps[j].append(i)

        # Fallback for approximate timestamps: greedily match only unpaired speech and subtitles.
        unpaired_sp = {i for i, js in sp_to_sbs.items() if not js}
        unpaired_sb = {j for j, is_ in sb_to_sps.items() if not is_}
        candidates: list[tuple[float, int, int]] = []
        for i in unpaired_sp:
            for j in unpaired_sb:
                gap = _interval_gap(speeches[i].interval, subtitles[j].interval)
                if gap <= SAMPLING_SECONDS:
                    candidates.append((gap, i, j))
        candidates.sort()
        for _, i, j in candidates:
            if i in unpaired_sp and j in unpaired_sb:
                sp_to_sbs[i].append(j)
                sb_to_sps[j].append(i)
                unpaired_sp.remove(i)
                unpaired_sb.remove(j)

        used_edges: set[tuple[int, int]] = set()
        for i, js in sp_to_sbs.items():
            if js and all(sb_to_sps[j] == [i] for j in js):
                raw_pairs.append((asset_id, (speeches[i],), tuple(subtitles[j] for j in js)))
                used_edges.update((i, j) for j in js)
        for j, is_ in sb_to_sps.items():
            if is_ and all(sp_to_sbs[i] == [j] for i in is_) and not any((i, j) in used_edges for i in is_):
                raw_pairs.append((asset_id, tuple(speeches[i] for i in is_), (subtitles[j],)))
                used_edges.update((i, j) for i in is_)
        for i, js in sp_to_sbs.items():
            for j in js:
                if (i, j) not in used_edges:
                    raw_pairs.append((asset_id, (speeches[i],), (subtitles[j],)))
                    used_edges.add((i, j))

    raw_pairs.sort(
        key=lambda item: (
            min(o.interval.start for o in item[1] + item[2]),
            max(o.interval.end for o in item[1] + item[2]),
            item[0],
        )
    )
    return [
        _SubtitlePair(
            pair_id=f"pair-{idx}",
            asset_or_source_id=asset_id,
            speech=sp_obs,
            subtitle=sb_obs,
        )
        for idx, (asset_id, sp_obs, sb_obs) in enumerate(raw_pairs, start=start_index)
    ]


def _select_subtitle_pairs(
    edit: EditOperation, submitted: list[Observation], source: list[Observation]
) -> list[_SubtitlePair]:
    scoped_source = _filter_source(source, edit.source_id)
    if edit.query is not None:
        rel_sub = _matching(submitted, edit.query, kinds=_SUBTITLE_COMPARE_KINDS)
        return _build_subtitle_pairs(rel_sub)
    if edit.reference is not None:
        rel_src = _matching(scoped_source, edit.reference, kinds=_SUBTITLE_COMPARE_KINDS)
        return _build_subtitle_pairs(rel_src)
    sub_pairs = _build_subtitle_pairs(_matching(submitted, None, kinds=_SUBTITLE_COMPARE_KINDS))
    src_pairs = _build_subtitle_pairs(
        _matching(scoped_source, None, kinds=_SUBTITLE_COMPARE_KINDS),
        start_index=len(sub_pairs) + 1,
    )
    return sub_pairs + src_pairs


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


def _contained(
    observations: list[Observation],
    target: Interval,
    *,
    kinds: frozenset[str] | None = None,
    margin: float = EPSILON,
) -> list[Observation]:
    return [
        o
        for o in observations
        if (kinds is None or o.kind in kinds) and _contained_in(o.interval, target, margin=margin)
    ]


def _select_relevant_observations(
    edit: EditOperation, submitted: list[Observation], source: list[Observation]
) -> tuple[list[Observation], list[Observation], list[Observation], list[Observation], bool]:
    """Filter observations relevant to `edit`, returning prompt sets, quote sets, and sufficiency."""
    scoped_source = _filter_source(source, edit.source_id)

    if edit.kind is EditKind.INSERTED:
        inserted_sub = _contained(submitted, edit.query) if edit.query is not None else []
        rel_src = (
            _matching(scoped_source, edit.reference, margin=SAMPLING_SECONDS)
            if edit.reference is not None
            else []
        )
        return inserted_sub, rel_src, inserted_sub, [], bool(inserted_sub)

    if edit.kind is EditKind.REORDERED and edit.query is not None and edit.reference is not None:
        rel_sub = _matching(submitted, edit.query, margin=_SEQUENCE_CONTEXT)
        rel_src = _matching(scoped_source, edit.reference, margin=_SEQUENCE_CONTEXT)
        sufficient = _shows_sequence(rel_sub, edit.query) and _shows_sequence(rel_src, edit.reference)
        return rel_sub, rel_src, rel_sub, rel_src, sufficient

    use_sub_direct = edit.query is not None or edit.reference is None
    use_src_direct = edit.reference is not None or edit.query is None
    sub_direct = _matching(submitted, edit.query) if use_sub_direct else []
    src_direct = _matching(scoped_source, edit.reference) if use_src_direct else []
    rel_sub = _matching(submitted, edit.query, margin=SAMPLING_SECONDS) if use_sub_direct else []
    rel_src = _matching(scoped_source, edit.reference, margin=SAMPLING_SECONDS) if use_src_direct else []

    if edit.kind is EditKind.REORDERED:  # one position is unknown, so there is no order to compare
        return rel_sub, rel_src, rel_sub, rel_src, False

    if edit.kind is EditKind.AUDIO_REPLACED:
        sufficient = any(o.kind in _AUDIO_KINDS for o in sub_direct + src_direct)
        return rel_sub, rel_src, rel_sub, rel_src, sufficient

    if edit.kind in (EditKind.MIRRORED, EditKind.CROPPED):
        sufficient = any(o.kind in _VISUAL_KINDS for o in sub_direct + src_direct)
        return rel_sub, rel_src, rel_sub, rel_src, sufficient

    return rel_sub, rel_src, rel_sub, rel_src, bool(sub_direct or src_direct)


def _shows_sequence(observations: list[Observation], span: Interval) -> bool:
    """An order needs two passages: the one in `span` and something next to it."""
    inside = [_shows(o, span) for o in observations]
    return any(inside) and not all(inside)


def _match_text(match: re.Match[str]) -> str:
    return next(group for group in match.groups() if group is not None)


def _extract_quotes_strict(text: str) -> list[str]:
    quotes = [_match_text(match) for match in _QUOTED.finditer(text)]
    remainder = _QUOTED.sub("", text)
    if any(ch in _STRICT_QUOTE_CHARS for ch in remainder):
        raise PerceptionError("explain: Gemini produced unmatched or malformed quotation marks")
    return quotes


def _normalize_text(text: str) -> str:
    """`text` as space-separated tokens, equal only when the wording and its symbols are the same."""
    folded = _INVISIBLE.sub("", unicodedata.normalize("NFC", text).translate(_FOLD))
    words = _SEPARATORS.sub(" ", folded.casefold()).replace("?", " ? ")
    return " ".join(_SPACED_PERCENT.sub("", words).split())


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
            if obs.kind not in _VERBATIM_KINDS:
                continue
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
    if not haystacks:
        return False
    segments = [seg for part in _ELLIPSIS.split(quote) if (seg := _normalize_text(part))]
    if not segments:
        return False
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
    quotes = _extract_quotes_strict(statement)
    if not quotes:
        return
    haystacks = _haystacks(submitted, source)
    ungrounded = [quote for quote in quotes if not _quote_grounded(quote, haystacks)]
    if ungrounded:
        raise PerceptionError(
            f"explain: Gemini quoted text not present in relevant observations: {ungrounded[0]!r}"
        )


def _pair_agrees(pair: _SubtitlePair) -> bool:
    speech, subtitle = (
        _normalize_text(" ".join(o.text for o in side)) for side in (pair.speech, pair.subtitle)
    )
    return speech == subtitle


def _same_wording(comparison: _SubtitleComparison, pair: _SubtitlePair) -> bool:
    """Equal quotes are not enough: "I agree" can be cut out of both sides of a contradiction."""
    return _pair_agrees(pair) and (
        _normalize_text(comparison.speech_quote) == _normalize_text(comparison.subtitle_quote)
    )


def _validate_subtitle_answer(
    explanation: str,
    comparisons: list[_SubtitleComparison],
    pairs_by_id: dict[str, _SubtitlePair],
) -> None:
    seen_pair_ids: set[str] = set()
    for comp in comparisons:
        pair = pairs_by_id.get(comp.pair_id)
        if pair is None:
            raise PerceptionError(f"explain: Gemini cited unknown subtitle pair: {comp.pair_id!r}")
        if comp.pair_id in seen_pair_ids:
            raise PerceptionError(f"explain: Gemini repeated subtitle pair: {comp.pair_id!r}")
        seen_pair_ids.add(comp.pair_id)
        speech_haystacks = _haystacks(list(pair.speech), [])
        subtitle_haystacks = _haystacks(list(pair.subtitle), [])
        speech_norm = _normalize_text(comp.speech_quote)
        subtitle_norm = _normalize_text(comp.subtitle_quote)
        if not speech_norm or not _quote_grounded(comp.speech_quote, speech_haystacks):
            raise PerceptionError(
                f"explain: Gemini speech quote not present in {comp.pair_id} speech: {comp.speech_quote!r}"
            )
        if not subtitle_norm or not _quote_grounded(comp.subtitle_quote, subtitle_haystacks):
            raise PerceptionError(
                f"explain: Gemini subtitle quote not present in {comp.pair_id} subtitle: "
                f"{comp.subtitle_quote!r}"
            )
        if not comp.matches and (speech_norm == subtitle_norm or _pair_agrees(pair)):
            raise PerceptionError(
                f"explain: Gemini claimed a mismatch for identical speech and subtitle in {comp.pair_id}"
            )

    quotes = _extract_quotes_strict(explanation)
    if quotes:
        raise PerceptionError(
            "explain: Gemini must place verbatim speech and subtitle quotes in comparisons, "
            f"not explanation: {quotes[0]!r}"
        )


def _format_subtitle_statement(
    explanation: str,
    comparisons: list[_SubtitleComparison],
    pairs_by_id: dict[str, _SubtitlePair],
) -> str:
    if not comparisons:
        return explanation
    parts = []
    for comp in comparisons:
        pair = pairs_by_id[comp.pair_id]
        start = min(o.interval.start for o in pair.speech + pair.subtitle)
        end = max(o.interval.end for o in pair.speech + pair.subtitle)
        if not comp.matches:
            verdict = "mismatch"
        else:  # a paraphrase or translation may be fair, but only the model says so
            verdict = "match" if _same_wording(comp, pair) else "match not verified"
        speech_q = " ".join(comp.speech_quote.split())
        subtitle_q = " ".join(comp.subtitle_quote.split())
        parts.append(f'[{start:.1f}-{end:.1f}s {verdict}: speech "{speech_q}" vs subtitle "{subtitle_q}"]')
    return f"{explanation} {' '.join(parts)}"
