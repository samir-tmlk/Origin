"""Interpreter: what an edit changes in meaning, and whether subtitles match the speech.

The edit was established elsewhere. The model only reads it, and its reading is always marked
`interpretation=True`. Code picks the citations and limits the status to what that evidence can carry.
"""

import hashlib
import json
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from origin.contracts import EditOperation, Evidence, Finding, Observation, Status, Tier

from ._gemini import REASONING_MODEL, GeminiRole, PerceptionError, enum_schema, object_schema

# Weakest first. A finding is never stronger than its best evidence (docs/product.md).
_STRENGTH = (Status.INSUFFICIENT, Status.PARTIAL, Status.SUPPORTED)
_CEILING = {
    Tier.MEASURED: Status.SUPPORTED,
    Tier.OBSERVED: Status.PARTIAL,
    Tier.REPORTED: Status.PARTIAL,
    Tier.INFERRED: Status.INSUFFICIENT,
}


class _Answer(BaseModel):
    explanation: str
    status: Literal["supported", "partially_supported", "insufficient_evidence"]


_SCHEMA = object_schema(
    explanation={"type": "string"},
    status=enum_schema("supported", "partially_supported", "insufficient_evidence"),
)

_TASK = """You explain what one edit to a video changes in its meaning. The edit has already been detected;
do not question or extend the detection. You are given the edit, what was observed in the submitted video,
what was observed in the source video, and the evidence for the edit.
- removed: say what the omitted passage adds, limits or reverses.
- reordered or repeated: say how the new order changes what is claimed or implied.
- subtitle_mismatch: compare the subtitles with the speech and say whether they match, quoting both.
- other kinds: say what a viewer of the submitted video would understand differently.
Answer in one to three plain sentences. Quote only words that appear in the observations. Do not judge
motive or intent. If the edit changes nothing that matters, say so. Set status to how far the observations
bear out your explanation: supported, partially_supported, or insufficient_evidence."""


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
        data = {
            "edit": edit.model_dump(mode="json"),
            "submitted_video": [_observed(o) for o in submitted],
            "source_video": [_observed(o) for o in source],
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
        ceiling = max((_CEILING[e.tier] for e in cited.values()), key=_STRENGTH.index)
        if not submitted and not source:
            ceiling = Status.INSUFFICIENT  # nothing was seen or heard to read a meaning from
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
