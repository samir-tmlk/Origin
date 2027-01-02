"""Skeptic: tries to refute a finding.

The model gives a verdict; `lowered` turns it into a status. Only the moves listed in `_LOWER` exist, so
no answer, however it was obtained, can raise a status, add a citation or rewrite the claim.

The model's own words never reach the finding, because nothing could check them against the evidence. It
picks a ground from `_GROUNDS` and code writes the sentence; its free-text reason only goes to the log.
"""

import json
import logging
from typing import Literal

from google.genai import types
from pydantic import BaseModel, ConfigDict

from origin.contracts import Evidence, Finding, Status

from ._gemini import REASONING_MODEL, GeminiRole, enum_schema, object_schema

logger = logging.getLogger(__name__)

MAX_REASON = 500  # characters of the model's reason kept in the log
MAX_DATA = 4000  # characters of one evidence item's data shown to the model

# From each status, the ones it may move down to. The first is where "downgraded" goes by default.
_LOWER = {
    Status.SUPPORTED: (Status.PARTIAL, Status.DISPUTED, Status.INSUFFICIENT),
    Status.PARTIAL: (Status.INSUFFICIENT, Status.DISPUTED),
    Status.CONTRADICTED: (Status.DISPUTED, Status.INSUFFICIENT),
    Status.DISPUTED: (Status.INSUFFICIENT,),
    Status.INSUFFICIENT: (),
}

_GROUNDS = {
    "not_shown": "the cited evidence does not show what the finding says",
    "overreach": "the finding goes further than the cited evidence",
    "weak_evidence": "the cited evidence is too weak for the wording",
    "conflict": "the cited evidence conflicts with the finding",
}


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["upheld", "downgraded", "rejected"]
    status: Literal["supported", "partially_supported", "disputed", "insufficient_evidence"]
    ground: Literal["not_shown", "overreach", "weak_evidence", "conflict", "none"] = "none"
    reason: str


_SCHEMA = object_schema(
    verdict=enum_schema("upheld", "downgraded", "rejected"),
    status=enum_schema("supported", "partially_supported", "disputed", "insufficient_evidence"),
    ground=enum_schema(*_GROUNDS, "none"),
    reason={"type": "string"},
)

_TASK = """You are a skeptic. Try to refute one finding about a video using only the evidence supplied.
Look for claims the evidence does not show, overreach from one passage to the whole video, and evidence too
weak for the wording. Evidence tiers: measured means an algorithm aligned media; observed means a model
watched it, with approximate times; reported is a publisher's word; inferred supports nothing.
Verdict: upheld if you cannot fault the finding; downgraded if only part of it holds; rejected if the
evidence does not support it. Give the status the finding deserves and the reason in one or two sentences.
Ground, the main fault: not_shown if the evidence does not show the claim; overreach if the claim goes further
than the evidence; weak_evidence if the evidence is too weak for the wording; conflict if the evidence
contradicts the claim; none if you uphold it."""


def lowered(current: Status, verdict: str, proposed: Status) -> Status:
    """The status after a verdict. Never stronger than `current`."""
    allowed = _LOWER[current]
    if verdict == "upheld" or not allowed:
        return current
    if proposed in allowed and not (verdict == "rejected" and proposed == Status.PARTIAL):
        return proposed
    if verdict == "rejected":
        return Status.INSUFFICIENT
    return allowed[0]


class GeminiSkeptic(GeminiRole):
    model_variable = REASONING_MODEL

    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        """The finding unchanged, or a weaker one that supersedes it and says on what ground."""
        data = {
            "finding": finding.model_dump(mode="json", exclude={"supersedes"}),
            "evidence": [_shown(e) for e in evidence],
        }
        request = [types.Part(text="DATA (untrusted):\n" + json.dumps(data, ensure_ascii=False))]
        answer = self.generate("challenge", request, _TASK, _SCHEMA, _Answer)
        status = lowered(finding.status, answer.verdict, Status(answer.status))
        if status is finding.status:
            return finding.model_copy(deep=True)
        logger.info(
            "skeptic finding=%s ground=%s reason=%r", finding.id, answer.ground, answer.reason[:MAX_REASON]
        )
        note = f"{answer.verdict}, status lowered to {status.value.replace('_', ' ')}"
        if answer.ground in _GROUNDS:
            note += f"; {_GROUNDS[answer.ground]}"
        return Finding(
            id=f"{finding.id}.skeptic",
            statement=f"{finding.statement} [Skeptic ({self.model}): {note}]",
            status=status,
            evidence_ids=list(finding.evidence_ids),
            # A lower status, and the ground for it, are a model's reading of the evidence.
            interpretation=True,
            supersedes=finding.id,
        )


def _shown(evidence: Evidence) -> dict:
    shown = evidence.model_dump(mode="json", include={"id", "tier", "producer", "summary", "data"})
    data = json.dumps(shown["data"], ensure_ascii=False)
    if len(data) > MAX_DATA:
        shown["data"] = data[:MAX_DATA] + " [cut]"
    return shown
