"""What one investigation may spend, and the meter that refuses anything beyond it.

Limits are checked before each step. A call in progress is not interrupted, and a port does not say in
advance how large a download is, so the last step can overrun its limit. Nothing starts after that, except
putting together the report from what is there. What cannot be known is charged high, never as nothing.
"""

import time
from collections import Counter
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from origin.contracts import EditOperation, Evidence, Finding, Lead, MediaAsset, Observation, ports

# Used only for ports that do not count tokens. Gemini documents about 100 tokens for a second of video at low
# media resolution and 300 at high (ai.google.dev/gemini-api/docs/tokens, read 2027-01-02).
VIDEO_TOKENS = 300
CHARACTERS_PER_TOKEN = 4
UNKNOWN_SECONDS = 600  # charged at least for watching a URL, which does not say how long its video is
# Charged for a fetch that failed, which does not say what it transferred: the most that the connectors in
# origin.discovery transfer for one file.
FAILED_DOWNLOAD = 512 * 1024**2


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wall_seconds: float = Field(default=900.0, ge=0)
    model_tokens: int = Field(default=2_000_000, ge=0)
    youtube_searches: int = Field(default=10, ge=0)
    downloaded_bytes: int = Field(default=2 * 1024**3, ge=0)
    recursion_depth: int = Field(default=3, ge=0)  # rounds of searching connectors


class BudgetSpent(Exception):
    """A step was refused. It is a limit doing its work, not a component failing."""


def _text(*items: BaseModel) -> int:
    return sum(len(item.model_dump_json()) for item in items) // CHARACTERS_PER_TOKEN


def _counted(port: object) -> int | None:
    used = getattr(port, "tokens_used", None)
    return used if isinstance(used, int) else None


class Meter:
    def __init__(self, budget: Budget, clock: Callable[[], float] = time.monotonic):
        self.budget = budget
        self.tokens = 0
        self.estimated = False  # some port did not say what it used
        self.downloaded = 0
        self.failed_downloads = 0
        self.searches: Counter[str] = Counter()  # by connector name
        self.refused: dict[str, None] = {}  # why something was left undone, in order
        self._clock = clock
        self._started = clock()

    def wall(self) -> str | None:
        """Why no time is left, or None. The other limits answer in the same way."""
        limit = self.budget.wall_seconds
        return f"Wall time budget ({limit:g} s) spent" if self._clock() - self._started >= limit else None

    def models(self) -> str | None:
        limit = self.budget.model_tokens
        return f"Model token budget ({limit}) spent" if self.tokens >= limit else None

    def youtube(self) -> str | None:
        limit = self.budget.youtube_searches
        return f"YouTube search budget ({limit}) spent" if self.searches["youtube"] >= limit else None

    def downloads(self) -> str | None:
        limit = self.budget.downloaded_bytes
        if self.downloaded < limit:
            return None
        counted = f", counting {FAILED_DOWNLOAD} for each failed download" if self.failed_downloads else ""
        return f"Downloaded bytes budget ({limit}) spent{counted}"

    def download_failed(self) -> None:
        self.downloaded += FAILED_DOWNLOAD
        self.failed_downloads += 1

    def out_of_time(self) -> str | None:
        """`wall`, asked by a step that is left undone if there is a reason."""
        if reason := self.wall():
            self.refuse(reason)
        return reason

    def refuse(self, reason: str) -> None:
        self.refused[reason] = None

    def ask[Answer](
        self, port: object, call: Callable[[], Answer], about: int, size: Callable[[Answer], int]
    ) -> Answer:
        """Make a model call if it is affordable, and charge for it whether or not it succeeds.

        `about` estimates what goes in and `size` what came out, for a port without `tokens_used`.
        """
        about = max(about, 1)  # no call is free
        before = _counted(port)
        reason = self.wall() or self.models()
        if not reason and before is None and self.tokens + about > self.budget.model_tokens:
            reason = f"Model token budget ({self.budget.model_tokens}) too small for the next call"
        if reason:
            self.refuse(reason)
            raise BudgetSpent(reason)
        estimate = about
        try:
            answer = call()
            estimate += size(answer)
            return answer
        finally:
            after = _counted(port)
            if before is None or after is None:
                self.tokens += estimate
                self.estimated = True
            else:
                self.tokens += max(after - before, 0)


class MeteredPerceiver:
    """Watches each video once, so that searching and interpreting share what was seen."""

    def __init__(self, port: ports.Perceiver, meter: Meter):
        self._port, self._meter = port, meter
        self._seen: dict[tuple[str, str], list[Observation]] = {}

    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]:
        held = isinstance(asset_or_url, MediaAsset)
        key = (asset_or_url.id if held else asset_or_url, ref_id)
        if key not in self._seen:

            def size(seen: list[Observation]) -> int:
                # What was reported can show that a video behind a URL is longer than was charged for.
                end = 0 if held else max((o.interval.end for o in seen), default=0)
                return _text(*seen) + round(max(end - UNKNOWN_SECONDS, 0) * VIDEO_TOKENS)

            about = round((asset_or_url.duration if held else UNKNOWN_SECONDS) * VIDEO_TOKENS)
            self._seen[key] = self._meter.ask(
                self._port, lambda: self._port.observe(asset_or_url, ref_id), about, size
            )
        return list(self._seen[key])

    def leads(self, observations: list[Observation]) -> list[Lead]:
        return self._meter.ask(
            self._port, lambda: self._port.leads(observations), _text(*observations), lambda found: _text(*found)
        )


class MeteredInterpreter:
    def __init__(self, port: ports.Interpreter, meter: Meter):
        self._port, self._meter = port, meter

    def explain(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        return self._meter.ask(
            self._port,
            lambda: self._port.explain(edit, submitted, source, evidence),
            _text(edit, *submitted, *source, *evidence),
            _text,
        )


class MeteredSkeptic:
    def __init__(self, port: ports.Skeptic, meter: Meter):
        self._port, self._meter = port, meter

    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        return self._meter.ask(
            self._port, lambda: self._port.challenge(finding, evidence), _text(finding, *evidence), _text
        )
