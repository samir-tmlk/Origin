"""Perceiver: timestamped observations of a video, and search leads drawn from them.

The model says what it saw and roughly when. Code decides which video the observations belong to and who
produced them, so nothing in the video can change either.
"""

import math
from pathlib import Path
from typing import Annotated, Literal

from google.genai import types
from pydantic import BaseModel, BeforeValidator, ConfigDict

from origin.contracts import Interval, Lead, MediaAsset, Observation

from ._gemini import PERCEPTION_MODEL, GeminiRole, PerceptionError, enum_schema, object_schema
from ._leads import leads_from
from ._video import file_part, youtube_url

# The default sampling is one frame per second, so that is what a single instant stands for.
SAMPLING_SECONDS = 1.0

Kind = Literal["speech", "on_screen_text", "subtitle", "scene", "sound", "entity", "event"]


def seconds(value: object) -> float:
    """`MM:SS.s`, `H:MM:SS` or a number of seconds, as seconds."""
    fields = str(value).strip().split(":")  # a bool or null fails in float() below
    if len(fields) > 3:
        raise ValueError(f"not a timestamp: {value!r}")
    total = 0.0
    for position, field in enumerate(fields):
        number = float(field)
        if not math.isfinite(number) or number < 0 or (position and number >= 60):
            raise ValueError(f"not a timestamp: {value!r}")
        total = total * 60 + number
    return total


Seconds = Annotated[float, BeforeValidator(seconds)]


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: Seconds
    end: Seconds
    kind: Kind
    text: str


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observations: list[_Row]


_SCHEMA = object_schema(
    observations={
        "type": "array",
        "items": object_schema(
            start={"type": "string", "description": "MM:SS.s from the start of the video"},
            end={"type": "string", "description": "MM:SS.s from the start of the video"},
            kind=enum_schema("speech", "on_screen_text", "subtitle", "scene", "sound", "entity", "event"),
            text={"type": "string"},
        ),
    }
)

_TASK = """You record what can be seen and heard in one video, as a list of timestamped observations.
Kinds:
- speech: words spoken, verbatim, in the language spoken. One observation per sentence or phrase.
- subtitle: a caption that transcribes or translates speech heard at that moment, verbatim.
- on_screen_text: any other visible text, verbatim.
- scene: what the picture shows, including the place if it can be seen.
- sound: a sound other than speech.
- entity: the name of a person, organisation, place or object, only if the video itself shows or says it.
- event: the name of a named or clearly identified event, only if the video itself shows or says it.
Report only what is in the video. Do not identify people from their faces, do not guess where the video
comes from, and leave out anything you are unsure you saw or heard."""


class GeminiPerceiver(GeminiRole):
    model_variable = PERCEPTION_MODEL

    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]:
        """Observations of a file we hold, or of a public YouTube video. Times are approximate."""
        if isinstance(asset_or_url, str):
            video = types.Part(file_data=types.FileData(file_uri=youtube_url(asset_or_url)))
            return self._observe(video, ref_id, duration=None)
        with file_part(self.client, Path(asset_or_url.path)) as video:
            return self._observe(video, ref_id, duration=asset_or_url.duration)

    def leads(self, observations: list[Observation]) -> list[Lead]:
        return leads_from(observations)

    def _observe(self, video: types.Part, ref_id: str, duration: float | None) -> list[Observation]:
        request = [video, types.Part(text="List the observations for this video.")]
        answer = self.generate("observe", request, _TASK, _SCHEMA, _Answer)
        producer = f"gemini:{self.model}"
        return [
            Observation(
                asset_or_source_id=ref_id,
                interval=_interval(row, duration),
                kind=row.kind,
                text=row.text.strip(),
                producer=producer,
            )
            for row in answer.observations
            if row.text.strip()
        ]


def _interval(row: _Row, duration: float | None) -> Interval:
    """Refuse times the video cannot contain; a model that gives them has not reported this video."""
    start, end = row.start, row.end
    if end == start:
        end = start + SAMPLING_SECONDS
    outside = duration is not None and (start >= duration or end > duration + SAMPLING_SECONDS)
    if end < start or outside:
        raise PerceptionError(f"observe: Gemini gave an impossible interval, {row.start}s to {row.end}s")
    return Interval(start=start, end=end if duration is None else min(end, duration))
