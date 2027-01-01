"""Shared predictor result type for the scorer and its module entry point."""

from dataclasses import dataclass

from origin.contracts import Interval, Timeline


@dataclass(frozen=True)
class Prediction:
    """What a predictor may return to have more than its timeline scored. None means not measured."""

    timeline: Timeline
    candidates: list[tuple[Interval, list[str]]] | None = None  # montage interval, source ids best first
    model_tokens: int | None = None
    api_calls: int | None = None
    partial: bool = False  # the run says that part of it failed or was cut short
