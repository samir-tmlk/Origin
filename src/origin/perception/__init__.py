"""Perception lane: Gemini as `ports.Perceiver`, `ports.Interpreter` and `ports.Skeptic`.

Models propose. Nothing here produces measured evidence, and what a video says is only ever data.
"""

from ._gemini import PerceptionError
from ._interpreter import GeminiInterpreter
from ._perceiver import GeminiPerceiver
from ._skeptic import GeminiSkeptic

__all__ = ["GeminiInterpreter", "GeminiPerceiver", "GeminiSkeptic", "PerceptionError"]
