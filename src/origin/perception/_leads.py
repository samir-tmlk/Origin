"""Leads from quoted speech, visible text and named events.

Plain code, not a second model call: every lead's value is copied from an observation, so no quotation
can be invented here, and it costs no quota. A lead is a search string and nothing else.
"""

import hashlib

from origin.contracts import Lead, Observation

MAX_LENGTH = 200
MIN_LETTERS = 4

# Observation kind -> lead kind, and how much a search for it is worth. Not a probability.
_KINDS = {
    "speech": ("speech_quote", 1.0),
    "subtitle": ("on_screen_text", 0.9),
    "on_screen_text": ("on_screen_text", 0.8),
    "event": ("event", 0.7),
    "entity": ("entity", 0.5),
}
_FULL_LENGTH = 40  # characters after which a longer string is no more distinctive


def leads_from(observations: list[Observation]) -> list[Lead]:
    """Most distinctive first, one per kind and text."""
    found: dict[tuple[str, str], Lead] = {}
    for observation in observations:
        if observation.kind not in _KINDS:
            continue
        kind, weight = _KINDS[observation.kind]
        value = _shorten(" ".join(observation.text.split()))
        if sum(character.isalnum() for character in value) < MIN_LETTERS:
            continue
        key = (kind, value.casefold())
        priority = round(weight * min(len(value), _FULL_LENGTH) / _FULL_LENGTH, 3)
        if key in found and found[key].priority >= priority:
            continue
        digest = hashlib.sha256("\0".join(key).encode()).hexdigest()[:16]
        found[key] = Lead(id=f"lead-{digest}", kind=kind, value=value, priority=priority)
    return sorted(found.values(), key=lambda lead: -lead.priority)


def _shorten(text: str) -> str:
    """Cut at a word boundary, so what remains is still a quotation."""
    if len(text) <= MAX_LENGTH:
        return text
    cut = text[: MAX_LENGTH + 1]
    return cut.rsplit(" ", 1)[0] if " " in cut else text[:MAX_LENGTH]
