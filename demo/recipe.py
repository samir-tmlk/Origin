"""Draw a montage recipe at random, for a judge who would rather press one button."""

import random
from pathlib import Path

from eval.montage import probe

NEEDED = 4  # sources in a drawn montage
CLIP = 5.0  # seconds, or less where a source is short
SPEED = 1.25


def draw(files: dict[str, Path], spoken: set[str], rng: random.Random) -> list[dict]:
    """Six clips that use every edit of the demo. Which sources, which seconds and what order is chance.

    The first source gets a passage cut out between two clips, so it is one with speech if there is any.
    """
    usable = {}
    for name, path in files.items():
        info = probe(path)
        margin = min(10.0, info.duration * 0.15)  # related videos share title and end cards
        low, high = margin, info.duration - margin
        if high - low >= 6.0 and info.sounds(low, high - low):
            usable[name] = (low, high)
    if len(usable) < NEEDED:
        raise ValueError(f"the demo needs {NEEDED} usable sources with sound; {len(usable)} are available")
    names = sorted(usable)
    rng.shuffle(names)
    names.sort(key=lambda name: name not in spoken)  # stable: still random among those with speech
    cut, voiced, flipped, fast = names[:NEEDED]

    def clip(name: str, part: int, parts: int, speed: float = 1.0) -> dict:
        """A clip from one of `parts` equal stretches of a source, so that clips never share footage."""
        low, high = usable[name]
        room = (high - low) / parts
        span = min(CLIP * speed, room)
        start = low + part * room + rng.uniform(0, room - span)
        return {"source_id": name, "start": round(start, 2), "end": round(start + span, 2)}

    low, high = usable[cut]
    length = min(CLIP, (high - low) / 3)
    first = rng.uniform(low, high - 3 * length)
    before, after = (
        {"source_id": cut, "start": round(start, 2), "end": round(start + length, 2)}
        for start in (first, first + 2 * length)
    )
    dubbed = clip(voiced, 1, 2)
    sound = clip(fast, 1, 2)
    dubbed |= {"audio_source_id": fast, "audio_start": sound["start"]}
    # A replacement as long as the clip has to fit in the half it is taken from.
    dubbed["end"] = round(min(dubbed["end"], dubbed["start"] + sound["end"] - sound["start"]), 2)
    groups = [
        [before, after],
        [clip(voiced, 0, 2) | {"crop": True}],
        [clip(flipped, 0, 1) | {"mirror": True}],
        [clip(fast, 0, 2, SPEED) | {"speed": SPEED}],
        [dubbed],
    ]
    rng.shuffle(groups)
    return [item for group in groups for item in group]
