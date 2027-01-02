"""IDs derived from content, so the same claim always has the same ID."""

import hashlib
import json


def content_id(prefix: str, *parts: object) -> str:
    return f"{prefix}_{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]}"
