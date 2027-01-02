import os
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo

import httpx

from origin.contracts.models import ConnectorPolicy, Lead, Source

from ._http import response_for


def read_key(explicit: str | None, variable: str, service: str) -> str:
    key = (explicit or os.environ.get(variable) or "").strip()
    if not key:
        raise ValueError(f"Missing {service} API key")
    if not (key.isascii() and key.isprintable()):
        # The HTTP client would quote such a key in its own error.
        raise ValueError(f"Malformed {service} API key")
    return key


class BaseConnector(ABC):
    """Reuse an instance across investigations. Cache and daily counts are in memory."""

    _policy: ConnectorPolicy
    _cache_seconds = 0

    def __init__(self):
        self._lock = Lock()
        self._cache: dict[str, tuple[float, list[Source]]] = {}
        self._day = None
        self._calls = 0

    @property
    def policy(self) -> ConnectorPolicy:
        return self._policy.model_copy()

    def _source(self, url: str, **fields) -> Source:
        name = self._policy.connector
        return Source(
            id=f"{name}:{sha256(url.encode()).hexdigest()}",
            connector=name,
            url=url,
            first_observed_at=datetime.now(UTC),
            **fields,
        )

    def search(self, lead: Lead) -> list[Source]:
        if not lead.value.strip():
            return []
        with self._lock:
            key = lead.value
            cached = self._cache.get(key)
            if cached and monotonic() < cached[0]:
                return [item.model_copy() for item in cached[1]]
            hits = self._search(lead)
            if self._policy.may_persist and self._cache_seconds:
                if len(self._cache) >= 128:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = monotonic() + self._cache_seconds, [s.model_copy() for s in hits]
            return hits

    def _json(self, endpoint: str, *, params=None, headers=None, body=None) -> dict:
        # Called under the search lock. Failed calls also consume quota.
        limit = self._policy.daily_quota
        if limit is not None:
            today = datetime.now(ZoneInfo("America/Los_Angeles")).date()
            if today != self._day:
                self._day, self._calls = today, 0
            if self._calls >= limit:
                raise RuntimeError(f"{self._policy.connector} daily quota exceeded")
            self._calls += 1
        url = httpx.URL(endpoint)
        if params:
            url = url.copy_merge_params(params)
        with response_for(url, headers=headers, body=body) as response:
            response.read()
            data = response.json()
        if not isinstance(data, dict) or "error" in data:
            raise RuntimeError(f"{self._policy.connector} API error")
        return data

    def fetch(self, source: Source) -> Path | None:
        if not self._policy.may_fetch_media or source.connector != self._policy.connector or not source.url:
            return None
        return self._fetch(source)

    @abstractmethod
    def _search(self, lead: Lead) -> list[Source]: ...

    def _fetch(self, source: Source) -> Path | None:
        return None
