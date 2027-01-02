"""Where daily counts are kept, so that adding to them is one step for everyone who shares them.

A new deployment runs beside the old one for a while. Both must count against the same limits, so neither
may overwrite what the other has just counted. Whatever cannot be counted is not allowed.
"""

import fcntl
import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from ._public import Busy, Counts

_TOKEN = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
_ATTEMPTS = 8
_LONGEST_WAIT = 4.0  # seconds; Cloud Storage takes about one write per second to the same object


class FileCounts:
    """In a file, for processes on one machine. Not for a mounted bucket: its locks are not shared."""

    def __init__(self, file: Path):
        self.file = file
        file.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> dict:
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def update(self, change: Callable[[dict], dict]) -> dict:
        with self.file.with_name(self.file.name + ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # also keeps out other threads, which open it for themselves
            counts = change(self.read())
            part = self.file.with_name(self.file.name + ".part")
            part.write_text(json.dumps(counts), encoding="utf-8")
            os.replace(part, self.file)
            return counts


class BucketCounts:
    """In a Cloud Storage object, for any number of instances. A write names the version it was worked out
    from, and Cloud Storage refuses it if there is a newer one. Then it is worked out again."""

    def __init__(self, bucket: str, name: str, client: httpx.Client | None = None):
        self._url = f"https://storage.googleapis.com/{bucket}/{name}"
        self._client = client or httpx.Client(timeout=10, trust_env=False)

    def read(self) -> dict:
        return self._retry(lambda: self._load(self._authorization())[0])

    def update(self, change: Callable[[dict], dict]) -> dict:
        def once() -> dict:
            authorization = self._authorization()
            counts, version = self._load(authorization)
            counts = change(counts)
            headers = authorization | {"x-goog-if-generation-match": version}
            self._client.put(self._url, json=counts, headers=headers).raise_for_status()
            return counts

        return self._retry(once)

    def _load(self, authorization: dict[str, str]) -> tuple[dict, str]:
        response = self._client.get(self._url, headers=authorization)
        if response.status_code == 404:
            return {}, "0"  # as a condition, 0 means that there must still be no such object
        response.raise_for_status()
        return response.json(), response.headers["x-goog-generation"]

    def _authorization(self) -> dict[str, str]:
        """As the account the service runs as. The metadata server keeps the token until it expires."""
        response = self._client.get(_TOKEN, headers={"Metadata-Flavor": "Google"})
        response.raise_for_status()
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _retry(self, once: Callable[[], dict]) -> dict:
        """If the answer to a write is lost, it may be counted twice, but never not at all."""
        for attempt in range(_ATTEMPTS):
            if attempt:
                time.sleep(random.uniform(0.5, 1) * min(_LONGEST_WAIT, 0.1 * 2**attempt))
            try:
                return once()
            except httpx.TransportError:
                continue
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status not in (412, 429) and status < 500:
                    raise
        raise Busy("the daily limits cannot be checked right now; try again in a moment")


def counts_in(name: str, default: Path, folder: Path | str | None = None) -> Counts:
    """In `folder` if given, else in the bucket $ORIGIN_QUOTA_BUCKET, the folder $ORIGIN_QUOTA_DIR or the
    `default` folder."""
    bucket = os.environ.get("ORIGIN_QUOTA_BUCKET", "").strip()
    if bucket and not folder:
        return BucketCounts(bucket, name)
    return FileCounts(Path(folder or os.environ.get("ORIGIN_QUOTA_DIR") or default) / name)
