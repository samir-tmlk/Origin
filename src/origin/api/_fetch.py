"""Fetching a submitted address without taking in more than an upload may have."""

import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from origin.contracts import Source, ports


def url_connector(max_bytes: int | None, max_seconds: float | None) -> ports.Connector:
    """The user URL connector, which has a much higher limit of its own. With `max_bytes`, a download stops
    there. What it checks about addresses, at every redirect too, is left to it."""
    from origin.discovery import UserURLConnector

    if max_bytes is None:
        return UserURLConnector()

    class Limited(UserURLConnector):
        def _fetch(self, source: Source) -> Path | None:
            return _download(source.url, max_bytes, max_seconds)

    return Limited()


def _download(url: str, max_bytes: int, max_seconds: float | None) -> Path | None:
    """Like `origin.discovery._http.download`, with limits. The caller removes the file."""
    from origin.discovery._http import response_for

    too_large = f"the file is too large; the limit is {max_bytes} bytes"
    started = time.monotonic()
    plain = {"Accept-Encoding": "identity"}
    with response_for(httpx.URL(url), headers=plain, redirects=5) as response:
        mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if mime and not mime.startswith("video/") and mime not in ("application/octet-stream", "application/ogg"):
            return None
        # A few compressed bytes can unpack to more than fits in memory before they can be counted.
        if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
            raise ValueError("the server sent the file compressed")
        declared = response.headers.get("content-length", "")
        if declared.isdecimal() and int(declared) > max_bytes:
            raise ValueError(too_large)
        with NamedTemporaryFile(delete=False) as output:
            path, size = Path(output.name), 0
            try:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(too_large)
                    if max_seconds is not None and time.monotonic() - started > max_seconds:
                        raise TimeoutError(f"the download took longer than {max_seconds:g} seconds")
                    output.write(chunk)
                if not size:
                    raise ValueError("the file is empty")
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return path
