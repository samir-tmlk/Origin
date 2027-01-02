"""Public HTTP only. Keep the original hostname for Host and TLS verification."""

import ipaddress
import socket
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpcore
import httpx

_YOUTUBE_PAGES = ("youtube.com", "youtube-nocookie.com", "youtu.be")
_YOUTUBE_MEDIA = ("googlevideo.com", "youtube.googleapis.com")
_MAX_BYTES = 512 * 1024 * 1024


def public_address(url: httpx.URL, *, domains: tuple[str, ...] = (), cite_only: bool = False) -> str:
    """`cite_only` also accepts YouTube pages, for a URL that is listed but never requested."""
    blocked = _YOUTUBE_MEDIA if cite_only else _YOUTUBE_PAGES + _YOUTUBE_MEDIA
    host = url.raw_host.decode("ascii").lower().rstrip(".")
    if url.scheme not in ("http", "https") or not host or url.userinfo or "%" in host:
        raise ValueError("Unsafe HTTP URL")
    if any(host == d or host.endswith("." + d) for d in blocked):
        raise PermissionError("YouTube media is blocked")
    if domains and (url.scheme != "https" or not any(host == d or host.endswith("." + d) for d in domains)):
        raise PermissionError("Blocked off-provider URL")

    rows = socket.getaddrinfo(
        url.raw_host, url.port or (443 if url.scheme == "https" else 80), type=socket.SOCK_STREAM
    )
    if not rows:
        raise ValueError("No public address")
    for *_, sockaddr in rows:
        ip = ipaddress.ip_address(sockaddr[0])
        if isinstance(ip, ipaddress.IPv6Address):
            ip = ip.ipv4_mapped or ip
        if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip, "is_site_local", False):
            raise PermissionError("Blocked non-public address")
    return rows[0][4][0]


class _PinnedBackend(httpcore.SyncBackend):
    def __init__(self, address: str):
        self.address = address

    def connect_tcp(self, host, port, **kwargs):
        return super().connect_tcp(self.address, port, **kwargs)


class _Transport(httpx.HTTPTransport):
    def __init__(self, address: str):
        # HTTPX doesn't expose a network_backend constructor argument.
        self._pool = httpcore.ConnectionPool(network_backend=_PinnedBackend(address))


@contextmanager
def response_for(url: httpx.URL, *, domains=(), headers=None, redirects=0, body=None):
    """GET, or POST when there is a JSON body."""
    method = "GET" if body is None else "POST"
    for hop in range(redirects + 1):
        address = public_address(url, domains=domains)
        with httpx.Client(
            transport=_Transport(address),
            trust_env=False,
            timeout=20,
            headers={"User-Agent": "Origin/0.0 (video discovery)"},
        ) as client:
            request = client.build_request(method, url, headers=headers, json=body)
            try:
                with closing(client.send(request, stream=True)) as response:
                    # A copy of the request, headers included. Redirects are followed here instead.
                    response.next_request = None
                    if response.has_redirect_location and hop < redirects:
                        url = url.join(response.headers["location"])
                        continue
                    response.raise_for_status()
                    yield response
                    return
            except BaseException:
                # HTTPX errors carry the request, and the caller's headers may hold an API key.
                for name in headers or ():
                    request.headers[name] = "[redacted]"
                raise


def download(url: str, *, domains=()) -> Path | None:
    """Caller owns the returned temporary file and must remove it after ingestion."""
    with response_for(httpx.URL(url), domains=domains, redirects=5) as response:
        mime = response.headers.get("content-type", "").partition(";")[0].lower()
        if (
            mime
            and not mime.startswith("video/")
            and mime not in ("application/octet-stream", "application/ogg")
        ):
            return None
        with NamedTemporaryFile(delete=False) as output:
            path = Path(output.name)
            try:
                for chunk in response.iter_bytes():
                    if output.tell() + len(chunk) > _MAX_BYTES:
                        raise ValueError("Media exceeds download limit")
                    output.write(chunk)
                if not output.tell():
                    raise ValueError("Empty media response")
                output.flush()
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return path
