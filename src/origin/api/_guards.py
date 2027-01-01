"""Checks on what comes in: submitted URLs and request body sizes."""

import ipaddress
import socket
from urllib.parse import urlsplit

from fastapi import HTTPException
from fastapi.responses import JSONResponse

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_MAX_URL = 2048


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in _NAT64:
            ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


def check_public_url(url: str) -> None:
    """Raise ValueError unless `url` is http(s) and its host resolves only to public addresses.

    This screens a submission. Whatever fetches the URL must check again at connect time and after
    every redirect, because DNS answers can change.
    """
    if len(url) > _MAX_URL or "\\" in url or any(c.isspace() or not c.isprintable() for c in url):
        raise ValueError("not a valid URL")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http and https URLs are accepted")
    try:
        found = socket.getaddrinfo(parts.hostname, parts.port or 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as error:
        raise ValueError("the host could not be resolved") from error
    if not found or not all(_is_public(info[4][0]) for info in found):
        raise ValueError("the URL points to a private or local address")


class LimitBody:
    """Refuse an oversized request before it is buffered or spooled to disk."""

    def __init__(self, app, upload_limit: int, other_limit: int = 64 * 1024):
        self.app = app
        self.upload_limit = upload_limit
        self.other_limit = other_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        is_upload = scope["method"] == "POST" and scope["path"].rstrip("/") == "/investigations"
        # other_limit doubles as the room allowed for multipart framing around the file.
        limit = self.other_limit + (self.upload_limit if is_upload else 0)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await JSONResponse({"detail": "request body too large"}, 413)(scope, receive, send)
        received = 0

        async def counted():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "request body too large")
            return message

        await self.app(scope, counted, send)
