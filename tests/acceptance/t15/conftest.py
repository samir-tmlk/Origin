"""Offline harness for T15 acceptance tests. No live network calls or real API keys."""

import ipaddress
import socket
from pathlib import Path

import httpx
import pytest
from PIL import Image

from origin.contracts.ports import Connector


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Live network access attempted during offline replay")

    def resolve(host, port, family=0, type=0, proto=0, flags=0):
        if isinstance(host, bytes):
            host = host.decode()
        addresses = {
            "internal.test": ["10.1.2.3"],
            "mixed.test": ["93.184.216.34", "169.254.169.254"],
            "localhost": ["127.0.0.1"],
        }
        try:
            default = str(ipaddress.ip_address(host))
        except ValueError:
            default = "93.184.216.34"
        rows = []
        for address in addresses.get(host, [default]):
            ipv6 = ":" in address
            af = socket.AF_INET6 if ipv6 else socket.AF_INET
            if family in (0, af):
                addr = (address, port, 0, 0) if ipv6 else (address, port)
                rows.append((af, type or socket.SOCK_STREAM, proto or socket.IPPROTO_TCP, "", addr))
        return rows

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "gethostbyname", lambda host: resolve(host, 0)[0][4][0])
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    for key in (
        "FILMOT_API_KEY",
        "GOOGLE_VISION_API_KEY",
        "YOUTUBE_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def make_connector(offline):
    def build(name: str, **kwargs) -> Connector:
        from origin import discovery

        return getattr(discovery, name)(**kwargs)

    return build


@pytest.fixture
def replay(offline, monkeypatch):
    """Replay synthetic HTTP fixtures at the httpx transport boundary."""

    def install(handler):
        calls: list[httpx.Request] = []

        def respond(transport, request: httpx.Request):
            request.read()
            calls.append(request)
            return handler(request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
        return calls

    return install


@pytest.fixture
def make_keyframe():
    """Create a real minimal image file (.jpg, .jpeg, .png, .webp) for offline tests."""

    def create(path: Path, *, color: tuple[int, int, int] = (24, 96, 180)) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
        }[path.suffix.lower()]
        image = Image.new("RGB", (16, 16), color=color)
        image.save(path, format=fmt)
        return path

    return create
