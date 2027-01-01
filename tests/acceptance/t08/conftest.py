"""Offline harness. Only make_connector assumes a public construction API."""

import ipaddress
import socket

import httpx
import pytest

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
    for key in ("YOUTUBE_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def make_connector(offline):
    def build(name, **kwargs) -> Connector:
        from origin import discovery

        return getattr(discovery, name)(**kwargs)

    return build


@pytest.fixture
def replay(offline, monkeypatch):
    """Replay synthetic HTTP fixtures at the transport boundary, preserving redirect logic."""

    def install(handler):
        calls = []

        def respond(transport, request):
            calls.append(request.url)
            return handler(request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
        return calls

    return install
