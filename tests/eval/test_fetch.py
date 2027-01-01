"""Fetching from a scripted server: throttling, dropped connections, bad manifests."""

import hashlib
import io
import json
import socket
import threading
import urllib.error

import pytest

from corpus import fetch

BODY = b"some video bytes " * 100


class Response(io.BytesIO):
    def __init__(self, headers, body):
        super().__init__(body)
        self.headers = headers


@pytest.fixture
def server(monkeypatch):
    """Answers each request with the next scripted (status, headers, body), then always with BODY."""
    script, waits = [], []

    def answer(url):
        status, headers, body = script.pop(0) if script else (200, {"Content-Length": str(len(BODY))}, BODY)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "", headers, None)
        return Response(headers, body)

    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    monkeypatch.setattr(fetch, "_open", answer)
    return "https://host.test/a.webm", script, waits


def run(tmp_path, monkeypatch, url, **changes):
    video = {"id": "a", "url": url, "sha256": hashlib.sha256(BODY).hexdigest(), "size_bytes": len(BODY),
             "split": "tune"} | changes  # fmt: skip
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"videos": [video]}))
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path / "data"))
    return fetch.main(["--manifest", str(manifest)]), sorted((tmp_path / "data" / "corpus").glob("*"))


def test_waits_as_long_as_a_throttling_server_asks(server, tmp_path, monkeypatch):
    url, script, waits = server
    script += [(429, {"Retry-After": "600"}, b""), (503, {}, b"")]
    code, files = run(tmp_path, monkeypatch, url)
    assert code == 0 and [f.name for f in files] == ["a.webm"]
    assert waits[0] >= 600 and len(waits) == 2


def test_a_dropped_connection_is_retried_and_leaves_no_partial_file(server, tmp_path, monkeypatch):
    url, script, _ = server
    script += [(200, {"Content-Length": str(len(BODY))}, BODY[:500])]
    code, files = run(tmp_path, monkeypatch, url)
    assert code == 0 and [f.read_bytes() for f in files] == [BODY]


def test_more_bytes_than_declared_are_refused_even_without_a_content_length(server, tmp_path, monkeypatch):
    url, script, _ = server
    script += [(200, {}, BODY * 50)]
    code, files = run(tmp_path, monkeypatch, url)
    assert code == 1 and files == []


@pytest.mark.parametrize(
    "changes",
    [
        {"url": "file:///etc/hosts.webm"},
        {"url": "https://host/video.sh"},
        {"id": "a/b"},
        {"size_bytes": 0},
        {"split": "train"},
        {"size_bytes": 6 * 10**9},
    ],
)
def test_bad_manifests_are_refused_before_anything_is_downloaded(server, tmp_path, monkeypatch, changes):
    code, files = run(tmp_path, monkeypatch, **({"url": server[0]} | changes))
    assert code == 2 and files == []


@pytest.fixture
def internet(monkeypatch):
    """A pretend network: names resolve through `dns`, addresses in `sites` answer, and `dialled` keeps score."""
    dns, sites, dialled = {}, {}, []

    def resolve(host, port, **_):
        return [(0, 0, 0, "", (address, port)) for address in dns.get(host, [host])]

    def dial(address, timeout):
        dialled.append(address[0])
        ours, theirs = socket.socketpair()
        ours.settimeout(5)

        def serve():
            with theirs:
                while b"\r\n\r\n" not in theirs.recv(65536):
                    pass
                theirs.sendall(sites[address[0]])

        threading.Thread(target=serve, daemon=True).start()
        return ours

    monkeypatch.setattr(fetch.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(fetch.socket, "create_connection", dial)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: pytest.fail("a refused address must not be retried"))
    return dns, sites, dialled


OK = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(BODY) + BODY


def moved(url):
    return f"HTTP/1.1 302 Found\r\nLocation: {url}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode()


def test_public_addresses_are_fetched_and_their_redirects_followed(internet, tmp_path, monkeypatch):
    dns, sites, dialled = internet
    monkeypatch.setenv("http_proxy", "http://10.0.0.9:3128")  # a proxy would hide where the request goes
    dns |= {"video.test": ["8.8.8.8"], "cdn.test": ["2620:0:861:ed1a::1"]}
    sites |= {"8.8.8.8": moved("http://cdn.test/a.webm"), "2620:0:861:ed1a::1": OK}
    code, files = run(tmp_path, monkeypatch, "http://video.test/a.webm")
    assert code == 0 and [f.read_bytes() for f in files] == [BODY]
    assert dialled == ["8.8.8.8", "2620:0:861:ed1a::1"]


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "::1", "10.1.2.3", "192.168.0.1", "169.254.169.254", "fe80::1%en0", "fd00::1", "100.64.0.1",
     "0.0.0.0", "224.0.0.1", "::ffff:10.0.0.1", "64:ff9b::a00:1"],
)  # fmt: skip
def test_names_at_internal_addresses_are_never_contacted(internet, tmp_path, monkeypatch, address):
    dns, sites, dialled = internet
    dns |= {"inside.test": ["8.8.8.8", address], "video.test": ["8.8.4.4"]}
    sites["8.8.4.4"] = moved("http://inside.test/a.webm")
    for url, contacted in (("https://inside.test/a.webm", []), ("http://video.test/a.webm", ["8.8.4.4"])):
        dialled.clear()
        code, files = run(tmp_path, monkeypatch, url)
        assert code == 1 and files == [] and dialled == contacted


@pytest.mark.parametrize(
    "target", ["http://127.0.0.1:81/a.webm", "http://10.0.0.1/a.webm", "ftp://8.8.8.8/a.webm", "file:///etc/hosts"]
)
def test_redirects_cannot_leave_the_public_web(internet, tmp_path, monkeypatch, target):
    dns, sites, dialled = internet
    dns["video.test"] = ["8.8.8.8"]
    sites["8.8.8.8"] = moved(target)
    code, files = run(tmp_path, monkeypatch, "http://video.test/a.webm")
    assert code == 1 and files == [] and dialled == ["8.8.8.8"]


def test_only_a_loopback_address_spelled_out_in_the_manifest_is_allowed(internet, tmp_path, monkeypatch):
    _, sites, dialled = internet
    sites["127.0.0.1"] = OK
    assert run(tmp_path, monkeypatch, "http://127.0.0.1:8000/a.webm")[0] == 0
    sites["127.0.0.1"] = moved("http://127.0.0.1:22/a.webm")  # another port is another service
    dialled.clear()
    assert run(tmp_path, monkeypatch, "http://127.0.0.1:8000/b.webm", id="b")[0] == 1
    assert dialled == ["127.0.0.1"]
    assert run(tmp_path, monkeypatch, "http://10.0.0.1/c.webm", id="c")[0] == 1


def test_the_real_manifest_has_enough_of_everything_in_every_split():
    entries = json.loads(fetch.MANIFEST.read_text(encoding="utf-8"))["videos"]
    fetch.load_manifest()
    for split in fetch.SPLITS:
        ours = [e for e in entries if e["split"] == split]
        groups = [e["lookalike_group"] for e in ours if "lookalike_group" in e]
        assert len(ours) >= 10
        assert sum(e["spoken"] for e in ours) >= 5
        assert len(groups) >= 4 and all(groups.count(g) >= 2 for g in groups)
        others = {e.get("lookalike_group") for e in entries if e["split"] != split}
        assert not others & set(groups)  # look-alikes compete within a split
