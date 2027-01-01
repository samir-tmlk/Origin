"""Fetching from a scripted server: throttling, dropped connections, bad manifests."""

import hashlib
import io
import json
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

    def answer(request, timeout):
        status, headers, body = script.pop(0) if script else (200, {"Content-Length": str(len(BODY))}, BODY)
        if status != 200:
            raise urllib.error.HTTPError(request.full_url, status, "", headers, None)
        return Response(headers, body)

    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", answer)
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
