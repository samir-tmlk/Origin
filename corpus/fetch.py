"""Download the evaluation corpus listed in manifest.json into $ORIGIN_DATA_DIR/corpus.

    python corpus/fetch.py [--manifest PATH]

Safe to re-run: files whose checksum is already right are left alone, anything else is fetched again.
A file only appears under its final name once its size and SHA-256 match the manifest. Exits non-zero
if any source could not be fetched. Standard library only.

Connects directly, never through a proxy, and only to public addresses, also after a redirect. The one
exception is a manifest URL that itself spells out a loopback address, such as http://127.0.0.1:8000/a.mp4.
"""

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

MANIFEST = Path(__file__).resolve().parent / "manifest.json"
MAX_TOTAL_BYTES = 5 * 10**9
SPLITS = ("tune", "gate", "final")
EXTENSIONS = {".webm", ".ogv", ".ogg", ".mp4", ".mkv", ".mov"}
USER_AGENT = "origin-corpus-fetch/1.0 (automated download of a fixed list of files)"
ATTEMPTS = 8
MAX_WAIT = 900  # seconds; Wikimedia throttles bulk downloads and asks for waits of up to 10 minutes
TIMEOUT = 60  # seconds without any data
CHUNK = 1 << 16
NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchError(Exception):
    """This source cannot be fetched as the manifest describes it."""


@dataclass(frozen=True)
class Entry:
    id: str
    url: str
    sha256: str
    size_bytes: int
    split: str

    @property
    def filename(self) -> str:
        return self.id + PurePosixPath(unquote(urlsplit(self.url).path)).suffix.lower()


def load_manifest(path: Path = MANIFEST) -> list[Entry]:
    """Read and validate the whole manifest. Ids become file names, so they are strictly limited."""
    entries = []
    for raw in json.loads(Path(path).read_text(encoding="utf-8"))["videos"]:
        entry = Entry(raw["id"], raw["url"], raw["sha256"], raw["size_bytes"], raw["split"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", entry.id):
            raise ValueError(f"unsafe source id {entry.id!r}")
        if urlsplit(entry.url).scheme not in ("http", "https"):
            raise ValueError(f"{entry.id}: only http and https URLs are allowed")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.sha256):
            raise ValueError(f"{entry.id}: sha256 is not a lower-case hex digest")
        if type(entry.size_bytes) is not int or entry.size_bytes <= 0:
            raise ValueError(f"{entry.id}: size_bytes must be a positive integer")
        if entry.split not in SPLITS:
            raise ValueError(f"{entry.id}: unknown split {entry.split!r}")
        if PurePosixPath(entry.filename).suffix not in EXTENSIONS:
            raise ValueError(f"{entry.id}: the URL does not end in a known video extension")
        entries.append(entry)
    if len({e.id.lower() for e in entries}) != len(entries):
        raise ValueError("duplicate source ids")
    return entries


def corpus_dir() -> Path:
    """$ORIGIN_DATA_DIR/corpus. Without the variable, ./data/corpus, which git ignores."""
    return Path(os.environ.get("ORIGIN_DATA_DIR") or "data") / "corpus"


def is_intact(path: Path, entry: Entry) -> bool:
    if not path.is_file() or path.stat().st_size != entry.size_bytes:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == entry.sha256


def local_sources(split: str, folder: Path, manifest: Path | None = None) -> dict[str, Path]:
    """The split's sources that are on disk and intact. Says on stderr which ones are not."""
    found = {}
    for entry in load_manifest(manifest or MANIFEST):
        path = Path(folder) / entry.filename
        if entry.split != split:
            continue
        if is_intact(path, entry):
            found[entry.id] = path
        else:
            print(f"not available: {entry.id} ({'damaged' if path.exists() else 'not downloaded'})", file=sys.stderr)
    return found


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.partition("%")[0])
    if ip.version == 6 and ip in NAT64:
        ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)  # the address the packets really go to
    return ip.is_global and not ip.is_multicast


def _named_loopback(url: str) -> tuple[str, int] | None:
    """Host and port, if the URL spells out a loopback address. A name that resolves to one does not count."""
    parts = urlsplit(url)
    try:
        if not ipaddress.ip_address(parts.hostname or "").is_loopback:
            return None
    except ValueError:
        return None
    return parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _connect(host: str, port: int, timeout: float, loopback: tuple[str, int] | None) -> socket.socket:
    """Resolve once, check every address, and connect to a checked one, so DNS cannot change in between."""
    addresses = list(dict.fromkeys(i[4][0] for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    if (host, port) != loopback and (refused := [a for a in addresses if not _is_public(a)]):
        raise FetchError(f"refused: {host} is at {refused[0]}, which is not a public address")
    problem: OSError = OSError(f"{host} has no address")
    for address in addresses:
        try:
            return socket.create_connection((address, port), timeout)
        except OSError as error:
            problem = error
    raise problem


class _Plain(http.client.HTTPConnection):
    def __init__(self, *args, loopback=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.loopback = loopback

    def connect(self) -> None:
        self.sock = _connect(self.host, self.port, self.timeout, self.loopback)


class _Secure(_Plain):
    default_port = http.client.HTTPS_PORT

    def connect(self) -> None:
        super().connect()
        self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=self.host)


class _Web(urllib.request.AbstractHTTPHandler):
    """Sends every request, the first and each redirect, through `_connect`."""

    def __init__(self, loopback: tuple[str, int] | None):
        super().__init__()
        self.loopback = loopback

    def http_open(self, request):
        return self.do_open(partial(_Plain, loopback=self.loopback), request)

    def https_open(self, request):
        return self.do_open(partial(_Secure, loopback=self.loopback), request)

    http_request = https_request = urllib.request.AbstractHTTPHandler.do_request_


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme not in ("http", "https"):
            raise FetchError(f"refused: redirected to {newurl[:200]!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str):
    # Built by hand: urllib's default opener also follows proxies and opens file, ftp and data URLs.
    opener = urllib.request.OpenerDirector()
    for handler in (
        _Web(_named_loopback(url)), _Redirects(), urllib.request.HTTPErrorProcessor(),
        urllib.request.HTTPDefaultErrorHandler(),
    ):  # fmt: skip
        opener.add_handler(handler)
    return opener.open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=TIMEOUT)


def _download(entry: Entry, target: Path) -> None:
    """One attempt. Reads at most the declared size, so a lying server cannot fill the disk."""
    part = target.with_name(target.name + ".part")
    try:
        with _open(entry.url) as response:
            advertised = response.headers.get("Content-Length")
            if advertised is not None and int(advertised) != entry.size_bytes:
                raise FetchError(f"server offers {advertised} bytes, manifest says {entry.size_bytes}")
            digest, received = hashlib.sha256(), 0
            with part.open("wb") as out:
                while data := response.read(CHUNK):
                    received += len(data)
                    if received > entry.size_bytes:
                        raise FetchError("server sent more bytes than the manifest declares")
                    digest.update(data)
                    out.write(data)
        if received < entry.size_bytes:
            raise ConnectionError(f"connection ended after {received} of {entry.size_bytes} bytes")
        if digest.hexdigest() != entry.sha256:
            raise FetchError(f"checksum mismatch: got {digest.hexdigest()}, manifest says {entry.sha256}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def fetch(entry: Entry, target: Path) -> None:
    """Download with retries for throttling, server errors and dropped connections only."""
    for attempt in range(1, ATTEMPTS + 1):
        wait = 2.0 ** (attempt + 1)
        try:
            return _download(entry, target)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise FetchError(f"HTTP {error.code}") from error
            retry_after = error.headers.get("Retry-After", "")
            wait = max(wait, min(float(retry_after), MAX_WAIT)) if retry_after.isdigit() else wait
            reason = f"HTTP {error.code}"
        except (OSError, http.client.HTTPException) as error:  # OSError covers URLError, timeouts and resets
            reason = str(error)
        if attempt < ATTEMPTS:
            print(f"  {entry.id}: {reason}; retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise FetchError(f"gave up after {ATTEMPTS} attempts: {reason}")


def _fetch_all(entries: list[Entry], folder: Path) -> int:
    """Bring every entry up to date, one after another. Returns how many failed."""
    failures = 0
    for entry in entries:
        target = folder / entry.filename
        if is_intact(target, entry):
            print(f"{entry.id}: already here", flush=True)
            continue
        print(f"{entry.id}: downloading {entry.size_bytes / 1e6:.1f} MB", flush=True)
        try:
            fetch(entry, target)
        except (FetchError, ValueError) as error:
            failures += 1
            print(f"{entry.id}: FAILED: {error}", file=sys.stderr, flush=True)
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the evaluation corpus.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)
    try:
        entries = load_manifest(args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"bad manifest: {error!r}", file=sys.stderr)
        return 2

    folder = corpus_dir()
    folder.mkdir(parents=True, exist_ok=True)
    ours = {e.filename for e in entries}
    other = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and p.name not in ours)
    planned = other + sum(e.size_bytes for e in entries)
    if planned > MAX_TOTAL_BYTES:
        print(f"{folder} would hold {planned} bytes; the limit is {MAX_TOTAL_BYTES}", file=sys.stderr)
        return 2

    by_host: dict[str, list[Entry]] = {}
    for entry in entries:
        by_host.setdefault(urlsplit(entry.url).netloc, []).append(entry)
    with ThreadPoolExecutor(len(by_host) or 1) as pool:  # one connection per host, hosts side by side
        failures = sum(pool.map(lambda group: _fetch_all(group, folder), by_host.values()))
    print(f"{len(entries) - failures} of {len(entries)} sources in {folder}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
