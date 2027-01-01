"""Offline acceptance tests for T04 corpus manifest and fetch script.

Expected interfaces:
- `corpus/manifest.json`: openly licensed sources split across `tune`, `gate`, `final`,
  each with URL, licence, and SHA-256 checksum; includes spoken footage and look-alike distractors.
- `python corpus/fetch.py` downloads into `$ORIGIN_DATA_DIR/corpus`, is safe to re-run,
  verifies checksums, and stays under 5 GB.
- `corpus/fetch.py` accepts `--manifest <path>` (defaulting to `corpus/manifest.json`)
  so offline tests can exercise fetching against a loopback HTTP fixture server.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from .conftest import (
    FETCH_SCRIPT,
    REPO_ROOT,
    SPLITS,
    clone_manifest_with_entries,
    entry_checksum,
    entry_id,
    entry_licence,
    load_raw_manifest,
    parse_manifest_entries,
)

FIVE_GIB = 5 * 1024**3
MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".ogv", ".m4v",
    ".wav", ".mp3", ".flac", ".ogg", ".aac", ".ts",
}
FORBIDDEN_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "googlevideo.com",
    "example.com",
    "example.org",
    "example.net",
    "localhost",
)
OPEN_LICENCE_PATTERNS = (
    r"\bpublic\s+domain\b",
    r"\bpd\b",
    r"\bpd-[a-z0-9-]+",
    r"\bcc0\b",
    r"\bcc[\s_-]?by\b",
    r"\bcreative\s+commons\b",
    r"\bus[\s_-]?gov",
    r"\bfederal\s+government\b",
    r"\bnasa\b",
    r"\bnoaa\b",
    r"\bwhite\s+house\b",
    r"\bogl\b",
    r"\bopen\s+government\b",
    r"\bmit\b",
    r"\bapache\b",
)
NON_OPEN_LICENCE_PATTERNS = (
    r"all\s+rights\s+reserved",
    r"\bproprietary\b",
    r"\bunknown\b",
    r"\bfair\s+use\b",
    r"\bplaceholder\b",
    r"\btbd\b",
    r"\btodo\b",
    r"^\s*none\s*$",
)
SPOKEN_KEYWORDS = (
    "speech", "hearing", "briefing", "testimony", "address", "press", "remarks",
    "statement", "debate", "interview", "lecture", "conference", "senate",
    "congress", "parliament", "council", "committee", "spoken", "dialogue",
    "keynote", "announcement", "panel", "q&a", "floor", "subcommittee",
)
DISTRACTOR_KEYWORDS = (
    "distractor", "lookalike", "look-alike", "look_alike", "confounder",
    "similar", "near-duplicate", "same-venue", "same_venue", "same-speaker",
    "same_speaker", "hard-negative", "hard_negative",
)


def _run_fetch(manifest_path: Path, data_dir: Path, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    assert FETCH_SCRIPT.exists(), f"Missing fetch script: {FETCH_SCRIPT}"
    env = {**os.environ, "ORIGIN_DATA_DIR": str(data_dir)}
    return subprocess.run(
        [sys.executable, str(FETCH_SCRIPT), "--manifest", str(manifest_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _normalize_sha256(raw: str) -> str:
    value = raw.strip()
    if value.lower().startswith("sha256:"):
        value = value.split(":", 1)[1].strip()
    return value.lower()


def _entry_text_blob(entry: dict) -> str:
    parts: list[str] = []
    for k, v in entry.items():
        if k in {"url", "sha256", "checksum"}:
            continue
        parts.append(f"{k}:{json.dumps(v) if not isinstance(v, str) else v}")
    return " ".join(parts).lower()


# ---------------------------------------------------------------------------
# Manifest contract tests
# ---------------------------------------------------------------------------

def test_manifest_exists_and_has_disjoint_splits():
    raw = load_raw_manifest()
    entries = parse_manifest_entries(raw)
    assert len(entries) >= 9, f"Corpus needs enough sources for 3 splits + distractors, got {len(entries)}"

    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_checksums: set[str] = set()

    for entry in entries:
        sid = entry_id(entry)
        url = entry.get("url")
        checksum = _normalize_sha256(entry_checksum(entry))
        split = entry.get("split")

        assert split in SPLITS, f"Entry {sid!r} has invalid split {split!r}; expected one of {SPLITS}"
        assert isinstance(url, str) and url.strip(), f"Entry {sid!r} missing url"
        assert sid not in seen_ids, f"Duplicate source id across manifest: {sid!r}"
        assert url not in seen_urls, f"Duplicate url across manifest: {url!r}"
        assert checksum not in seen_checksums, f"Duplicate checksum across manifest: {checksum!r}"

        seen_ids.add(sid)
        seen_urls.add(url)
        seen_checksums.add(checksum)
        by_split[split].append(entry)

    for split in SPLITS:
        assert len(by_split[split]) >= 2, f"Split {split!r} must have at least 2 distinct sources"


def test_manifest_urls_are_public_https_and_respect_constraints():
    entries = parse_manifest_entries(load_raw_manifest())
    for entry in entries:
        sid = entry_id(entry)
        url = entry["url"]
        parsed = urlparse(url)
        assert parsed.scheme == "https", f"Entry {sid!r} URL must use https: {url!r}"
        host = (parsed.hostname or "").lower()
        assert host and "." in host, f"Entry {sid!r} has invalid host: {url!r}"
        for forbidden in FORBIDDEN_DOMAINS:
            assert host != forbidden and not host.endswith("." + forbidden), (
                f"Entry {sid!r} uses disallowed domain {host!r} (see docs/constraints.md)"
            )
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            assert not (addr.is_private or addr.is_loopback or addr.is_link_local), (
                f"Entry {sid!r} points to non-public IP: {url!r}"
            )


def test_manifest_licences_and_checksums_are_valid_and_open():
    entries = parse_manifest_entries(load_raw_manifest())
    declared_total_bytes = 0

    for entry in entries:
        sid = entry_id(entry)
        licence = entry_licence(entry)
        lower_lic = licence.lower()
        assert any(re.search(pat, lower_lic) for pat in OPEN_LICENCE_PATTERNS), (
            f"Entry {sid!r} licence {licence!r} is not recognized as an open licence"
        )
        assert not any(re.search(pat, lower_lic) for pat in NON_OPEN_LICENCE_PATTERNS), (
            f"Entry {sid!r} has disallowed licence {licence!r}"
        )

        digest = _normalize_sha256(entry_checksum(entry))
        assert re.fullmatch(r"[0-9a-f]{64}", digest), (
            f"Entry {sid!r} checksum must be a 64-char hex SHA-256 digest, got {entry_checksum(entry)!r}"
        )
        assert len(set(digest)) >= 8, (
            f"Entry {sid!r} checksum looks like a placeholder: {digest!r}"
        )

        for size_key in ("size_bytes", "bytes", "size"):
            if size_key in entry and isinstance(entry[size_key], (int, float)):
                assert entry[size_key] > 0, f"Entry {sid!r} has non-positive {size_key}"
                declared_total_bytes += int(entry[size_key])
                break

    if declared_total_bytes:
        assert declared_total_bytes < FIVE_GIB, (
            f"Declared corpus size {declared_total_bytes} exceeds 5 GiB limit"
        )


def test_manifest_includes_spoken_footage_and_lookalike_distractors():
    entries = parse_manifest_entries(load_raw_manifest())
    spoken_count = 0
    distractor_count = 0
    group_counts: dict[str, int] = {}

    for entry in entries:
        blob = _entry_text_blob(entry)
        if (
            entry.get("spoken") is True
            or entry.get("has_speech") is True
            or any(kw in blob for kw in SPOKEN_KEYWORDS)
        ):
            spoken_count += 1

        if (
            entry.get("distractor") is True
            or entry.get("is_distractor") is True
            or entry.get("distractor_of")
            or any(kw in blob for kw in DISTRACTOR_KEYWORDS)
        ):
            distractor_count += 1

        for gkey in ("group", "lookalike_group", "cluster", "pair", "topic"):
            gval = entry.get(gkey)
            if isinstance(gval, str) and gval.strip():
                group_counts[gval.strip().lower()] = group_counts.get(gval.strip().lower(), 0) + 1

    assert spoken_count >= 4, (
        f"Manifest must include plenty of spoken footage (speeches/hearings/briefings); found {spoken_count}"
    )
    has_grouped_lookalikes = any(count >= 2 for count in group_counts.values())
    assert distractor_count >= 2 or has_grouped_lookalikes, (
        "Manifest must include look-alike distractors (marked via distractor/lookalike metadata or groups)"
    )


def test_no_media_files_committed_under_corpus():
    corpus_dir = REPO_ROOT / "corpus"
    assert corpus_dir.is_dir(), "Missing corpus/ directory"
    committed_media = [
        p.relative_to(REPO_ROOT)
        for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    ]
    assert committed_media == [], f"Media files must not be committed under corpus/: {committed_media}"


# ---------------------------------------------------------------------------
# Offline fetch script contract tests (loopback HTTP fixture server)
# ---------------------------------------------------------------------------

def test_fetch_downloads_into_data_dir_and_is_idempotent(local_server, tmp_path):
    raw_template = load_raw_manifest()
    payload_a = b"synthetic-video-payload-alpha-" * 128
    payload_b = b"synthetic-video-payload-beta-" * 128
    url_a, sha_a = local_server.add_bytes("/alpha.mp4", payload_a)
    url_b, sha_b = local_server.add_bytes("/beta.mp4", payload_b)

    manifest = clone_manifest_with_entries(
        raw_template,
        [
            {"id": "syn_a", "url": url_a, "sha256": sha_a, "split": "tune", "size_bytes": len(payload_a)},
            {"id": "syn_b", "url": url_b, "sha256": sha_b, "split": "gate", "size_bytes": len(payload_b)},
        ],
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_dir = tmp_path / "data"

    first = _run_fetch(manifest_file, data_dir)
    assert first.returncode == 0, f"First fetch failed:\n{first.stdout}\n{first.stderr}"

    corpus_out = data_dir / "corpus"
    assert corpus_out.is_dir(), f"Expected downloads in {corpus_out}"
    downloaded = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p
        for p in corpus_out.rglob("*")
        if p.is_file()
    }
    assert sha_a in downloaded and sha_b in downloaded, (
        f"Downloaded files in {corpus_out} do not match expected SHA-256 digests"
    )
    counts_after_first = dict(local_server.get_counts)

    # Re-run: must succeed and avoid re-downloading already-verified files.
    second = _run_fetch(manifest_file, data_dir)
    assert second.returncode == 0, f"Re-run fetch failed:\n{second.stdout}\n{second.stderr}"
    assert local_server.get_counts == counts_after_first, (
        f"Safe re-run should not re-download verified files: {counts_after_first} -> {local_server.get_counts}"
    )

    # Corrupt a cached file and re-run: fetch must detect checksum mismatch and repair it.
    target = downloaded[sha_a]
    target.write_bytes(b"corrupted-partial-file")
    third = _run_fetch(manifest_file, data_dir)
    assert third.returncode == 0, f"Repair fetch failed:\n{third.stdout}\n{third.stderr}"
    repaired_digests = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in corpus_out.rglob("*")
        if p.is_file()
    }
    assert sha_a in repaired_digests and sha_b in repaired_digests


def test_fetch_rejects_checksum_mismatch_and_leaves_no_corrupt_file(local_server, tmp_path):
    raw_template = load_raw_manifest()
    bad_payload = b"tampered-bytes-not-matching-manifest" * 64
    url, actual_sha = local_server.add_bytes("/tampered.mp4", bad_payload)
    wrong_sha = hashlib.sha256(b"expected-original-video-bytes").hexdigest()
    assert wrong_sha != actual_sha

    manifest = clone_manifest_with_entries(
        raw_template,
        [{"id": "syn_bad", "url": url, "sha256": wrong_sha, "split": "tune", "size_bytes": len(bad_payload)}],
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_dir = tmp_path / "data"

    result = _run_fetch(manifest_file, data_dir)
    assert result.returncode != 0, "fetch.py must fail loudly when downloaded bytes fail checksum verification"

    corpus_out = data_dir / "corpus"
    if corpus_out.is_dir():
        leftover_digests = {
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in corpus_out.rglob("*")
            if p.is_file()
        }
        assert actual_sha not in leftover_digests, (
            "fetch.py must not keep unverified/tampered bytes in $ORIGIN_DATA_DIR/corpus"
        )


def test_fetch_reports_http_failure_without_silent_fallback(local_server, tmp_path):
    raw_template = load_raw_manifest()
    missing_url = f"{local_server.base_url}/does-not-exist.mp4"
    dummy_sha = hashlib.sha256(b"missing-video").hexdigest()

    manifest = clone_manifest_with_entries(
        raw_template,
        [{"id": "syn_404", "url": missing_url, "sha256": dummy_sha, "split": "tune", "size_bytes": 1024}],
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_dir = tmp_path / "data"

    result = _run_fetch(manifest_file, data_dir)
    assert result.returncode != 0, "fetch.py must exit non-zero on HTTP 404 (no silent fallback)"


def test_fetch_enforces_five_gb_limit(local_server, tmp_path):
    raw_template = load_raw_manifest()
    huge_url = local_server.add_oversized("/huge.mp4", 6 * 1024**3)
    dummy_sha = hashlib.sha256(b"oversized-video").hexdigest()

    manifest = clone_manifest_with_entries(
        raw_template,
        # Intentionally lie in manifest size_bytes so fetch.py must check the HTTP response size.
        [{"id": "syn_huge", "url": huge_url, "sha256": dummy_sha, "split": "tune", "size_bytes": 1024}],
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_dir = tmp_path / "data"

    result = _run_fetch(manifest_file, data_dir)
    assert result.returncode != 0, "fetch.py must refuse downloads exceeding the 5 GB cap"
    bytes_sent = local_server.oversized_bytes_sent.get("/huge.mp4", 0)
    assert bytes_sent < 1024 * 1024, (
        f"fetch.py streamed {bytes_sent} bytes of a 6 GiB Content-Length response instead of aborting"
    )


def test_fetch_blocks_path_traversal_in_manifest_id(local_server, tmp_path):
    raw_template = load_raw_manifest()
    payload = b"traversal-test-payload" * 32
    url, sha = local_server.add_bytes("/escape.mp4", payload)

    manifest = clone_manifest_with_entries(
        raw_template,
        [{"id": "../../escaped_pwn", "url": url, "sha256": sha, "split": "tune", "size_bytes": len(payload)}],
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_dir = tmp_path / "nested" / "data"

    result = _run_fetch(manifest_file, data_dir)
    escaped_matches = list(tmp_path.glob("escaped_pwn*")) + list((tmp_path / "nested").glob("escaped_pwn*"))
    assert escaped_matches == [], f"Path traversal escaped $ORIGIN_DATA_DIR/corpus: {escaped_matches}"
    assert result.returncode != 0, "fetch.py should reject path-traversal IDs"
