"""Which file an asset id may open, and serving it by byte range."""

import hashlib
import os
import re
import stat
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from origin.contracts import ConnectorPolicy, MediaAsset, Report

SUBMISSION_CONNECTOR = "submission"  # the policy name that governs serving a user's own upload
_ASSET_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_RANGE = re.compile(r"bytes=(\d{0,18})-(\d{0,18})", re.ASCII)
_CHUNK = 64 * 1024


def _inside(path: Path, roots: list[Path]) -> Path | None:
    """The resolved file, if it exists and is still under one of `roots` after following symlinks."""
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved.is_file() and any(resolved.is_relative_to(root.resolve()) for root in roots):
        return resolved
    return None


def _own_file(media_dir: Path, asset_id: str) -> Path | None:
    """The regular file stored under exactly this name. A symlink, a hard link or a differently cased
    name can open another asset's bytes, which the checks on this asset id say nothing about."""
    try:
        if asset_id not in os.listdir(media_dir):
            return None
        path = media_dir.resolve() / asset_id
        info = path.lstat()
    except OSError:
        return None
    return path if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else None


@lru_cache(maxsize=256)
def _sha256(path: Path, _version: tuple[int, ...]) -> str:
    """Cached, so that seeking does not re-read the whole file; `_version` changes when the file does."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _submission_file(submission: MediaAsset, data_dir: Path, media_dir: Path) -> Path | None:
    """The submission's own file: an upload, or the media file named by its id, holding the very
    bytes that were submitted. Its recorded path alone does not show that the file is its own."""
    uploads = data_dir / "uploads"
    # A relative submission path is relative to the data directory.
    path = _inside(data_dir / submission.path, [uploads, media_dir])
    if path is None:
        return None
    named_for_it = path.parent == media_dir.resolve() and path.name == submission.id
    if not (named_for_it or path.is_relative_to(uploads.resolve())):
        return None
    info = path.stat()
    version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return path if _sha256(path, version) == submission.sha256.lower() else None


def locate(
    report: Report,
    asset_id: str,
    policies: Mapping[str, ConnectorPolicy],
    data_dir: Path,
    media_dir: Path,
) -> Path:
    """The file behind an asset of this investigation. 404 if unknown, 403 if policy forbids it."""
    submission = report.investigation.submission
    connectors = {s.connector for s in report.sources if s.asset_id == asset_id}
    if asset_id == submission.id:
        connectors.add(SUBMISSION_CONNECTOR)
    if not connectors:
        raise HTTPException(404, "no such asset in this investigation")
    for name in connectors:
        policy = policies.get(name)
        if policy is None or not (policy.may_fetch_media and policy.may_persist):
            raise HTTPException(403, f"connector policy does not allow serving media from {name!r}")
    path = None
    if asset_id == submission.id:
        path = _submission_file(submission, data_dir, media_dir)
    elif _ASSET_ID.fullmatch(asset_id):
        path = _own_file(media_dir, asset_id)
    if path is None:
        raise HTTPException(404, "media is not available")
    return path


def _content_type(path: Path) -> str:
    with path.open("rb") as handle:
        head = handle.read(12)
    if head[4:8] == b"ftyp":
        return "video/mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    return "application/octet-stream"


def _chunks(path: Path, start: int, length: int) -> Iterator[bytes]:
    with path.open("rb") as handle:
        handle.seek(start)
        while length > 0 and (chunk := handle.read(min(_CHUNK, length))):
            length -= len(chunk)
            yield chunk


def serve(path: Path, range_header: str | None) -> StreamingResponse:
    """The whole file, or the single byte range asked for."""
    size = path.stat().st_size
    start, end, status = 0, size - 1, 200
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private",
        "X-Content-Type-Options": "nosniff",
    }
    if range_header is not None:
        found = _RANGE.fullmatch(range_header.strip())
        if not found or not any(found.groups()):
            raise HTTPException(400, "unsupported Range header")
        first, last = found.groups()
        if first:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
        else:  # suffix range: the final N bytes
            start = max(size - int(last), 0)
        if start > end or start >= size:
            raise HTTPException(416, "range not satisfiable", headers={"Content-Range": f"bytes */{size}"})
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    length = end - start + 1
    headers["Content-Length"] = str(length)
    return StreamingResponse(
        _chunks(path, start, length), status, headers=headers, media_type=_content_type(path)
    )
