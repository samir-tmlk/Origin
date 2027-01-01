"""Which file an asset id may open, and serving it by byte range."""

import re
from collections.abc import Iterator, Mapping
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from origin.contracts import ConnectorPolicy, Report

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
        # A relative submission path is relative to the data directory.
        path = _inside(data_dir / submission.path, [data_dir / "uploads", media_dir])
    elif _ASSET_ID.fullmatch(asset_id):
        path = _inside(media_dir / asset_id, [media_dir])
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
