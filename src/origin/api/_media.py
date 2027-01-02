"""Which file an asset id may open, and serving it by byte range.

A file is opened once. Every check and every byte served uses that one handle, so what was validated
is what is sent, whatever happens to its name meanwhile.
"""

import hashlib
import os
import re
import stat
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import BinaryIO, NamedTuple, Protocol

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from origin.contracts import ConnectorPolicy, MediaAsset, Report

from ._public import is_open_licence

SUBMISSION_CONNECTOR = "submission"  # the policy name that governs serving a user's own upload
_ASSET_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_CONTENT_ID = re.compile(r"asset-[0-9a-f]{16}")  # an id that says which bytes it stands for
_RANGE =re.compile(r"bytes=(\d{0,18})-(\d{0,18})", re.ASCII)
_CHUNK = 64 * 1024
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK  # without O_NONBLOCK, a named pipe would hang


class Files(Protocol):
    """Source files kept outside the media directory, by source id."""

    def files(self) -> Mapping[str, Path]: ...
    def checksum(self, source_id: str) -> str | None: ...


class OpenFile(NamedTuple):
    handle: BinaryIO
    size: int
    modified: int

    def unchanged(self) -> bool:
        info = os.fstat(self.handle.fileno())
        return (info.st_size, info.st_mtime_ns) == (self.size, self.modified)


def _open(root: Path, *names: str, sole: bool = False) -> OpenFile | None:
    """The regular file at root/names, reached one step at a time without following any symlink, the
    root itself included. `sole`: only if exactly this name, and no other, leads to the file."""
    folder = descriptor = None
    try:
        folder = os.open(root, _FOLDER)
        for name in names[:-1]:
            inner = os.open(name, _FOLDER, dir_fd=folder)
            os.close(folder)
            folder = inner
        descriptor = os.open(names[-1], _FILE, dir_fd=folder)
        info = os.fstat(descriptor)
        # The listing is of the folder that was opened, whatever its path leads to by now.
        alone = not sole or (info.st_nlink == 1 and names[-1] in os.listdir(folder))
        if stat.S_ISREG(info.st_mode) and alone:
            served, descriptor = descriptor, None  # from here on, the returned file closes it
            return OpenFile(open(served, "rb"), info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        pass
    finally:
        for opened in (folder, descriptor):
            if opened is not None:
                os.close(opened)
    return None


def _own_file(media_dir: Path, asset_id: str) -> OpenFile | None:
    """The regular file stored under exactly this name. A symlink, a hard link or a differently cased
    name can open another asset's bytes, which the checks on this asset id say nothing about."""
    return _open(media_dir, asset_id, sole=True)


_digests: dict[tuple[int, ...], str] = {}  # so that seeking does not re-read the whole file


def _sha256(file: OpenFile) -> str | None:
    """None if the file was written to meanwhile."""
    info = os.fstat(file.handle.fileno())
    version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    digest = _digests.get(version)
    if digest is None:
        digest = hashlib.file_digest(file.handle, "sha256").hexdigest()
        if file.unchanged():
            if len(_digests) >= 256:
                _digests.clear()
            _digests[version] = digest
    return digest if file.unchanged() else None


def _submission_file(submission: MediaAsset, data_dir: Path, media_dir: Path) -> OpenFile | None:
    """The submission's own file: an upload, or the media file named by its id, holding the very
    bytes that were submitted. Its recorded path alone does not show that the file is its own."""
    # The folders themselves are not resolved: one replaced by a symlink then contains nothing.
    uploads, media = data_dir.resolve() / "uploads", media_dir.parent.resolve() / media_dir.name
    try:
        # A relative submission path is relative to the data directory.
        path = (data_dir / submission.path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if path != uploads and path.is_relative_to(uploads):
        file = _open(uploads, *path.relative_to(uploads).parts)
    elif path.parent == media and path.name == submission.id:
        file = _open(media, path.name)
    else:
        return None
    if file is None or _sha256(file) == submission.sha256.lower():
        return file
    file.handle.close()
    return None


def _corpus_file(report: Report, asset_id: str, corpus: Files) -> OpenFile | None:
    """The corpus file of a source, if it still holds the bytes that were searched. The operator fills
    that folder and may use links in it, so content decides what is served, not a name. For an asset id
    that does not name its content, the checksum in the manifest does."""
    try:
        files = corpus.files()
        names = [s.id for s in report.sources if s.asset_id == asset_id and s.id in files]
        path = files[names[0]].resolve(strict=True)
    except (IndexError, OSError, RuntimeError, ValueError):
        return None
    file = _open(path.parent, path.name)
    if file is None:
        return None
    digest = _sha256(file) or ""
    if f"asset-{digest[:16]}" == asset_id:
        return file
    if digest and not _CONTENT_ID.fullmatch(asset_id) and digest == corpus.checksum(names[0]):
        return file
    file.handle.close()
    return None


def locate(
    report: Report,
    asset_id: str,
    policies: Mapping[str, ConnectorPolicy],
    data_dir: Path,
    media_dir: Path,
    corpus: Files | None = None,
    open_only: bool = False,
) -> OpenFile:
    """The open file behind an asset of this investigation. 404 if unknown, 403 if policy forbids it or,
    with `open_only`, if it belongs to a source that is not under an open licence."""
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
    licences = [s.licence for s in report.sources if s.asset_id == asset_id]
    if open_only and asset_id != submission.id and not all(map(is_open_licence, licences)):
        raise HTTPException(403, "only openly licensed sources are served")
    file = None
    if asset_id == submission.id:
        file = _submission_file(submission, data_dir, media_dir)
    elif _ASSET_ID.fullmatch(asset_id):
        file = _own_file(media_dir, asset_id)
        if file is None and corpus is not None:
            file = _corpus_file(report, asset_id, corpus)
    if file is None:
        raise HTTPException(404, "media is not available")
    return file


def _content_type(handle: BinaryIO) -> str:
    handle.seek(0)
    head = handle.read(12)
    if head[4:8] == b"ftyp":
        return "video/mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    if head[:4] == b"OggS":
        return "video/ogg"
    return "application/octet-stream"


def _chunks(file: OpenFile, start: int, length: int) -> Iterator[bytes]:
    with file.handle as handle:
        handle.seek(start)
        while length > 0 and (chunk := handle.read(min(_CHUNK, length))):
            if not file.unchanged():
                raise OSError("the media file was changed while it was being served")
            length -= len(chunk)
            yield chunk


def _respond(file: OpenFile, range_header: str | None) -> StreamingResponse:
    size = file.size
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
    kind = _content_type(file.handle)
    return StreamingResponse(_chunks(file, start, length), status, headers=headers, media_type=kind)


def serve(file: OpenFile, range_header: str | None) -> StreamingResponse:
    """The whole file, or the single byte range asked for. Takes over closing the file."""
    try:
        return _respond(file, range_header)
    except BaseException:
        file.handle.close()
        raise
