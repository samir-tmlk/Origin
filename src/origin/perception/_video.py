"""Turn a submission file or a public YouTube URL into a request part.

A file goes inline while the request stays under the API's 20 MB, otherwise through the Files API, from
which it is deleted as soon as the call ends.
"""

import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from google import genai
from google.genai import types

from ._gemini import PerceptionError

logger = logging.getLogger(__name__)

INLINE_LIMIT = 14 * 1024 * 1024  # base64 adds a third
UPLOAD_LIMIT = 2 * 1024**3
UPLOAD_WAIT = 600.0
POLL_SECONDS = 2.0

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def youtube_url(url: str) -> str:
    """The canonical watch URL. Anything that is not a YouTube video is refused."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
    except ValueError:
        raise PerceptionError("not a valid URL") from None
    path = parts.path.strip("/").split("/")
    video = None
    if parts.scheme in ("http", "https"):
        if host == "youtu.be" and len(path) == 1:
            video = path[0]
        elif host in _YOUTUBE_HOSTS:
            if path == ["watch"]:
                video = parse_qs(parts.query).get("v", [None])[0]
            elif len(path) == 2 and path[0] in ("shorts", "live", "embed"):
                video = path[1]
    if not video or not _VIDEO_ID.fullmatch(video):
        raise PerceptionError("only a public YouTube video URL can be watched without the file")
    return f"https://www.youtube.com/watch?v={video}"


def mime_type(head: bytes) -> str:
    """Read from the first bytes, since a stored submission's name proves nothing."""
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand == b"qt  ":
            return "video/mov"
        return "video/3gpp" if brand.startswith(b"3gp") else "video/mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"  # Matroska too; Gemini lists no separate type for it
    if head.startswith(b"RIFF") and head[8:12] == b"AVI ":
        return "video/avi"
    if head.startswith(b"FLV"):
        return "video/x-flv"
    if head.startswith(b"\x00\x00\x01\xba"):
        return "video/mpeg"
    if head.startswith(b"\x30\x26\xb2\x75"):
        return "video/wmv"
    raise PerceptionError("the file is not in a video format that Gemini accepts")


@contextmanager
def file_part(client: genai.Client, path: Path) -> Iterator[types.Part]:
    try:
        size = path.stat().st_size
        with path.open("rb") as file:
            mime = mime_type(file.read(16))
        data = path.read_bytes() if size <= INLINE_LIMIT else None
    except OSError as exc:
        raise PerceptionError(f"cannot read the video file: {exc.strerror}") from exc
    if data is not None:
        yield types.Part.from_bytes(data=data, mime_type=mime)
        return
    if size > UPLOAD_LIMIT:
        raise PerceptionError("the video is larger than the Files API accepts (2 GB)")
    try:
        uploaded = client.files.upload(file=str(path), config=types.UploadFileConfig(mime_type=mime))
    except Exception as exc:
        raise PerceptionError(f"uploading the video to Gemini failed: {exc}") from exc
    try:
        _wait_until_active(client, uploaded)
        yield types.Part(file_data=types.FileData(file_uri=uploaded.uri, mime_type=mime))
    finally:
        _delete(client, uploaded.name)


def _wait_until_active(client: genai.Client, uploaded: types.File) -> None:
    deadline = time.monotonic() + UPLOAD_WAIT
    state = uploaded.state
    while state != types.FileState.ACTIVE:
        if state == types.FileState.FAILED:
            raise PerceptionError("Gemini could not process the uploaded video")
        if time.monotonic() >= deadline:
            raise PerceptionError("Gemini did not finish processing the uploaded video in time")
        time.sleep(POLL_SECONDS)
        try:
            state = client.files.get(name=uploaded.name).state
        except Exception as exc:
            raise PerceptionError(f"checking the uploaded video failed: {exc}") from exc


def _delete(client: genai.Client, name: str) -> None:
    try:
        client.files.delete(name=name)
    except Exception:  # Gemini expires uploads itself; the answer we have is still good
        logger.warning("could not delete uploaded file %s", name, exc_info=True)
