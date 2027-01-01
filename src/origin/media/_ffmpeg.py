"""The only place this lane starts FFmpeg.

Every input is untrusted: arguments are passed as a list (no shell), only local files may be read,
only real media containers may be demuxed (no playlists or concat scripts, which can point at other
files or URLs), and every process has a timeout.
"""

import os
import selectors
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

PROTOCOLS = "file"
CONTAINERS = "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf"


class MediaError(ValueError):
    """The input was refused or could not be decoded."""


def input_args(path: Path) -> list[str]:
    """Guarded input options. The `file:` prefix stops a file name being read as a protocol."""
    return [
        "-protocol_whitelist", PROTOCOLS,
        "-format_whitelist", CONTAINERS,
        "-i", f"file:{path}",
    ]  # fmt: skip


def _failure(tool: str, code: int, stderr: bytes) -> MediaError:
    detail = stderr.decode(errors="replace").strip()[-600:]
    return MediaError(f"{tool} failed (exit {code}): {detail or 'no error message'}")


def run(args: list[str], timeout: float) -> bytes:
    """Run to completion and return stdout."""
    try:
        done = subprocess.run(
            args, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{args[0]} exceeded {timeout:g} s") from None
    if done.returncode:
        raise _failure(args[0], done.returncode, done.stderr)
    return done.stdout


def stream(args: list[str], chunk_size: int, timeout: float) -> Iterator[bytes]:
    """Yield stdout in chunks of exactly chunk_size bytes, without holding the whole output.

    The timeout limits the total time spent waiting on the process, not the caller's own work.
    """
    remaining = timeout
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                buffer = bytearray()
                while True:
                    started = time.monotonic()
                    ready = remaining > 0 and selector.select(remaining)
                    remaining -= time.monotonic() - started
                    if not ready:
                        raise TimeoutError(f"{args[0]} exceeded {timeout:g} s")
                    data = os.read(process.stdout.fileno(), chunk_size - len(buffer))
                    if not data:
                        break
                    buffer += data
                    if len(buffer) == chunk_size:
                        yield bytes(buffer)
                        buffer.clear()
            try:
                code = process.wait(timeout=max(remaining, 1.0))
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"{args[0]} exceeded {timeout:g} s") from None
            if code or buffer:
                errors.seek(0)
                raise _failure(args[0], code, errors.read())
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            process.stdout.close()
