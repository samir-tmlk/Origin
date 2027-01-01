"""The only place this lane starts FFmpeg.

Every input is untrusted: arguments are passed as a list (no shell), only local files may be read,
only real media containers may be demuxed (no playlists or concat scripts, which can point at other
files or URLs), and every process has a timeout. Anything FFmpeg or ffprobe reports at error level is a
failure, even with exit code 0: they can log damage, carry on and return partial output.
"""

import os
import selectors
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

PROTOCOLS = "file"
CONTAINERS = "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf"
READ_SIZE = 1 << 20
MAX_LINE = 4096
ERROR_TAIL = 600


class MediaError(ValueError):
    """The input was refused or could not be decoded."""


def input_args(path: Path) -> list[str]:
    """Guarded, strict input options. The `file:` prefix stops a file name being read as a protocol."""
    return [
        "-xerror", "-err_detect", "crccheck+explode",
        "-protocol_whitelist", PROTOCOLS,
        "-format_whitelist", CONTAINERS,
        "-i", f"file:{path}",
    ]  # fmt: skip


def _failure(tool: str, code: int, stderr: bytes) -> MediaError:
    detail = stderr.decode(errors="replace").strip()[-ERROR_TAIL:]
    return MediaError(f"{tool} failed (exit {code}): {detail or 'no error message'}")


def run(args: list[str], timeout: float) -> bytes:
    """Run to completion and return stdout."""
    try:
        done = subprocess.run(
            args, check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{args[0]} exceeded {timeout:g} s") from None
    if done.returncode or done.stderr.strip():
        raise _failure(args[0], done.returncode, done.stderr)
    return done.stdout


def _read(args: list[str], timeout: float) -> Iterator[bytes]:
    """Yield stdout as it arrives. Failure is only known, and raised, once the output ends.

    The timeout limits the total time spent waiting on the process, not the caller's own work.
    """
    remaining = timeout
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    started = time.monotonic()
                    ready = remaining > 0 and selector.select(remaining)
                    remaining -= time.monotonic() - started
                    if not ready:
                        raise TimeoutError(f"{args[0]} exceeded {timeout:g} s")
                    data = os.read(process.stdout.fileno(), READ_SIZE)
                    if not data:
                        break
                    yield data
            try:
                code = process.wait(timeout=max(remaining, 1.0))
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"{args[0]} exceeded {timeout:g} s") from None
            size = errors.seek(0, os.SEEK_END)
            if code or size:
                errors.seek(max(0, size - ERROR_TAIL))
                raise _failure(args[0], code, errors.read())
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            process.stdout.close()


def stream(args: list[str], chunk_size: int, timeout: float) -> Iterator[bytes]:
    """Yield stdout in chunks of exactly chunk_size bytes, without holding the whole output."""
    buffer = bytearray()
    with closing(_read(args, timeout)) as pieces:
        for data in pieces:
            buffer += data
            while len(buffer) >= chunk_size:
                yield bytes(buffer[:chunk_size])
                del buffer[:chunk_size]
    if buffer:
        raise MediaError(f"{args[0]} output ended part way through a chunk")


def lines(args: list[str], timeout: float) -> Iterator[str]:
    """Yield stdout line by line, without holding the whole output."""
    rest = b""
    with closing(_read(args, timeout)) as pieces:
        for data in pieces:
            *complete, rest = (rest + data).split(b"\n")
            if len(rest) > MAX_LINE:
                raise MediaError(f"{args[0]} wrote an over-long line")
            for line in complete:
                yield line.decode(errors="replace")
    if rest:
        yield rest.decode(errors="replace")
