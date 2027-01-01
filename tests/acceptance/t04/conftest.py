"""Shared offline fixtures and helpers for T04 acceptance tests.

All media clips are synthesized locally with FFmpeg; no external network access or API keys are used.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import http.server
import json
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
FETCH_SCRIPT = REPO_ROOT / "corpus" / "fetch.py"
SPLITS = ("tune", "gate", "final")


def as_dict(obj: Any) -> dict[str, Any]:
    """Normalize a dict, Pydantic BaseModel, or dataclass score result into a plain dict."""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Expected dict, BaseModel, or dataclass, got {type(obj).__name__}")


def run_ffmpeg(*args: str | Path, raw: bytes | None = None, timeout: int = 30) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", *(str(a) for a in args)],
        input=raw,
        capture_output=True,
        check=True,
        timeout=timeout,
    ).stdout


def probe_media(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        timeout=20,
    )
    return json.loads(out)


def probe_duration(path: Path) -> float:
    info = probe_media(path)
    return float(info["format"]["duration"])


def decode_frame_rgb(path: Path, timestamp: float) -> np.ndarray:
    """Decode one video frame at `timestamp` seconds as an (H, W, 3) uint8 RGB array."""
    info = probe_media(path)
    vstream = next(s for s in info["streams"] if s.get("codec_type") == "video")
    width, height = int(vstream["width"]), int(vstream["height"])
    raw = run_ffmpeg(
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        path,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    )
    expected = height * width * 3
    assert len(raw) >= expected, f"Expected at least {expected} RGB bytes at t={timestamp}s, got {len(raw)}"
    return np.frombuffer(raw[:expected], dtype=np.uint8).reshape(height, width, 3)


def dominant_audio_hz(path: Path, sample_rate: int = 16000) -> float:
    """Decode audio to mono PCM and return the dominant frequency (> 50 Hz)."""
    raw = run_ffmpeg(
        "-i",
        path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    )
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    assert samples.size >= sample_rate // 4, f"Audio too short for FFT ({samples.size} samples)"
    window = np.hanning(samples.size)
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
    mask = freqs >= 50.0
    idx = int(np.argmax(spectrum[mask]))
    return float(freqs[mask][idx])


def stream_md5(path: Path, stream_selector: str) -> str:
    """Return FFmpeg's decoded stream MD5 hash (independent of container timestamps/metadata)."""
    out = run_ffmpeg("-i", path, "-map", stream_selector, "-f", "md5", "-")
    return out.decode().strip()


def render_synthetic_clip(
    folder: Path,
    name: str,
    frames_1fps: np.ndarray,
    freq_hz: float,
    *,
    fps: int = 15,
) -> Path:
    """Render an MP4 from 1-fps RGB frames `(N, H, W, 3)` and a sine tone of `freq_hz`."""
    duration = int(frames_1fps.shape[0])
    height, width = int(frames_1fps.shape[1]), int(frames_1fps.shape[2])
    sample_rate = 48000
    t = np.arange(duration * sample_rate, dtype=np.float64) / sample_rate
    pcm = (np.sin(2.0 * np.pi * freq_hz * t) * 14000.0).astype("<i2")
    wav_path = folder / f"{name}.wav"
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())

    mp4_path = folder / f"{name}.mp4"
    run_ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "1",
        "-i",
        "-",
        "-i",
        wav_path,
        "-vf",
        f"fps={fps},format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-shortest",
        mp4_path,
        raw=frames_1fps.astype(np.uint8).tobytes(),
    )
    wav_path.unlink(missing_ok=True)
    return mp4_path


@pytest.fixture(scope="session")
def synthetic_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Four 6-second synthetic clips with distinct visual patterns and audio tones."""
    folder = tmp_path_factory.mktemp("t04_sources")
    h, w, secs = 180, 320, 6

    # 1) Horizontally asymmetric (bright left, dark right) + 440 Hz tone -> tests mirror & audio swap.
    asym = np.zeros((secs, h, w, 3), dtype=np.uint8)
    asym[:, :, : w // 2, :] = 235
    asym[:, :, w // 2 :, :] = 25

    # 2) 8px bright-red outer border, dark-blue interior + 660 Hz tone -> tests crop.
    bordered = np.zeros((secs, h, w, 3), dtype=np.uint8)
    bordered[:, :, :, 0] = 25
    bordered[:, :, :, 1] = 25
    bordered[:, :, :, 2] = 220
    border = 8
    bordered[:, :border, :, :] = (235, 25, 25)
    bordered[:, -border:, :, :] = (235, 25, 25)
    bordered[:, :, :border, :] = (235, 25, 25)
    bordered[:, :, -border:, :] = (235, 25, 25)

    # 3) Time-coded color bands (0-2s red, 2-4s green, 4-6s blue) + 1100 Hz tone -> tests slicing/reorder/removed.
    bands = np.zeros((secs, h, w, 3), dtype=np.uint8)
    bands[0:2, :, :, :] = (220, 30, 30)
    bands[2:4, :, :, :] = (30, 220, 30)
    bands[4:6, :, :, :] = (30, 30, 220)

    # 4) Uniform mid-gray + 1760 Hz tone -> tests visual overlay.
    gray = np.full((secs, h, w, 3), 128, dtype=np.uint8)

    return {
        "src_asym": render_synthetic_clip(folder, "src_asym", asym, 440.0),
        "src_bordered": render_synthetic_clip(folder, "src_bordered", bordered, 660.0),
        "src_bands": render_synthetic_clip(folder, "src_bands", bands, 1100.0),
        "src_gray": render_synthetic_clip(folder, "src_gray", gray, 1760.0),
    }


@pytest.fixture(scope="session")
def split_synthetic_clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Path]]:
    """Three 4-second synthetic clips per split (tune, gate, final) for offline split tests."""
    folder = tmp_path_factory.mktemp("t04_split_clips")
    clips: dict[str, dict[str, Path]] = {}
    h, w, secs = 120, 160, 4
    for s_idx, split in enumerate(SPLITS):
        clips[split] = {}
        for i in range(3):
            rng = np.random.default_rng(1000 + s_idx * 100 + i)
            blocks = rng.integers(30, 225, size=(secs, 6, 8, 3), dtype=np.uint8)
            frames = blocks.repeat(h // 6, axis=1).repeat(w // 8, axis=2)
            freq = 350.0 + (s_idx * 3 + i) * 140.0
            src_id = f"syn_{split}_{i}"
            clips[split][src_id] = render_synthetic_clip(folder, src_id, frames, freq, fps=10)
    return clips


# ---------------------------------------------------------------------------
# Manifest parsing & schema-preserving cloning helpers
# ---------------------------------------------------------------------------

def load_raw_manifest(path: Path = MANIFEST_PATH) -> Any:
    assert path.exists(), f"Missing manifest file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def parse_manifest_entries(raw: Any) -> list[dict[str, Any]]:
    """Extract normalized entry dicts from any reasonable manifest JSON structure.

    Accepts:
    - a top-level list of entry dicts
    - a top-level dict with a list under 'videos' / 'sources' / 'items' / 'entries'
    - a top-level dict mapping split names ('tune', 'gate', 'final') to entry lists
    """
    if isinstance(raw, list):
        return [dict(e) for e in raw]
    if isinstance(raw, dict):
        for key in ("videos", "sources", "items", "entries"):
            if key in raw and isinstance(raw[key], list):
                return [dict(e) for e in raw[key]]
        if any(s in raw and isinstance(raw[s], list) for s in SPLITS):
            entries: list[dict[str, Any]] = []
            for split in SPLITS:
                for item in raw.get(split, []):
                    entry = dict(item)
                    entry.setdefault("split", split)
                    entries.append(entry)
            return entries
    raise AssertionError(f"Unrecognized manifest top-level structure: {type(raw).__name__}")


def entry_id(entry: dict[str, Any]) -> str:
    val = entry.get("id") or entry.get("source_id")
    assert isinstance(val, str) and val.strip(), f"Manifest entry missing id/source_id: {entry}"
    return val


def entry_checksum(entry: dict[str, Any]) -> str:
    val = entry.get("sha256") or entry.get("checksum")
    assert isinstance(val, str) and val.strip(), f"Manifest entry missing sha256/checksum: {entry}"
    return val


def entry_licence(entry: dict[str, Any]) -> str:
    val = entry.get("licence") or entry.get("license")
    assert isinstance(val, str) and val.strip(), f"Manifest entry missing licence/license: {entry}"
    return val


def clone_manifest_with_entries(
    raw_template: Any,
    specs: list[dict[str, Any]],
) -> Any:
    """Build a test manifest matching `raw_template`'s exact JSON schema and field names.

    Each spec in `specs` provides: `id`, `url`, `sha256`, `split`, and optional `size_bytes`.
    """
    template_entries = parse_manifest_entries(raw_template)
    assert template_entries, "Manifest template has no entries to clone"
    sample = template_entries[0]

    id_key = "id" if "id" in sample else "source_id"
    checksum_key = "sha256" if "sha256" in sample else "checksum"
    uses_prefix = str(sample.get(checksum_key, "")).lower().startswith("sha256:")
    size_key = next((k for k in ("size_bytes", "bytes", "size") if k in sample), None)

    built: list[dict[str, Any]] = []
    for spec in specs:
        item = copy.deepcopy(sample)
        item[id_key] = spec["id"]
        item["url"] = spec["url"]
        digest = spec["sha256"]
        item[checksum_key] = f"sha256:{digest}" if uses_prefix else digest
        if "split" in sample or not isinstance(raw_template, dict) or not any(s in raw_template for s in SPLITS):
            item["split"] = spec["split"]
        if "filename" in item:
            item["filename"] = f"{spec['id']}.mp4"
        if size_key is not None and "size_bytes" in spec:
            item[size_key] = spec["size_bytes"]
        built.append(item)

    if isinstance(raw_template, list):
        return built
    cloned = copy.deepcopy(raw_template)
    for key in ("videos", "sources", "items", "entries"):
        if key in cloned and isinstance(cloned[key], list):
            cloned[key] = built
            return cloned
    if any(s in cloned and isinstance(cloned[s], list) for s in SPLITS):
        for split in SPLITS:
            cloned[split] = [e for e in built if e.get("split") == split]
        return cloned
    raise AssertionError("Could not clone unrecognized manifest structure")


# ---------------------------------------------------------------------------
# Local HTTP fixture server (loopback only, fully offline)
# ---------------------------------------------------------------------------

class LocalFixtureServer:
    """Loopback HTTP server serving synthetic payloads, 404s, and oversized responses."""

    def __init__(self) -> None:
        self.routes: dict[str, bytes] = {}
        self.oversized_routes: dict[str, int] = {}
        self.get_counts: dict[str, int] = {}
        self.oversized_bytes_sent: dict[str, int] = {}
        self._lock = threading.Lock()

        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_HEAD(self) -> None:
                if self.path in owner.oversized_routes:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(owner.oversized_routes[self.path]))
                    self.end_headers()
                    return
                if self.path in owner.routes:
                    payload = owner.routes[self.path]
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_GET(self) -> None:
                with owner._lock:
                    owner.get_counts[self.path] = owner.get_counts.get(self.path, 0) + 1
                if self.path in owner.oversized_routes:
                    advertised = owner.oversized_routes[self.path]
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(advertised))
                    self.end_headers()
                    chunk = b"\x00" * 65536
                    sent = 0
                    # Cap actual bytes written at 2 MB so a buggy client cannot fill disk.
                    while sent < 2 * 1024 * 1024:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            sent += len(chunk)
                        except OSError:
                            break
                    with owner._lock:
                        owner.oversized_bytes_sent[self.path] = sent
                    return
                if self.path in owner.routes:
                    payload = owner.routes[self.path]
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def add_bytes(self, route: str, data: bytes) -> tuple[str, str]:
        if not route.startswith("/"):
            route = "/" + route
        self.routes[route] = data
        return f"{self.base_url}{route}", hashlib.sha256(data).hexdigest()

    def add_file(self, route: str, path: Path) -> tuple[str, str]:
        return self.add_bytes(route, path.read_bytes())

    def add_oversized(self, route: str, advertised_bytes: int) -> str:
        if not route.startswith("/"):
            route = "/" + route
        self.oversized_routes[route] = advertised_bytes
        return f"{self.base_url}{route}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def local_server():
    server = LocalFixtureServer()
    try:
        yield server
    finally:
        server.close()
