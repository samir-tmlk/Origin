"""Shared offline fixtures, synthetic media helpers, and contract specs for T13 acceptance tests.

All tests run strictly offline with zero network access and zero real API keys. Media fixtures are
synthesized locally with FFmpeg; time-dependent controls use an injectable UTC clock.

Expected backward-compatible `origin.api:create_app` extensions for T13:
- Existing defaults (`public_mode=False`) preserve T06 and T11 behaviour unchanged (local/offline
  runs without `GEMINI_API_KEY` continue to work).
- `public_mode: bool = False`: enables public Cloud Run deployment posture, turning on finite
  default upload size & duration limits, per-visitor & global daily model-call limits, private
  per-visitor investigations with expiration TTL, openly-licensed-only corpus media serving, SSRF
  protections, and requiring `GEMINI_API_KEY` at startup (unless `require_gemini_key=False` is
  passed explicitly for offline tests).
- `require_gemini_key: bool | None = None`: defaults to `True` when `public_mode=True`, `False`
  otherwise. When `True`, `create_app` raises `RuntimeError` or `ValueError` (mentioning the
  Gemini key) if `GEMINI_API_KEY` is unset, empty, or whitespace-only.
- `max_duration_seconds: float | None = None`: maximum accepted uploaded video duration in seconds
  (finite default in `public_mode=True`). Submissions exceeding this duration (measured via
  FFmpeg/ffprobe container/stream duration) or unreadable as media when duration enforcement is on
  are refused at `POST /investigations` with `400`, `413`, or `422` before running the pipeline or
  consuming daily model-call quota.
- `visitor_daily_model_limit: int | None = None`: maximum model calls per visitor per UTC day
  (finite default in `public_mode=True`). Visitors are identified from the trusted rightmost IP in
  `X-Forwarded-For` (Cloud Run appends the true client IP, preventing leftmost header spoofing) or
  the peer address. Exceeding the limit refuses `POST /investigations` and
  `POST /investigations/{id}/questions` with `429 Too Many Requests`, stops invoking model ports
  once exhausted, and persists counts in `data_dir` across restarts within the same UTC day.
- `global_daily_model_limit: int | None = None`: maximum model calls globally across all visitors
  per UTC day (finite default in `public_mode=True`). Exceeding it refuses requests from any
  visitor with `429 Too Many Requests` and persists in `data_dir` for the UTC day.
- `investigation_ttl_seconds: float | None = None`: seconds after creation until an investigation
  expires (finite default in `public_mode=True`). Once expired, all `/investigations/{id}*`
  endpoints return `404` or `410`, private uploaded submission media in `data_dir` is deleted from
  disk, and corpus files in `corpus_dir` remain untouched.
- `private_investigations: bool | None = None`: defaults to `True` when `public_mode=True`, `False`
  otherwise. `POST /investigations` binds the new investigation to an `HttpOnly` visitor session
  cookie; requests without that matching session cookie (unauthenticated, forged, another visitor's
  session, or same IP without the cookie) receive `401`, `403`, or `404` on all
  `/investigations/{id}*` routes.
- `open_licence_only: bool | None = None`: defaults to `True` when `public_mode=True`, `False`
  otherwise. `GET /investigations/{id}/media/{asset_id}` refuses (`403` or `404`) any corpus/source
  media lacking an explicitly recognized open licence (e.g. Public domain, CC0, CC BY, CC BY-SA) or
  disallowed by `ConnectorPolicy(may_fetch_media=False)`.
- `clock: Callable[[], datetime] | None = None`: UTC clock used for daily quota windows and
  investigation TTL expiration (defaults to `lambda: datetime.now(UTC)`).
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import shlex
import socket
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from origin.contracts import (
    Block,
    Correspondence,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    Investigation,
    Lead,
    LedgerEvent,
    MediaAsset,
    Modality,
    Observation,
    Report,
    Source,
    Status,
    Tier,
    Timeline,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
DEPLOY_DIR = REPO_ROOT / "deploy"
DEPLOY_README_PATH = DEPLOY_DIR / "README.md"
CORPUS_MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
WEB_DIR = REPO_ROOT / "web"

SENSITIVE_ENV_VARS = (
    "GEMINI_API_KEY",
    "YOUTUBE_API_KEY",
    "GOOGLE_API_KEY",
    "BRAVE_API_KEY",
    "FILMOT_API_KEY",
    "GOOGLE_VISION_API_KEY",
)


@pytest.fixture(autouse=True)
def offline_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce strictly offline execution with deterministic DNS and no real API keys."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Live network access attempted during offline T13 acceptance test")

    def resolve(host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0):
        if isinstance(host, bytes):
            host = host.decode()
        addresses: dict[str, list[str]] = {
            "internal.test": ["10.1.2.3"],
            "mixed.test": ["93.184.216.34", "169.254.169.254"],
            "metadata.google.internal": ["169.254.169.254"],
            "localhost": ["127.0.0.1"],
            "public.test": ["93.184.216.34"],
        }
        try:
            default = str(ipaddress.ip_address(host))
        except ValueError:
            default = "93.184.216.34"
        rows = []
        for address in addresses.get(host, [default]):
            ipv6 = ":" in address
            af = socket.AF_INET6 if ipv6 else socket.AF_INET
            if family in (0, af):
                addr = (address, port, 0, 0) if ipv6 else (address, port)
                rows.append((af, type or socket.SOCK_STREAM, proto or socket.IPPROTO_TCP, "", addr))
        return rows

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "gethostbyname", lambda host: resolve(host, 0)[0][4][0])
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    for key in SENSITIVE_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


class MutableClock:
    """Deterministic UTC clock for testing daily quota resets and investigation expiration."""

    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2027, 1, 5, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, *, seconds: float = 0.0, hours: float = 0.0, days: float = 0.0) -> datetime:
        self.current = self.current + timedelta(seconds=seconds, hours=hours, days=days)
        return self.current


@dataclass
class SpyPerceiver:
    """Offline `Perceiver` port double that counts every model invocation."""

    observe_calls: list[tuple[Any, str]] = field(default_factory=list)
    leads_calls: int = 0

    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]:
        self.observe_calls.append((asset_or_url, ref_id))
        duration = asset_or_url.duration if isinstance(asset_or_url, MediaAsset) else 2.0
        end = min(duration, 1.5)
        return [
            Observation(
                asset_or_source_id=ref_id,
                interval=Interval(start=0.0, end=max(end, 0.5)),
                kind="speech",
                text="Recorded offline observation for public demo test.",
                producer="gemini:offline-spy",
            )
        ]

    def leads(self, observations: list[Observation]) -> list[Lead]:
        self.leads_calls += 1
        return []


@dataclass
class SpyInterpreter:
    """Offline `Interpreter` port double that counts every model invocation."""

    calls: list[EditOperation] = field(default_factory=list)

    def explain(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        self.calls.append(edit)
        ev_ids = edit.evidence_ids or [ev.id for ev in evidence[:1]] or ["ev-measured-1"]
        return Finding(
            id=f"interp-{len(self.calls)}",
            statement=f"Offline interpretation for {edit.kind.value}.",
            status=Status.SUPPORTED,
            evidence_ids=ev_ids,
            interpretation=True,
        )


@dataclass
class SpySkeptic:
    """Offline `Skeptic` port double that counts every model invocation."""

    calls: list[Finding] = field(default_factory=list)

    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        self.calls.append(finding)
        return finding


def make_video(
    path: Path,
    *,
    duration_s: float = 2.0,
    audio_duration_s: float | None = None,
    width: int = 160,
    height: int = 120,
    fps: int = 10,
    color: str = "navy",
) -> Path:
    """Generate a valid MP4 file offline using FFmpeg synthetic lavfi sources."""
    path.parent.mkdir(parents=True, exist_ok=True)
    aud_dur = duration_s if audio_duration_s is None else audio_duration_s
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=16000:duration={aud_dur}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "32k",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"FFmpeg failed generating {path}: {res.stderr}"
    return path


@pytest.fixture(scope="session")
def sample_videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Session-cached synthetic MP4 fixtures for fast offline acceptance tests."""
    root = tmp_path_factory.mktemp("t13_media")
    return {
        "short_2s": make_video(root / "short_2s.mp4", duration_s=2.0, color="navy"),
        "medium_3s": make_video(root / "medium_3s.mp4", duration_s=3.0, color="darkgreen"),
        "long_7s": make_video(root / "long_7s.mp4", duration_s=7.0, color="maroon"),
        "audio_overrun": make_video(
            root / "audio_overrun.mp4", duration_s=2.0, audio_duration_s=7.0, color="purple"
        ),
        "very_long_20m": make_video(
            root / "very_long_20m.mp4",
            duration_s=1200.0,
            audio_duration_s=1.0,
            width=16,
            height=16,
            fps=1,
            color="black",
        ),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_synthetic_report(
    montage_path: Path,
    sources: dict[str, Path],
    *,
    source_meta: dict[str, dict[str, Any]] | None = None,
    duration_s: float = 2.0,
    edits: list[EditOperation] | None = None,
) -> Report:
    """Build a valid contract `Report` referencing the given submission and corpus sources."""
    now = datetime(2027, 1, 5, 12, 0, 0, tzinfo=UTC)
    sub_sha = file_sha256(montage_path)
    submission = MediaAsset(
        id="sub-1",
        path=str(montage_path),
        duration=duration_s,
        sha256=sub_sha,
        has_audio=True,
    )
    ev = Evidence(
        id="ev-align-1",
        tier=Tier.MEASURED,
        producer="aligner",
        summary="Measured frame alignment for offline test.",
        created_at=now,
    )
    meta_map = source_meta or {}
    source_models: list[Source] = []
    first_source_id: str | None = None
    for sid in sources:
        if first_source_id is None:
            first_source_id = sid
        meta = meta_map.get(sid, {})
        source_models.append(
            Source(
                id=sid,
                connector=meta.get("connector", "corpus"),
                url=meta.get("url", f"https://commons.wikimedia.org/wiki/File:{sid}.mp4"),
                title=meta.get("title", f"Synthetic {sid}"),
                publisher=meta.get("author", "Synthetic Archive"),
                first_observed_at=now,
                licence=meta.get("licence", "Public domain"),
                asset_id=meta.get("asset_id", sid),
            )
        )

    correspondences: list[Correspondence] = []
    blocks: list[Block] = []
    if first_source_id is not None:
        corr = Correspondence(
            id="corr-1",
            source_id=first_source_id,
            modality=Modality.VISUAL,
            query=Interval(start=0.0, end=duration_s),
            reference=Interval(start=0.0, end=duration_s),
            score=0.95,
            evidence_ids=[ev.id],
        )
        correspondences.append(corr)
        blocks.append(
            Block(
                query=Interval(start=0.0, end=duration_s),
                source_id=first_source_id,
                reference=Interval(start=0.0, end=duration_s),
                correspondence_ids=[corr.id],
            )
        )
    else:
        blocks.append(Block(query=Interval(start=0.0, end=duration_s)))

    timeline = Timeline(
        submission_asset_id=submission.id,
        duration=duration_s,
        blocks=blocks,
        edits=edits or [],
    )
    finding = Finding(
        id="finding-1",
        statement="Matched against synthetic corpus source.",
        status=Status.SUPPORTED,
        evidence_ids=[ev.id],
    )
    return Report(
        investigation=Investigation(
            id="placeholder",
            submission=submission,
            state="complete",
            created_at=now,
        ),
        timeline=timeline,
        sources=source_models,
        correspondences=correspondences,
        evidence=[ev],
        findings=[finding],
        searched_scope=["indexed corpus (openly licensed)"],
        stop_reason="all_attributed",
    )


def parse_sse_events(text: str) -> list[tuple[str | None, LedgerEvent]]:
    """Parse an SSE stream body into `(event_id, LedgerEvent)` pairs."""
    parsed: list[tuple[str | None, LedgerEvent]] = []
    for raw_frame in text.split("\n\n"):
        frame = raw_frame.strip()
        if not frame or frame.startswith(":"):
            continue
        event_id: str | None = None
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("id:"):
                event_id = line[3:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            parsed.append((event_id, LedgerEvent.model_validate_json("\n".join(data_lines))))
    return parsed


@dataclass
class DockerStage:
    """Parsed instructions from the final build stage of a `Dockerfile`."""

    workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    entrypoint: list[str] | str | None = None
    cmd: list[str] | str | None = None
    instructions: list[tuple[str, str]] = field(default_factory=list)


def _logical_dockerfile_lines(text: str) -> list[str]:
    logical: list[str] = []
    buf = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("#") and buf:
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            logical.append(buf.strip())
            buf = ""
    if buf.strip():
        logical.append(buf.strip())
    return logical


def _parse_docker_arg(rest: str) -> list[str] | str:
    stripped = rest.strip()
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, list) and all(isinstance(x, str) for x in loaded):
                return loaded
        except json.JSONDecodeError:
            pass
    return stripped


def parse_final_dockerfile_stage(path: Path) -> DockerStage:
    """Parse `WORKDIR`, `ENV`, `ENTRYPOINT`, and `CMD` from the final `FROM` stage."""
    stage = DockerStage()
    for line in _logical_dockerfile_lines(path.read_text(encoding="utf-8")):
        parts = line.split(None, 1)
        if not parts:
            continue
        verb = parts[0].upper()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if verb == "FROM":
            stage = DockerStage()
            stage.instructions.append((verb, rest))
            continue
        stage.instructions.append((verb, rest))
        if verb == "WORKDIR":
            stage.workdir = rest
        elif verb == "ENV":
            tokens = shlex.split(rest)
            if tokens and "=" in tokens[0]:
                for tok in tokens:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        stage.env[k] = v
            elif len(tokens) >= 2:
                stage.env[tokens[0]] = rest.split(None, 1)[1].strip()
        elif verb == "ENTRYPOINT":
            stage.entrypoint = _parse_docker_arg(rest)
        elif verb == "CMD":
            stage.cmd = _parse_docker_arg(rest)
    return stage
