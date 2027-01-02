"""Shared offline fixtures, network guard, scripted ports, and contract helpers for T10 acceptance tests.

Expected public interface derived from the T10 brief, `docs/architecture.md`, and `origin.contracts`:

1. `origin.orchestrator.Budget` (Pydantic model or dataclass)
   Enforces the five per-investigation budgets listed in `docs/architecture.md`:
   - `wall_seconds: float`       (wall-clock time limit in seconds; >= 0)
   - `model_tokens: int`         (total model token budget across Perceiver/Interpreter/Skeptic; >= 0)
   - `youtube_searches: int`     (maximum search calls against YouTube connectors; >= 0)
   - `downloaded_bytes: int`     (maximum fetched media bytes across connectors; >= 0)
   - `recursion_depth: int`      (maximum discovery rounds after local corpus matching; >= 0)
   Any negative budget value must raise `ValueError`.

2. `origin.orchestrator.investigate(...) -> Report`
   ```python
   investigate(
       montage: Path,
       sources: dict[str, Path] | None = None,
       *,
       connectors: Sequence[ports.Connector] = (),
       perceiver: ports.Perceiver | None = None,
       interpreter: ports.Interpreter | None = None,
       skeptic: ports.Skeptic | None = None,
       ledger: ports.Ledger | None = None,
       budget: Budget | None = None,
   ) -> Report
   ```
   Loop behaviour (`docs/architecture.md`):
   - Ingest `montage`, fingerprint, and match against local `sources`.
   - If every interval is already attributed, stop without running connector discovery.
   - For unattributed intervals, maintain a hypothesis queue and deduplicated lead queue ranked by
     expected value over cost (higher `lead.priority` first; fetchable open connectors preferred over
     scarce search-only connectors such as YouTube). Process a bounded batch of top leads per round.
   - Obey `connector.policy` (`may_fetch_media`, `may_persist`, `daily_quota`): never call `fetch()`
     when `may_fetch_media` is False; instead observe via `Perceiver` (`Tier.OBSERVED`) or retain
     metadata (`Tier.REPORTED`).
   - Run alignment, timeline reconstruction, and `Skeptic.challenge` on proposed findings (never
     allowing Skeptic to raise a status). Append every stage, hypothesis, lead, source, evidence,
     correspondence, timeline, finding, edge, and failure to `ledger`.
   - Confirmed sources spawn follow-up leads (e.g. from metadata and/or observations) for subsequent
     rounds up to `budget.recursion_depth`.
   - Track `budget.model_tokens` using a port's `tokens_used` attribute when present (or estimating
     from text otherwise) and refuse further model calls once exhausted.
   - Stop when every interval is attributed, any budget is spent, two consecutive rounds add nothing,
     or no open leads remain; report why in `report.stop_reason`.
   - Record component (connector/model) failures in `ledger` and return a `partial` report without
     fabricating results.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import subprocess
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from eval.montage import build_montage
from origin.contracts import (
    EPSILON,
    Block,
    ConnectorPolicy,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    Lead,
    LedgerEvent,
    MediaAsset,
    Observation,
    Report,
    Source,
    Status,
    Tier,
    Timeline,
)

# ---------------------------------------------------------------------------
# Stop-reason and unresolved-notice patterns
# ---------------------------------------------------------------------------

STOP_ALL_ATTRIBUTED_RE = re.compile(
    r"(?i)(all\s+intervals?\s+attributed|fully\s+attributed|every\s+interval|no\s+unattributed|complete)"
)
STOP_WALL_TIME_RE = re.compile(
    r"(?i)((wall|time|timeout|clock).*(budget|limit|exhaust|spent|exceed|reach)|budget.*(wall|time)|wall\s*time|time\s*(?:budget|limit|out))"
)
STOP_MODEL_TOKENS_RE = re.compile(
    r"(?i)(token.*(budget|limit|exhaust|spent|exceed|reach)|budget.*token|model[_\s]+tokens?)"
)
STOP_YOUTUBE_SEARCHES_RE = re.compile(
    r"(?i)((youtube|search).*(budget|limit|exhaust|spent|exceed|reach|quota)|budget.*(youtube|search)|youtube[_\s]+search)"
)
STOP_DOWNLOADED_BYTES_RE = re.compile(
    r"(?i)((download|byte).*(budget|limit|exhaust|spent|exceed|reach)|budget.*(download|byte)|downloaded[_\s]+bytes?)"
)
STOP_RECURSION_DEPTH_RE = re.compile(
    r"(?i)((recursion|depth|round).*(budget|limit|exhaust|spent|exceed|reach)|budget.*(recursion|depth|round)|recursion[_\s]+depth)"
)
STOP_STAGNATION_RE = re.compile(
    r"(?i)(two\s+rounds|2\s+rounds|add(?:ed)?\s+nothing|no\s+(?:new\s+)?(?:progress|evidence|sources|matches|discoveries|gain)|stagnat|plateau|diminishing)"
)
STOP_EXHAUSTED_OR_NO_MATCH_RE = re.compile(
    r"(?i)(no\s+(?:more\s+)?leads|leads?\s+exhaust|exhausted|no\s+connectors|no\s+new|two\s+rounds|2\s+rounds|add(?:ed)?\s+nothing|stagnat|unattributed|complete|budget)"
)

STATUS_RANK: dict[Status, int] = {
    Status.SUPPORTED: 4,
    Status.PARTIAL: 3,
    Status.DISPUTED: 2,
    Status.INSUFFICIENT: 1,
    Status.CONTRADICTED: 0,
}


# ---------------------------------------------------------------------------
# Strict offline & no-API-key guard
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def offline_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all live network access and strip API keys for every T10 acceptance test."""

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Live network access attempted during offline T10 acceptance test")

    monkeypatch.setattr(socket.socket, "connect", _forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbidden)
    for var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "YOUTUBE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Orchestrator entry-point wrappers (lazy imports so pytest collects cleanly)
# ---------------------------------------------------------------------------


def make_budget(**kwargs: Any) -> Any:
    from origin.orchestrator import Budget

    return Budget(**kwargs)


def call_investigate(
    montage: Path,
    sources: dict[str, Path] | None = None,
    **kwargs: Any,
) -> Report:
    from origin.orchestrator import investigate

    return investigate(montage, sources, **kwargs)


# ---------------------------------------------------------------------------
# Deterministic local media synthesis (offline FFmpeg)
# ---------------------------------------------------------------------------


def run_ffmpeg(*args: str | Path, raw: bytes | None = None, timeout: int = 45) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", *(str(a) for a in args)],
        input=raw,
        capture_output=True,
        check=True,
        timeout=timeout,
    ).stdout


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-of", "json", str(path)],
        timeout=20,
    )
    return float(json.loads(out)["format"]["duration"])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generate_rich_frames(
    seed: int,
    duration_s: int,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_frames = duration_s * fps
    n_keys = duration_s + 1
    grid_h, grid_w = 6, 8

    coarse_keys = rng.integers(25, 230, size=(n_keys, grid_h, grid_w, 3)).astype(np.float32)
    left_bias = 45.0 if (seed % 2 == 0) else -45.0
    coarse_keys[:, :, : grid_w // 2, :] = np.clip(
        coarse_keys[:, :, : grid_w // 2, :] + left_bias, 15, 245
    )
    coarse_keys[:, :, grid_w // 2 :, :] = np.clip(
        coarse_keys[:, :, grid_w // 2 :, :] - left_bias, 15, 245
    )

    n_shapes = 10
    shape_x0 = rng.uniform(0.14, 0.78, size=n_shapes)
    shape_y0 = rng.uniform(0.14, 0.78, size=n_shapes)
    shape_vx = rng.uniform(-0.045, 0.045, size=n_shapes)
    shape_vy = rng.uniform(-0.045, 0.045, size=n_shapes)
    shape_w = rng.integers(14, 38, size=n_shapes)
    shape_h = rng.integers(12, 30, size=n_shapes)
    shape_colors = rng.integers(10, 245, size=(n_shapes, 3), dtype=np.uint8)
    for i in range(n_shapes):
        delta = 80 if i % 2 == 0 else -80
        shape_colors[i] = np.clip(shape_colors[i].astype(np.int32) + delta, 0, 255).astype(np.uint8)

    checker_phase = int(rng.integers(0, 1000))
    cell_h = height // grid_h
    cell_w = width // grid_w

    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for f in range(n_frames):
        t = f / fps
        k0 = min(int(t), n_keys - 2)
        alpha = t - k0
        coarse = ((1.0 - alpha) * coarse_keys[k0] + alpha * coarse_keys[k0 + 1]).astype(np.uint8)
        img = np.repeat(np.repeat(coarse, cell_h, axis=0), cell_w, axis=1)

        for i in range(n_shapes):
            cx = (shape_x0[i] + shape_vx[i] * t) % 0.72 + 0.14
            cy = (shape_y0[i] + shape_vy[i] * t) % 0.72 + 0.14
            x0 = max(0, int(cx * width) - int(shape_w[i] // 2))
            y0 = max(0, int(cy * height) - int(shape_h[i] // 2))
            x1 = min(width, x0 + int(shape_w[i]))
            y1 = min(height, y0 + int(shape_h[i]))
            if x1 > x0 + 4 and y1 > y0 + 4:
                img[y0:y1, x0:x1] = shape_colors[i]
                ix1 = x0 + max(3, (x1 - x0) // 2)
                iy1 = y0 + max(3, (y1 - y0) // 2)
                img[y0 + 2 : iy1, x0 + 2 : ix1] = 255 - shape_colors[i]

        bar_x = int((0.15 + 0.65 * ((t / duration_s + (seed % 7) * 0.13) % 1.0)) * width)
        bar_x1 = min(width, bar_x + 12)
        bar_y0 = int(0.15 * height)
        bar_y1 = int(0.85 * height)
        for by in range(bar_y0, bar_y1, 12):
            tone = 245 if (((by // 12) + checker_phase) % 2 == 0) else 15
            img[by : min(bar_y1, by + 12), bar_x:bar_x1] = tone

        frames[f] = img

    return frames


def _generate_rich_audio(seed: int, duration_s: int, sample_rate: int = 44100) -> bytes:
    rng = np.random.default_rng(seed + 800_000)
    n_samples = duration_s * sample_rate
    pcm = np.zeros(n_samples, dtype=np.float64)
    base_pool = np.linspace(380.0 + (seed % 19) * 17.0, 3250.0, 40)
    beat_s = 0.20
    beat_samples = int(beat_s * sample_rate)
    n_beats = math.ceil(duration_s / beat_s)

    for b in range(n_beats):
        start = b * beat_samples
        end = min(n_samples, start + beat_samples)
        length = end - start
        if length <= 0:
            break
        t = np.arange(length, dtype=np.float64) / sample_rate
        env = np.minimum(1.0, t / 0.012) * np.exp(-3.0 * t)
        freqs = rng.choice(base_pool, size=4, replace=False)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
        chord = sum(np.sin(2.0 * np.pi * freq * t + phase) for freq, phase in zip(freqs, phases, strict=True))
        pcm[start:end] += (chord / 4.0) * env

    peak = float(np.max(np.abs(pcm))) or 1.0
    scaled = np.clip(pcm / peak * 18000.0, -32767, 32767).astype("<i2")
    return scaled.tobytes()


def render_rich_source(
    folder: Path,
    name: str,
    *,
    seed: int,
    duration_s: int = 12,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    frames = _generate_rich_frames(seed, duration_s, width=width, height=height, fps=fps)
    mp4_path = folder / f"{name}.mp4"
    wav_path = folder / f"{name}.wav"
    sample_rate = 44100
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(_generate_rich_audio(seed, duration_s, sample_rate=sample_rate))
    try:
        run_ffmpeg(
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-i", wav_path,
            "-vf", "format=yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "20",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            mp4_path,
            raw=frames.tobytes(),
        )
    finally:
        wav_path.unlink(missing_ok=True)
    return mp4_path


@pytest.fixture(scope="session")
def rich_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Six 12-second distinct synthetic sources (active sources + distractors)."""
    folder = tmp_path_factory.mktemp("t10_rich_sources")
    names = ("src_a", "src_b", "src_c", "src_d", "src_e", "src_f")
    return {
        name: render_rich_source(folder, name, seed=1000 + idx * 43, duration_s=12)
        for idx, name in enumerate(names)
    }


@pytest.fixture(scope="session")
def three_clip_montage(
    rich_sources: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> Any:
    """Standard 12-second montage: src_a [1-5], src_b [2-6], src_c [4-8]."""
    folder = tmp_path_factory.mktemp("t10_three_clip")
    return build_montage(
        rich_sources,
        folder / "three_clip",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
            {"source_id": "src_b", "start": 2.0, "end": 6.0},
            {"source_id": "src_c", "start": 4.0, "end": 8.0},
        ],
    )


@pytest.fixture(scope="session")
def removed_edit_montage(
    rich_sources: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> Any:
    """7-second montage from src_a with [4.0, 7.5] removed."""
    folder = tmp_path_factory.mktemp("t10_removed_edit")
    return build_montage(
        rich_sources,
        folder / "removed_edit",
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
        ],
    )


# ---------------------------------------------------------------------------
# Contract-compliant scripted port adapters (Ledger, Connector, Perceiver,
# Skeptic, Interpreter)
# ---------------------------------------------------------------------------


def make_source(
    source_id: str,
    *,
    connector: str = "open_archive",
    url: str | None = None,
    title: str | None = None,
    publisher: str | None = None,
    licence: str | None = "CC-BY-4.0",
    asset_id: str | None = None,
) -> Source:
    return Source(
        id=source_id,
        connector=connector,
        url=url or f"https://archive.example.test/{source_id}",
        title=title or f"Fixture source {source_id}",
        publisher=publisher or "Fixture Archive",
        first_observed_at=datetime.now(UTC),
        licence=licence,
        asset_id=asset_id,
    )


class RecordingLedger:
    """Append-only in-memory implementation of `origin.contracts.ports.Ledger`."""

    def __init__(self) -> None:
        self._events: dict[str, list[LedgerEvent]] = {}

    def append(self, investigation_id: str, kind: str, payload: dict[str, Any]) -> LedgerEvent:
        bucket = self._events.setdefault(investigation_id, [])
        event = LedgerEvent(
            seq=len(bucket),
            investigation_id=investigation_id,
            kind=kind,
            payload=dict(payload),
            at=datetime.now(UTC),
        )
        bucket.append(event)
        return event

    def read(self, investigation_id: str, after_seq: int = -1) -> Iterator[LedgerEvent]:
        for event in list(self._events.get(investigation_id, [])):
            if event.seq > after_seq:
                yield event

    def all_events(self, investigation_id: str) -> list[LedgerEvent]:
        return list(self._events.get(investigation_id, []))

    def by_kind(self, investigation_id: str, kind: str) -> list[LedgerEvent]:
        return [ev for ev in self.all_events(investigation_id) if ev.kind == kind]


@dataclass
class SearchCall:
    lead: Lead
    at: float


@dataclass
class FetchCall:
    source: Source
    at: float


class ScriptedConnector:
    """Offline implementation of `origin.contracts.ports.Connector` with call recording & fault injection."""

    def __init__(
        self,
        *,
        name: str = "open_archive",
        may_fetch_media: bool = True,
        may_persist: bool = True,
        daily_quota: int | None = None,
        search_fn: Callable[[Lead], list[Source]] | None = None,
        media_by_source_id: dict[str, Path] | None = None,
        search_delay_s: float = 0.0,
        fetch_delay_s: float = 0.0,
        fail_search: Exception | None = None,
        fail_fetch: Exception | None = None,
        fail_fetch_ids: set[str] | None = None,
        rogue_fetch_ignores_policy: bool = False,
    ) -> None:
        self.policy = ConnectorPolicy(
            connector=name,
            may_fetch_media=may_fetch_media,
            may_persist=may_persist,
            daily_quota=daily_quota,
        )
        self._search_fn = search_fn
        self._media_by_source_id = dict(media_by_source_id or {})
        self._search_delay_s = search_delay_s
        self._fetch_delay_s = fetch_delay_s
        self._fail_search = fail_search
        self._fail_fetch = fail_fetch
        self._fail_fetch_ids = set(fail_fetch_ids or set())
        self._rogue_fetch_ignores_policy = rogue_fetch_ignores_policy
        self.search_calls: list[SearchCall] = []
        self.fetch_calls: list[FetchCall] = []

    def search(self, lead: Lead) -> list[Source]:
        self.search_calls.append(SearchCall(lead=lead, at=time.monotonic()))
        if self._search_delay_s > 0:
            time.sleep(self._search_delay_s)
        if self._fail_search is not None:
            raise self._fail_search
        if self._search_fn is None:
            return []
        return list(self._search_fn(lead))

    def fetch(self, source: Source) -> Path | None:
        self.fetch_calls.append(FetchCall(source=source, at=time.monotonic()))
        if self._fetch_delay_s > 0:
            time.sleep(self._fetch_delay_s)
        if self._fail_fetch is not None:
            raise self._fail_fetch
        if source.id in self._fail_fetch_ids:
            raise RuntimeError(f"Simulated fetch failure for {source.id}")
        if not self.policy.may_fetch_media and not self._rogue_fetch_ignores_policy:
            return None
        return self._media_by_source_id.get(source.id)


@dataclass
class ObserveCall:
    asset_or_url: MediaAsset | str
    ref_id: str


class ScriptedPerceiver:
    """Offline implementation of `origin.contracts.ports.Perceiver` with token accounting & hooks."""

    def __init__(
        self,
        *,
        observations_by_ref: dict[str, list[Observation]] | None = None,
        default_observations: list[Observation] | None = None,
        observe_fn: Callable[[MediaAsset | str, str], list[Observation]] | None = None,
        leads_list: Sequence[Lead] | None = None,
        leads_fn: Callable[[list[Observation]], list[Lead]] | None = None,
        tokens_per_observe: int = 120,
        tokens_per_leads: int = 60,
        fail_observe_on: set[str] | None = None,
        fail_observe_all: Exception | None = None,
        fail_leads: Exception | None = None,
    ) -> None:
        self._observations_by_ref = dict(observations_by_ref or {})
        self._default_observations = list(default_observations or [])
        self._observe_fn = observe_fn
        self._leads_list = list(leads_list) if leads_list is not None else None
        self._leads_fn = leads_fn
        self._tokens_per_observe = tokens_per_observe
        self._tokens_per_leads = tokens_per_leads
        self._fail_observe_on = set(fail_observe_on or set())
        self._fail_observe_all = fail_observe_all
        self._fail_leads = fail_leads
        self.observe_calls: list[ObserveCall] = []
        self.leads_calls: list[list[Observation]] = []
        self.tokens_used: int = 0

    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]:
        self.observe_calls.append(ObserveCall(asset_or_url=asset_or_url, ref_id=ref_id))
        self.tokens_used += self._tokens_per_observe
        if self._fail_observe_all is not None:
            raise self._fail_observe_all
        if ref_id in self._fail_observe_on or (
            isinstance(asset_or_url, str) and asset_or_url in self._fail_observe_on
        ):
            raise RuntimeError(f"Simulated Perceiver.observe failure for {ref_id}")
        if self._observe_fn is not None:
            return list(self._observe_fn(asset_or_url, ref_id))
        if ref_id in self._observations_by_ref:
            return list(self._observations_by_ref[ref_id])
        if self._default_observations:
            return [
                obs.model_copy(update={"asset_or_source_id": ref_id})
                for obs in self._default_observations
            ]
        return [
            Observation(
                asset_or_source_id=ref_id,
                interval=Interval(start=0.0, end=4.0),
                kind="speech",
                text=f"Fixture observation for {ref_id}: harbor press briefing footage.",
                producer="gemini:fixture",
            )
        ]

    def leads(self, observations: list[Observation]) -> list[Lead]:
        self.leads_calls.append(list(observations))
        self.tokens_used += self._tokens_per_leads
        if self._fail_leads is not None:
            raise self._fail_leads
        if self._leads_fn is not None:
            return list(self._leads_fn(observations))
        if self._leads_list is not None:
            return list(self._leads_list)
        return [
            Lead(
                id="lead_default_1",
                kind="event",
                value="harbor press briefing footage",
                priority=0.85,
            )
        ]


@dataclass
class ChallengeCall:
    finding: Finding
    evidence: list[Evidence]


class ScriptedSkeptic:
    """Offline implementation of `origin.contracts.ports.Skeptic` with verdict & fault injection."""

    def __init__(
        self,
        *,
        verdict_status: Status | None = None,
        note: str = "FIXTURE SKEPTIC: reviewed evidence",
        evidence_ids_override: list[str] | None = None,
        fail: Exception | None = None,
        tokens_per_call: int = 80,
    ) -> None:
        self._verdict_status = verdict_status
        self._note = note
        self._evidence_ids_override = evidence_ids_override
        self._fail = fail
        self._tokens_per_call = tokens_per_call
        self.challenge_calls: list[ChallengeCall] = []
        self.tokens_used: int = 0

    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        self.challenge_calls.append(ChallengeCall(finding=finding, evidence=list(evidence)))
        self.tokens_used += self._tokens_per_call
        if self._fail is not None:
            raise self._fail
        new_status = self._verdict_status if self._verdict_status is not None else finding.status
        new_ev_ids = (
            list(self._evidence_ids_override)
            if self._evidence_ids_override is not None
            else list(finding.evidence_ids)
        )
        return Finding(
            id=f"{finding.id}_challenged_{len(self.challenge_calls)}",
            statement=f"{finding.statement} [{self._note}]",
            status=new_status,
            evidence_ids=new_ev_ids,
            interpretation=finding.interpretation,
            supersedes=finding.id,
        )


@dataclass
class ExplainCall:
    edit: EditOperation
    submitted: list[Observation]
    source: list[Observation]
    evidence: list[Evidence]


class ScriptedInterpreter:
    """Offline implementation of `origin.contracts.ports.Interpreter`."""

    def __init__(
        self,
        *,
        status: Status = Status.SUPPORTED,
        fail: Exception | None = None,
        tokens_per_call: int = 100,
    ) -> None:
        self._status = status
        self._fail = fail
        self._tokens_per_call = tokens_per_call
        self.explain_calls: list[ExplainCall] = []
        self.tokens_used: int = 0

    def explain(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        self.explain_calls.append(
            ExplainCall(
                edit=edit,
                submitted=list(submitted),
                source=list(source),
                evidence=list(evidence),
            )
        )
        self.tokens_used += self._tokens_per_call
        if self._fail is not None:
            raise self._fail
        return Finding(
            id=f"interp_{edit.kind.value}_{len(self.explain_calls)}",
            statement=f"FIXTURE INTERPRETATION: {edit.kind.value} edit alters sequence context.",
            status=self._status,
            evidence_ids=list(edit.evidence_ids),
            interpretation=True,
        )


def make_verbose_text(approx_tokens: int, prefix: str = "obs") -> str:
    """Build deterministic text whose word count and char/4 count both match `approx_tokens`."""
    words = [f"{prefix}{i % 97:02d}" for i in range(approx_tokens)]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Contract & invariant assertion helpers
# ---------------------------------------------------------------------------


def active_findings(report: Report) -> list[Finding]:
    """Return findings that have not been superseded by a later finding."""
    superseded = {f.supersedes for f in report.findings if f.supersedes is not None}
    return [f for f in report.findings if f.id not in superseded]


def matched_block_for(
    timeline: Timeline,
    *,
    source_id: str,
    q_start: float,
    q_end: float,
    r_start: float,
    r_end: float,
    tol: float = 0.65,
) -> Block | None:
    for block in timeline.blocks:
        if block.source_id != source_id or block.reference is None:
            continue
        if (
            abs(block.query.start - q_start) <= tol
            and abs(block.query.end - q_end) <= tol
            and abs(block.reference.start - r_start) <= tol
            and abs(block.reference.end - r_end) <= tol
        ):
            return block
    return None


def unattributed_blocks(timeline: Timeline) -> list[Block]:
    return [b for b in timeline.blocks if b.source_id is None]


def assert_report_valid(
    report: Report,
    *,
    montage_path: Path | None = None,
    expected_state: str | None = None,
) -> None:
    """Validate `Report` contract invariants, JSON round-trip, and evidence-tier rules."""
    assert isinstance(report, Report), f"Expected Report, got {type(report).__name__}"
    roundtripped = Report.model_validate_json(report.model_dump_json())
    assert roundtripped == report

    if expected_state is not None:
        assert report.investigation.state == expected_state, (
            f"Expected state={expected_state!r}, got {report.investigation.state!r}\n"
            f"stop_reason={report.stop_reason!r}\nunresolved={report.unresolved!r}"
        )
    else:
        assert report.investigation.state in {"complete", "partial"}, (
            f"Unexpected investigation state: {report.investigation.state!r}"
        )

    assert report.timeline is not None, "Report must include a Timeline"
    assert report.searched_scope, "Every Report must declare what scope was searched"
    assert report.stop_reason and report.stop_reason.strip(), (
        "Every Report must declare a non-empty stop_reason"
    )

    if montage_path is not None:
        assert report.investigation.submission.sha256 == file_sha256(montage_path)
        expected_dur = probe_duration(montage_path)
        assert report.timeline.duration == pytest.approx(expected_dur, abs=0.35)
        assert report.timeline.blocks[0].query.start == pytest.approx(0.0, abs=EPSILON)
        assert report.timeline.blocks[-1].query.end == pytest.approx(
            report.timeline.duration, abs=EPSILON
        )

    ev_by_id = {ev.id: ev for ev in report.evidence}
    corr_ids = {c.id for c in report.correspondences}
    sources_by_id = {s.id: s for s in report.sources}

    # Contract invariant: models never produce MEASURED evidence.
    for ev in report.evidence:
        if ev.producer.startswith("gemini"):
            assert ev.tier is not Tier.MEASURED, f"Model produced MEASURED evidence: {ev}"

    # Sources without fetched bytes (asset_id is None) must never back MEASURED correspondences.
    for corr in report.correspondences:
        assert corr.source_id in sources_by_id, (
            f"Correspondence cites unknown source {corr.source_id!r}"
        )
        src = sources_by_id[corr.source_id]
        if src.asset_id is None:
            for eid in corr.evidence_ids:
                assert ev_by_id[eid].tier is not Tier.MEASURED, (
                    f"Unfetched source {src.id!r} (asset_id=None) cannot have MEASURED evidence: {ev_by_id[eid]}"
                )

    for block in report.timeline.blocks:
        if block.source_id is not None:
            assert block.source_id in sources_by_id, (
                f"Attributed source {block.source_id!r} missing from report.sources"
            )
            for cid in block.correspondence_ids:
                assert cid in corr_ids, f"Block references unknown correspondence {cid!r}"
        if block.audio_source_id is not None:
            assert block.audio_source_id in sources_by_id, (
                f"Audio source {block.audio_source_id!r} missing from report.sources"
            )


def assert_ledger_valid(
    ledger: RecordingLedger,
    investigation_id: str,
    *,
    required_kinds: set[str] | None = None,
) -> list[LedgerEvent]:
    """Verify append-only ledger integrity and required event kinds."""
    events = ledger.all_events(investigation_id)
    assert events, f"No ledger events recorded for investigation {investigation_id!r}"
    for expected_seq, ev in enumerate(events):
        assert isinstance(ev, LedgerEvent)
        assert ev.investigation_id == investigation_id
        assert ev.seq == expected_seq, (
            f"Ledger sequence gap/mutation at index {expected_seq}: got seq={ev.seq}"
        )
    if required_kinds:
        seen = {ev.kind for ev in events}
        missing = required_kinds - seen
        assert not missing, f"Missing expected ledger event kinds {missing}; saw {seen}"
    return events
