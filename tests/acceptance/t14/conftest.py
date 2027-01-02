"""Shared offline fixtures, network guard, and contract helpers for T14 acceptance tests.

Expected public interface derived from the T14 brief and `origin.contracts`:
1. `origin.orchestrator.decompile(montage, sources, *, perceiver=None, interpreter=None, skeptic=None) -> Report`
   - When `perceiver`, `interpreter`, `skeptic` (implementing `origin.contracts.ports.Perceiver`,
     `Interpreter`, `Skeptic`) are supplied, `decompile` uses them after deterministic decompilation
     without requiring an API key or network access.
   - When perception ports are omitted and `GEMINI_API_KEY` is set, `decompile` wires live Gemini
     implementations using the models configured in env / `.env.example`.
   - When `GEMINI_API_KEY` is absent/empty (and no ports are supplied), or when any perception
     component fails, `decompile` still returns a valid `Report` containing the measured timeline
     and edits, and records that the edit was not interpreted.
2. CLI: `python -m origin.orchestrator decompile <montage>` prints the JSON `Report` to stdout.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import subprocess
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from origin.contracts import EPSILON, EditKind, EditOperation, Finding, Report, Status, Tier

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"

UNINTERPRETED_PATTERN = re.compile(
    r"(?i)("
    r"not\s+(?:be(?:en)?\s+)?interpret\w*"
    r"|uninterpreted"
    r"|could\s+not\s+(?:be\s+)?interpret\w*"
    r"|unable\s+to\s+interpret\w*"
    r"|without\s+interpret\w*"
    r"|interpret\w*\s+(?:was\s+|were\s+)?(?:skipped|failed|unavailable|disabled|omitted|not\s+run)"
    r"|skip\w*\s+interpret\w*"
    r"|fail\w*\s+to\s+interpret\w*"
    r")"
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live: live Gemini API test (skipped without GEMINI_API_KEY; skips on HTTP 429/503)",
    )


@pytest.fixture(autouse=True)
def offline_guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all live network access and clear LLM API keys for every non-live test."""
    if request.node.get_closest_marker("live") is not None:
        return

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Live network access attempted during offline T14 acceptance test")

    monkeypatch.setattr(socket.socket, "connect", _forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbidden)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def parse_env_example(path: Path = ENV_EXAMPLE_PATH) -> dict[str, str]:
    """Read key=value defaults from `.env.example` without hardcoding model IDs."""
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip()
    return values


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
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        timeout=20,
    )
    info = json.loads(out).get("format", {})
    return float(info.get("duration", 0.0))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_rich_frames(
    seed: int,
    duration_s: int,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
) -> np.ndarray:
    """Synthesize distinct, smoothly evolving, high-contrast visual frames for deterministic alignment."""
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
    """Synthesize distinct multi-tone percussive chords for deterministic audio landmarking."""
    rng = np.random.default_rng(seed + 700_000)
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
    """Render a deterministic MP4 with rich visuals and distinct multi-tone audio."""
    folder.mkdir(parents=True, exist_ok=True)
    frames = generate_rich_frames(seed, duration_s, width=width, height=height, fps=fps)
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
    """Five 12-second synthetic sources (three active candidates + two distractors)."""
    folder = tmp_path_factory.mktemp("t14_rich_sources")
    names = ("src_a", "src_b", "src_c", "src_d", "src_e")
    return {
        name: render_rich_source(folder, name, seed=1400 + idx * 41, duration_s=12)
        for idx, name in enumerate(names)
    }


def active_findings(report: Report) -> list[Finding]:
    """Return findings that have not been superseded by a later finding."""
    superseded = {f.supersedes for f in report.findings if f.supersedes is not None}
    return [f for f in report.findings if f.id not in superseded]


def assert_report_valid(
    report: Report,
    *,
    montage_path: Path | None = None,
    allowed_sources: set[str] | None = None,
) -> None:
    """Validate `Report` contract invariants, JSON round-tripping, and evidence tier rules."""
    assert isinstance(report, Report), f"Expected Report, got {type(report).__name__}"
    roundtripped = Report.model_validate_json(report.model_dump_json())
    assert roundtripped == report

    assert report.investigation.state in {"complete", "partial"}, (
        f"Expected complete or partial report, got state={report.investigation.state!r}"
    )
    assert report.timeline is not None, "Report must include a reconstructed Timeline"
    assert report.searched_scope, "Report must declare what scope was searched"

    if montage_path is not None:
        assert report.investigation.submission.sha256 == file_sha256(montage_path)
        expected_dur = probe_duration(montage_path)
        assert report.timeline.duration == pytest.approx(expected_dur, abs=0.35)
        assert report.timeline.blocks[0].query.start == pytest.approx(0.0, abs=EPSILON)
        assert report.timeline.blocks[-1].query.end == pytest.approx(report.timeline.duration, abs=EPSILON)

    ev_by_id = {ev.id: ev for ev in report.evidence}
    corr_ids = {c.id for c in report.correspondences}
    source_ids = {s.id for s in report.sources}

    # Models never produce MEASURED evidence.
    for ev in report.evidence:
        if ev.producer.startswith("gemini"):
            assert ev.tier is not Tier.MEASURED, f"Model produced MEASURED evidence: {ev}"

    for corr in report.correspondences:
        if allowed_sources is not None:
            assert corr.source_id in allowed_sources, (
                f"Correspondence cited unindexed source {corr.source_id!r}"
            )
        for eid in corr.evidence_ids:
            assert eid in ev_by_id
            assert ev_by_id[eid].tier is Tier.MEASURED
            assert not ev_by_id[eid].producer.startswith("gemini")

    for block in report.timeline.blocks:
        if block.source_id is not None:
            if allowed_sources is not None:
                assert block.source_id in allowed_sources
            assert block.source_id in source_ids
            for cid in block.correspondence_ids:
                assert cid in corr_ids
        if block.audio_source_id is not None:
            if allowed_sources is not None:
                assert block.audio_source_id in allowed_sources
            assert block.audio_source_id in source_ids


def find_measured_edits(
    report: Report,
    kind: EditKind,
    *,
    source_id: str | None = None,
) -> list[EditOperation]:
    assert report.timeline is not None
    ev_by_id = {ev.id: ev for ev in report.evidence}
    matches: list[EditOperation] = []
    for op in report.timeline.edits:
        if op.kind is not kind:
            continue
        if source_id is not None and op.source_id != source_id:
            continue
        assert op.evidence_ids, f"EditOperation {op} has no evidence_ids"
        assert all(
            eid in ev_by_id
            and ev_by_id[eid].tier is Tier.MEASURED
            and not ev_by_id[eid].producer.startswith("gemini")
            for eid in op.evidence_ids
        ), f"Measured edit {op} must cite only non-gemini MEASURED evidence"
        matches.append(op)
    return matches


def findings_citing_edit(report: Report, edit: EditOperation) -> list[Finding]:
    """Return active interpretation findings that cite at least one evidence ID of `edit`."""
    edit_ev = set(edit.evidence_ids)
    return [
        f
        for f in active_findings(report)
        if f.interpretation is True and (set(f.evidence_ids) & edit_ev)
    ]


def assert_cites_measured_edit(finding: Finding, edit: EditOperation, report: Report) -> None:
    """Verify an interpretation finding properly cites measured evidence from `edit`."""
    assert finding.interpretation is True, f"Model explanation must set interpretation=True: {finding}"
    assert finding.statement.strip(), f"Finding statement must be non-empty: {finding}"
    ev_by_id = {ev.id: ev for ev in report.evidence}
    shared = set(finding.evidence_ids) & set(edit.evidence_ids)
    assert shared, (
        f"Interpretation finding {finding.id!r} does not cite measured edit evidence "
        f"{edit.evidence_ids!r}; cited {finding.evidence_ids!r}"
    )
    for eid in shared:
        ev = ev_by_id[eid]
        assert ev.tier is Tier.MEASURED, f"Cited edit evidence {eid!r} is not MEASURED: {ev}"
        assert not ev.producer.startswith("gemini"), f"Measured edit evidence came from Gemini: {ev}"


def assert_says_not_interpreted(
    report: Report,
    *,
    edit: EditOperation | None = None,
) -> None:
    """Verify the report explicitly communicates that the edit was not interpreted."""
    notices: list[str] = list(report.unresolved)
    for finding in active_findings(report):
        if finding.interpretation is False and finding.status is Status.INSUFFICIENT:
            notices.append(finding.statement)

    assert any(UNINTERPRETED_PATTERN.search(text) for text in notices), (
        "Report must state that the edit was not interpreted (in `report.unresolved` or a "
        f"non-interpretation INSUFFICIENT finding).\n"
        f"unresolved={report.unresolved!r}\n"
        f"findings={report.findings!r}\n"
        f"stop_reason={report.stop_reason!r}"
    )

    if edit is not None:
        assert not findings_citing_edit(report, edit), (
            f"Uninterpreted edit {edit} must not have a fabricated interpretation finding: "
            f"{findings_citing_edit(report, edit)}"
        )
