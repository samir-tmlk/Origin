"""Shared offline fixtures, labelled recorded port doubles, and API contract helpers for T11.

All media clips are synthesized locally with FFmpeg; no external network access or API keys are used.
Tests exercise T11 solely through the documented HTTP API (`origin.api:create_app`), `origin.contracts`,
`origin.contracts.ports`, `origin.ledger.fold_report`, `eval.montage`, `demo/`, and `web/`.

Expected `origin.api:create_app` extensions for T11 (backward-compatible with T06):
- Existing kwargs (`data_dir`, `ledger`, `media_dir`, `policies`, `max_upload_bytes`, `fixture_mode`,
  `sse_idle_seconds`) keep their T06 semantics: `fixture_mode=True` replays fixtures with
  `X-Origin-Fixture: true`; `fixture_mode=False` with no corpus/pipeline still returns `503` without
  `X-Origin-Fixture`.
- `POST /investigations` additionally accepts an optional short text field `claim` (<= 500 chars,
  strictly untrusted data, never instructions) alongside `file` or `url`, still rejecting any other
  unknown fields, and forwards `claim` to the investigation pipeline when supported.
- When `fixture_mode=False` and `corpus_dir` (and optional `manifest_path`) or `pipeline` is supplied,
  `create_app` runs the real investigation pipeline (using T10 if merged, otherwise T14
  `origin.orchestrator.decompile`), writes real `LedgerEvent`s to the SQLite ledger (no `fixture: true`,
  no `X-Origin-Fixture` header), enriches `Source` credit/licence metadata from the manifest, serves
  submission and allowed corpus media via `GET /investigations/{id}/media/{asset_id}`, and optionally
  accepts `perceiver`, `interpreter`, `skeptic` (`origin.contracts.ports`) for offline recorded runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from origin.contracts import (
    EPSILON,
    Block,
    EditKind,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    Investigation,
    Lead,
    LedgerEvent,
    MediaAsset,
    Observation,
    Report,
    Status,
    Tier,
    Timeline,
)
from origin.ledger import fold_report

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
DEMO_DIR = REPO_ROOT / "demo"
WEB_DIR = REPO_ROOT / "web"

RECORDED_PRODUCER = "gemini:recorded-fixture"

CORPUS_METADATA: dict[str, dict[str, str]] = {
    "demo_a": {
        "title": "Senate Transit Hearing - Opening Statement",
        "author": "United States Senate",
        "licence": "Public domain",
        "page_url": "https://commons.wikimedia.org/wiki/File:Demo_A_Synthetic.mp4",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Demo_A_Synthetic.mp4",
        "kind": "hearing",
        "lookalike_group": "transit-hearing",
    },
    "demo_b": {
        "title": "Municipal Budget Briefing - Fare Policy",
        "author": "City Clerk Archive",
        "licence": "CC0 1.0",
        "page_url": "https://archive.org/details/demo-b-synthetic",
        "url": "https://archive.org/download/demo-b-synthetic/demo_b.mp4",
        "kind": "briefing",
        "lookalike_group": "budget-briefing",
    },
    "demo_c": {
        "title": "Port Authority Press Conference",
        "author": "Regional Media Commons",
        "licence": "CC BY 4.0",
        "page_url": "https://commons.wikimedia.org/wiki/File:Demo_C_Synthetic.mp4",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Demo_C_Synthetic.mp4",
        "kind": "speech",
        "lookalike_group": "port-press",
    },
    "demo_d": {
        "title": "NASA Orbital Operations Update",
        "author": "NASA Johnson",
        "licence": "Public domain",
        "page_url": "https://commons.wikimedia.org/wiki/File:Demo_D_Synthetic.mp4",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Demo_D_Synthetic.mp4",
        "kind": "interview",
        "lookalike_group": "orbital-ops",
    },
    "distractor_1": {
        "title": "Senate Transit Hearing - Afternoon Session",
        "author": "United States Senate",
        "licence": "Public domain",
        "page_url": "https://commons.wikimedia.org/wiki/File:Distractor_1_Synthetic.mp4",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Distractor_1_Synthetic.mp4",
        "kind": "hearing",
        "lookalike_group": "transit-hearing",
    },
    "distractor_2": {
        "title": "Municipal Budget Briefing - Parks Department",
        "author": "City Clerk Archive",
        "licence": "CC0 1.0",
        "page_url": "https://archive.org/details/distractor-2-synthetic",
        "url": "https://archive.org/download/distractor-2-synthetic/distractor_2.mp4",
        "kind": "briefing",
        "lookalike_group": "budget-briefing",
    },
    "distractor_3": {
        "title": "NASA Ground Control Summary",
        "author": "NASA Johnson",
        "licence": "Public domain",
        "page_url": "https://commons.wikimedia.org/wiki/File:Distractor_3_Synthetic.mp4",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Distractor_3_Synthetic.mp4",
        "kind": "interview",
        "lookalike_group": "orbital-ops",
    },
}

DISTRACTOR_IDS = frozenset({"distractor_1", "distractor_2", "distractor_3"})


@pytest.fixture(autouse=True)
def _strip_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every T11 acceptance test strictly offline and independent of live API keys."""
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ORIGIN_MODEL_PERCEPTION",
        "ORIGIN_MODEL_REASONING",
    ):
        monkeypatch.delenv(name, raising=False)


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
    """Synthesize smoothly evolving, horizontally asymmetric, corner-rich frames."""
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
        for by in range(int(0.15 * height), int(0.85 * height), 12):
            tone = 245 if (((by // 12) + checker_phase) % 2 == 0) else 15
            img[by : min(int(0.85 * height), by + 12), bar_x:bar_x1] = tone

        frames[f] = img

    return frames


def _generate_rich_audio(seed: int, duration_s: int, sample_rate: int = 44100) -> bytes:
    """Synthesize distinct time-varying multi-tone chords for landmark audio hashing."""
    rng = np.random.default_rng(seed + 910_000)
    n_samples = duration_s * sample_rate
    pcm = np.zeros(n_samples, dtype=np.float64)
    base_pool = np.linspace(380.0 + (seed % 19) * 17.0, 3250.0, 40)
    beat_s = 0.20
    beat_samples = int(beat_s * sample_rate)

    for b in range(math.ceil(duration_s / beat_s)):
        start = b * beat_samples
        end = min(n_samples, start + beat_samples)
        length = end - start
        if length <= 0:
            break
        t = np.arange(length, dtype=np.float64) / sample_rate
        env = np.minimum(1.0, t / 0.012) * np.exp(-3.0 * t)
        freqs = rng.choice(base_pool, size=4, replace=False)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
        chord = sum(np.sin(2.0 * np.pi * f * t + p) for f, p in zip(freqs, phases, strict=True))
        pcm[start:end] += (chord / 4.0) * env

    peak = float(np.max(np.abs(pcm))) or 1.0
    return np.clip(pcm / peak * 18000.0, -32767, 32767).astype("<i2").tobytes()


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
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        stream.writeframes(_generate_rich_audio(seed, duration_s, sample_rate=44100))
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


def write_corpus_manifest(sources: dict[str, Path], dest: Path) -> Path:
    """Write a corpus manifest JSON matching the `corpus/manifest.json` schema."""
    videos = []
    for sid, path in sources.items():
        meta = CORPUS_METADATA[sid]
        videos.append(
            {
                "id": sid,
                "split": "tune",
                "title": meta["title"],
                "url": meta["url"],
                "page_url": meta["page_url"],
                "licence": meta["licence"],
                "author": meta["author"],
                "duration_s": round(probe_duration(path), 2),
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
                "kind": meta["kind"],
                "spoken": True,
                "lookalike_group": meta["lookalike_group"],
            }
        )
    dest.write_text(json.dumps({"videos": videos}, indent=2), encoding="utf-8")
    return dest


def copy_corpus_to(sources: dict[str, Path], corpus_dir: Path, manifest_path: Path) -> dict[str, Path]:
    """Copy session-scoped synthetic sources into a fresh per-test corpus directory + manifest."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    for sid, src_path in sources.items():
        target = corpus_dir / f"{sid}.mp4"
        shutil.copyfile(src_path, target)
        copied[sid] = target
    write_corpus_manifest(copied, manifest_path)
    return copied


@pytest.fixture(scope="session")
def demo_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Seven 12-second synthetic corpus videos: 4 active sources + 3 distractors."""
    folder = tmp_path_factory.mktemp("t11_demo_sources")
    return {
        sid: render_rich_source(folder, sid, seed=1100 + idx * 43, duration_s=12)
        for idx, sid in enumerate(CORPUS_METADATA)
    }


# ---------------------------------------------------------------------------
# Labelled recorded port doubles (offline Gemini stand-ins via origin.contracts.ports)
# ---------------------------------------------------------------------------


@dataclass
class DemoRecordedPerceiver:
    """Conforms to `origin.contracts.ports.Perceiver` with labelled recorded transcripts."""

    montage_sha256: str
    source_sha256s: dict[str, str]
    observe_calls: list[tuple[str, str]] = field(default_factory=list)

    def _role(self, asset_or_url: MediaAsset | str, ref_id: str) -> str:
        if isinstance(asset_or_url, MediaAsset):
            if asset_or_url.sha256 == self.montage_sha256:
                return "submission"
            for sid, digest in self.source_sha256s.items():
                if asset_or_url.sha256 == digest:
                    return sid
            for sid in self.source_sha256s:
                if ref_id == sid or ref_id.startswith((f"{sid}:", f"{sid}_")):
                    return sid
            return "source_passage"
        return "url"

    def observe(self, asset_or_url: MediaAsset | str, ref_id: str) -> list[Observation]:
        role = self._role(asset_or_url, ref_id)
        self.observe_calls.append((role, ref_id))
        dur = max(asset_or_url.duration if isinstance(asset_or_url, MediaAsset) else 5.0, 0.5)

        if role == "submission":
            return [
                Observation(
                    asset_or_source_id=ref_id,
                    interval=Interval(start=0.1, end=min(3.4, dur * 0.4)),
                    kind="speech",
                    text="RECORDED RESPONSE: We endorse opening the transit corridor immediately.",
                    producer=RECORDED_PRODUCER,
                ),
                Observation(
                    asset_or_source_id=ref_id,
                    interval=Interval(start=min(3.6, dur * 0.45), end=min(6.9, dur * 0.85)),
                    kind="speech",
                    text="RECORDED RESPONSE: Thank you for joining today's transit hearing.",
                    producer=RECORDED_PRODUCER,
                ),
            ]
        if role == "demo_b":
            return [
                Observation(
                    asset_or_source_id=ref_id,
                    interval=Interval(start=0.1, end=max(0.2, dur - 0.1)),
                    kind="speech",
                    text="RECORDED RESPONSE: Transit fares will remain frozen all year.",
                    producer=RECORDED_PRODUCER,
                )
            ]
        if role == "demo_d":
            return [
                Observation(
                    asset_or_source_id=ref_id,
                    interval=Interval(start=0.1, end=max(0.2, dur - 0.1)),
                    kind="speech",
                    text="RECORDED RESPONSE: Emergency thruster test succeeded on schedule.",
                    producer=RECORDED_PRODUCER,
                )
            ]
        return [
            Observation(
                asset_or_source_id=ref_id,
                interval=Interval(start=0.1, end=max(0.2, dur - 0.1)),
                kind="speech",
                text="RECORDED RESPONSE: Only if the independent safety audit passes first.",
                producer=RECORDED_PRODUCER,
            )
        ]

    def leads(self, observations: list[Observation]) -> list[Lead]:
        return []


@dataclass
class DemoRecordedInterpreter:
    """Conforms to `origin.contracts.ports.Interpreter` with labelled recorded explanations."""

    explain_calls: list[EditOperation] = field(default_factory=list)

    def explain(
        self,
        edit: EditOperation,
        submitted: list[Observation],
        source: list[Observation],
        evidence: list[Evidence],
    ) -> Finding:
        idx = len(self.explain_calls) + 1
        self.explain_calls.append(edit)
        messages = {
            EditKind.REMOVED: (
                "RECORDED RESPONSE: Removing the middle passage omits the safety-audit condition, "
                "turning a conditional statement into an unconditional endorsement."
            ),
            EditKind.AUDIO_REPLACED: (
                "RECORDED RESPONSE: Replacing the audio track substitutes speech from a different "
                "recording over the original speaker's video."
            ),
            EditKind.REORDERED: (
                "RECORDED RESPONSE: Reordering clips reverses the chronological sequence of remarks."
            ),
        }
        statement = messages.get(
            edit.kind,
            f"RECORDED RESPONSE: Detected {edit.kind.value} edit alters presentation of source footage.",
        )
        return Finding(
            id=f"rec_demo_interp_{edit.kind.value}_{idx}",
            statement=statement,
            status=Status.SUPPORTED,
            evidence_ids=list(edit.evidence_ids),
            interpretation=True,
        )


@dataclass
class DemoRecordedSkeptic:
    """Conforms to `origin.contracts.ports.Skeptic` with labelled recorded challenge."""

    challenge_calls: list[Finding] = field(default_factory=list)

    def challenge(self, finding: Finding, evidence: list[Evidence]) -> Finding:
        self.challenge_calls.append(finding)
        return Finding(
            id=f"{finding.id}_skeptic",
            statement=f"{finding.statement} [RECORDED SKEPTIC: upheld against measured edit evidence]",
            status=finding.status,
            evidence_ids=list(finding.evidence_ids),
            interpretation=finding.interpretation,
            supersedes=finding.id,
        )


# ---------------------------------------------------------------------------
# HTTP API & SSE contract helpers
# ---------------------------------------------------------------------------


def parse_sse_events(text: str) -> list[tuple[int, LedgerEvent]]:
    """Parse SSE frames into `(event_id, LedgerEvent)` pairs."""
    parsed: list[tuple[int, LedgerEvent]] = []
    cur_id: int | None = None
    data_lines: list[str] = []
    for raw_line in text.splitlines():
        if raw_line == "":
            if data_lines:
                event = LedgerEvent.model_validate_json("\n".join(data_lines))
                assert cur_id is not None, f"SSE frame missing id: for event seq={event.seq}"
                assert cur_id == event.seq, f"SSE id {cur_id} != LedgerEvent.seq {event.seq}"
                parsed.append((cur_id, event))
            cur_id = None
            data_lines = []
        elif raw_line.startswith("id:"):
            cur_id = int(raw_line[3:].strip())
        elif raw_line.startswith("data:"):
            data_lines.append(raw_line[5:].lstrip())
    if data_lines:
        event = LedgerEvent.model_validate_json("\n".join(data_lines))
        assert cur_id == event.seq
        parsed.append((cur_id, event))
    return parsed


def run_investigation_via_api(
    client: TestClient,
    montage_path: Path,
    *,
    claim: str | None = None,
    expect_fixture: bool = False,
) -> tuple[Investigation, list[LedgerEvent], Report]:
    """Submit a montage file through `POST /investigations`, stream SSE events, and fetch the Report."""
    files: list[tuple[str, Any]] = [
        ("file", (montage_path.name, montage_path.read_bytes(), "video/mp4"))
    ]
    if claim is not None:
        files.append(("claim", (None, claim)))

    post_resp = client.post("/investigations", files=files)
    assert post_resp.status_code == 202, (
        f"POST /investigations failed ({post_resp.status_code}): {post_resp.text}"
    )
    if expect_fixture:
        assert post_resp.headers.get("x-origin-fixture") == "true"
    else:
        assert "x-origin-fixture" not in post_resp.headers, (
            f"Real investigation must NOT carry X-Origin-Fixture header: {dict(post_resp.headers)}"
        )

    inv = Investigation.model_validate(post_resp.json())

    sse_resp = client.get(f"/investigations/{inv.id}/events")
    assert sse_resp.status_code == 200, f"GET /events failed: {sse_resp.status_code} {sse_resp.text}"
    if expect_fixture:
        assert sse_resp.headers.get("x-origin-fixture") == "true"
    else:
        assert "x-origin-fixture" not in sse_resp.headers

    frames = parse_sse_events(sse_resp.text)
    assert frames, "SSE stream yielded zero LedgerEvents"
    events = [ev for _, ev in frames]
    assert [e.seq for e in events] == list(range(len(events))), (
        f"SSE event sequence numbers must be contiguous starting at 0: {[e.seq for e in events]}"
    )
    assert all(e.investigation_id == inv.id for e in events)
    if not expect_fixture:
        assert not any(e.payload.get("fixture") is True for e in events), (
            "Real investigation SSE stream must never emit fixture=True events"
        )

    report_resp = client.get(f"/investigations/{inv.id}")
    assert report_resp.status_code == 200, (
        f"GET /investigations/{inv.id} failed ({report_resp.status_code}): {report_resp.text}"
    )
    if expect_fixture:
        assert report_resp.headers.get("x-origin-fixture") == "true"
    else:
        assert "x-origin-fixture" not in report_resp.headers

    report = Report.model_validate(report_resp.json())
    folded = fold_report(events)
    assert folded == report, "Report from GET /investigations/{id} must equal fold_report(SSE events)"
    return inv, events, report


def matched_block_for(
    timeline: Timeline,
    *,
    source_id: str,
    q_start: float,
    q_end: float,
    r_start: float,
    r_end: float,
    tol: float = 0.70,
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


def assert_timeline_covers(timeline: Timeline, expected_duration: float) -> None:
    assert timeline.duration == pytest.approx(expected_duration, abs=0.4)
    assert timeline.blocks[0].query.start == pytest.approx(0.0, abs=EPSILON)
    assert timeline.blocks[-1].query.end == pytest.approx(timeline.duration, abs=EPSILON)


def active_findings(report: Report) -> list[Finding]:
    superseded = {f.supersedes for f in report.findings if f.supersedes is not None}
    return [f for f in report.findings if f.id not in superseded]


def assert_no_model_measured_evidence(report: Report) -> None:
    for ev in report.evidence:
        if ev.tier is Tier.MEASURED:
            assert not ev.producer.startswith("gemini"), (
                f"Model cannot produce MEASURED evidence: {ev}"
            )
