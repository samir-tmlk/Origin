"""Shared offline fixtures and contract helpers for T05 acceptance tests.

All media clips are synthesized locally with FFmpeg; no external network access or API keys are used.
Tests exercise `origin.orchestrator` solely through the documented CLI, `decompile(montage, sources)`,
`origin.contracts`, and `eval` interfaces.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from eval.prediction import Prediction
from origin.contracts import EPSILON, Report, Tier, Timeline

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
SPLITS = ("tune", "gate", "final")


def as_dict(obj: Any) -> dict[str, Any]:
    """Normalize a dict, Pydantic BaseModel, or dataclass into a plain dict."""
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
    """Synthesize smoothly evolving, horizontally asymmetric, high-corner textured RGB frames.

    Designed so every source and every second has distinct low-frequency DCT structure (for
    perceptual hashing), sharp geometric corners inside the centre 80% (for crop local features),
    strong left-right asymmetry (for mirror detection), and smooth frame-to-frame motion (avoiding
    spurious shot cuts inside a continuous clip).
    """
    rng = np.random.default_rng(seed)
    n_frames = duration_s * fps

    # Smoothly interpolated 8x6 coarse color field changing every 1.0s.
    n_keys = duration_s + 1
    grid_h, grid_w = 6, 8
    # Bias left vs right brightness distinctly per source so mirroring always flips structure.
    coarse_keys = rng.integers(25, 230, size=(n_keys, grid_h, grid_w, 3)).astype(np.float32)
    left_bias = 45.0 if (seed % 2 == 0) else -45.0
    coarse_keys[:, :, : grid_w // 2, :] = np.clip(
        coarse_keys[:, :, : grid_w // 2, :] + left_bias, 15, 245
    )
    coarse_keys[:, :, grid_w // 2 :, :] = np.clip(
        coarse_keys[:, :, grid_w // 2 :, :] - left_bias, 15, 245
    )

    # Precompute sharp-edged moving shapes concentrated within the central 80% as well as edges.
    n_shapes = 10
    shape_x0 = rng.uniform(0.14, 0.78, size=n_shapes)
    shape_y0 = rng.uniform(0.14, 0.78, size=n_shapes)
    shape_vx = rng.uniform(-0.045, 0.045, size=n_shapes)
    shape_vy = rng.uniform(-0.045, 0.045, size=n_shapes)
    shape_w = rng.integers(14, 38, size=n_shapes)
    shape_h = rng.integers(12, 30, size=n_shapes)
    shape_colors = rng.integers(10, 245, size=(n_shapes, 3), dtype=np.uint8)
    # Give shapes high contrast against mid-tones.
    for i in range(n_shapes):
        if i % 2 == 0:
            shape_colors[i] = np.clip(shape_colors[i].astype(np.int32) + 80, 0, 255).astype(np.uint8)
        else:
            shape_colors[i] = np.clip(shape_colors[i].astype(np.int32) - 80, 0, 255).astype(np.uint8)

    # A per-source asymmetric high-contrast corner marker band inside the centre 80%.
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

        # Draw moving high-contrast asymmetric rectangles with inner stripes/corners.
        for i in range(n_shapes):
            cx = (shape_x0[i] + shape_vx[i] * t) % 0.72 + 0.14
            cy = (shape_y0[i] + shape_vy[i] * t) % 0.72 + 0.14
            x0 = int(cx * width) - int(shape_w[i] // 2)
            y0 = int(cy * height) - int(shape_h[i] // 2)
            x1 = min(width, max(0, x0 + int(shape_w[i])))
            y1 = min(height, max(0, y0 + int(shape_h[i])))
            x0 = max(0, x0)
            y0 = max(0, y0)
            if x1 > x0 + 4 and y1 > y0 + 4:
                img[y0:y1, x0:x1] = shape_colors[i]
                # High-contrast inner notch for sharp local corners and asymmetry.
                ix0, iy0 = x0 + 2, y0 + 2
                ix1 = x0 + max(3, (x1 - x0) // 2)
                iy1 = y0 + max(3, (y1 - y0) // 2)
                img[iy0:iy1, ix0:ix1] = 255 - shape_colors[i]

        # Sweeping asymmetric vertical bar + checkerboard patch inside centre 80%.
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
    """Synthesize distinct time-varying multi-tone chords (350-3400 Hz) for landmark audio hashing."""
    rng = np.random.default_rng(seed + 900_000)
    n_samples = duration_s * sample_rate
    pcm = np.zeros(n_samples, dtype=np.float64)

    # Disjoint base pitch offset per source so no two sources share the same chord table.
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
        # Sharp percussive attack + smooth decay envelope produces crisp spectral peaks.
        env = np.minimum(1.0, t / 0.012) * np.exp(-3.0 * t)
        freqs = rng.choice(base_pool, size=4, replace=False)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
        chord = np.zeros(length, dtype=np.float64)
        for freq, phase in zip(freqs, phases, strict=True):
            # Mild vibrato/FM adds distinct secondary peaks while keeping tonal landmarks sharp.
            chord += np.sin(2.0 * np.pi * freq * t + phase)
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
    has_audio: bool = True,
) -> Path:
    """Render a deterministic MP4 with rich time-varying visuals and optional multi-tone audio."""
    folder.mkdir(parents=True, exist_ok=True)
    frames = _generate_rich_frames(seed, duration_s, width=width, height=height, fps=fps)
    mp4_path = folder / f"{name}.mp4"

    if has_audio:
        sample_rate = 44100
        wav_path = folder / f"{name}.wav"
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
                timeout=45,
            )
        finally:
            wav_path.unlink(missing_ok=True)
    else:
        run_ffmpeg(
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-vf", "format=yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "20",
            "-an",
            "-movflags", "+faststart",
            mp4_path,
            raw=frames.tobytes(),
            timeout=45,
        )

    return mp4_path


def assert_report_invariants(
    report: Report,
    *,
    montage_path: Path | None = None,
    allowed_sources: set[str] | None = None,
    allow_failed: bool = False,
) -> None:
    """Validate `Report` contract and Milestone 1 (no LLM, measured-only) invariants."""
    assert isinstance(report, Report)
    # Round-trip JSON serialization must preserve the contract cleanly.
    roundtripped = Report.model_validate_json(report.model_dump_json())
    assert roundtripped == report

    valid_states = {"complete", "partial", "failed"} if allow_failed else {"complete", "partial"}
    assert report.investigation.state in valid_states, (
        f"Unexpected investigation state: {report.investigation.state!r}"
    )

    if montage_path is not None:
        assert report.investigation.submission.sha256 == file_sha256(montage_path)
        assert report.investigation.submission.duration == pytest.approx(
            probe_duration(montage_path), abs=0.35
        )

    if not allow_failed:
        assert report.timeline is not None, "Completed/partial Report must include a Timeline"
        assert report.searched_scope, "Every Report must declare what scope was searched"

    # Milestone 1: no LLM producers, no model interpretations.
    for ev in report.evidence:
        assert not ev.producer.startswith("gemini"), f"LLM evidence forbidden in Milestone 1: {ev}"
    for finding in report.findings:
        assert finding.interpretation is False, f"LLM interpretation forbidden in Milestone 1: {finding}"

    ev_by_id = {ev.id: ev for ev in report.evidence}
    corr_ids = {c.id for c in report.correspondences}
    source_ids = {s.id for s in report.sources}

    for corr in report.correspondences:
        if allowed_sources is not None:
            assert corr.source_id in allowed_sources, (
                f"Correspondence cited unindexed source {corr.source_id!r} (allowed: {allowed_sources})"
            )
        for eid in corr.evidence_ids:
            assert eid in ev_by_id
            assert ev_by_id[eid].tier is Tier.MEASURED, (
                f"Milestone 1 correspondence must cite MEASURED evidence, got {ev_by_id[eid]}"
            )

    if allowed_sources is not None:
        assert source_ids <= allowed_sources, (
            f"Report listed unindexed sources: {source_ids - allowed_sources}"
        )

    if report.timeline is not None:
        if montage_path is not None:
            assert report.timeline.duration == pytest.approx(probe_duration(montage_path), abs=0.35)
        for block in report.timeline.blocks:
            if block.source_id is not None:
                if allowed_sources is not None:
                    assert block.source_id in allowed_sources, (
                        f"Block attributed unindexed source {block.source_id!r}"
                    )
                assert block.source_id in source_ids, (
                    f"Attributed source {block.source_id!r} missing from report.sources"
                )
                for cid in block.correspondence_ids:
                    assert cid in corr_ids, (
                        f"Block references unknown correspondence id {cid!r}"
                    )
            if block.audio_source_id is not None:
                if allowed_sources is not None:
                    assert block.audio_source_id in allowed_sources, (
                        f"Block attributed unindexed audio source {block.audio_source_id!r}"
                    )
                assert block.audio_source_id in source_ids, (
                    f"Attributed audio source {block.audio_source_id!r} missing from report.sources"
                )


def extract_decompile_result(
    result: Any,
    *,
    allowed_sources: set[str] | None = None,
    montage_path: Path | None = None,
) -> tuple[Timeline, Report | None, Prediction | None]:
    """Validate and unpack the return value of `origin.orchestrator.decompile`.

    Per eval/README.md, `decompile` may return a `Timeline`, `Report`, or `eval.score.Prediction`.
    """
    if isinstance(result, Report):
        assert_report_invariants(
            result,
            montage_path=montage_path,
            allowed_sources=allowed_sources,
        )
        assert result.timeline is not None
        return result.timeline, result, None

    if isinstance(result, Prediction):
        assert isinstance(result.timeline, Timeline)
        assert result.model_tokens in (None, 0), f"Milestone 1 must use 0 model tokens, got {result.model_tokens}"
        assert result.api_calls in (None, 0), f"Milestone 1 must make 0 API calls, got {result.api_calls}"
        if allowed_sources is not None:
            for block in result.timeline.blocks:
                if block.source_id is not None:
                    assert block.source_id in allowed_sources
                if block.audio_source_id is not None:
                    assert block.audio_source_id in allowed_sources
            if result.candidates is not None:
                for _, cand_ids in result.candidates:
                    assert set(cand_ids) <= allowed_sources, (
                        f"Prediction.candidates leaked unindexed source(s): {set(cand_ids) - allowed_sources}"
                    )
        if montage_path is not None:
            assert result.timeline.duration == pytest.approx(probe_duration(montage_path), abs=0.35)
        return result.timeline, None, result

    if isinstance(result, Timeline):
        if allowed_sources is not None:
            for block in result.blocks:
                if block.source_id is not None:
                    assert block.source_id in allowed_sources
                if block.audio_source_id is not None:
                    assert block.audio_source_id in allowed_sources
        if montage_path is not None:
            assert result.duration == pytest.approx(probe_duration(montage_path), abs=0.35)
        return result, None, None

    pytest.fail(
        f"decompile() must return Timeline, Report, or eval.prediction.Prediction; got {type(result).__name__}"
    )


def assert_timeline_covers(timeline: Timeline, expected_duration: float) -> None:
    assert timeline.duration == pytest.approx(expected_duration, abs=0.35)
    assert timeline.blocks[0].query.start == pytest.approx(0.0, abs=EPSILON)
    assert timeline.blocks[-1].query.end == pytest.approx(timeline.duration, abs=EPSILON)


# ---------------------------------------------------------------------------
# Manifest cloning & local HTTP fixture server (for evaluate_split offline tests)
# ---------------------------------------------------------------------------

def load_raw_manifest(path: Path = MANIFEST_PATH) -> Any:
    assert path.exists(), f"Missing manifest file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_manifest_entries(raw: Any) -> list[dict[str, Any]]:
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


def clone_manifest_with_entries(raw_template: Any, specs: list[dict[str, Any]]) -> Any:
    template_entries = _parse_manifest_entries(raw_template)
    assert template_entries, "Manifest template has no entries"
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


@pytest.fixture(scope="session")
def rich_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Five 12-second synthetic sources with rich time-varying visuals and multi-tone audio."""
    folder = tmp_path_factory.mktemp("t05_rich_sources")
    names = ("src_a", "src_b", "src_c", "src_d", "src_e")
    return {
        name: render_rich_source(folder, name, seed=500 + idx * 37, duration_s=12)
        for idx, name in enumerate(names)
    }


@pytest.fixture(scope="session")
def silent_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 10-second rich visual source with no audio stream."""
    folder = tmp_path_factory.mktemp("t05_silent_source")
    return render_rich_source(folder, "src_silent", seed=999, duration_s=10, has_audio=False)


@pytest.fixture(scope="session")
def ten_split_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Ten 10-second rich synthetic sources so `evaluate_split` scores 20 generated montages."""
    folder = tmp_path_factory.mktemp("t05_ten_sources")
    return {
        f"syn_t05_{idx:02d}": render_rich_source(
            folder, f"syn_t05_{idx:02d}", seed=2000 + idx * 53, duration_s=10
        )
        for idx in range(10)
    }
