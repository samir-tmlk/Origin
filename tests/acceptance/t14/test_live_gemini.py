"""Live Gemini pipeline acceptance test on locally generated speech media.

Rules from T14 brief:
- Skipped when `GEMINI_API_KEY` is absent or empty.
- Runs on generated speech media with a removed passage.
- Keeps live calls to a few calls on the free-tier models named in `.env.example`.
- Skips (never fails) on HTTP 429 or 503.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from eval.montage import build_montage
from origin.contracts import EditKind, Report, Tier

from .conftest import (
    assert_cites_measured_edit,
    assert_report_valid,
    find_measured_edits,
    findings_citing_edit,
    generate_rich_frames,
    parse_env_example,
    probe_duration,
    run_ffmpeg,
)

RATE_OR_OUTAGE_PATTERN = re.compile(
    r"(?i)(\b429\b|\b503\b|RESOURCE_EXHAUSTED|UNAVAILABLE|too\s+many\s+requests|service\s+unavailable|quota\s+exceeded)"
)


def _synthesize_speech_wav(text: str, wav_path: Path) -> bool:
    """Synthesize spoken WAV using local OS TTS (`say`, `espeak-ng`, `espeak`, or `flite`)."""
    if shutil.which("say"):
        aiff_path = wav_path.with_suffix(".aiff")
        try:
            subprocess.run(
                ["say", "-o", str(aiff_path), text],
                capture_output=True,
                check=False,
                timeout=20,
            )
            if aiff_path.is_file() and probe_duration(aiff_path) > 0.4:
                run_ffmpeg(
                    "-i", aiff_path,
                    "-ar", "22050",
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    wav_path,
                )
                return wav_path.is_file() and probe_duration(wav_path) > 0.4
        finally:
            aiff_path.unlink(missing_ok=True)

    for tool, args in (
        ("espeak-ng", ["-w", str(wav_path), text]),
        ("espeak", ["-w", str(wav_path), text]),
        ("flite", ["-t", text, "-o", str(wav_path)]),
    ):
        if shutil.which(tool):
            subprocess.run([tool, *args], capture_output=True, check=False, timeout=20)
            if wav_path.is_file() and probe_duration(wav_path) > 0.4:
                return True

    return False


def _build_speech_source(folder: Path) -> Path:
    """Build a 12-second source video with 3 distinct 4-second spoken passages + rich visuals."""
    folder.mkdir(parents=True, exist_ok=True)
    passages = [
        "We strongly support building the new pedestrian bridge.",
        "Only if the independent safety inspection passes first.",
        "Thank you for attending this public meeting.",
    ]

    padded_wavs: list[Path] = []
    for idx, line in enumerate(passages):
        raw_wav = folder / f"seg_{idx}_raw.wav"
        if not _synthesize_speech_wav(line, raw_wav):
            pytest.skip("No working local TTS binary available to generate speech media for live test")
        padded = folder / f"seg_{idx}_4s.wav"
        run_ffmpeg(
            "-i", raw_wav,
            "-af", "apad=whole_dur=4.0,atrim=0:4.0",
            "-ar", "22050",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            padded,
        )
        raw_wav.unlink(missing_ok=True)
        padded_wavs.append(padded)

    combined_wav = folder / "src_speech.wav"
    run_ffmpeg(
        "-i", padded_wavs[0],
        "-i", padded_wavs[1],
        "-i", padded_wavs[2],
        "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
        "-map", "[a]",
        "-ar", "22050",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        combined_wav,
    )
    for p in padded_wavs:
        p.unlink(missing_ok=True)

    frames = generate_rich_frames(seed=1499, duration_s=12, width=320, height=180, fps=15)
    mp4_path = folder / "src_speech.mp4"
    try:
        run_ffmpeg(
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", "320x180",
            "-r", "15",
            "-i", "-",
            "-i", combined_wav,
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
        combined_wav.unlink(missing_ok=True)

    return mp4_path


def _is_rate_limit_or_outage_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {429, 503}:
        return True
    cur: BaseException | None = exc
    while cur is not None:
        if RATE_OR_OUTAGE_PATTERN.search(str(cur)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _report_mentions_rate_limit_or_outage(report: Report) -> bool:
    texts = [
        *report.unresolved,
        report.stop_reason or "",
        *(f.statement for f in report.findings),
        *(ev.summary for ev in report.evidence),
    ]
    return any(RATE_OR_OUTAGE_PATTERN.search(t) for t in texts)


@pytest.mark.live
def test_live_removed_speech_passage_yields_interpretation_citing_measured_edit(
    tmp_path, monkeypatch
):
    """Live test: skipped without GEMINI_API_KEY; skips on HTTP 429/503; uses `.env.example` models."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        pytest.skip("GEMINI_API_KEY not set; skipping live Gemini pipeline test")

    # Enforce free-tier models from `.env.example` unless explicitly configured.
    defaults = parse_env_example()
    for var in ("ORIGIN_MODEL_PERCEPTION", "ORIGIN_MODEL_REASONING"):
        if not os.environ.get(var, "").strip() and defaults.get(var):
            monkeypatch.setenv(var, defaults[var])

    src_speech = _build_speech_source(tmp_path / "speech_source")
    sources = {"src_speech": src_speech}

    # Omit the middle caveat [4.0, 8.0] ("Only if the independent safety inspection passes first.").
    res = build_montage(
        sources,
        tmp_path / "live_removed",
        recipe=[
            {"source_id": "src_speech", "start": 0.0, "end": 4.0},
            {"source_id": "src_speech", "start": 8.0, "end": 12.0},
        ],
    )

    from origin.orchestrator import decompile

    try:
        report = decompile(res.video_path, sources)
    except Exception as exc:
        if _is_rate_limit_or_outage_error(exc):
            pytest.skip(f"Gemini API returned HTTP 429/503 during live test: {exc}")
        raise

    assert_report_valid(report, montage_path=res.video_path, allowed_sources={"src_speech"})

    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_speech")
    assert removed_edits, f"Measured REMOVED edit missing on generated speech montage: {report.timeline.edits}"
    removed_edit = removed_edits[0]

    cited = findings_citing_edit(report, removed_edit)
    if not cited and _report_mentions_rate_limit_or_outage(report):
        pytest.skip(
            f"Gemini API returned HTTP 429/503 during live interpretation: {report.unresolved}"
        )

    assert cited, (
        "Live Gemini run did not produce an interpretation finding citing the measured REMOVED edit.\n"
        f"findings={report.findings}\nunresolved={report.unresolved}"
    )
    assert_cites_measured_edit(cited[0], removed_edit, report)

    # Confirm Gemini evidence never claims Tier.MEASURED and respects `.env.example` free-tier models.
    allowed_models = {
        os.environ.get("ORIGIN_MODEL_PERCEPTION", defaults.get("ORIGIN_MODEL_PERCEPTION", "")),
        os.environ.get("ORIGIN_MODEL_REASONING", defaults.get("ORIGIN_MODEL_REASONING", "")),
    } - {""}
    for ev in report.evidence:
        if ev.producer.startswith("gemini:"):
            assert ev.tier is not Tier.MEASURED
            model_used = ev.producer.split(":", 1)[1]
            assert any(m in model_used for m in allowed_models), (
                f"Live test used unexpected model {model_used!r}; expected one of {allowed_models}"
            )
