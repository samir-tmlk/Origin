"""Offline acceptance tests for the T05 CLI: `python -m origin.orchestrator decompile <montage>`."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.montage import build_montage
from origin.contracts import Report

from .conftest import REPO_ROOT, assert_report_invariants, run_ffmpeg


def _offline_env(data_dir: Path) -> dict[str, str]:
    """Build a clean environment with no LLM API keys and an isolated ORIGIN_DATA_DIR."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
    }
    (data_dir / "corpus").mkdir(parents=True, exist_ok=True)
    env["ORIGIN_DATA_DIR"] = str(data_dir)
    return env


def _run_cli(args: list[str], *, data_dir: Path, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    # Ensure the CLI entry point exists before invoking it (so negative tests fail before T05).
    import origin.orchestrator.__main__  # noqa: F401

    return subprocess.run(
        [sys.executable, "-m", "origin.orchestrator", *args],
        cwd=REPO_ROOT,
        env=_offline_env(data_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_cli_decompile_prints_valid_report_offline_without_api_keys(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "montage",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 4.0},
            {"source_id": "src_b", "start": 2.0, "end": 5.0},
        ],
    )

    proc = _run_cli(["decompile", str(res.video_path)], data_dir=tmp_path / "empty_data")
    assert proc.returncode == 0, (
        f"CLI failed with exit {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip(), "CLI printed nothing to stdout"

    report = Report.model_validate_json(proc.stdout)
    assert_report_invariants(report, montage_path=res.video_path, allowed_sources=set())

    assert report.timeline is not None
    assert all(b.source_id is None for b in report.timeline.blocks), (
        "With an empty corpus, CLI must leave all blocks unattributed rather than fabricating matches"
    )
    assert all(b.audio_source_id is None for b in report.timeline.blocks)
    assert report.correspondences == []


def test_cli_handles_filename_with_spaces_and_shell_metacharacters(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "src_montage",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 4.0}],
    )
    tricky = tmp_path / "montage $(echo injected) & 'clip'.mp4"
    shutil.copyfile(res.video_path, tricky)

    proc = _run_cli(["decompile", str(tricky)], data_dir=tmp_path / "empty_data")
    assert proc.returncode == 0, f"CLI failed on tricky path:\n{proc.stdout}\n{proc.stderr}"
    report = Report.model_validate_json(proc.stdout)
    assert_report_invariants(report, montage_path=tricky, allowed_sources=set())


def _assert_cli_failed(proc: subprocess.CompletedProcess[str], label: str) -> None:
    assert proc.returncode != 0, (
        f"CLI must exit non-zero for {label}, got exit 0.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    if proc.stdout.strip():
        try:
            report = Report.model_validate_json(proc.stdout)
        except ValidationError:
            return
        assert report.investigation.state == "failed", (
            f"CLI printed a non-failed Report on {label}: state={report.investigation.state!r}"
        )


def test_cli_rejects_missing_montage_file(tmp_path):
    missing = tmp_path / "does_not_exist.mp4"
    proc = _run_cli(["decompile", str(missing)], data_dir=tmp_path / "data")
    _assert_cli_failed(proc, "missing montage file")


def test_cli_rejects_corrupt_montage_file(tmp_path):
    broken = tmp_path / "corrupt.mp4"
    broken.write_bytes(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00not_a_real_video")
    proc = _run_cli(["decompile", str(broken)], data_dir=tmp_path / "data")
    _assert_cli_failed(proc, "corrupt montage file")


def test_cli_rejects_disguised_remote_playlist(tmp_path):
    playlist = tmp_path / "playlist.mp4"
    playlist.write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:1/segment.ts\n#EXT-X-ENDLIST\n",
        encoding="utf-8",
    )
    proc = _run_cli(["decompile", str(playlist)], data_dir=tmp_path / "data")
    _assert_cli_failed(proc, "disguised remote HLS playlist")


def test_cli_rejects_audio_only_container(tmp_path):
    audio_only = tmp_path / "audio_only.mp4"
    run_ffmpeg(
        "-protocol_whitelist", "file,pipe",
        "-f", "lavfi",
        "-i", "sine=frequency=440:duration=2",
        "-c:a", "aac",
        audio_only,
    )
    proc = _run_cli(["decompile", str(audio_only)], data_dir=tmp_path / "data")
    _assert_cli_failed(proc, "audio-only container")


@pytest.mark.parametrize("bad_args", [[], ["decompile"], ["nonexistent_subcommand"]])
def test_cli_rejects_invalid_arguments(bad_args, tmp_path):
    # Ensure the CLI module is implemented before checking argument validation.
    import origin.orchestrator.__main__  # noqa: F401

    proc = _run_cli(bad_args, data_dir=tmp_path / "data")
    assert proc.returncode != 0, f"CLI should fail for args={bad_args!r}"
