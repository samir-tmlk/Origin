"""Offline acceptance tests for T05 gate (>= 20 scored montages), failure handling, and lane boundaries."""

from __future__ import annotations

import ast
import importlib.abc
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval.montage import build_montage
from eval.prediction import Prediction
from eval.score import evaluate_split
from origin.contracts import Report

from .conftest import (
    REPO_ROOT,
    as_dict,
    assert_report_invariants,
    clone_manifest_with_entries,
    extract_decompile_result,
    file_sha256,
    load_raw_manifest,
    run_ffmpeg,
)

ORCHESTRATOR_DIR = REPO_ROOT / "src" / "origin" / "orchestrator"
FORBIDDEN_TOP_LEVEL_PREFIXES = (
    "google",
    "origin.perception",
    "origin.api",
    "origin.discovery",
    "fastapi",
    "uvicorn",
)
# T14 wires public `origin.perception` and T10 wires public `origin.discovery` into orchestrator;
# keep raw SDK / API / UI imports and all private lane internals statically forbidden, and keep
# the full runtime offline guard in `test_decompile_runs_offline_with_llm_and_ui_modules_blocked`.
STATIC_FORBIDDEN_PREFIXES = (
    "google",
    "origin.api",
    "fastapi",
    "uvicorn",
)
OTHER_LANES = ("media", "fingerprint", "align", "ledger", "api", "discovery", "perception")


def _import_decompile():
    from origin.orchestrator import decompile

    return decompile


# ---------------------------------------------------------------------------
# Architectural boundaries: no LLM, no UI, ports-only lane wiring
# ---------------------------------------------------------------------------

def test_orchestrator_has_no_llm_no_ui_and_no_private_lane_imports():
    py_files = sorted(ORCHESTRATOR_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {ORCHESTRATOR_DIR}"

    # Must actually implement/export `decompile` (fails before T05 is built).
    decompile = _import_decompile()
    assert callable(decompile)

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
                if node.level == 0:
                    modules.extend(f"{node.module}.{alias.name}" for alias in node.names)

            for mod in modules:
                for prefix in STATIC_FORBIDDEN_PREFIXES:
                    if mod == prefix or mod.startswith(prefix + "."):
                        violations.append(f"{path.relative_to(REPO_ROOT)}: forbidden import {mod!r}")
                parts = mod.split(".")
                if (
                    len(parts) >= 3
                    and parts[0] == "origin"
                    and parts[1] in OTHER_LANES
                    and any(seg.startswith("_") for seg in parts[2:])
                ):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}: private lane internal import {mod!r}"
                    )

    assert not violations, "Orchestrator boundary violations:\n" + "\n".join(violations)


def test_decompile_runs_offline_with_llm_and_ui_modules_blocked(rich_sources, tmp_path, monkeypatch):
    """Runtime guard: blocking LLM/perception/API/discovery imports and removing API keys must not break decompile."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    class _BlockForbiddenImports(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            for prefix in FORBIDDEN_TOP_LEVEL_PREFIXES:
                if fullname == prefix or fullname.startswith(prefix + "."):
                    raise AssertionError(f"Milestone 1 orchestrator must not import {fullname!r}")

    blocker = _BlockForbiddenImports()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])

    decompile = _import_decompile()
    res = build_montage(
        rich_sources,
        tmp_path / "offline_guard",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 4.5}],
    )
    raw = decompile(res.video_path, {"src_a": rich_sources["src_a"], "src_d": rich_sources["src_d"]})
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources={"src_a", "src_d"}, montage_path=res.video_path
    )
    assert any(b.source_id == "src_a" for b in tl.blocks)


# ---------------------------------------------------------------------------
# Negative & failure reporting tests (no silent fallback to fake data)
# ---------------------------------------------------------------------------

def _assert_rejected_exception(fn) -> None:
    try:
        result = fn()
    except (NotImplementedError, subprocess.TimeoutExpired, TimeoutError):
        raise
    except Exception as exc:  # noqa: BLE001
        assert str(exc).strip(), "Failure exception should carry a diagnostic message"
    else:
        pytest.fail(f"Expected failure exception, got normal return: {result!r}")


def test_decompile_rejects_missing_corrupt_playlist_and_audio_only_montages(rich_sources, tmp_path):
    decompile = _import_decompile()

    missing = tmp_path / "missing.mp4"
    _assert_rejected_exception(lambda: decompile(missing, rich_sources))

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00broken")
    _assert_rejected_exception(lambda: decompile(corrupt, rich_sources))

    playlist = tmp_path / "remote.mp4"
    playlist.write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:1/seg.ts\n#EXT-X-ENDLIST\n",
        encoding="utf-8",
    )
    _assert_rejected_exception(lambda: decompile(playlist, rich_sources))

    audio_only = tmp_path / "audio_only.mp4"
    run_ffmpeg(
        "-protocol_whitelist", "file,pipe",
        "-f", "lavfi",
        "-i", "sine=frequency=440:duration=2",
        "-c:a", "aac",
        audio_only,
    )
    _assert_rejected_exception(lambda: decompile(audio_only, rich_sources))


def _assert_failure_reported_on_bad_source(decompile, montage: Path, sources: dict[str, Path], bad_id: str):
    """A corrupt or missing source in `sources` must either raise or report partial/failed state."""
    try:
        raw = decompile(montage, sources)
    except (NotImplementedError, subprocess.TimeoutExpired, TimeoutError):
        raise
    except Exception as exc:  # noqa: BLE001
        assert str(exc).strip()
        return

    if isinstance(raw, Report):
        assert_report_invariants(raw, montage_path=montage, allowed_sources=set(sources), allow_failed=True)
        assert raw.investigation.state in {"partial", "failed"}, (
            f"Corrupt/missing source {bad_id!r} was silently ignored with state={raw.investigation.state!r}"
        )
        if raw.timeline is not None:
            assert all(b.source_id != bad_id and b.audio_source_id != bad_id for b in raw.timeline.blocks)
    elif isinstance(raw, Prediction):
        assert raw.partial is True, (
            f"Corrupt/missing source {bad_id!r} was silently ignored with Prediction.partial=False"
        )
        assert all(b.source_id != bad_id and b.audio_source_id != bad_id for b in raw.timeline.blocks)
    else:
        pytest.fail(
            f"Corrupt/missing source {bad_id!r} must raise or return a partial/failed Report/Prediction; "
            f"silently returned {type(raw).__name__}"
        )


def test_decompile_reports_failure_on_corrupt_or_missing_source(rich_sources, tmp_path):
    decompile = _import_decompile()
    res = build_montage(
        rich_sources,
        tmp_path / "good_montage",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 4.5}],
    )

    corrupt_src = tmp_path / "corrupt_src.mp4"
    corrupt_src.write_bytes(b"not a valid video file")
    missing_src = tmp_path / "missing_src.mp4"

    # Mixed valid + corrupt source.
    _assert_failure_reported_on_bad_source(
        decompile,
        res.video_path,
        {"src_a": rich_sources["src_a"], "src_corrupt": corrupt_src},
        "src_corrupt",
    )
    # Mixed valid + missing source.
    _assert_failure_reported_on_bad_source(
        decompile,
        res.video_path,
        {"src_a": rich_sources["src_a"], "src_missing": missing_src},
        "src_missing",
    )
    # Only a corrupt source.
    _assert_failure_reported_on_bad_source(
        decompile,
        res.video_path,
        {"src_corrupt": corrupt_src},
        "src_corrupt",
    )


# ---------------------------------------------------------------------------
# Gate test: >= 20 generated montages scored end-to-end through `eval.score`
# ---------------------------------------------------------------------------

def test_scorer_evaluates_at_least_20_generated_montages_through_orchestrator(
    ten_split_sources, tmp_path
):
    """T05 Gate: score >= 20 generated montages with real per-transformation & FAR metrics."""
    decompile = _import_decompile()

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    raw_template = load_raw_manifest()
    specs = []
    for src_id, clip_path in ten_split_sources.items():
        dst = corpus_dir / f"{src_id}.mp4"
        shutil.copyfile(clip_path, dst)
        specs.append(
            {
                "id": src_id,
                "url": f"https://example.invalid/{src_id}.mp4",
                "sha256": file_sha256(dst),
                "split": "tune",
                "size_bytes": dst.stat().st_size,
            }
        )

    manifest_path = tmp_path / "manifest_t05.json"
    manifest_path.write_text(
        json.dumps(clone_manifest_with_entries(raw_template, specs)),
        encoding="utf-8",
    )

    summary = as_dict(
        evaluate_split(
            "tune",
            decompile,
            corpus_dir=corpus_dir,
            manifest_path=manifest_path,
        )
    )

    assert summary.get("error") is None, f"evaluate_split reported error: {summary}"
    assert summary["n"] >= 20, f"Gate requires at least 20 scored montages, got n={summary['n']}"
    assert summary.get("unknowable_segments", 0) > 0, f"Withheld-source check did not run: {summary}"
    assert summary.get("partial_runs", 0) == 0, f"Unexpected partial runs on clean synthetic split: {summary}"

    assert isinstance(summary["segment_f1"], (int, float))
    assert summary["segment_f1"] >= 0.40, f"Segment F1 too low across 20 montages: {summary}"

    assert isinstance(summary["false_attribution_rate"], (int, float))
    assert 0.0 <= summary["false_attribution_rate"] <= 0.15, (
        f"False attribution rate too high across 20 montages: {summary}"
    )

    assert isinstance(summary["transformation_f1"], (int, float))
    assert 0.0 <= summary["transformation_f1"] <= 1.0

    assert summary["boundary_error"] is not None
    assert summary["boundary_error"] <= 1.0, f"Median boundary error too high: {summary}"

    assert summary.get("model_tokens") in (None, 0), f"Milestone 1 must not use LLM tokens: {summary}"
    assert summary.get("api_calls") in (None, 0), f"Milestone 1 must not make LLM API calls: {summary}"
