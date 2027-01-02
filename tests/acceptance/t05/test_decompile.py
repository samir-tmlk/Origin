"""Offline acceptance tests for `origin.orchestrator.decompile(montage, sources)`."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from eval.montage import build_montage
from eval.score import score_timeline
from origin.contracts import Block, EditKind, Timeline

from .conftest import as_dict, assert_timeline_covers, extract_decompile_result, probe_duration


def call_decompile(montage: Path, sources: dict[str, Path]):
    from origin.orchestrator import decompile

    return decompile(montage, sources)


def _matched_block_for(
    timeline: Timeline,
    *,
    source_id: str,
    q_start: float,
    q_end: float,
    r_start: float,
    r_end: float,
    tol: float = 0.65,
) -> Block | None:
    for b in timeline.blocks:
        if b.source_id != source_id or b.reference is None:
            continue
        if (
            abs(b.query.start - q_start) <= tol
            and abs(b.query.end - q_end) <= tol
            and abs(b.reference.start - r_start) <= tol
            and abs(b.reference.end - r_end) <= tol
        ):
            return b
    return None


# ---------------------------------------------------------------------------
# Core attribution, scope enforcement, and abstention
# ---------------------------------------------------------------------------

def test_decompile_clean_multi_source_montage_with_distractors(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "clean",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
            {"source_id": "src_b", "start": 3.0, "end": 7.0},
            {"source_id": "src_c", "start": 5.0, "end": 9.0},
        ],
    )

    raw = call_decompile(res.video_path, rich_sources)
    tl, _, _ = extract_decompile_result(
        raw,
        allowed_sources=set(rich_sources),
        montage_path=res.video_path,
    )
    assert_timeline_covers(tl, res.timeline.duration)

    # Distractors must never be falsely attributed.
    attributed_sources = {b.source_id for b in tl.blocks if b.source_id is not None}
    assert attributed_sources.isdisjoint({"src_d", "src_e"}), (
        f"Distractor sources were falsely attributed: {attributed_sources}"
    )

    scores = as_dict(score_timeline(tl, res.timeline))
    assert scores["segment_recall"] >= 0.99, f"Missed clean segment(s): {scores}\n{tl}"
    assert scores["segment_precision"] >= 0.80, f"Low precision on clean montage: {scores}\n{tl}"
    assert scores["segment_f1"] >= 0.85, f"Low segment F1 on clean montage: {scores}\n{tl}"
    assert scores["boundary_error"] <= 0.6, f"High boundary error on clean montage: {scores}"


def test_decompile_withheld_source_abstains_honestly(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "withheld",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
            {"source_id": "src_b", "start": 2.0, "end": 6.0},
            {"source_id": "src_c", "start": 4.0, "end": 8.0},
        ],
    )
    indexed = {k: v for k, v in rich_sources.items() if k != "src_b"}

    raw = call_decompile(res.video_path, indexed)
    tl, _, _ = extract_decompile_result(
        raw,
        allowed_sources=set(indexed),
        montage_path=res.video_path,
    )
    assert_timeline_covers(tl, res.timeline.duration)

    # Withheld segment must come back unattributed; indexed segments still attributed.
    scores = as_dict(score_timeline(tl, res.timeline, withheld_sources={"src_b"}))
    assert scores["false_attribution_rate"] == pytest.approx(0.0), (
        f"Withheld source segment was falsely attributed: {scores}\n{tl}"
    )
    assert _matched_block_for(tl, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0)
    assert _matched_block_for(tl, source_id="src_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0)


def test_decompile_empty_sources_returns_unattributed_timeline(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "empty_sources",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 4.0},
            {"source_id": "src_b", "start": 2.0, "end": 5.0},
        ],
    )

    raw = call_decompile(res.video_path, {})
    tl, _, _ = extract_decompile_result(raw, allowed_sources=set(), montage_path=res.video_path)
    assert_timeline_covers(tl, res.timeline.duration)
    assert all(b.source_id is None for b in tl.blocks)
    assert all(b.audio_source_id is None for b in tl.blocks)
    assert all(not b.correspondence_ids for b in tl.blocks)


def test_decompile_only_distractors_produces_zero_false_attributions(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "distractors_only",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
            {"source_id": "src_b", "start": 2.0, "end": 6.0},
        ],
    )
    distractors = {"src_d": rich_sources["src_d"], "src_e": rich_sources["src_e"]}

    raw = call_decompile(res.video_path, distractors)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(distractors), montage_path=res.video_path
    )
    scores = as_dict(score_timeline(tl, res.timeline, withheld_sources={"src_a", "src_b"}))
    assert scores["false_attribution_rate"] == pytest.approx(0.0), (
        f"Distractor-only scope falsely attributed unknown footage: {scores}\n{tl}"
    )
    assert all(b.source_id is None for b in tl.blocks)


# ---------------------------------------------------------------------------
# Adversarial cache isolation across consecutive calls
# ---------------------------------------------------------------------------

def test_decompile_cache_does_not_leak_withheld_source_across_calls(rich_sources, tmp_path):
    """eval/README.md asks to reuse fingerprints across calls; cached sources must never leak."""
    res = build_montage(
        rich_sources,
        tmp_path / "cache_leak",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
            {"source_id": "src_b", "start": 2.0, "end": 6.0},
            {"source_id": "src_c", "start": 3.0, "end": 7.0},
        ],
    )

    # Call 1: full corpus -> populates any internal fingerprint cache.
    raw_full = call_decompile(res.video_path, rich_sources)
    tl_full, _, _ = extract_decompile_result(
        raw_full, allowed_sources=set(rich_sources), montage_path=res.video_path
    )
    assert _matched_block_for(tl_full, source_id="src_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0)

    # Call 2: withhold src_b on the exact same montage -> src_b MUST NOT leak from cache.
    without_b = {k: v for k, v in rich_sources.items() if k != "src_b"}
    raw_withheld = call_decompile(res.video_path, without_b)
    tl_withheld, _, _ = extract_decompile_result(
        raw_withheld, allowed_sources=set(without_b), montage_path=res.video_path
    )
    scores = as_dict(score_timeline(tl_withheld, res.timeline, withheld_sources={"src_b"}))
    assert scores["false_attribution_rate"] == pytest.approx(0.0), (
        f"Withheld source leaked or caused false attribution after cached call: {scores}\n{tl_withheld}"
    )


def test_decompile_cache_invalidates_when_source_content_changes(rich_sources, tmp_path):
    """Reusing a source_id with a different file or overwritten content must not return stale matches."""
    res = build_montage(
        rich_sources,
        tmp_path / "cache_stale",
        recipe=[{"source_id": "src_a", "start": 2.0, "end": 6.0}],
    )

    # 1) Same source_id rebound to a different file path.
    raw1 = call_decompile(res.video_path, {"slot": rich_sources["src_a"]})
    tl1, _, _ = extract_decompile_result(raw1, allowed_sources={"slot"}, montage_path=res.video_path)
    assert any(b.source_id == "slot" for b in tl1.blocks)

    raw2 = call_decompile(res.video_path, {"slot": rich_sources["src_d"]})
    tl2, _, _ = extract_decompile_result(raw2, allowed_sources={"slot"}, montage_path=res.video_path)
    assert all(b.source_id is None for b in tl2.blocks), (
        f"Stale cache matched rebound source_id 'slot' to unrelated src_d:\n{tl2}"
    )

    # 2) Same path overwritten on disk with unrelated video bytes.
    mutable = tmp_path / "mutable_source.mp4"
    shutil.copyfile(rich_sources["src_a"], mutable)
    raw3 = call_decompile(res.video_path, {"slot_mut": mutable})
    tl3, _, _ = extract_decompile_result(raw3, allowed_sources={"slot_mut"}, montage_path=res.video_path)
    assert any(b.source_id == "slot_mut" for b in tl3.blocks)

    shutil.copyfile(rich_sources["src_d"], mutable)
    stat = mutable.stat()
    os.utime(mutable, (stat.st_atime + 2, stat.st_mtime + 2))
    raw4 = call_decompile(res.video_path, {"slot_mut": mutable})
    tl4, _, _ = extract_decompile_result(raw4, allowed_sources={"slot_mut"}, montage_path=res.video_path)
    assert all(b.source_id is None for b in tl4.blocks), (
        f"Stale cache matched overwritten file on disk:\n{tl4}"
    )


# ---------------------------------------------------------------------------
# Transformations & edit detection
# ---------------------------------------------------------------------------

def test_decompile_mirrored_clip(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "mirrored",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0, "mirror": True},
            {"source_id": "src_b", "start": 2.0, "end": 6.0, "mirror": False},
        ],
    )

    raw = call_decompile(res.video_path, rich_sources)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(rich_sources), montage_path=res.video_path
    )
    assert _matched_block_for(tl, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0), (
        f"Failed to attribute mirrored clip:\n{tl}"
    )
    assert _matched_block_for(tl, source_id="src_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0)
    assert any(
        op.kind is EditKind.MIRRORED and op.source_id == "src_a" for op in tl.edits
    ), f"Missing MIRRORED edit for src_a:\n{tl.edits}"


def test_decompile_speed_change_clip(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "speed",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 6.0, "speed": 1.25},
            {"source_id": "src_b", "start": 2.0, "end": 6.0, "speed": 1.0},
        ],
    )

    raw = call_decompile(res.video_path, rich_sources)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(rich_sources), montage_path=res.video_path
    )
    assert _matched_block_for(tl, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=6.0), (
        f"Failed to attribute 1.25x speed-changed clip:\n{tl}"
    )
    assert any(
        op.kind is EditKind.SPEED and op.source_id == "src_a" for op in tl.edits
    ), f"Missing SPEED edit for src_a:\n{tl.edits}"


def test_decompile_audio_replaced_clip(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "audio_swap",
        recipe=[
            {
                "source_id": "src_a",
                "start": 1.0,
                "end": 5.0,
                "audio_source_id": "src_c",
                "audio_start": 3.0,
            },
            {"source_id": "src_b", "start": 2.0, "end": 6.0},
        ],
    )

    raw = call_decompile(res.video_path, rich_sources)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(rich_sources), montage_path=res.video_path
    )
    block = _matched_block_for(tl, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0)
    assert block is not None, f"Failed visual attribution on audio-replaced clip:\n{tl}"
    assert block.audio_source_id == "src_c", (
        f"Expected audio_source_id='src_c' on replaced-audio block, got {block}"
    )
    assert any(op.kind is EditKind.AUDIO_REPLACED for op in tl.edits), (
        f"Missing AUDIO_REPLACED edit:\n{tl.edits}"
    )


def test_decompile_reordered_and_removed_edits(rich_sources, tmp_path):
    # Reordered: later segment of src_a appears before an earlier segment of src_a.
    reordered = build_montage(
        rich_sources,
        tmp_path / "reordered",
        recipe=[
            {"source_id": "src_a", "start": 6.5, "end": 10.5},
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
        ],
    )
    raw_re = call_decompile(reordered.video_path, rich_sources)
    tl_re, _, _ = extract_decompile_result(
        raw_re, allowed_sources=set(rich_sources), montage_path=reordered.video_path
    )
    assert _matched_block_for(tl_re, source_id="src_a", q_start=0.0, q_end=4.0, r_start=6.5, r_end=10.5)
    assert _matched_block_for(tl_re, source_id="src_a", q_start=4.0, q_end=8.0, r_start=1.0, r_end=5.0)
    assert any(
        op.kind is EditKind.REORDERED and op.source_id == "src_a" for op in tl_re.edits
    ), f"Missing REORDERED edit:\n{tl_re.edits}"

    # Removed: middle span [4.0, 7.5] of src_a omitted between two in-order clips.
    removed = build_montage(
        rich_sources,
        tmp_path / "removed",
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
        ],
    )
    raw_rm = call_decompile(removed.video_path, rich_sources)
    tl_rm, _, _ = extract_decompile_result(
        raw_rm, allowed_sources=set(rich_sources), montage_path=removed.video_path
    )
    assert _matched_block_for(tl_rm, source_id="src_a", q_start=0.0, q_end=3.5, r_start=0.5, r_end=4.0)
    assert _matched_block_for(tl_rm, source_id="src_a", q_start=3.5, q_end=7.0, r_start=7.5, r_end=11.0)
    removed_ops = [op for op in tl_rm.edits if op.kind is EditKind.REMOVED and op.source_id == "src_a"]
    assert removed_ops, f"Missing REMOVED edit:\n{tl_rm.edits}"
    assert any(
        op.reference is not None
        and op.reference.start <= 5.0
        and op.reference.end >= 6.5
        for op in removed_ops
    ), f"REMOVED edit reference interval did not cover omitted span [4.0, 7.5]:\n{removed_ops}"


def test_decompile_audio_match_alone_never_attributes_unrelated_picture(rich_sources, tmp_path):
    """Adversarial (docs/architecture.md): audio alone must never attribute an unrelated picture."""
    res = build_montage(
        rich_sources,
        tmp_path / "audio_only_match",
        recipe=[
            {
                "source_id": "src_e",
                "start": 1.0,
                "end": 5.0,
                "audio_source_id": "src_a",
                "audio_start": 2.0,
            },
        ],
    )
    # Index src_a (the audio donor) and distractors, but withhold src_e (the visual source).
    indexed = {k: v for k, v in rich_sources.items() if k != "src_e"}

    raw = call_decompile(res.video_path, indexed)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(indexed), montage_path=res.video_path
    )
    assert all(b.source_id is None for b in tl.blocks), (
        f"Audio match alone falsely attributed picture to a source:\n{tl}"
    )


def test_decompile_cropped_clip_attributes_source(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "cropped",
        recipe=[
            {"source_id": "src_a", "start": 1.0, "end": 5.0, "crop": True},
            {"source_id": "src_b", "start": 2.0, "end": 6.0, "crop": False},
        ],
    )

    raw = call_decompile(res.video_path, rich_sources)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(rich_sources), montage_path=res.video_path
    )
    assert _matched_block_for(tl, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0), (
        f"Failed to attribute centre-80% cropped clip:\n{tl}"
    )
    assert _matched_block_for(tl, source_id="src_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0)


def test_decompile_silent_video_without_audio_stream(rich_sources, silent_source, tmp_path):
    sources = {**rich_sources, "src_silent": silent_source}
    res = build_montage(
        sources,
        tmp_path / "silent_montage",
        recipe=[{"source_id": "src_silent", "start": 1.0, "end": 5.0}],
    )

    raw = call_decompile(res.video_path, sources)
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources=set(sources), montage_path=res.video_path
    )
    assert_timeline_covers(tl, probe_duration(res.video_path))
    block = _matched_block_for(tl, source_id="src_silent", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0)
    assert block is not None, f"Failed to attribute silent (video-only) clip:\n{tl}"
    assert block.audio_source_id is None


def test_decompile_handles_tricky_source_and_montage_paths(rich_sources, tmp_path):
    tricky_src = tmp_path / "source $(echo bad) & '1'.mp4"
    shutil.copyfile(rich_sources["src_a"], tricky_src)

    res = build_montage(
        {"tricky": tricky_src},
        tmp_path / "m",
        recipe=[{"source_id": "tricky", "start": 1.0, "end": 5.0}],
    )
    tricky_montage = tmp_path / "montage $(echo bad) & '2'.mp4"
    shutil.copyfile(res.video_path, tricky_montage)

    raw = call_decompile(tricky_montage, {"tricky": tricky_src, "other": rich_sources["src_d"]})
    tl, _, _ = extract_decompile_result(
        raw, allowed_sources={"tricky", "other"}, montage_path=tricky_montage
    )
    assert _matched_block_for(tl, source_id="tricky", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0)
