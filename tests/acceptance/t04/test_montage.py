"""Offline acceptance tests for T04 montage generator (`eval/montage.py`).

Expected interface:
    from eval.montage import build_montage

    result = build_montage(
        sources: dict[str, Path],
        output_dir: Path,
        *,
        seed: int | None = None,
        recipe: list[dict] | None = None,
    )

Where `result` exposes:
    - `video_path: Path` (rendered MP4 file)
    - `timeline_path: Path` (ground-truth `origin.contracts.Timeline` written as JSON)
    - `timeline: Timeline` (validated `origin.contracts.Timeline`)

And each clip dict in `recipe` supports:
    - `source_id: str`, `start: float`, `end: float`
    - optional `crop: bool`, `mirror: bool`, `speed: float`, `overlay: bool`
    - optional `audio_source_id: str | None`, `audio_start: float | None`
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from origin.contracts import EditKind, Timeline

from .conftest import (
    decode_frame_rgb,
    dominant_audio_hz,
    probe_duration,
    stream_md5,
)


def call_build_montage(*args, **kwargs):
    from eval.montage import build_montage

    return build_montage(*args, **kwargs)


def _assert_valid_result(result, expected_sources: set[str]) -> Timeline:
    assert isinstance(result.video_path, Path) and result.video_path.is_file()
    assert isinstance(result.timeline_path, Path) and result.timeline_path.is_file()
    assert isinstance(result.timeline, Timeline)

    on_disk = Timeline.model_validate_json(result.timeline_path.read_text(encoding="utf-8"))
    assert on_disk == result.timeline

    actual_duration = probe_duration(result.video_path)
    assert result.timeline.duration == pytest.approx(actual_duration, abs=0.25)

    for block in result.timeline.blocks:
        if block.source_id is not None:
            assert block.source_id in expected_sources
            assert block.reference is not None
            assert block.correspondence_ids
        if block.audio_source_id is not None:
            assert block.audio_source_id in expected_sources
    return on_disk


# ---------------------------------------------------------------------------
# Seed determinism & diversity
# ---------------------------------------------------------------------------

def test_same_seed_produces_identical_montage_and_timeline(synthetic_sources, tmp_path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    res_a = call_build_montage(synthetic_sources, out_a, seed=2027)
    res_b = call_build_montage(synthetic_sources, out_b, seed=2027)

    tl_a = _assert_valid_result(res_a, set(synthetic_sources))
    tl_b = _assert_valid_result(res_b, set(synthetic_sources))

    assert tl_a.duration == pytest.approx(tl_b.duration, abs=1e-6)
    assert tl_a.blocks == tl_b.blocks
    assert tl_a.edits == tl_b.edits

    # Rendered video and audio content must be bit-for-bit identical for the same seed.
    assert stream_md5(res_a.video_path, "0:v:0") == stream_md5(res_b.video_path, "0:v:0")
    assert stream_md5(res_a.video_path, "0:a:0") == stream_md5(res_b.video_path, "0:a:0")


def test_different_seeds_produce_distinct_valid_montages_with_transforms(synthetic_sources, tmp_path):
    seen_signatures = set()
    observed_edit_kinds: set[EditKind] = set()

    for seed in range(1, 7):
        res = call_build_montage(synthetic_sources, tmp_path / f"seed_{seed}", seed=seed)
        tl = _assert_valid_result(res, set(synthetic_sources))
        sig = tuple(
            (b.source_id, round(b.reference.start, 2) if b.reference else None, b.audio_source_id)
            for b in tl.blocks
        )
        seen_signatures.add(sig)
        observed_edit_kinds.update(op.kind for op in tl.edits)

    assert len(seen_signatures) >= 2, "Different seeds must not produce identical hardcoded montages"
    assert observed_edit_kinds, "Seeded montages should include edit transformations, not only raw copies"


# ---------------------------------------------------------------------------
# Recipe-driven transformations verified on actual pixels, audio, and Timeline
# ---------------------------------------------------------------------------

def test_recipe_mirror_flips_pixels_and_records_edit(synthetic_sources, tmp_path):
    plain = call_build_montage(
        synthetic_sources,
        tmp_path / "plain",
        recipe=[{"source_id": "src_asym", "start": 1.0, "end": 3.0, "mirror": False}],
    )
    mirrored = call_build_montage(
        synthetic_sources,
        tmp_path / "mirrored",
        recipe=[{"source_id": "src_asym", "start": 1.0, "end": 3.0, "mirror": True}],
    )
    tl = _assert_valid_result(mirrored, set(synthetic_sources))

    plain_frame = decode_frame_rgb(plain.video_path, 1.0)
    mirror_frame = decode_frame_rgb(mirrored.video_path, 1.0)
    w = plain_frame.shape[1]

    # Source has bright left half and dark right half.
    assert plain_frame[:, : w // 2].mean() > 170
    assert plain_frame[:, w // 2 :].mean() < 70
    # Mirrored output must have dark left half and bright right half.
    assert mirror_frame[:, : w // 2].mean() < 70
    assert mirror_frame[:, w // 2 :].mean() > 170
    assert any(op.kind is EditKind.MIRRORED for op in tl.edits)


def test_recipe_crop_removes_outer_border_and_records_edit(synthetic_sources, tmp_path):
    plain = call_build_montage(
        synthetic_sources,
        tmp_path / "plain",
        recipe=[{"source_id": "src_bordered", "start": 1.0, "end": 3.0, "crop": False}],
    )
    cropped = call_build_montage(
        synthetic_sources,
        tmp_path / "cropped",
        recipe=[{"source_id": "src_bordered", "start": 1.0, "end": 3.0, "crop": True}],
    )
    tl = _assert_valid_result(cropped, set(synthetic_sources))

    plain_frame = decode_frame_rgb(plain.video_path, 1.0)
    crop_frame = decode_frame_rgb(cropped.video_path, 1.0)

    # Uncropped outer 2px edge is bright red (R >> B).
    assert plain_frame[:2, :, 0].mean() > 160 and plain_frame[:2, :, 2].mean() < 90
    # Cropped outer 2px edges lose the red border on at least two sides (blue interior reaches edge).
    edges = (crop_frame[:2, :], crop_frame[-2:, :], crop_frame[:, :2], crop_frame[:, -2:])
    blue_edges = sum(1 for edge in edges if edge[:, :, 2].mean() > edge[:, :, 0].mean())
    assert blue_edges >= 2, "Cropped video still retains the full outer border"
    assert any(op.kind is EditKind.CROPPED for op in tl.edits)


@pytest.mark.parametrize(("speed", "start", "end", "expected_dur"), [
    (2.0, 1.0, 5.0, 2.0),
    (0.5, 1.0, 3.0, 4.0),
])
def test_recipe_speed_changes_duration_and_records_edit(
    synthetic_sources, tmp_path, speed, start, end, expected_dur
):
    res = call_build_montage(
        synthetic_sources,
        tmp_path / f"speed_{speed}",
        recipe=[{"source_id": "src_bands", "start": start, "end": end, "speed": speed}],
    )
    tl = _assert_valid_result(res, set(synthetic_sources))

    assert tl.duration == pytest.approx(expected_dur, abs=0.2)
    assert len(tl.blocks) == 1
    blk = tl.blocks[0]
    assert blk.reference is not None
    assert blk.reference.start == pytest.approx(start, abs=0.05)
    assert blk.reference.end == pytest.approx(end, abs=0.05)
    assert (blk.query.end - blk.query.start) == pytest.approx(expected_dur, abs=0.2)
    assert any(op.kind is EditKind.SPEED for op in tl.edits)


def test_recipe_overlay_modifies_rendered_pixels(synthetic_sources, tmp_path):
    plain = call_build_montage(
        synthetic_sources,
        tmp_path / "plain",
        recipe=[{"source_id": "src_gray", "start": 1.0, "end": 3.0, "overlay": False}],
    )
    overlaid = call_build_montage(
        synthetic_sources,
        tmp_path / "overlaid",
        recipe=[{"source_id": "src_gray", "start": 1.0, "end": 3.0, "overlay": True}],
    )
    _assert_valid_result(overlaid, set(synthetic_sources))

    plain_frame = decode_frame_rgb(plain.video_path, 1.0).astype(np.int16)
    over_frame = decode_frame_rgb(overlaid.video_path, 1.0).astype(np.int16)
    diff = np.abs(over_frame - plain_frame)
    assert int(diff.max()) > 25 and int(np.count_nonzero(diff > 15)) >= 50, (
        "Overlay option did not render a visible overlay onto the video frames"
    )


def test_recipe_audio_swap_replaces_audio_track_and_records_edit(synthetic_sources, tmp_path):
    res = call_build_montage(
        synthetic_sources,
        tmp_path / "audio_swap",
        recipe=[{
            "source_id": "src_asym",
            "start": 1.0,
            "end": 4.0,
            "audio_source_id": "src_bands",
            "audio_start": 1.0,
        }],
    )
    tl = _assert_valid_result(res, set(synthetic_sources))

    # Video must still come from src_asym (bright left, dark right).
    frame = decode_frame_rgb(res.video_path, 1.5)
    w = frame.shape[1]
    assert frame[:, : w // 2].mean() > 170
    assert frame[:, w // 2 :].mean() < 70

    # Audio must come from src_bands (1100 Hz), not src_asym (440 Hz).
    peak_hz = dominant_audio_hz(res.video_path)
    assert peak_hz == pytest.approx(1100.0, abs=40.0)

    blk = tl.blocks[0]
    assert blk.source_id == "src_asym"
    assert blk.audio_source_id == "src_bands"
    assert blk.audio_reference is not None
    assert blk.audio_reference.start == pytest.approx(1.0, abs=0.1)
    assert blk.audio_reference.end == pytest.approx(4.0, abs=0.2)
    assert any(op.kind is EditKind.AUDIO_REPLACED for op in tl.edits)


def test_recipe_reorder_and_removed_context_edits(synthetic_sources, tmp_path):
    # Reorder: take blue [4..6s] before red [0..2s] from src_bands.
    reordered = call_build_montage(
        synthetic_sources,
        tmp_path / "reordered",
        recipe=[
            {"source_id": "src_bands", "start": 4.0, "end": 6.0},
            {"source_id": "src_bands", "start": 0.0, "end": 2.0},
        ],
    )
    tl_reord = _assert_valid_result(reordered, set(synthetic_sources))
    first_frame = decode_frame_rgb(reordered.video_path, 1.0)
    second_frame = decode_frame_rgb(reordered.video_path, 3.0)
    assert first_frame[:, :, 2].mean() > 160 and first_frame[:, :, 0].mean() < 80  # blue
    assert second_frame[:, :, 0].mean() > 160 and second_frame[:, :, 2].mean() < 80  # red
    assert any(op.kind is EditKind.REORDERED for op in tl_reord.edits)

    # Removed context: take red [0..2s] then blue [4..6s], omitting green [2..4s].
    removed = call_build_montage(
        synthetic_sources,
        tmp_path / "removed",
        recipe=[
            {"source_id": "src_bands", "start": 0.0, "end": 2.0},
            {"source_id": "src_bands", "start": 4.0, "end": 6.0},
        ],
    )
    tl_rem = _assert_valid_result(removed, set(synthetic_sources))
    rem_ops = [op for op in tl_rem.edits if op.kind is EditKind.REMOVED]
    assert rem_ops, "Omitting a middle span of one source must record EditKind.REMOVED"
    assert any(
        op.source_id == "src_bands"
        and op.reference is not None
        and op.reference.start == pytest.approx(2.0, abs=0.15)
        and op.reference.end == pytest.approx(4.0, abs=0.15)
        for op in rem_ops
    )


def test_recipe_multi_source_combined_transforms(synthetic_sources, tmp_path):
    res = call_build_montage(
        synthetic_sources,
        tmp_path / "combined",
        recipe=[
            {"source_id": "src_asym", "start": 0.5, "end": 2.5, "mirror": True},
            {"source_id": "src_bordered", "start": 1.0, "end": 4.0, "crop": True, "speed": 1.5},
            {
                "source_id": "src_gray",
                "start": 1.0,
                "end": 3.0,
                "overlay": True,
                "audio_source_id": "src_bands",
                "audio_start": 0.5,
            },
        ],
    )
    tl = _assert_valid_result(res, set(synthetic_sources))
    assert len(tl.blocks) == 3
    assert tl.duration == pytest.approx(6.0, abs=0.3)
    kinds = {op.kind for op in tl.edits}
    assert {EditKind.MIRRORED, EditKind.CROPPED, EditKind.SPEED, EditKind.AUDIO_REPLACED} <= kinds


# ---------------------------------------------------------------------------
# Negative & adversarial tests
# ---------------------------------------------------------------------------

def test_montage_rejects_invalid_recipes_and_sources(synthetic_sources, tmp_path):
    # Missing source file.
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError)):
        call_build_montage(
            {"missing": tmp_path / "does_not_exist.mp4"},
            tmp_path / "out_missing",
            recipe=[{"source_id": "missing", "start": 0.0, "end": 2.0}],
        )

    # Corrupt source file.
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real mp4 file")
    with pytest.raises((ValueError, RuntimeError, subprocess.CalledProcessError)):
        call_build_montage(
            {"corrupt": corrupt},
            tmp_path / "out_corrupt",
            recipe=[{"source_id": "corrupt", "start": 0.0, "end": 2.0}],
        )

    # Empty sources with seed.
    with pytest.raises(ValueError):
        call_build_montage({}, tmp_path / "out_empty_src", seed=1)

    # Empty recipe.
    with pytest.raises(ValueError):
        call_build_montage(synthetic_sources, tmp_path / "out_empty_rec", recipe=[])

    # Neither seed nor recipe.
    with pytest.raises(ValueError):
        call_build_montage(synthetic_sources, tmp_path / "out_neither")

    # Unknown source_id.
    with pytest.raises((KeyError, ValueError)):
        call_build_montage(
            synthetic_sources,
            tmp_path / "out_unknown",
            recipe=[{"source_id": "no_such_source", "start": 0.0, "end": 2.0}],
        )

    # Inverted interval.
    with pytest.raises(ValueError):
        call_build_montage(
            synthetic_sources,
            tmp_path / "out_inverted",
            recipe=[{"source_id": "src_asym", "start": 4.0, "end": 2.0}],
        )

    # Out-of-bounds clip past source EOF (source is 6s).
    with pytest.raises((ValueError, RuntimeError)):
        call_build_montage(
            synthetic_sources,
            tmp_path / "out_oob",
            recipe=[{"source_id": "src_asym", "start": 50.0, "end": 55.0}],
        )

    # Non-positive speed.
    with pytest.raises(ValueError):
        call_build_montage(
            synthetic_sources,
            tmp_path / "out_speed",
            recipe=[{"source_id": "src_asym", "start": 0.0, "end": 2.0, "speed": 0.0}],
        )


def test_montage_handles_shell_metacharacters_safely(synthetic_sources, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "pwned_marker"
    tricky_path = tmp_path / "clip $(touch pwned_marker) & 1.mp4"
    shutil.copy2(synthetic_sources["src_asym"], tricky_path)

    res = call_build_montage(
        {"src_tricky": tricky_path},
        tmp_path / "out_tricky",
        recipe=[{"source_id": "src_tricky", "start": 0.5, "end": 2.5}],
    )
    _assert_valid_result(res, {"src_tricky"})
    assert not marker.exists(), "Shell command injection occurred while invoking FFmpeg"
