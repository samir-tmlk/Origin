"""Offline acceptance tests for T04 evaluator and scorer (`eval/score.py`).

Expected interfaces:
1. CLI (required by the build runner):
       python -m eval.score --split {tune,gate,final} --json
   Prints one JSON object as its last line with `segment_f1`, `false_attribution_rate`, and `n`.
   Scores only what is available in `$ORIGIN_DATA_DIR/corpus` and reports `n`.

2. Python API:
       from eval.score import score_timeline, aggregate_scores, evaluate_split

   - `score_timeline(prediction, truth, *, withheld_sources=frozenset(), candidates=None,
     latency_s=0.0, model_tokens=0, api_calls=0)`
     Returns a dict / BaseModel / dataclass with:
       `segment_precision`, `segment_recall`, `segment_f1`, `boundary_error`,
       `transformation_f1`, `false_attribution_rate`, `source_recall_at_5`,
       `latency_s`, `model_tokens`, `api_calls`.
   - `aggregate_scores(scores)` -> aggregated dict / BaseModel / dataclass including `n`.
   - `evaluate_split(split, predictor, *, corpus_dir, manifest_path=None)`
     Loads only `split`'s available sources from `corpus_dir`, builds deterministic montages
     from a fixed seed per split, evaluates normal + withheld-source attribution by calling
     `predictor(montage_path, indexed_sources)`, and returns the aggregated summary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from origin.contracts import Block, EditKind, EditOperation, Interval, Timeline

from .conftest import (
    FETCH_SCRIPT,
    REPO_ROOT,
    SPLITS,
    as_dict,
    clone_manifest_with_entries,
    load_raw_manifest,
    probe_duration,
    stream_md5,
)


def call_score_timeline(*args, **kwargs) -> dict:
    from eval.score import score_timeline

    return as_dict(score_timeline(*args, **kwargs))


def call_aggregate_scores(scores) -> dict:
    from eval.score import aggregate_scores

    return as_dict(aggregate_scores(scores))


def call_evaluate_split(*args, **kwargs) -> dict:
    from eval.score import evaluate_split

    return as_dict(evaluate_split(*args, **kwargs))


def _block(
    q0: float,
    q1: float,
    source_id: str | None = None,
    r0: float | None = None,
    r1: float | None = None,
    cid: str = "c1",
) -> Block:
    if source_id is None:
        return Block(query=Interval(start=q0, end=q1))
    assert r0 is not None and r1 is not None
    return Block(
        query=Interval(start=q0, end=q1),
        source_id=source_id,
        reference=Interval(start=r0, end=r1),
        correspondence_ids=[cid],
    )


def _edit(kind: EditKind, q0: float, q1: float, source_id: str = "src_a") -> EditOperation:
    return EditOperation(
        kind=kind,
        query=Interval(start=q0, end=q1),
        source_id=source_id,
        evidence_ids=["e1"],
    )


def _empty_timeline(duration: float, asset_id: str = "sub") -> Timeline:
    return Timeline(
        submission_asset_id=asset_id,
        duration=duration,
        blocks=[Block(query=Interval(start=0.0, end=duration))],
        edits=[],
    )


def _sample_truth() -> Timeline:
    return Timeline(
        submission_asset_id="sub_1",
        duration=15.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 10.0, "src_b", 2.0, 7.0, "c2"),
            _block(10.0, 15.0, "src_c", 20.0, 25.0, "c3"),
        ],
        edits=[
            _edit(EditKind.CROPPED, 0.0, 5.0, "src_a"),
            _edit(EditKind.MIRRORED, 5.0, 10.0, "src_b"),
        ],
    )


# ---------------------------------------------------------------------------
# Core scoring invariants
# ---------------------------------------------------------------------------

def test_scoring_truth_against_itself_is_perfect():
    truth = _sample_truth()
    result = call_score_timeline(
        truth,
        truth,
        candidates=[["src_a", "d1"], ["d1", "src_b"], ["d1", "d2", "d3", "d4", "src_c"]],
        latency_s=1.25,
        model_tokens=100,
        api_calls=2,
    )
    assert result["segment_precision"] == pytest.approx(1.0)
    assert result["segment_recall"] == pytest.approx(1.0)
    assert result["segment_f1"] == pytest.approx(1.0)
    assert result["boundary_error"] == pytest.approx(0.0)
    assert result["transformation_f1"] == pytest.approx(1.0)
    assert result["false_attribution_rate"] == pytest.approx(0.0)
    assert result["source_recall_at_5"] == pytest.approx(1.0)
    assert result["latency_s"] == pytest.approx(1.25)
    assert result["model_tokens"] == 100
    assert result["api_calls"] == 2


def test_empty_prediction_scores_zero_recall_and_zero_false_attribution():
    truth = _sample_truth()
    empty = _empty_timeline(truth.duration, truth.submission_asset_id)
    result = call_score_timeline(empty, truth, candidates=[[], [], []])
    assert result["segment_recall"] == pytest.approx(0.0)
    assert result["segment_f1"] == pytest.approx(0.0)
    assert result["transformation_f1"] == pytest.approx(0.0)
    assert result["false_attribution_rate"] == pytest.approx(0.0)
    assert result["source_recall_at_5"] == pytest.approx(0.0)


def test_segment_matching_respects_half_second_tolerance():
    truth = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 10.0, "src_b", 20.0, 25.0, "c2"),
        ],
    )

    # Shifted by 0.3s (within ±0.5s tolerance) -> perfect match.
    within = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.3, "src_a", 10.3, 15.3, "c1"),
            _block(5.3, 10.0, "src_b", 20.3, 25.0, "c2"),
        ],
    )
    res_within = call_score_timeline(within, truth)
    assert res_within["segment_precision"] == pytest.approx(1.0)
    assert res_within["segment_recall"] == pytest.approx(1.0)
    assert res_within["segment_f1"] == pytest.approx(1.0)

    # Reference interval shifted by +0.8s (outside ±0.5s tolerance) -> fails match.
    outside_ref = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.8, 15.8, "c1"),
            _block(5.0, 10.0, "src_b", 20.0, 25.0, "c2"),
        ],
    )
    res_outside = call_score_timeline(outside_ref, truth)
    assert res_outside["segment_precision"] == pytest.approx(0.5)
    assert res_outside["segment_recall"] == pytest.approx(0.5)
    assert res_outside["segment_f1"] == pytest.approx(0.5)

    # Wrong source_id with exact intervals -> zero precision and recall.
    wrong_src = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_b", 10.0, 15.0, "c1"),
            _block(5.0, 10.0, "src_a", 20.0, 25.0, "c2"),
        ],
    )
    res_wrong = call_score_timeline(wrong_src, truth)
    assert res_wrong["segment_precision"] == pytest.approx(0.0)
    assert res_wrong["segment_recall"] == pytest.approx(0.0)
    assert res_wrong["segment_f1"] == pytest.approx(0.0)


def test_segment_matching_is_one_to_one_against_duplicate_predictions():
    """Adversarial: two predicted blocks within ±0.5s of one ground-truth block must not double-count."""
    truth = Timeline(
        submission_asset_id="sub",
        duration=6.0,
        blocks=[
            _block(0.0, 0.6, "src_a", 1.0, 1.6, "c1"),
            _block(0.6, 6.0, "src_b", 10.0, 15.4, "c2"),
        ],
    )
    # Two adjacent tiny blocks both within ±0.5s of truth block 0; truth block 1 is unattributed.
    pred = Timeline(
        submission_asset_id="sub",
        duration=6.0,
        blocks=[
            _block(0.0, 0.3, "src_a", 1.0, 1.3, "p1"),
            _block(0.3, 0.6, "src_a", 1.3, 1.6, "p2"),
            _block(0.6, 6.0),
        ],
    )
    res = call_score_timeline(pred, truth)
    assert res["segment_recall"] <= 0.5 + 1e-6, "One ground-truth block cannot be matched twice"
    assert res["segment_precision"] <= 0.5 + 1e-6, "Duplicate matching block must be a false positive"
    assert 0.0 <= res["segment_f1"] <= 1.0


def test_boundary_error_is_median_of_internal_cuts():
    # Two blocks -> 1 internal cut at 5.0 vs 5.3 (must NOT be diluted to 0.0 by endpoints 0.0 & 10.0).
    truth_2 = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 0.0, 5.0, "c1"),
            _block(5.0, 10.0, "src_b", 0.0, 5.0, "c2"),
        ],
    )
    pred_2 = Timeline(
        submission_asset_id="sub",
        duration=10.0,
        blocks=[
            _block(0.0, 5.3, "src_a", 0.0, 5.3, "c1"),
            _block(5.3, 10.0, "src_b", 0.3, 5.0, "c2"),
        ],
    )
    assert call_score_timeline(pred_2, truth_2)["boundary_error"] == pytest.approx(0.3, abs=1e-6)

    # Four blocks -> 3 internal cuts shifted by [0.1, 0.4, 1.2]: median is 0.4 (mean would be 0.567).
    truth_4 = Timeline(
        submission_asset_id="sub",
        duration=12.0,
        blocks=[
            _block(0.0, 3.0, "src_a", 0.0, 3.0, "c1"),
            _block(3.0, 6.0, "src_b", 0.0, 3.0, "c2"),
            _block(6.0, 9.0, "src_c", 0.0, 3.0, "c3"),
            _block(9.0, 12.0, "src_d", 0.0, 3.0, "c4"),
        ],
    )
    pred_4 = Timeline(
        submission_asset_id="sub",
        duration=12.0,
        blocks=[
            _block(0.0, 3.1, "src_a", 0.0, 3.1, "c1"),
            _block(3.1, 6.4, "src_b", 0.1, 3.4, "c2"),
            _block(6.4, 10.2, "src_c", 0.4, 4.2, "c3"),
            _block(10.2, 12.0, "src_d", 1.2, 3.0, "c4"),
        ],
    )
    assert call_score_timeline(pred_4, truth_4)["boundary_error"] == pytest.approx(0.4, abs=1e-6)


def test_transformation_f1_partial_wrong_and_spurious():
    truth = _sample_truth()  # CROPPED on [0,5] and MIRRORED on [5,10]

    # Partial: 1 of 2 true edits -> P=1, R=0.5, F1=2/3.
    partial = truth.model_copy(update={"edits": [_edit(EditKind.CROPPED, 0.0, 5.0, "src_a")]})
    assert call_score_timeline(partial, truth)["transformation_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)

    # Wrong edit kinds -> F1=0.
    wrong = truth.model_copy(update={"edits": [_edit(EditKind.SPEED, 0.0, 5.0, "src_a")]})
    assert call_score_timeline(wrong, truth)["transformation_f1"] == pytest.approx(0.0)

    # Extra spurious edits: 2 right + 2 spurious -> P=0.5, R=1.0, F1=2/3.
    spurious = truth.model_copy(
        update={
            "edits": [
                *truth.edits,
                _edit(EditKind.SPEED, 10.0, 15.0, "src_c"),
                _edit(EditKind.AUDIO_REPLACED, 10.0, 15.0, "src_c"),
            ]
        }
    )
    assert call_score_timeline(spurious, truth)["transformation_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)


def test_false_attribution_rate_with_withheld_sources_and_unattributed_truth():
    truth = _sample_truth()  # src_a [0,5], src_b [5,10], src_c [10,15]
    withheld = {"src_b", "src_c"}

    # Honest abstention on both withheld segments -> FAR = 0.0.
    honest = Timeline(
        submission_asset_id="sub_1",
        duration=15.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 10.0),
            _block(10.0, 15.0),
        ],
    )
    assert call_score_timeline(honest, truth, withheld_sources=withheld)["false_attribution_rate"] == pytest.approx(0.0)

    # One withheld segment falsely attributed to src_a, one left unattributed -> FAR = 0.5.
    half_false = Timeline(
        submission_asset_id="sub_1",
        duration=15.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 10.0, "src_a", 0.0, 5.0, "c_bad"),
            _block(10.0, 15.0),
        ],
    )
    assert call_score_timeline(half_false, truth, withheld_sources=withheld)[
        "false_attribution_rate"
    ] == pytest.approx(0.5)

    # Both withheld segments attributed (even guessing the withheld ID itself!) -> FAR = 1.0.
    all_false = Timeline(
        submission_asset_id="sub_1",
        duration=15.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 10.0, "src_b", 2.0, 7.0, "c_bad1"),
            _block(10.0, 15.0, "src_a", 1.0, 6.0, "c_bad2"),
        ],
    )
    assert call_score_timeline(all_false, truth, withheld_sources=withheld)[
        "false_attribution_rate"
    ] == pytest.approx(1.0)

    # Partial overlap false attribution on a withheld segment must still be caught (> 0).
    partial_false = Timeline(
        submission_asset_id="sub_1",
        duration=15.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 10.0, 15.0, "c1"),
            _block(5.0, 7.5, "src_a", 0.0, 2.5, "c_bad"),
            _block(7.5, 15.0),
        ],
    )
    assert call_score_timeline(partial_false, truth, withheld_sources=withheld)["false_attribution_rate"] > 0.0

    # Ground-truth unattributed block (unknown footage) falsely attributed -> FAR = 1.0.
    truth_unattr = Timeline(
        submission_asset_id="sub_2",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 0.0, 5.0, "c1"),
            _block(5.0, 10.0),
        ],
    )
    pred_hallucinated = Timeline(
        submission_asset_id="sub_2",
        duration=10.0,
        blocks=[
            _block(0.0, 5.0, "src_a", 0.0, 5.0, "c1"),
            _block(5.0, 10.0, "src_a", 5.0, 10.0, "c2"),
        ],
    )
    assert call_score_timeline(pred_hallucinated, truth_unattr)["false_attribution_rate"] == pytest.approx(1.0)


def test_source_recall_at_5_enforces_strict_top_5_cutoff():
    truth = _sample_truth()  # src_a, src_b, src_c
    # src_a at rank 1 (hit), src_b at rank 5 (hit), src_c at rank 6 (miss!).
    cands = [
        ["src_a", "d1", "d2"],
        ["d1", "d2", "d3", "d4", "src_b", "d5"],
        ["d1", "d2", "d3", "d4", "d5", "src_c"],
    ]
    res = call_score_timeline(truth, truth, candidates=cands)
    assert res["source_recall_at_5"] == pytest.approx(2.0 / 3.0, abs=1e-6)


def test_aggregate_scores_empty_and_nonempty():
    empty_agg = call_aggregate_scores([])
    assert empty_agg["n"] == 0
    assert empty_agg["segment_f1"] == pytest.approx(0.0)
    assert empty_agg["false_attribution_rate"] == pytest.approx(0.0)

    truth = _sample_truth()
    s1 = call_score_timeline(truth, truth, latency_s=1.0, model_tokens=50, api_calls=1)
    s2 = call_score_timeline(_empty_timeline(truth.duration), truth, latency_s=3.0, model_tokens=150, api_calls=3)
    agg = call_aggregate_scores([s1, s2])
    assert agg["n"] == 2
    assert agg["segment_f1"] == pytest.approx(0.5, abs=1e-6)
    assert agg["false_attribution_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# End-to-end integration: montage -> scorer
# ---------------------------------------------------------------------------

def test_generated_montage_ground_truth_scores_perfect_and_empty_scores_zero(synthetic_sources, tmp_path):
    from eval.montage import build_montage

    res = build_montage(synthetic_sources, tmp_path / "m1", seed=77)
    gt = Timeline.model_validate_json(res.timeline_path.read_text(encoding="utf-8"))

    perfect = call_score_timeline(gt, gt)
    assert perfect["segment_precision"] == pytest.approx(1.0)
    assert perfect["segment_recall"] == pytest.approx(1.0)
    assert perfect["segment_f1"] == pytest.approx(1.0)
    assert perfect["boundary_error"] == pytest.approx(0.0)
    assert perfect["false_attribution_rate"] == pytest.approx(0.0)

    empty = call_score_timeline(_empty_timeline(gt.duration, gt.submission_asset_id), gt)
    assert empty["segment_recall"] == pytest.approx(0.0)
    assert empty["segment_f1"] == pytest.approx(0.0)
    assert empty["false_attribution_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Build-runner CLI contract tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("split", SPLITS)
def test_cli_reports_json_last_line_with_zero_available_sources(split, tmp_path):
    env = {**os.environ, "ORIGIN_DATA_DIR": str(tmp_path / "empty_data")}
    proc = subprocess.run(
        [sys.executable, "-m", "eval.score", "--split", split, "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"eval.score --split {split} --json failed:\n{proc.stdout}\n{proc.stderr}"
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert lines, "eval.score produced no stdout"
    payload = json.loads(lines[-1])
    assert isinstance(payload, dict)
    for key in ("segment_f1", "false_attribution_rate", "n"):
        assert key in payload, f"Missing required runner key {key!r} in {payload}"
    assert payload["n"] == 0, f"Expected n=0 with empty ORIGIN_DATA_DIR, got {payload}"
    assert payload["segment_f1"] == pytest.approx(0.0)
    assert payload["false_attribution_rate"] == pytest.approx(0.0)


def test_cli_rejects_invalid_split(tmp_path):
    import eval.score  # noqa: F401  # must exist before testing CLI argument validation

    env = {**os.environ, "ORIGIN_DATA_DIR": str(tmp_path / "empty_data")}
    proc = subprocess.run(
        [sys.executable, "-m", "eval.score", "--split", "not_a_split", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0, "eval.score must reject unknown split names"


# ---------------------------------------------------------------------------
# Split isolation, fixed seeds, partial availability, and withheld evaluation
# ---------------------------------------------------------------------------

def _populate_synthetic_corpus(local_server, split_synthetic_clips, tmp_path: Path, splits_to_fetch=SPLITS):
    """Fetch synthetic clips via corpus/fetch.py so layout matches the implementation's own convention."""
    raw_template = load_raw_manifest()
    all_specs = []
    fetch_specs = []
    for split in SPLITS:
        for src_id, clip_path in split_synthetic_clips[split].items():
            url, sha = local_server.add_file(f"/{src_id}.mp4", clip_path)
            spec = {
                "id": src_id,
                "url": url,
                "sha256": sha,
                "split": split,
                "size_bytes": clip_path.stat().st_size,
            }
            all_specs.append(spec)
            if split in splits_to_fetch:
                fetch_specs.append(spec)

    full_manifest = tmp_path / "manifest_full.json"
    full_manifest.write_text(json.dumps(clone_manifest_with_entries(raw_template, all_specs)), encoding="utf-8")

    fetch_manifest = tmp_path / "manifest_fetch.json"
    fetch_manifest.write_text(json.dumps(clone_manifest_with_entries(raw_template, fetch_specs)), encoding="utf-8")

    data_dir = tmp_path / "data"
    env = {**os.environ, "ORIGIN_DATA_DIR": str(data_dir)}
    proc = subprocess.run(
        [sys.executable, str(FETCH_SCRIPT), "--manifest", str(fetch_manifest)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Synthetic corpus fetch failed:\n{proc.stdout}\n{proc.stderr}"
    return data_dir / "corpus", full_manifest


def test_evaluate_split_isolation_fixed_seed_and_withheld_sources(
    local_server, split_synthetic_clips, tmp_path
):
    corpus_dir, manifest_path = _populate_synthetic_corpus(local_server, split_synthetic_clips, tmp_path)

    def make_recording_empty_predictor():
        calls: list[tuple[str, frozenset[str]]] = []

        def predict(montage_path: Path, indexed_sources: dict[str, Path]) -> Timeline:
            dur = probe_duration(montage_path)
            calls.append((stream_md5(montage_path, "0:v:0"), frozenset(indexed_sources)))
            return _empty_timeline(dur)

        return predict, calls

    # 1) Split isolation: each split only ever exposes its own source videos.
    seen_per_split: dict[str, set[str]] = {}
    for split in SPLITS:
        predict, calls = make_recording_empty_predictor()
        summary = call_evaluate_split(split, predict, corpus_dir=corpus_dir, manifest_path=manifest_path)
        assert summary["n"] > 0
        assert summary["segment_f1"] == pytest.approx(0.0)
        assert summary["false_attribution_rate"] == pytest.approx(0.0)
        all_seen = set().union(*(srcs for _, srcs in calls))
        expected = set(split_synthetic_clips[split])
        assert all_seen <= expected, f"Split {split!r} leaked sources from another split: {all_seen - expected}"
        assert all_seen, f"Split {split!r} exposed no sources"
        seen_per_split[split] = all_seen
        # At least one evaluation pass must withhold a source from indexed_sources.
        assert any(len(srcs) < len(expected) for _, srcs in calls), (
            f"Split {split!r} never ran a withheld-source evaluation"
        )

    assert seen_per_split["tune"].isdisjoint(seen_per_split["gate"])
    assert seen_per_split["tune"].isdisjoint(seen_per_split["final"])
    assert seen_per_split["gate"].isdisjoint(seen_per_split["final"])

    # 2) Fixed seed per split: re-running `tune` produces the exact same montages.
    predict_a, calls_a = make_recording_empty_predictor()
    predict_b, calls_b = make_recording_empty_predictor()
    call_evaluate_split("tune", predict_a, corpus_dir=corpus_dir, manifest_path=manifest_path)
    call_evaluate_split("tune", predict_b, corpus_dir=corpus_dir, manifest_path=manifest_path)
    assert calls_a == calls_b, "Same split must generate identical montages from its fixed seed"

    # 3) A predictor that always hallucinates a source gets positive false_attribution_rate.
    def lying_predictor(montage_path: Path, indexed_sources: dict[str, Path]) -> Timeline:
        dur = probe_duration(montage_path)
        guess = next(iter(sorted(indexed_sources)), "hallucinated_source")
        return Timeline(
            submission_asset_id=montage_path.stem,
            duration=dur,
            blocks=[_block(0.0, dur, guess, 0.0, dur, "c_lie")],
        )

    lie_summary = call_evaluate_split("tune", lying_predictor, corpus_dir=corpus_dir, manifest_path=manifest_path)
    assert lie_summary["n"] > 0
    assert lie_summary["false_attribution_rate"] > 0.0, (
        "Hallucinating attributions when true sources are withheld must yield false_attribution_rate > 0"
    )


def test_evaluate_split_scores_only_available_sources(local_server, split_synthetic_clips, tmp_path):
    # Only populate `tune` on disk; `gate` and `final` files are missing.
    corpus_dir, manifest_path = _populate_synthetic_corpus(
        local_server, split_synthetic_clips, tmp_path, splits_to_fetch=("tune",)
    )

    def empty_predictor(montage_path: Path, indexed_sources: dict[str, Path]) -> Timeline:
        return _empty_timeline(probe_duration(montage_path))

    tune_res = call_evaluate_split("tune", empty_predictor, corpus_dir=corpus_dir, manifest_path=manifest_path)
    gate_res = call_evaluate_split("gate", empty_predictor, corpus_dir=corpus_dir, manifest_path=manifest_path)
    final_res = call_evaluate_split("final", empty_predictor, corpus_dir=corpus_dir, manifest_path=manifest_path)

    assert tune_res["n"] > 0
    assert gate_res["n"] == 0
    assert final_res["n"] == 0
