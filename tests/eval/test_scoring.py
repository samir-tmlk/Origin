"""Scoring choices the acceptance tests do not pin down."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from corpus.fetch import load_manifest
from eval import score
from origin.contracts import (
    Block,
    EditKind,
    EditOperation,
    Interval,
    Investigation,
    MediaAsset,
    Report,
    Timeline,
)

ROOT = Path(__file__).resolve().parents[2]


def block(start, end, source=None, at=0.0, sound=None):
    span = Interval(start=at, end=at + end - start)
    return Block(
        query=Interval(start=start, end=end),
        source_id=source,
        reference=span if source else None,
        audio_source_id=sound,
        audio_reference=span if sound else None,
        correspondence_ids=["c"] if source else [],
    )


def timeline(*blocks, edits=()):
    return Timeline(
        submission_asset_id="s", duration=blocks[-1].query.end, blocks=list(blocks), edits=list(edits)
    )


def edit(kind, query=None, source="a", reference=None):
    return EditOperation(
        kind=kind,
        query=Interval(start=query[0], end=query[1]) if query else None,
        source_id=source,
        reference=Interval(start=reference[0], end=reference[1]) if reference else None,
        evidence_ids=["e"],
    )


def test_a_late_cut_next_to_a_withheld_segment_is_not_a_false_attribution():
    truth = timeline(block(0, 5, "a"), block(5, 10, "b"), block(10, 15, "c"))
    slop = timeline(block(0, 5.4, "a"), block(5.4, 9.6), block(9.6, 15, "c"))
    claim = timeline(block(0, 6, "a"), block(6, 10), block(10, 15, "c"))
    assert score.score_timeline(slop, truth, withheld_sources={"b"})["false_attribution_rate"] == 0
    assert score.score_timeline(claim, truth, withheld_sources={"b"})["false_attribution_rate"] == 1


def test_naming_the_wrong_sound_source_is_a_false_attribution():
    truth = timeline(block(0, 5, "a", sound="b"))
    honest = timeline(block(0, 5, "a"))
    guess = timeline(block(0, 5, "a", sound="a"))
    assert score.score_timeline(honest, truth, withheld_sources={"b"})["false_attribution_rate"] == 0
    assert score.score_timeline(guess, truth, withheld_sources={"b"})["false_attribution_rate"] == 1
    # The sound may be named when only the picture's source is withheld.
    sound_only = timeline(block(0, 5, sound="b"))
    assert score.score_timeline(sound_only, truth, withheld_sources={"a"})["false_attribution_rate"] == 0


def test_removed_spans_are_matched_by_the_source_span_they_omit():
    blocks = (block(0, 5, "a"), block(5, 10, "a", at=20))
    truth = timeline(*blocks, edits=[edit(EditKind.REMOVED, reference=(5, 20))])
    near = timeline(*blocks, edits=[edit(EditKind.REMOVED, query=(5, 6), reference=(5.3, 19.8))])
    far = timeline(*blocks, edits=[edit(EditKind.REMOVED, reference=(5, 18))])
    assert score.score_timeline(near, truth)["edits"]["removed"] == {"hits": 1, "predicted": 1, "truth": 1}
    assert score.score_timeline(far, truth)["edits"]["removed"]["hits"] == 0


def test_an_edit_in_the_wrong_place_does_not_count():
    blocks = (block(0, 5, "a"), block(5, 10, "b"))
    truth = timeline(*blocks, edits=[edit(EditKind.MIRRORED, (0, 5))])
    wrong = timeline(*blocks, edits=[edit(EditKind.MIRRORED, (5, 10))])
    assert score.score_timeline(wrong, truth)["transformation_f1"] == 0


def test_what_was_not_measured_is_null_not_zero():
    truth = timeline(block(0, 5, "a"), block(5, 10, "b"))
    result = score.score_timeline(timeline(block(0, 10)), truth, model_tokens=None)
    assert result["source_recall_at_5"] is None and result["boundary_error"] is None
    summary = score.aggregate_scores([result])
    assert summary["source_recall_at_5"] is None and summary["model_tokens"] is None
    with pytest.raises(ValueError):
        score.score_timeline(truth, truth, candidates=[["a"]])


def test_false_attributions_are_pooled_over_the_segments_where_one_was_possible():
    truth = timeline(block(0, 5, "a"), block(5, 10, "b"))
    indexed = [score.score_timeline(truth, truth) for _ in range(9)]
    withheld = score.score_timeline(truth, truth, withheld_sources={"b"})
    assert score.aggregate_scores([*indexed, withheld])["false_attribution_rate"] == 1


def test_candidates_are_looked_up_by_time():
    truth = timeline(block(0, 5, "a"), block(5, 10, "b"))
    found = score.Prediction(truth, [(Interval(start=4, end=10), ["b"]), (Interval(start=0, end=4), ["x", "a"])])
    assert score._candidates(found, truth) == [["x", "a"], ["b"]]


def test_a_report_without_a_timeline_is_an_error_not_an_abstention():
    now = datetime.now(UTC)
    asset = MediaAsset(id="s", path="s.mp4", duration=1, sha256="0")
    failed = Report(investigation=Investigation(id="i", submission=asset, state="failed", created_at=now))
    with pytest.raises(RuntimeError):
        score._as_prediction(failed)


def test_evaluation_scores_a_perfect_predictor_perfectly_and_lets_crashes_out(tmp_path, monkeypatch):
    sources = {}
    for i, name in enumerate(("red", "green", "blue")):
        sources[name] = tmp_path / f"{name}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=10:d=8,hue=h={120 * i}",
             "-f", "lavfi", "-i", f"sine=f={400 + 200 * i}:d=8", str(sources[name])],
            check=True,
        )  # fmt: skip
    monkeypatch.setattr(score, "local_sources", lambda *_: sources)
    truths = []
    build = score.build_montage

    def remember(*args, **kwargs):
        made = build(*args, **kwargs)
        truths.append(made.timeline)
        return made

    monkeypatch.setattr(score, "build_montage", remember)

    def perfect(montage, indexed):
        assert montage.is_file() and not list(montage.parent.glob("*.json"))  # the truth is not beside it
        blocks = [
            b.model_copy(update={
                "source_id": b.source_id if b.source_id in indexed else None,
                "audio_source_id": b.audio_source_id if b.audio_source_id in indexed else None,
            }) for b in truths[-1].blocks
        ]  # fmt: skip
        return truths[-1].model_copy(update={"blocks": blocks})

    summary = score.evaluate_split("tune", perfect, corpus_dir=tmp_path)
    assert summary["n"] == 6 and summary["unknowable_segments"] >= 6
    assert summary["segment_f1"] == summary["transformation_f1"] == 1
    assert summary["false_attribution_rate"] == 0
    assert all(t["recall"] == 1 for t in summary["segments_by_treatment"].values())
    json.dumps(summary)

    def broken(montage, indexed):
        raise OSError("disk full")

    with pytest.raises(OSError):
        score.evaluate_split("tune", broken, corpus_dir=tmp_path)


def test_the_command_fails_loudly_when_there_is_no_pipeline_to_score(tmp_path, monkeypatch):
    import origin.orchestrator

    monkeypatch.delattr(origin.orchestrator, "decompile", raising=False)
    with pytest.raises(SystemExit, match="does not exist"):
        score.pipeline(tmp_path / "montage.mp4", {})


def test_the_command_rejects_damaged_sources(tmp_path):
    entry = next(e for e in load_manifest() if e.split == "gate")
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / entry.filename).write_bytes(b"half a download")
    done = subprocess.run(
        [sys.executable, "-m", "eval.score", "--split", "gate", "--json"],
        cwd=ROOT, env={**os.environ, "ORIGIN_DATA_DIR": str(tmp_path)}, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(done.stdout.splitlines()[-1])["n"] == 0
    assert f"{entry.id} (damaged)" in done.stderr
