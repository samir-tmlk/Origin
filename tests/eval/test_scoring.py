"""Scoring choices the acceptance tests do not pin down."""

import json
import os
import runpy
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


def test_a_segment_must_be_claimed_for_the_stretch_that_shows_it():
    truth = timeline(block(0, 10, "a"))

    def found(start, end):
        """The right source interval, but attributed only between these montage times."""
        claim = Block(query=Interval(start=start, end=end), source_id="a",
                      reference=Interval(start=0, end=10), correspondence_ids=["c"])  # fmt: skip
        rest = [block(a, b) for a, b in ((0, start), (end, 10)) if b > a]
        blocks = sorted([claim, *rest], key=lambda b: b.query.start)
        return score.score_timeline(timeline(*blocks), truth)["segment_f1"]

    assert found(0, 0.08) == found(5, 5.08) == found(0, 5) == found(0, 9.4) == 0
    assert found(0, 9.6) == found(0.4, 9.7) == 1

    # Half a second is no excuse when the segment itself is that short.
    short = timeline(block(0, 0.5, "a"), block(0.5, 5))
    sliver = timeline(block(0, 0.1, "a"), block(0.1, 5))
    assert score.score_timeline(sliver, short)["segment_f1"] == 0


def test_the_montage_tolerance_grows_with_slow_motion():
    def slow(cut, end):
        span = Interval(start=0, end=end)
        first = Block(query=Interval(start=0, end=cut), source_id="a", reference=span, correspondence_ids=["c"])
        return timeline(first, block(cut, 20))

    truth = slow(10, 5)  # half speed: 0.4 s of source is 0.8 s of montage
    assert score.score_timeline(slow(9.2, 4.6), truth)["segment_f1"] == 1
    assert score.score_timeline(slow(8.8, 4.6), truth)["segment_f1"] == 0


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


def report(state, made=None):
    asset = MediaAsset(id="s", path="s.mp4", duration=1, sha256="0")
    run = Investigation(id="i", submission=asset, state=state, created_at=datetime.now(UTC))
    return Report(investigation=run, timeline=made)


def test_a_run_that_did_not_finish_is_an_error_not_an_abstention():
    nothing_found = timeline(block(0, 1))
    for state in ("failed", "running", "queued"):
        with pytest.raises(RuntimeError, match=state):
            score._as_prediction(report(state, nothing_found))
    for state in ("complete", "partial"):
        with pytest.raises(RuntimeError, match="no timeline"):
            score._as_prediction(report(state))
        assert score._as_prediction(report(state, nothing_found)).partial == (state == "partial")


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

    monkeypatch.setattr(score, "MONTAGES_PER_SOURCE", 1)
    cut_short = score.evaluate_split(
        "tune", lambda montage, indexed: report("partial", perfect(montage, indexed).model_copy(
            update={"edits": []})), corpus_dir=tmp_path)  # fmt: skip
    assert cut_short["n"] == 3 and cut_short["partial_runs"] == 6


def test_without_a_pipeline_the_command_prints_an_error_object_and_no_score(tmp_path, monkeypatch, capsys):
    import origin.orchestrator

    def one_montage(split, predictor, **_):
        return predictor(tmp_path / "montage.mp4", {})

    monkeypatch.delattr(origin.orchestrator, "decompile", raising=False)
    monkeypatch.setattr(score, "evaluate_split", one_montage)
    monkeypatch.setattr(sys, "argv", ["score", "--split", "tune", "--json"])
    assert score.main() == 1
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "does not exist" in result["error"] and result["n"] == 0
    assert result["segment_f1"] is None and result["false_attribution_rate"] is None


def test_the_command_scores_whatever_the_orchestrator_provides(tmp_path, monkeypatch):
    import origin.orchestrator

    def decompile(montage, sources):
        return montage, sources

    monkeypatch.setattr(origin.orchestrator, "decompile", decompile, raising=False)
    assert score.pipeline(tmp_path, {"a": tmp_path}) == (tmp_path, {"a": tmp_path})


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


def test_module_entry_point_accepts_predictions_from_the_imported_scorer():
    # The module entry point executes in a separate namespace from an orchestrator's import.
    entry = runpy.run_path(score.__file__)
    result = score.Prediction(timeline(block(0, 5)), model_tokens=7, api_calls=1, partial=True)
    assert entry["_as_prediction"](result) is result


@pytest.mark.parametrize("start,end", [(5, 5.4), (9.6, 10)])
@pytest.mark.parametrize("audio", [False, True])
def test_separate_edge_claims_count_even_when_naming_a_neighbour(start, end, audio):
    truth = timeline(block(0, 5, "a", sound="a"), block(5, 10, "b", sound="b"), block(10, 15, "a", sound="a"))
    claim = block(start, end, sound="a") if audio else block(start, end, "a")
    prediction = timeline(block(0, start), claim, block(end, 15))
    assert score.score_timeline(prediction, truth, withheld_sources={"b"})["false_attribution_rate"] == 1


def test_a_wrong_neighbour_crossing_the_cut_is_a_false_claim():
    truth = timeline(block(0, 5, "a"), block(5, 10, "b"))
    prediction = timeline(block(0, 5.4, "c"), block(5.4, 10))
    assert score.score_timeline(prediction, truth, withheld_sources={"b"})["false_attribution_rate"] == 1
