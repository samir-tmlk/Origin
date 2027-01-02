"""The interpretation stage. Every model answer here is synthetic, written by hand; no network is used."""

import json
import subprocess
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from google import genai
from google.genai import types

import origin.perception  # noqa: F401 - loaded before its client class is replaced
from origin.contracts import (
    Block,
    EditKind,
    EditOperation,
    Evidence,
    Finding,
    Interval,
    MediaAsset,
    Observation,
    Status,
    Tier,
    Timeline,
)
from origin.orchestrator import decompile
from origin.orchestrator.decode import cut
from origin.orchestrator.interpret import MAX_EDITS, Roles, _differing_subtitles, interpret

from .conftest import ffmpeg, through_ledger

SUBMISSION = MediaAsset(id="asset-sub", path="unused.mp4", duration=12, sha256="0" * 64)


def seen(start, end, kind, text, ref="asset-sub"):
    interval = Interval(start=start, end=end)
    return Observation(asset_or_source_id=ref, interval=interval, kind=kind, text=text, producer="gemini:synthetic")


def measured(name):
    return Evidence(id=name, tier=Tier.MEASURED, producer="aligner", summary=name, created_at=datetime.now(UTC))


def edit(kind, query, reference, source="one", evidence="ev"):
    return EditOperation(
        kind=kind,
        query=Interval(start=query[0], end=query[1]),
        source_id=source,
        reference=Interval(start=reference[0], end=reference[1]),
        evidence_ids=[evidence],
    )


def timeline(*edits, blocks=None):
    blocks = blocks or [Block(query=Interval(start=0, end=12))]
    return Timeline(submission_asset_id="asset-sub", duration=12, blocks=blocks, edits=list(edits))


class Models:
    """All three roles, answering with fixed synthetic text and keeping what they were given."""

    def __init__(self, submitted=(), passage=None, verdict=lambda finding: finding):
        self.submitted = list(submitted) or [seen(0, 2, "speech", "kept words")]
        self.passage = passage
        self.verdict = verdict
        self.explained, self.challenged, self.wanted = [], [], []

    def observe(self, asset, ref_id):
        if asset is SUBMISSION:
            return self.submitted
        if self.passage is not None:
            return self.passage
        return [seen(0, asset.duration + 0.03, "speech", "source words", ref_id)]

    def explain(self, edit, submitted, source, evidence):
        self.explained.append((edit, submitted, source))
        name = f"reading-{len(self.explained)}"
        return Finding(
            id=name, statement=name, status=Status.PARTIAL, evidence_ids=edit.evidence_ids, interpretation=True
        )

    def challenge(self, finding, evidence):
        self.challenged.append((finding, evidence))
        return self.verdict(finding)

    def run(self, line, evidence=("ev",)):
        def passage(source_id, wanted, folder):
            self.wanted.append((source_id, wanted.start, wanted.end))
            clip = MediaAsset(id="clip", path="clip.mp4", duration=wanted.end - wanted.start, sha256="1" * 64)
            return clip, wanted

        return interpret(SUBMISSION, line, [measured(i) for i in evidence], Roles(self, self, self), passage)


def test_omitted_words_are_placed_inside_the_omitted_passage():
    models = Models()
    result = models.run(timeline(edit(EditKind.REMOVED, (3.9, 4.1), (4, 7.5))))
    assert models.wanted == [("one", 4, 7.5)]  # nothing beside it
    ((_, _, source),) = models.explained
    assert [(o.interval.start, o.interval.end) for o in source] == [(4, 7.5)]
    assert not result.unresolved and not result.failed


def test_an_order_is_read_with_its_surroundings():
    models = Models()
    models.run(timeline(edit(EditKind.REORDERED, (4, 8), (3, 7))))
    assert models.wanted == [("one", 0, 12)]


def test_replaced_sound_is_compared_with_what_the_picture_was_recorded_with():
    def block(start, end, source, reference):
        place = Interval(start=reference, end=reference + end - start)
        query = Interval(start=start, end=end)
        return Block(query=query, source_id=source, reference=place, correspondence_ids=["c"])

    blocks = [block(0, 3, "one", 10), block(3, 12, "two", 20)]
    swap = edit(EditKind.AUDIO_REPLACED, (1, 8), (50, 57), source="three")
    models = Models()
    result = models.run(timeline(swap, blocks=blocks))
    assert models.wanted == [("two", 20, 25)]
    assert models.explained[0][0].kind is EditKind.AUDIO_REPLACED
    assert "ev" in result.findings[0].evidence_ids


def test_the_skeptic_sees_the_words_and_the_report_keeps_them():
    models = Models()
    result = models.run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    ((_, evidence),) = models.challenged
    shown = json.dumps([e.data for e in evidence])
    assert "kept words" in shown and "source words" in shown
    readings = [e for e in evidence if e.id != "ev"]
    assert {e.tier for e in readings} == {Tier.OBSERVED}
    assert result.evidence == readings
    assert result.findings[0].evidence_ids == ["ev", *(e.id for e in readings)]


@pytest.mark.parametrize(
    "verdict",
    [
        lambda f: f.model_copy(update={"status": Status.SUPPORTED}),
        lambda f: f.model_copy(update={"statement": "another claim"}),
    ],
)
def test_a_challenge_that_oversteps_publishes_nothing(verdict):
    result = Models(verdict=verdict).run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    assert not result.findings and not result.evidence
    assert result.failed
    assert "was not interpreted: the challenge" in result.unresolved[0]


def test_a_passage_with_nothing_in_it_is_not_explained():
    models = Models(passage=[])
    result = models.run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    assert not models.explained and not result.findings
    assert not result.failed
    assert "was not interpreted" in result.unresolved[0]


def test_edits_past_the_limit_are_named():
    edits = [edit(EditKind.REMOVED, (i, i + 0.1), (20 + 2 * i, 21 + 2 * i)) for i in range(MAX_EDITS + 2)]
    models = Models()
    result = models.run(timeline(*edits))
    assert len(result.findings) == len(models.explained) == MAX_EDITS
    assert len(result.unresolved) == 2
    assert not result.failed


@pytest.mark.parametrize(
    ("observations", "differing"),
    [
        ([(0, 2, "speech", "It's fine, really."), (0, 2, "subtitle", "it's fine really")], 0),
        # One sentence shown as two subtitles.
        ([(0, 4, "speech", "we meet at noon"), (0, 2, "subtitle", "We meet"), (2, 4, "subtitle", "at noon.")], 0),
        ([(0, 2, "speech", "we will not go"), (0, 2, "subtitle", "we will go")], 2),
        ([(0, 2, "speech", "it grew 1.5%"), (0, 2, "subtitle", "it grew 15%")], 2),
        ([(0, 2, "speech", "is it safe?"), (0, 2, "subtitle", "it is safe")], 2),
        ([(0, 2, "speech", "we will not go"), (2.4, 4, "subtitle", "we will go")], 2),  # rough times
        ([(0, 2, "speech", "hello"), (6, 8, "subtitle", "goodbye")], 0),  # not shown with it
        ([(0, 2, "speech", "hello"), (0, 2, "on_screen_text", "EXIT")], 0),
        # Only the pair that differs is sent.
        (
            [
                (0, 2, "speech", "one"), (0, 2, "subtitle", "one"),
                (2, 4, "speech", "two"), (2, 4, "subtitle", "three"),
            ],
            2,
        ),
    ],
)  # fmt: skip
def test_subtitles_are_checked_where_the_wording_differs(observations, differing):
    submitted = [seen(*o) for o in observations]
    assert len(_differing_subtitles(submitted)) == differing
    models = Models(submitted=submitted)
    result = models.run(timeline())
    assert len(result.findings) == (1 if differing else 0)
    if differing:
        ((check, compared, _),) = models.explained
        assert check.kind is EditKind.SUBTITLE_MISMATCH
        assert len(compared) == differing
        assert [e.tier for e in result.evidence] == [Tier.OBSERVED]


def test_cut_holds_the_passage(sources, tmp_path):
    out = tmp_path / "cut.mp4"
    cut(sources["one"], 2.5, 5.0, out)
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", out]
    info = json.loads(subprocess.check_output(probe, timeout=20))
    assert float(info["format"]["duration"]) == pytest.approx(2.5, abs=0.1)
    assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"}


@pytest.fixture
def gemini(monkeypatch):
    """The real perception roles over a client that gives synthetic answers, chosen by what is asked."""
    calls = []

    def generate_content(model, contents, config):
        task, parts = config.system_instruction, contents[0].parts
        calls.append((model, task, parts))
        if task.startswith("You record"):
            first = sum(1 for c in calls if c[1].startswith("You record")) == 1
            rows = [("00:00.2", "00:02.5", "we support it")] if first else [("00:00.0", "00:03.0", "if it is safe")]
            answer = {"observations": [{"start": a, "end": b, "kind": "speech", "text": t} for a, b, t in rows]}
        elif task.startswith("You are a skeptic"):
            answer = {
                "verdict": "downgraded", "status": "partially_supported",
                "ground": "weak_evidence", "reason": "synthetic",
            }  # fmt: skip
        else:
            answer = {"explanation": 'The condition "if it is safe" is gone.', "status": "supported"}
        content = types.Content(role="model", parts=[types.Part(text=json.dumps(answer))])
        candidate = types.Candidate(content=content, finish_reason="STOP")
        return types.GenerateContentResponse(candidates=[candidate])

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(genai, "Client", lambda **_: client)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setenv("ORIGIN_MODEL_PERCEPTION", "synthetic-perception")
    monkeypatch.setenv("ORIGIN_MODEL_REASONING", "synthetic-reasoning")
    return calls


def joined(path, first, second, out):
    """Two stretches of a clip with what lies between them left out."""
    (a, b), (c, d) = first, second
    graph = (
        f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[a];[0:v]trim={c}:{d},setpts=PTS-STARTPTS[b];"
        f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS[c];[0:a]atrim={c}:{d},asetpts=PTS-STARTPTS[d];"
        "[a][b]concat=n=2:v=1[v];[c][d]concat=n=2:v=0:a=1[s]"
    )
    ffmpeg("-i", path, "-filter_complex", graph, "-map", "[v]", "-map", "[s]", out)
    return out


@pytest.mark.parametrize("unset", ["GEMINI_API_KEY", "ORIGIN_MODEL_PERCEPTION", "ORIGIN_MODEL_REASONING"])
def test_unless_gemini_is_configured_it_only_measures(sources, tmp_path, gemini, monkeypatch, unset):
    """As a benchmark run must, so that it neither depends on a model quota nor spends it."""
    monkeypatch.setenv(unset, " ")
    report = decompile(joined(sources["one"], (1, 4), (7, 10), tmp_path / "query.mp4"), sources)
    assert not gemini
    assert report.investigation.state == "complete" and not report.findings
    (note,) = [note for note in report.unresolved if "removed passage" in note]
    assert "was not interpreted" in note and f"({unset} is not set)" in note


def test_roles_are_given_together(sources):
    with pytest.raises(ValueError, match="interpreter, skeptic"):
        decompile(sources["one"], {}, perceiver=Models())


def test_a_failing_model_leaves_the_measured_report(sources, tmp_path, gemini, monkeypatch):
    def unavailable(**_):
        raise ConnectionError("synthetic outage")

    monkeypatch.setattr(genai.Client().models, "generate_content", unavailable)
    query = joined(sources["one"], (1, 4), (7, 10), tmp_path / "query.mp4")
    report = decompile(query, sources)
    assert report.investigation.state == "partial" and not report.findings
    assert [e.kind for e in report.timeline.edits] == [EditKind.REMOVED]
    assert "was not interpreted" in report.unresolved[0] and "synthetic outage" in report.unresolved[0]
    through_ledger(report)


def test_with_a_key_gemini_interprets_the_measured_edit(sources, tmp_path, gemini):
    query = joined(sources["one"], (1, 4), (7, 10), tmp_path / "query.mp4")
    report = decompile(query, sources)

    (removed,) = [e for e in report.timeline.edits if e.kind is EditKind.REMOVED]
    (finding,) = report.findings
    assert set(removed.evidence_ids) < set(finding.evidence_ids)
    assert finding.interpretation and finding.status is Status.PARTIAL
    assert "if it is safe" in finding.statement and "Skeptic" in finding.statement
    assert report.investigation.state == "complete" and not report.unresolved
    assert [model for model, _, _ in gemini] == ["synthetic-perception"] * 2 + ["synthetic-reasoning"] * 2
    asked = gemini[3][2][0].text
    assert "we support it" in asked and "if it is safe" in asked
    through_ledger(report)
