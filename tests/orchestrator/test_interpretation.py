"""The interpretation stage. Every model answer here is synthetic, written by hand; no network is used."""

import json
import subprocess
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from google import genai
from google.genai import types

import origin.perception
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
from origin.orchestrator import Budget, decompile, investigate
from origin.orchestrator.decode import cut
from origin.orchestrator.interpret import Roles, interpret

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


def shot(start, end, source, reference):
    place = Interval(start=reference, end=reference + end - start)
    query = Interval(start=start, end=end)
    return Block(query=query, source_id=source, reference=place, correspondence_ids=["c"])


def test_replaced_sound_is_compared_with_what_every_shot_was_recorded_with():
    # The second shot is divided in the timeline, as it is where a sound starts or stops.
    blocks = [shot(0, 3, "one", 10), shot(3, 6, "two", 20), shot(6, 9, "two", 23), shot(9, 12, "one", 40)]
    swap = edit(EditKind.AUDIO_REPLACED, (1, 10), (50, 59), source="three")
    models = Models()
    result = models.run(timeline(swap, blocks=blocks))
    assert models.wanted == [("one", 11, 13), ("two", 20, 26), ("one", 40, 41)]
    assert [e.source_id for e, _, _ in models.explained] == ["one", "two", "one"]
    assert {e.kind for e, _, _ in models.explained} == {EditKind.AUDIO_REPLACED}
    assert len(models.challenged) == len(result.findings) == 3
    for finding, span in zip(result.findings, ("1.00-3.00s", "3.00-9.00s", "9.00-10.00s"), strict=True):
        assert span in finding.statement and "ev" in finding.evidence_ids
    assert not result.unresolved


def test_replaced_sound_under_one_shot_is_explained_as_a_whole():
    swap = edit(EditKind.AUDIO_REPLACED, (1, 8), (50, 57), source="three")
    result = Models().run(timeline(swap, blocks=[shot(0, 12, "one", 10)]))
    assert [f.statement for f in result.findings] == ["reading-1"]


def test_a_shot_whose_original_sound_is_not_interpreted_is_named():
    class Failing(Models):
        def explain(self, edit, *rest):
            if edit.source_id == "two":
                raise RuntimeError("synthetic outage")
            return super().explain(edit, *rest)

    blocks = [shot(0, 3, "one", 10), shot(3, 6, "two", 20), Block(query=Interval(start=6, end=12))]
    swap = edit(EditKind.AUDIO_REPLACED, (1, 8), (50, 57), source="three")
    result = Failing().run(timeline(swap, blocks=blocks))
    assert len(result.findings) == 1 and "1.00-3.00s" in result.findings[0].statement
    assert result.failed and len(result.unresolved) == 2
    assert all("was not interpreted" in note for note in result.unresolved)
    assert any("3.00-6.00s: synthetic outage" in note for note in result.unresolved)
    assert any("6.00-8.00s: no attributed picture" in note for note in result.unresolved)


def test_replaced_sound_without_a_known_picture_is_not_a_failure():
    models = Models()
    result = models.run(timeline(edit(EditKind.AUDIO_REPLACED, (1, 8), (50, 57))))
    assert not models.wanted and not result.findings and not result.failed
    assert "was not interpreted" in result.unresolved[0]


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


@pytest.mark.parametrize("field,value", [("status", Status.SUPPORTED), ("statement", "another claim")])
def test_skeptic_cannot_change_the_baseline_in_place(field, value):
    def mutate(finding):
        setattr(finding, field, value)
        return finding

    result = Models(verdict=mutate).run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    assert result.failed and not result.findings
    assert "was not interpreted: the challenge" in result.unresolved[0]


@pytest.mark.parametrize("status", [Status.PARTIAL, Status.INSUFFICIENT])
@pytest.mark.parametrize("added", [". Jane Doe published it", " [upheld] Jane Doe published it [really]"])
def test_what_the_skeptic_adds_is_told_apart_from_the_claim(status, added):
    def boast(finding):
        changes = {"id": "other", "statement": finding.statement + added, "status": status, "supersedes": "x"}
        return finding.model_copy(update=changes)

    result = Models(verdict=boast).run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    (finding,) = result.findings
    claim, note = finding.statement.split(" [", 1)
    assert claim == finding.id == "reading-1" and finding.supersedes is None
    assert finding.status is status and finding.interpretation
    lowered = "status lowered to insufficient evidence; " if status is Status.INSUFFICIENT else ""
    assert note.startswith(f"Skeptic: {lowered}in its own words, which were not checked against the evidence: ")
    # The note runs to the end: its words cannot close it and go on as if they were the claim.
    assert "Jane Doe" in note and note.index("]") == len(note) - 1


def test_skeptic_cannot_change_citations_or_observed_words_in_place():
    class Mutating(Models):
        def challenge(self, finding, evidence):
            finding.evidence_ids.clear()
            evidence[-1].data["observations"][0]["text"] = "rewritten"
            return finding

    result = Mutating().run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    assert result.findings[0].evidence_ids == ["ev", *(e.id for e in result.evidence)]
    assert result.evidence[-1].data["observations"][0]["text"] == "source words"


def test_a_passage_with_nothing_in_it_is_not_explained():
    models = Models(passage=[])
    result = models.run(timeline(edit(EditKind.REMOVED, (1.9, 2.1), (4, 7))))
    assert not models.explained and not result.findings
    assert not result.failed
    assert "was not interpreted" in result.unresolved[0]


def test_every_edit_is_explained_and_challenged():
    edits = [edit(EditKind.REMOVED, (i / 4, i / 4 + 0.1), (20 + 2 * i, 21 + 2 * i)) for i in range(25)]
    models = Models()
    result = models.run(timeline(*edits))
    assert len(result.findings) == len(models.explained) == len(models.challenged) == 25
    assert not result.unresolved and not result.failed


@pytest.mark.parametrize("failing", ["explain", "challenge"])
def test_a_failed_subtitle_check_claims_no_mismatch(monkeypatch, failing):
    def unavailable(*_):
        raise RuntimeError("synthetic outage")

    models = Models(submitted=[seen(0, 2, "speech", "we go at noon"), seen(2.5, 4, "subtitle", "Then we eat")])
    monkeypatch.setattr(models, failing, unavailable)
    result = models.run(timeline())
    assert result.failed and not result.findings
    (note,) = result.unresolved
    assert "was not interpreted" in note and "synthetic outage" in note
    assert "differ" not in note and "mismatch" not in note
    (kept,) = result.evidence  # what prompted the check
    assert kept.tier is Tier.OBSERVED and kept.id in note
    assert [o["text"] for o in kept.data["observations"]] == ["we go at noon", "Then we eat"]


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
    models = Models(submitted=submitted)
    result = models.run(timeline())
    assert len(result.findings) == (1 if differing else 0)
    if differing:
        ((check, compared, _),) = models.explained
        assert check.kind is EditKind.SUBTITLE_MISMATCH
        assert len(compared) == differing
        assert [e.tier for e in result.evidence] == [Tier.OBSERVED]


@pytest.mark.parametrize("speech", [(0, 2), (1.7, 3.5)])
@pytest.mark.parametrize("ending", ["not go", "go"])
def test_split_subtitles_just_beside_speech_are_checked_together(speech, ending):
    models = Models(
        submitted=[
            seen(*speech, "speech", "we will not go"),
            seen(0, 1.5, "subtitle", "we will"),
            seen(2.2, 3.5, "subtitle", ending),
        ]
    )
    result = models.run(timeline())
    assert not result.unresolved
    if ending == "not go":
        assert not result.findings and not models.explained and not models.challenged
    else:
        ((_, compared, _),) = models.explained
        ((_, [reading]),) = models.challenged
        expected = ["we will", "we will not go", ending]
        assert [o.text for o in compared] == expected
        assert [o["text"] for o in reading.data["observations"]] == expected


def test_unpaired_subtitles_are_retained_without_claiming_a_mismatch():
    models = Models(
        submitted=[
            seen(0, 2, "speech", "hello"),
            seen(0, 2, "subtitle", "hello"),
            seen(6, 8, "subtitle", "synthetic quote"),
        ]
    )
    result = models.run(timeline())
    assert not result.failed and not result.findings and not models.explained
    (note,) = result.unresolved
    (reading,) = result.evidence
    assert "6.00-8.00s" in note and "no nearby speech" in note and reading.id in note
    assert reading.tier is Tier.OBSERVED
    assert [o["text"] for o in reading.data["observations"]] == ["synthetic quote"]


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


@pytest.mark.parametrize("tokens", [2_000_000, 0])
def test_an_investigation_uses_gemini_within_its_budget(sources, tmp_path, gemini, tokens):
    query = joined(sources["one"], (1, 4), (7, 10), tmp_path / "query.mp4")
    report = investigate(query, sources, budget=Budget(model_tokens=tokens))
    # A budget that refuses a call is not a failure.
    assert report.investigation.state == "complete"
    assert [e.kind for e in report.timeline.edits] == [EditKind.REMOVED]
    if tokens:
        explained, matched = report.findings
        assert "if it is safe" in explained.statement and "the same picture as one" in matched.statement
        assert {f.status for f in report.findings} == {Status.PARTIAL}
        assert report.stop_reason == "Every interval attributed"
        # Why a measured match was lowered is told apart from the match, as the Skeptic's own words.
        (lowered,) = report.unresolved
        assert "lowered the match with one" in lowered and "too weak for the wording" in lowered
        assert "too weak for the wording" not in matched.statement
    else:
        assert not gemini and not report.findings
        assert "Model token budget (0) spent" in report.stop_reason
        assert any("removed passage" in note and "budget" in note for note in report.unresolved)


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


@pytest.mark.parametrize("stage", ["initialization", "call"])
def test_a_failing_model_leaves_the_measured_report(sources, tmp_path, gemini, monkeypatch, stage):
    def unavailable(**_):
        raise ConnectionError("synthetic outage")

    if stage == "initialization":
        monkeypatch.setattr(origin.perception, "GeminiPerceiver", unavailable)
    else:
        monkeypatch.setattr(genai.Client().models, "generate_content", unavailable)
    query = joined(sources["one"], (1, 4), (7, 10), tmp_path / "query.mp4")
    report = decompile(query, sources)
    assert report.investigation.state == "partial" and not report.findings
    assert [e.kind for e in report.timeline.edits] == [EditKind.REMOVED]
    assert "was not interpreted" in report.unresolved[0] and "synthetic outage" in report.unresolved[0]
    through_ledger(report)


def test_sound_replaced_under_two_shots_is_explained_for_both(sources, tmp_path, gemini):
    """The aligner reports one replacement here, and each shot had its own original sound."""
    query = tmp_path / "query.mp4"
    graph = (
        "[0:v]trim=1:4,setpts=PTS-STARTPTS[a];[1:v]trim=6:9,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[v];"
        "[1:a]atrim=0:6,asetpts=PTS-STARTPTS[s]"
    )
    inputs = ("-i", sources["one"], "-i", sources["two"])
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[s]", query)
    report = decompile(query, sources)

    (swap,) = [e for e in report.timeline.edits if e.kind is EditKind.AUDIO_REPLACED]
    found = [f for f in report.findings if f.statement.startswith("Under the picture at")]
    assert len(found) == 2 and len({f.id for f in found}) == 2
    assert all(set(swap.evidence_ids) < set(f.evidence_ids) for f in found)
    assert {"one", "two"} <= {e.data["watched"] for e in report.evidence if "watched" in e.data}
    assert report.investigation.state == "complete"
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
