"""Offline T14 acceptance tests using labelled recorded responses through `origin.contracts.ports`."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.montage import build_montage
from origin.contracts import EditKind, MediaAsset, Report, Status, Tier

from .conftest import (
    active_findings,
    assert_cites_measured_edit,
    assert_report_valid,
    file_sha256,
    find_measured_edits,
    findings_citing_edit,
)
from .recordings import RecordedInterpreter, RecordedPerceiver, RecordedSkeptic


def _call_decompile(montage: Path, sources: dict[str, Path], **kwargs) -> Report:
    from origin.orchestrator import decompile

    return decompile(montage, sources, **kwargs)


def _make_perceiver(
    scenario: str,
    montage: Path,
    sources: dict[str, Path],
    **kwargs,
) -> RecordedPerceiver:
    return RecordedPerceiver(
        scenario=scenario,
        montage_path=montage,
        sources=sources,
        montage_sha256=file_sha256(montage),
        source_sha256s={sid: file_sha256(path) for sid, path in sources.items()},
        **kwargs,
    )


def test_removed_passage_yields_skeptic_challenged_interpretation_citing_measured_edit(
    rich_sources, tmp_path
):
    """Core acceptance: a removed passage yields a Skeptic-challenged interpretation citing the measured edit."""
    res = build_montage(
        rich_sources,
        tmp_path / "removed",
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
        ],
    )
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    # Measured REMOVED edit must still be present and cover the omitted [4.0, 7.5] span.
    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")
    assert removed_edits, f"Expected measured REMOVED edit on src_a:\n{report.timeline.edits}"
    removed_edit = next(
        (
            op
            for op in removed_edits
            if op.reference is not None and op.reference.start <= 5.0 and op.reference.end >= 6.5
        ),
        None,
    )
    assert removed_edit is not None, f"REMOVED edit did not cover [4.0, 7.5]: {removed_edits}"

    # Perceiver must observe both the submitted clip and the source (or removed/surrounding passage),
    # with real files on disk, and must NOT waste calls on unrelated distractors.
    assert any(c.resolved_role == "submission" for c in perceiver.observe_calls), (
        f"Perceiver never observed submitted clip: {perceiver.observe_calls}"
    )
    assert any(c.resolved_role in {"src_a", "source_passage"} for c in perceiver.observe_calls), (
        f"Perceiver never observed source or removed passage: {perceiver.observe_calls}"
    )
    for call in perceiver.observe_calls:
        if isinstance(call.asset_or_url, MediaAsset):
            assert call.file_existed, f"Perceiver received non-existent media path: {call.asset_or_url}"
        assert call.resolved_role not in {"src_d", "src_e"}, (
            f"Perceiver wasted call on unrelated distractor {call.resolved_role!r}"
        )

    # Interpreter must be called on the REMOVED edit with observations and measured evidence.
    removed_explains = [c for c in interpreter.explain_calls if c.edit.kind is EditKind.REMOVED]
    assert removed_explains, f"Interpreter was never called for REMOVED edit: {interpreter.explain_calls}"
    exp = removed_explains[0]
    assert exp.submitted, "Interpreter.explain must receive submitted clip observations"
    assert exp.source, "Interpreter.explain must receive source passage observations"
    passed_ev_ids = {ev.id for ev in exp.evidence}
    assert set(removed_edit.evidence_ids) <= passed_ev_ids, (
        f"Interpreter.explain missing measured edit evidence: {removed_edit.evidence_ids} vs {passed_ev_ids}"
    )

    # Skeptic must challenge the explanation and receive its cited evidence.
    assert skeptic.challenge_calls, "Skeptic.challenge was never called on the interpretation"
    challenged_call = next(
        (c for c in skeptic.challenge_calls if set(c.finding.evidence_ids) & set(removed_edit.evidence_ids)),
        None,
    )
    assert challenged_call is not None, (
        f"Skeptic was not asked to challenge the REMOVED edit finding: {skeptic.challenge_calls}"
    )
    assert set(challenged_call.finding.evidence_ids) <= {ev.id for ev in challenged_call.evidence}

    # Final report must contain an active interpretation finding citing the measured edit.
    cited_findings = findings_citing_edit(report, removed_edit)
    assert cited_findings, (
        f"No active interpretation finding cites measured REMOVED edit {removed_edit.evidence_ids}:\n"
        f"{report.findings}"
    )
    finding = cited_findings[0]
    assert_cites_measured_edit(finding, removed_edit, report)
    assert finding.status is Status.SUPPORTED
    assert "RECORDED RESPONSE" in finding.statement
    assert "RECORDED SKEPTIC" in finding.statement


def test_reordered_clips_yield_interpretation_citing_measured_reorder_edit(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "reordered",
        recipe=[
            {"source_id": "src_a", "start": 6.5, "end": 10.5},
            {"source_id": "src_a", "start": 1.0, "end": 5.0},
        ],
    )
    perceiver = _make_perceiver("reordered_sequence", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    reordered_edits = find_measured_edits(report, EditKind.REORDERED, source_id="src_a")
    assert reordered_edits, f"Expected measured REORDERED edit on src_a:\n{report.timeline.edits}"
    reordered_edit = reordered_edits[0]

    assert any(c.edit.kind is EditKind.REORDERED for c in interpreter.explain_calls), (
        f"Interpreter was not called for REORDERED edit: {interpreter.explain_calls}"
    )
    assert any(
        set(c.finding.evidence_ids) & set(reordered_edit.evidence_ids)
        for c in skeptic.challenge_calls
    ), "Skeptic did not challenge the REORDERED interpretation"

    cited = findings_citing_edit(report, reordered_edit)
    assert cited, f"No active interpretation finding cites REORDERED edit:\n{report.findings}"
    assert_cites_measured_edit(cited[0], reordered_edit, report)
    assert "RECORDED RESPONSE" in cited[0].statement
    assert "RECORDED SKEPTIC" in cited[0].statement


def test_audio_replaced_yields_interpretation_citing_measured_audio_edit(rich_sources, tmp_path):
    res = build_montage(
        rich_sources,
        tmp_path / "audio_replaced",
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
    perceiver = _make_perceiver("audio_replaced", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    audio_edits = find_measured_edits(report, EditKind.AUDIO_REPLACED)
    assert audio_edits, f"Expected measured AUDIO_REPLACED edit:\n{report.timeline.edits}"
    audio_edit = audio_edits[0]

    assert any(c.edit.kind is EditKind.AUDIO_REPLACED for c in interpreter.explain_calls), (
        f"Interpreter was not called for AUDIO_REPLACED edit: {interpreter.explain_calls}"
    )
    assert any(
        set(c.finding.evidence_ids) & set(audio_edit.evidence_ids)
        for c in skeptic.challenge_calls
    ), "Skeptic did not challenge the AUDIO_REPLACED interpretation"

    cited = findings_citing_edit(report, audio_edit)
    assert cited, f"No active interpretation finding cites AUDIO_REPLACED edit:\n{report.findings}"
    assert_cites_measured_edit(cited[0], audio_edit, report)
    assert "RECORDED RESPONSE" in cited[0].statement
    assert "RECORDED SKEPTIC" in cited[0].statement


def test_subtitle_mismatch_against_speech_is_checked_and_challenged(rich_sources, tmp_path):
    """Even on a structurally intact clip, contradicting subtitles vs speech must be caught and challenged."""
    res = build_montage(
        rich_sources,
        tmp_path / "sub_mismatch",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 5.0}],
    )
    perceiver = _make_perceiver("subtitle_mismatch", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    sub_explains = [c for c in interpreter.explain_calls if c.edit.kind is EditKind.SUBTITLE_MISMATCH]
    assert sub_explains, (
        "Pipeline must check subtitles against speech via Interpreter.explain(SUBTITLE_MISMATCH) "
        f"when speech and subtitle observations disagree; calls={interpreter.explain_calls}"
    )
    exp = sub_explains[0]
    submitted_kinds = {o.kind for o in exp.submitted}
    assert {"speech", "subtitle"} <= submitted_kinds, (
        f"Subtitle check must pass both speech and subtitle observations: got {submitted_kinds}"
    )

    # Subtitle observations come from Gemini, so evidence backing SUBTITLE_MISMATCH must not be MEASURED.
    ev_by_id = {ev.id: ev for ev in report.evidence}
    for eid in exp.edit.evidence_ids:
        assert eid in ev_by_id, f"SUBTITLE_MISMATCH evidence {eid!r} missing from report.evidence"
        assert ev_by_id[eid].tier is not Tier.MEASURED, (
            f"Subtitle check evidence cannot be Tier.MEASURED: {ev_by_id[eid]}"
        )

    assert any(
        set(c.finding.evidence_ids) & set(exp.edit.evidence_ids)
        for c in skeptic.challenge_calls
    ), "Skeptic must challenge the subtitle-mismatch explanation"

    sub_findings = findings_citing_edit(report, exp.edit)
    assert sub_findings, f"Expected active interpretation finding for subtitle mismatch:\n{report.findings}"
    assert sub_findings[0].status is Status.SUPPORTED
    assert "subtitle" in sub_findings[0].statement.lower()
    assert "RECORDED SKEPTIC" in sub_findings[0].statement


def test_matching_subtitles_do_not_produce_supported_subtitle_mismatch(rich_sources, tmp_path):
    """Negative case: when subtitles match speech, no supported subtitle-mismatch finding may be reported."""
    res = build_montage(
        rich_sources,
        tmp_path / "sub_match",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 5.0}],
    )
    perceiver = _make_perceiver("subtitle_matching", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    supported_sub_findings = [
        f
        for f in active_findings(report)
        if f.status in {Status.SUPPORTED, Status.PARTIAL} and "subtitle" in f.statement.lower()
    ]
    assert not supported_sub_findings, (
        f"Matching subtitles falsely produced a supported mismatch finding: {supported_sub_findings}"
    )
    assert not any(op.kind is EditKind.SUBTITLE_MISMATCH for op in report.timeline.edits), (
        f"Matching subtitles falsely added SUBTITLE_MISMATCH edit: {report.timeline.edits}"
    )


@pytest.mark.parametrize(
    "downgraded_status",
    [Status.PARTIAL, Status.INSUFFICIENT, Status.DISPUTED, Status.CONTRADICTED],
)
def test_skeptic_downgrade_and_rejection_take_effect_in_report(
    rich_sources, tmp_path, downgraded_status
):
    """Skeptic's lower verdict must replace/supersede the Interpreter's initial SUPPORTED status."""
    res = build_montage(
        rich_sources,
        tmp_path / f"skeptic_{downgraded_status.value}",
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
        ],
    )
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter(status_override=Status.SUPPORTED)
    skeptic = RecordedSkeptic(
        verdict_status=downgraded_status,
        note=f"RECORDED SKEPTIC: downgraded to {downgraded_status.value}",
    )

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]

    cited = findings_citing_edit(report, removed_edit)
    assert cited, f"Expected active finding after Skeptic verdict {downgraded_status}: {report.findings}"
    assert all(f.status is downgraded_status for f in cited), (
        f"Skeptic downgrade to {downgraded_status} did not take effect; active findings: {cited}"
    )
    assert all(f.status is not Status.SUPPORTED for f in cited)
    assert_cites_measured_edit(cited[0], removed_edit, report)


def test_multiple_edits_each_explained_and_challenged(rich_sources, tmp_path):
    """When a montage has both a removal and an audio replacement, every edit is explained and challenged."""
    res = build_montage(
        rich_sources,
        tmp_path / "multi_edit",
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
            {
                "source_id": "src_b",
                "start": 1.0,
                "end": 5.0,
                "audio_source_id": "src_c",
                "audio_start": 3.0,
            },
        ],
    )
    perceiver = _make_perceiver("multi_edit", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))

    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")
    audio_edits = find_measured_edits(report, EditKind.AUDIO_REPLACED)
    assert removed_edits, f"Expected REMOVED edit in multi-edit montage: {report.timeline.edits}"
    assert audio_edits, f"Expected AUDIO_REPLACED edit in multi-edit montage: {report.timeline.edits}"

    explained_kinds = {c.edit.kind for c in interpreter.explain_calls}
    assert {EditKind.REMOVED, EditKind.AUDIO_REPLACED} <= explained_kinds, (
        f"Expected both REMOVED and AUDIO_REPLACED to be explained; got {explained_kinds}"
    )
    assert len(skeptic.challenge_calls) >= 2, (
        f"Expected Skeptic to challenge every explanation; got {len(skeptic.challenge_calls)}"
    )

    removed_findings = findings_citing_edit(report, removed_edits[0])
    audio_findings = findings_citing_edit(report, audio_edits[0])
    assert removed_findings, f"Missing interpretation finding for REMOVED edit: {report.findings}"
    assert audio_findings, f"Missing interpretation finding for AUDIO_REPLACED edit: {report.findings}"
    assert_cites_measured_edit(removed_findings[0], removed_edits[0], report)
    assert_cites_measured_edit(audio_findings[0], audio_edits[0], report)


def test_intact_clip_without_subtitles_fabricates_no_interpretations(rich_sources, tmp_path):
    """Negative case: a clean intact clip with no edits and no subtitles produces no spurious interpretations."""
    res = build_montage(
        rich_sources,
        tmp_path / "intact",
        recipe=[{"source_id": "src_a", "start": 1.0, "end": 5.0}],
    )
    perceiver = _make_perceiver("intact_no_subtitles", res.video_path, rich_sources)
    interpreter = RecordedInterpreter()
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    assert not interpreter.explain_calls, (
        f"Clean intact clip without subtitles should not invoke Interpreter.explain: {interpreter.explain_calls}"
    )
    assert not any(f.interpretation for f in active_findings(report)), (
        f"Clean intact clip fabricated interpretation findings: {report.findings}"
    )
