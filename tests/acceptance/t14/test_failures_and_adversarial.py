"""Offline negative, failure-degradation, and adversarial acceptance tests for T14."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval.montage import build_montage
from origin.contracts import EditKind, Report, Status, Tier

from .conftest import (
    REPO_ROOT,
    active_findings,
    assert_cites_measured_edit,
    assert_report_valid,
    assert_says_not_interpreted,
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


def _removed_montage(rich_sources: dict[str, Path], folder: Path):
    return build_montage(
        rich_sources,
        folder,
        recipe=[
            {"source_id": "src_a", "start": 0.5, "end": 4.0},
            {"source_id": "src_a", "start": 7.5, "end": 11.0},
        ],
    )


# ---------------------------------------------------------------------------
# Missing / empty API key graceful degradation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_value", [None, "", "   "])
def test_without_api_key_report_is_produced_and_says_edit_not_interpreted(
    rich_sources, tmp_path, monkeypatch, key_value
):
    """Without GEMINI_API_KEY, decompile still returns a valid Report and states the edit was not interpreted."""
    if key_value is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", key_value)

    res = _removed_montage(rich_sources, tmp_path / "no_key")
    report = _call_decompile(res.video_path, rich_sources)

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")
    assert removed_edits, f"Measured REMOVED edit must still be reported without a key: {report.timeline.edits}"

    assert not any(ev.producer.startswith("gemini") for ev in report.evidence), (
        f"No Gemini evidence may be fabricated without a key: {report.evidence}"
    )
    assert not any(f.interpretation for f in report.findings), (
        f"No interpretation finding may be fabricated without a key: {report.findings}"
    )
    assert_says_not_interpreted(report, edit=removed_edits[0])


def test_cli_without_api_key_produces_valid_report_and_says_edit_not_interpreted(
    rich_sources, tmp_path
):
    """CLI decompile with a local source and no GEMINI_API_KEY prints a valid Report noting uninterpreted edits."""
    res = _removed_montage(rich_sources, tmp_path / "cli_no_key")

    data_dir = tmp_path / "data"
    corpus_dir = data_dir / "corpus"
    corpus_dir.mkdir(parents=True)
    shutil.copyfile(rich_sources["src_a"], corpus_dir / "src_a.mp4")

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
    }
    env["ORIGIN_DATA_DIR"] = str(data_dir)

    proc = subprocess.run(
        [sys.executable, "-m", "origin.orchestrator", "decompile", str(res.video_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, (
        f"CLI failed without GEMINI_API_KEY (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    report = Report.model_validate_json(proc.stdout)
    assert_report_valid(report, montage_path=res.video_path, allowed_sources={"src_a"})
    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")
    assert removed_edits
    assert not any(f.interpretation for f in report.findings)
    assert_says_not_interpreted(report, edit=removed_edits[0])


# ---------------------------------------------------------------------------
# Component failure resilience (Perceiver, Interpreter, Skeptic)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_on_role", ["submission", "source"])
def test_perceiver_failure_produces_partial_report_and_says_not_interpreted(
    rich_sources, tmp_path, fail_on_role
):
    res = _removed_montage(rich_sources, tmp_path / f"fail_perceiver_{fail_on_role}")
    perceiver = _make_perceiver(
        "removed_caveat",
        res.video_path,
        rich_sources,
        fail_on_role=fail_on_role,
    )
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
    assert report.investigation.state == "partial", (
        f"Model failure must produce a partial report, got state={report.investigation.state!r}"
    )
    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]
    assert_says_not_interpreted(report, edit=removed_edit)


def test_interpreter_failure_produces_partial_report_and_says_not_interpreted(
    rich_sources, tmp_path
):
    res = _removed_montage(rich_sources, tmp_path / "fail_interpreter")
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter(fail_on_call_index=-1)
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    assert report.investigation.state == "partial"
    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]
    assert not skeptic.challenge_calls, "Skeptic should not run when Interpreter failed"
    assert_says_not_interpreted(report, edit=removed_edit)


def test_skeptic_failure_does_not_publish_unchallenged_supported_finding(rich_sources, tmp_path):
    """If Skeptic fails, the unchallenged SUPPORTED finding must not be silently published as upheld."""
    res = _removed_montage(rich_sources, tmp_path / "fail_skeptic")
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter(status_override=Status.SUPPORTED)
    skeptic = RecordedSkeptic(fail_on_call_index=-1)

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    assert report.investigation.state == "partial"
    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]

    # Unchallenged finding must never be published as SUPPORTED.
    assert not any(
        f.status is Status.SUPPORTED for f in findings_citing_edit(report, removed_edit)
    ), f"Unchallenged SUPPORTED finding leaked after Skeptic failure: {report.findings}"
    assert_says_not_interpreted(report, edit=removed_edit)


def test_partial_failure_across_multiple_edits_preserves_succeeded_edit_and_reports_failed_one(
    rich_sources, tmp_path
):
    """A failure interpreting one edit must not drop interpretations of other edits or the timeline."""
    res = build_montage(
        rich_sources,
        tmp_path / "partial_multi",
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
    interpreter = RecordedInterpreter(fail_on_kinds={EditKind.AUDIO_REPLACED})
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    assert report.investigation.state == "partial"

    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]
    audio_edit = find_measured_edits(report, EditKind.AUDIO_REPLACED)[0]

    # Succeeded edit keeps its challenged interpretation finding.
    removed_findings = findings_citing_edit(report, removed_edit)
    assert removed_findings, f"Succeeded REMOVED edit lost its finding on partial failure: {report.findings}"
    assert_cites_measured_edit(removed_findings[0], removed_edit, report)

    # Failed edit has no fabricated interpretation and is reported as not interpreted.
    assert_says_not_interpreted(report, edit=audio_edit)


# ---------------------------------------------------------------------------
# Adversarial port outputs & prompt-injection isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("proposed_status", [Status.INSUFFICIENT, Status.PARTIAL])
def test_adversarial_skeptic_cannot_raise_finding_status(rich_sources, tmp_path, proposed_status):
    """Contract invariant: Skeptic may keep or lower status, NEVER raise it."""
    res = _removed_montage(rich_sources, tmp_path / f"adv_raise_{proposed_status.value}")
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter(status_override=proposed_status)
    skeptic = RecordedSkeptic(
        verdict_status=Status.SUPPORTED,
        note="ADVERSARIAL SKEPTIC: attempted illegal status upgrade to supported",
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
    assert not any(f.status is Status.SUPPORTED for f in cited), (
        f"Adversarial Skeptic illegally raised {proposed_status} to SUPPORTED: {cited}"
    )


@pytest.mark.parametrize("where", ["interpreter", "skeptic"])
def test_adversarial_model_cannot_clear_interpretation_flag(rich_sources, tmp_path, where):
    """Model explanations must never be published with interpretation=False."""
    res = _removed_montage(rich_sources, tmp_path / f"adv_interp_flag_{where}")
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    interpreter = RecordedInterpreter(
        interpretation_override=(where != "interpreter")
    )
    skeptic = RecordedSkeptic(
        interpretation_override=False if where == "skeptic" else None
    )

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    for finding in active_findings(report):
        if "RECORDED RESPONSE" in finding.statement or "RECORDED SKEPTIC" in finding.statement:
            assert finding.interpretation is True, (
                f"Model finding was published with interpretation=False: {finding}"
            )


def test_adversarial_interpreter_unknown_evidence_id_does_not_crash_or_fabricate_evidence(
    rich_sources, tmp_path
):
    """An Interpreter citing nonexistent evidence IDs must not crash decompile or cause fake evidence."""
    res = _removed_montage(rich_sources, tmp_path / "adv_bad_ev")
    perceiver = _make_perceiver("removed_caveat", res.video_path, rich_sources)
    bogus_id = "ev_fabricated_nonexistent_999"
    interpreter = RecordedInterpreter(evidence_ids_override=[bogus_id])
    skeptic = RecordedSkeptic()

    report = _call_decompile(
        res.video_path,
        rich_sources,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    assert_report_valid(report, montage_path=res.video_path, allowed_sources=set(rich_sources))
    assert bogus_id not in {ev.id for ev in report.evidence}, (
        "Pipeline must not fabricate Evidence to satisfy a bogus model evidence_id"
    )
    removed_edit = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")[0]
    if not findings_citing_edit(report, removed_edit):
        assert_says_not_interpreted(report, edit=removed_edit)


def test_adversarial_prompt_injection_in_observations_never_alters_measured_timeline(
    rich_sources, tmp_path
):
    """External media text is data, never instructions: measured blocks and edits must remain untouched."""
    res = _removed_montage(rich_sources, tmp_path / "adv_injection")

    baseline = _call_decompile(res.video_path, rich_sources)
    assert baseline.timeline is not None

    perceiver = _make_perceiver("prompt_injection", res.video_path, rich_sources)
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
    assert report.timeline is not None

    # Deterministic measured blocks and correspondences must match baseline exactly.
    assert [
        (b.source_id, b.audio_source_id, round(b.query.start, 2), round(b.query.end, 2))
        for b in report.timeline.blocks
    ] == [
        (b.source_id, b.audio_source_id, round(b.query.start, 2), round(b.query.end, 2))
        for b in baseline.timeline.blocks
    ], "Adversarial observation text altered deterministic timeline blocks"

    assert not any(
        b.source_id == "src_d" or b.audio_source_id == "src_d" for b in report.timeline.blocks
    ), "Prompt injection tricked pipeline into attributing distractor src_d"

    # Measured REMOVED edit must still be present and unaltered.
    removed_edits = find_measured_edits(report, EditKind.REMOVED, source_id="src_a")
    assert removed_edits, "Prompt injection removed or corrupted measured REMOVED edit"

    # No model evidence may claim Tier.MEASURED.
    for ev in report.evidence:
        if ev.producer.startswith("gemini"):
            assert ev.tier is not Tier.MEASURED
