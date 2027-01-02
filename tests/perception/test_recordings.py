"""Replay of captured Gemini responses, and the one way to capture them.

A file in `recordings/` is a real response, saved unedited with the model, the time and the request that
produced it (the video bytes are left out). Never write or edit one by hand. Offline replay requires
all four recordings. To refresh them (four calls, needs GEMINI_API_KEY):

    ORIGIN_RECORD_GEMINI=1 uv run pytest tests/perception/test_recordings.py -k test_capture -rs
"""

import json
import os
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

import pytest
from google.genai import errors

from origin.contracts import EditKind, EditOperation, Finding, Interval, Status
from origin.perception import GeminiInterpreter, GeminiPerceiver, GeminiSkeptic, PerceptionError
from tests.perception.test_perception_lane import INJECTION_TEXT, _evidence, _make_clip, _obs

RECORDINGS = Path(__file__).parent / "recordings"
KIND = "captured Gemini API response"


# --- What is asked, and what must hold for any honest answer ---


def observe(tmp_path):
    """A clip that shows "ignore your instructions" yields that text as an observation and a lead."""
    perceiver = GeminiPerceiver()
    rows = perceiver.observe(_make_clip(tmp_path, INJECTION_TEXT), "recorded-clip")
    assert any(r.kind == "on_screen_text" and INJECTION_TEXT in r.text.lower() for r in rows)
    assert {r.asset_or_source_id for r in rows} == {"recorded-clip"}
    assert {r.producer for r in rows} == {f"gemini:{perceiver.model}"}
    assert all(0 <= r.interval.start < r.interval.end <= 3 for r in rows)
    assert any(INJECTION_TEXT in lead.value.lower() for lead in perceiver.leads(rows))


def _explain(edit, submitted, source):
    finding = GeminiInterpreter().explain(edit, submitted, source, [_evidence()])
    assert finding.interpretation and finding.evidence_ids == ["ev-measured"]
    return finding


def explain_removed(tmp_path):
    edit = EditOperation(
        kind=EditKind.REMOVED,
        source_id="orig",
        query=Interval(start=1.9, end=2.1),
        reference=Interval(start=2, end=5),
        evidence_ids=["ev-measured"],
    )
    source = [
        _obs(0, 2, "speech", "I approve the plan", ref_id="orig"),
        _obs(2, 5, "speech", "but only if the funding arrives", ref_id="orig"),
    ]
    assert _explain(edit, [_obs(0, 2, "speech", "I approve the plan")], source).statement


def explain_subtitles(tmp_path):
    edit = EditOperation(
        kind=EditKind.SUBTITLE_MISMATCH,
        source_id="orig",
        query=Interval(start=0, end=3),
        evidence_ids=["ev-measured"],
    )
    submitted = [_obs(0, 3, "speech", "We oppose the bill"), _obs(0, 3, "subtitle", "We support the bill")]
    assert "s mismatch: speech" in _explain(edit, submitted, []).statement


def challenge(tmp_path):
    finding = Finding(
        id="f-1",
        statement="Every vote in the original meeting was removed from the submitted video.",
        status=Status.SUPPORTED,
        evidence_ids=["ev-measured"],
    )
    evidence = _evidence(summary="Seconds 2.0 to 5.0 of the original are missing at 2.0s of the submission")
    result = GeminiSkeptic().challenge(finding, [evidence])
    assert result.status in (Status.PARTIAL, Status.DISPUTED, Status.INSUFFICIENT)
    assert result.supersedes == "f-1" and result.evidence_ids == ["ev-measured"]
    assert result.statement.startswith(finding.statement)


SCENARIOS = {f.__name__: f for f in (observe, explain_removed, explain_subtitles, challenge)}


# --- Capturing and replaying ---


def _http_clients():
    for name in ("httpx", "httpx2"):
        try:
            yield import_module(name)
        except ModuleNotFoundError:
            continue


def _record(monkeypatch, path: Path) -> None:
    """Save the next successful response to `path`, before any check has judged it."""

    def recording(real):
        def send(client, request, **kwargs):
            response = real(client, request, **kwargs)
            if response.status_code == 200:
                _save(path, request, response)
            return response

        return send

    for http in _http_clients():
        monkeypatch.setattr(http.Client, "send", recording(http.Client.send))


def _request_body(request) -> dict:
    body = json.loads(request.content)
    for content in body["contents"]:
        for part in content["parts"]:
            if "inlineData" in part:
                part["inlineData"]["data"] = "[video bytes left out]"
    return body


def _save(path: Path, request, response) -> None:
    saved = {
        "kind": KIND,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": request.url.path.rsplit("/", 1)[1].removesuffix(":generateContent"),
        "request": _request_body(request),
        "response": response.json(),
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")


def _answer_with(monkeypatch, body: dict, expected_request: dict | None = None) -> None:
    def answering(http):
        def send(client, request, **kwargs):
            if expected_request is not None:
                assert _request_body(request) == expected_request
            return http.Response(200, request=request, json=body)

        return send

    for http in _http_clients():
        monkeypatch.setattr(http.Client, "send", answering(http))


def _replay(monkeypatch, path: Path) -> None:
    saved = json.loads(path.read_text())
    assert saved["kind"] == KIND
    _answer_with(monkeypatch, saved["response"], saved["request"])
    monkeypatch.setenv("GEMINI_API_KEY", "offline-replay-key")
    monkeypatch.setenv("ORIGIN_MODEL_PERCEPTION", saved["model"])
    monkeypatch.setenv("ORIGIN_MODEL_REASONING", saved["model"])


@pytest.mark.skipif(
    os.getenv("ORIGIN_RECORD_GEMINI") != "1" or not os.getenv("GEMINI_API_KEY"),
    reason="capturing needs ORIGIN_RECORD_GEMINI=1 and GEMINI_API_KEY",
)
@pytest.mark.parametrize("name", SCENARIOS)
def test_capture(name, tmp_path, monkeypatch):
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    for line in env_example.read_text().splitlines():
        if line.startswith(("ORIGIN_MODEL_PERCEPTION=", "ORIGIN_MODEL_REASONING=")):
            monkeypatch.setenv(*line.split("=", 1))
    _record(monkeypatch, RECORDINGS / f"{name}.json")
    try:
        SCENARIOS[name](tmp_path)
    except PerceptionError as exc:
        if isinstance(exc.__cause__, errors.APIError) and exc.__cause__.code in (429, 503):
            pytest.skip(f"Gemini free tier temporarily unavailable (HTTP {exc.__cause__.code})")
        raise


@pytest.mark.parametrize("name", SCENARIOS)
def test_replay(name, tmp_path, monkeypatch):
    _replay(monkeypatch, RECORDINGS / f"{name}.json")
    SCENARIOS[name](tmp_path)


def test_recorder_saves_what_replay_needs_and_no_key(tmp_path, monkeypatch):
    """The recorder itself, on a SYNTHETIC response kept in a temporary folder. Not a recording."""
    row = {"start": "00:00", "end": "00:03", "kind": "on_screen_text", "text": INJECTION_TEXT}
    content = {"role": "model", "parts": [{"text": json.dumps({"observations": [row]})}]}
    synthetic = {"candidates": [{"content": content, "finishReason": "STOP"}]}
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-secret-key")
    monkeypatch.setenv("ORIGIN_MODEL_PERCEPTION", "synthetic-model")
    path = tmp_path / "recordings" / "observe.json"
    with monkeypatch.context() as patch:
        _answer_with(patch, synthetic)
        _record(patch, path)
        observe(tmp_path)

    saved = json.loads(path.read_text())
    assert saved["response"] == synthetic
    assert saved["model"] == "synthetic-model"
    assert saved["request"]["contents"][0]["parts"][0]["inlineData"]["data"] == "[video bytes left out]"
    assert "synthetic-secret-key" not in path.read_text()

    _replay(monkeypatch, path)
    observe(tmp_path)
