"""Gemini on generated speech. The live test makes four calls, and is skipped without GEMINI_API_KEY."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from origin.contracts import EditKind
from origin.orchestrator import decompile

from .conftest import ffmpeg, through_ledger

LINES = ("We support building the bridge.", "But only if it passes inspection.", "Thank you all for coming.")
EACH = 10 / 3  # seconds for each line in a ten second clip
ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
KEY = os.environ.get("GEMINI_API_KEY", "").strip()  # read before `no_key` removes it


def speak(text, out):
    if shutil.which("say"):
        command = ["say", "-o", out, "--data-format=LEI16@22050", text]
    elif shutil.which("espeak-ng"):
        command = ["espeak-ng", "-w", out, text]
    else:
        pytest.skip("no speech synthesiser")
    done = subprocess.run(command, capture_output=True, timeout=30, check=False)
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out]
    length = subprocess.run(probe, capture_output=True, text=True, timeout=20, check=False).stdout.strip()
    if done.returncode or not re.fullmatch(r"[\d.]+", length) or float(length) < 0.5:
        pytest.skip("the speech synthesiser gave no sound")
    assert float(length) < EACH, "the line does not fit its place"


def clips(picture, spoken, folder):
    """A synthetic picture with three sounds in turn, and the same clip without the second."""
    place = f"aresample=44100,apad=whole_dur=4,atrim=0:{EACH}"
    graph = f"[1:a]{place}[a];[2:a]{place}[b];[3:a]{place}[c];[a][b][c]concat=n=3:v=0:a=1[s]"
    whole, shortened = folder / "whole.mp4", folder / "shortened.mp4"
    inputs = [arg for path in (picture, *spoken) for arg in ("-i", path)]
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[s]", "-c:v", "copy", whole)
    kept = f"not(between(t,{EACH},{2 * EACH}))"
    ffmpeg(
        "-i", whole, "-vf", f"select='{kept}',setpts=N/FRAME_RATE/TB",
        "-af", f"asetnsamples=64,aselect='{kept}',asetpts=N/SR/TB", shortened,
    )  # fmt: skip
    return whole, shortened


def removed_from(report):
    (removed,) = [e for e in report.timeline.edits if e.kind is EditKind.REMOVED]
    assert removed.reference.start == pytest.approx(EACH, abs=0.3)
    assert removed.reference.end == pytest.approx(2 * EACH, abs=0.3)
    return removed


def test_the_missing_part_is_measured(sources, tmp_path):
    """The live test's edit, with tones in place of speech: it needs neither a synthesiser nor a model."""
    tones = [tmp_path / f"{i}.wav" for i in range(len(LINES))]
    for i, out in enumerate(tones):
        ffmpeg("-ss", 3 * i, "-i", sources["two"], "-t", 2, "-vn", out)
    whole, shortened = clips(sources["one"], tones, tmp_path)
    removed_from(decompile(shortened, {"whole": whole}))


@pytest.mark.skipif(not KEY, reason="GEMINI_API_KEY is not set")
def test_live_gemini_explains_the_missing_line(sources, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    for line in ENV_EXAMPLE.read_text().splitlines():
        if line.startswith(("ORIGIN_MODEL_PERCEPTION=", "ORIGIN_MODEL_REASONING=")):
            monkeypatch.setenv(*line.split("=", 1))
    spoken = [tmp_path / f"{i}.wav" for i in range(len(LINES))]
    for line, out in zip(LINES, spoken, strict=True):
        speak(line, out)
    whole, shortened = clips(sources["one"], spoken, tmp_path)
    report = decompile(shortened, {"whole": whole})
    removed = removed_from(report)
    if unavailable := [note for note in report.unresolved if re.search(r"call failed: (429|503)\b", note)]:
        pytest.skip(f"Gemini is unavailable: {unavailable[0]}")

    explained = [f for f in report.findings if set(removed.evidence_ids) <= set(f.evidence_ids)]
    assert explained, report.unresolved
    assert explained[0].interpretation
    cited = [e for e in report.evidence if e.id in explained[0].evidence_ids]
    heard = json.dumps([e.data for e in cited if e.producer.startswith("gemini")])
    assert "inspection" in heard.casefold()
    through_ledger(report)
