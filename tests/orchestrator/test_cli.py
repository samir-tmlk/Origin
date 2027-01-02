"""Exercise the CLI with a populated local corpus."""

import subprocess
import sys

import pytest

from origin.contracts import EditKind, Report
from origin.orchestrator.__main__ import local_sources, main


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    """The command asks Gemini when it can. Nothing here may depend on that."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_cli_hands_over_the_gemini_roles(monkeypatch, tmp_path):
    given = {}

    def decompile(montage, sources, **roles):
        given.update(roles)
        raise ValueError("stop here")

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("origin.orchestrator.__main__.decompile", decompile)
    monkeypatch.setattr(sys, "argv", ["origin.orchestrator", "decompile", "query.mp4"])
    assert main() == 1
    assert {name: type(role).__name__ for name, role in given.items()} == {
        "perceiver": "GeminiPerceiver",
        "interpreter": "GeminiInterpreter",
        "skeptic": "GeminiSkeptic",
    }


def test_local_source_ids(tmp_path):
    folder = tmp_path / "corpus"
    assert local_sources(folder) == {}
    folder.mkdir()
    video = folder / "first.cut.MP4"
    video.touch()
    (folder / "manifest.json").touch()
    assert local_sources(folder) == {"first.cut": video}
    (folder / "first.cut.webm").touch()
    with pytest.raises(ValueError, match="duplicate source ID"):
        local_sources(folder)


def test_missing_corpus_target_is_reported(tmp_path):
    (tmp_path / "source.mp4").symlink_to(tmp_path / "missing.mp4")
    with pytest.raises(ValueError, match="source.mp4"):
        local_sources(tmp_path)


def test_cli_rejects_broken_corpus_link(tmp_path, monkeypatch, capsys):
    (tmp_path / "corpus").symlink_to(tmp_path / "missing", target_is_directory=True)
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["origin.orchestrator", "decompile", "query.mp4"])
    assert main() == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert str(tmp_path / "corpus") in captured.err


def test_cli_reports_component_timeout(monkeypatch, tmp_path, capsys):
    def timeout(montage, sources):
        raise subprocess.TimeoutExpired("ffmpeg", 60)

    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("origin.orchestrator.__main__.decompile", timeout)
    monkeypatch.setattr(sys, "argv", ["origin.orchestrator", "decompile", "query.mp4"])
    assert main() == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "ffmpeg" in captured.err


def test_cli_searches_local_corpus(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(tmp_path))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=480x270:duration=5,rotate=0.8*t",
            "-c:v",
            "libx264",
            str(source),
        ],
        check=True,
    )
    montage = tmp_path / "query.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "1", "-i", str(source), "-t", "3", str(montage)], check=True
    )
    monkeypatch.setattr(sys, "argv", ["origin.orchestrator", "decompile", str(montage)])
    assert main() == 0
    report = Report.model_validate_json(capsys.readouterr().out)
    assert [s.id for s in report.sources] == ["fixture"]
    assert any(block.source_id == "fixture" for block in report.timeline.blocks)
    assert not any(op.kind is EditKind.CROPPED for op in report.timeline.edits)
    assert any("GEMINI_API_KEY is not set" in note for note in report.unresolved)
