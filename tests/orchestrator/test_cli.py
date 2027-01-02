"""Exercise the CLI with a populated local corpus."""

import subprocess
import sys

import pytest

from origin.contracts import EditKind, Report
from origin.orchestrator.__main__ import local_sources, main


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


@pytest.mark.parametrize("cropped", [False, True])
def test_cli_searches_local_corpus(tmp_path, monkeypatch, capsys, cropped):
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
    transform = ["-vf", "crop=iw*0.8:ih*0.8,scale=480:270"] if cropped else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "1", "-i", str(source), "-t", "3", *transform, str(montage)],
        check=True,
    )
    monkeypatch.setattr(sys, "argv", ["origin.orchestrator", "decompile", str(montage)])
    assert main() == 0
    report = Report.model_validate_json(capsys.readouterr().out)
    assert [s.id for s in report.sources] == ["fixture"]
    assert any(block.source_id == "fixture" for block in report.timeline.blocks)
    edits = [op for op in report.timeline.edits if op.kind is EditKind.CROPPED]
    assert bool(edits) == cropped
    for edit in edits:
        proofs = [ev for ev in report.evidence if ev.id in edit.evidence_ids]
        proxy = next(ev for ev in proofs if ev.producer == "orchestrator")
        assert proxy.data["original_asset_id"] == report.sources[0].asset_id
        assert proxy.data["alignment_evidence_id"] in edit.evidence_ids
        assert any(
            proxy.id in match.evidence_ids and proxy.data["alignment_evidence_id"] in match.evidence_ids
            for match in report.correspondences
        )
        assert any(ev.data.get("reference_asset_id") == proxy.data["proxy_asset_id"] for ev in proofs)
