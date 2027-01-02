"""Claims reach as far as they were measured, and rest on the files that were indexed. Synthetic clips."""

import shutil

import numpy as np
import pytest

from origin import orchestrator
from origin.contracts import EditKind, Modality
from origin.media import Media
from origin.orchestrator import decompile
from origin.orchestrator.decode import FPS, read_sound, read_stills

from .conftest import HEIGHT, WIDTH, ffmpeg, through_ledger

CROP = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
STEP = 1 / FPS  # how finely the picture is sampled


def seconds(blocks, start, end):
    return sum(max(0.0, min(b.query.end, end) - max(b.query.start, start)) for b in blocks)


def interrupted(sources, out, start, end):
    """Seconds 1 to 9 of one source, cropped, with its sound running through an insert of the other's picture."""
    graph = (
        f"[0:v]trim=1:9,setpts=PTS-STARTPTS,{CROP}[a];[1:v]trim=1:9,setpts=PTS-STARTPTS[b];"
        f"[a][b]overlay=enable='gte(t,{start})*lt(t,{end})'[v];[0:a]atrim=1:9,asetpts=PTS-STARTPTS[s]"
    )
    ffmpeg("-i", sources["one"], "-i", sources["two"], "-filter_complex", graph, "-map", "[v]", "-map", "[s]", out)
    return out


@pytest.mark.parametrize(("start", "end"), [(3, 5), (3, 3.5)])
def test_insert_under_continuous_sound_is_not_attributed(sources, tmp_path, start, end):
    query = interrupted(sources, tmp_path / "query.mp4", start, end)
    report = decompile(query, {"one": sources["one"]})
    shown = [b for b in report.timeline.blocks if b.source_id]
    assert {b.source_id for b in shown} == {"one"}
    assert seconds(shown, start, end) <= 0.1
    assert seconds(shown, 0, start) >= start - STEP
    assert seconds(shown, end, 8) >= 8 - end - STEP
    for block in shown:
        assert block.reference.start == pytest.approx(block.query.start + 1, abs=0.15)
    crops = [e for e in report.timeline.edits if e.kind is EditKind.CROPPED]
    assert len(crops) == 2
    assert seconds(crops, start, end) <= 0.1
    through_ledger(report)


@pytest.mark.parametrize("sound", [True, False])
@pytest.mark.parametrize("end", [3.25, 3.5, 3.75])
def test_insert_in_a_whole_picture_match_is_cut_out(sources, tmp_path, end, sound):
    """Uncropped, so the frame hashes match on both sides and bridge the insert."""
    graph = (
        "[0:v]trim=1:9,setpts=PTS-STARTPTS[a];[1:v]trim=1:9,setpts=PTS-STARTPTS[b];"
        f"[a][b]overlay=enable='gte(t,3)*lt(t,{end})'[v]"
    )
    audio = ["-map", "2:a"] if sound else []
    query = tmp_path / "query.mp4"
    ffmpeg(
        "-i", sources["one"], "-i", sources["two"], "-ss", 1, "-i", sources["one"],
        "-filter_complex", graph, "-map", "[v]", *audio, "-t", 8, query,
    )  # fmt: skip
    report = decompile(query, {"one": sources["one"]})
    shown = [b for b in report.timeline.blocks if b.source_id]
    assert [b.source_id for b in shown] == ["one", "one"]
    assert seconds(shown, 3, end) <= 0.1
    assert seconds(shown, 0, 3) >= 3 - STEP
    assert seconds(shown, end, 8) >= 8 - end - STEP
    pictures = [m for m in report.correspondences if m.modality is Modality.VISUAL]
    assert len(pictures) == 2
    for match in pictures:
        assert match.query.end <= 3.1 or match.query.start >= end - 0.1
        assert match.reference.start == pytest.approx(match.query.start + 1, abs=0.15)
        proofs = [e for e in report.evidence if e.id in match.evidence_ids]
        assert any("unverified_query_seconds" in e.data for e in proofs)
    assert not report.timeline.edits
    through_ledger(report)


def test_insert_is_attributed_to_its_own_source(sources, tmp_path):
    report = decompile(interrupted(sources, tmp_path / "query.mp4", 3, 5), sources)
    for block in report.timeline.blocks:
        middle = (block.query.start + block.query.end) / 2
        assert block.source_id == ("two" if 3 < middle < 5 else "one")
        assert block.audio_source_id == "one"
    through_ledger(report)


@pytest.mark.parametrize("edge", ["silent", "foreign"])
def test_sound_is_not_claimed_where_it_was_not_heard(sources, tmp_path, edge):
    """The source's picture throughout, but its sound only between 0.4 s after the start and before the end."""
    outside = "between(t,0,0.4)+gt(t,4.6)"
    graph = (
        f"[0:a]atrim=2:7,asetpts=PTS-STARTPTS,volume=0:enable='{outside}'[own];"
        f"[1:a]atrim=2:7,asetpts=PTS-STARTPTS,volume={0 if edge == 'silent' else 1},"
        f"volume=0:enable='not({outside})'[other];[own][other]amix=inputs=2:normalize=0[s]"
    )
    query = tmp_path / "query.mp4"
    ffmpeg(
        "-i", sources["one"], "-i", sources["two"], "-filter_complex", f"[0:v]trim=2:7,setpts=PTS-STARTPTS[v];{graph}",
        "-map", "[v]", "-map", "[s]", query,
    )  # fmt: skip
    report = decompile(query, {"one": sources["one"]})
    assert {b.source_id for b in report.timeline.blocks} == {"one"}
    heard = [b for b in report.timeline.blocks if b.audio_source_id]
    assert seconds(heard, 0.5, 4.5) == pytest.approx(4, abs=0.2)
    assert seconds(heard, 0, 0.4) <= 0.1
    assert seconds(heard, 4.6, 5) <= 0.1
    through_ledger(report)


def test_sound_is_followed_to_the_cut_by_measuring_it(sources, tmp_path):
    query = tmp_path / "query.mp4"
    ffmpeg("-ss", 2, "-i", sources["one"], "-t", 5, query)
    report = decompile(query, sources)
    (block,) = report.timeline.blocks
    assert block.source_id == block.audio_source_id == "one"
    (sound,) = [m for m in report.correspondences if m.modality is Modality.AUDIO]
    proofs = [e for e in report.evidence if e.id in sound.evidence_ids]
    assert {e.producer for e in proofs} == {"aligner", "orchestrator"}
    (beyond,) = [e.data for e in proofs if e.producer == "orchestrator"]
    assert beyond["mean_correlation"] > beyond["mean_correlation_nearby"]
    assert sound.reference.start == pytest.approx(sound.query.start + 2, abs=0.1)


def test_needs_no_more_of_media_than_its_port(sources, tmp_path, monkeypatch):
    class OnlyThePort:
        ingest = staticmethod(Media().ingest)
        shots = staticmethod(Media().shots)

    monkeypatch.setattr(orchestrator, "_media", OnlyThePort())
    query = tmp_path / "query.mp4"
    ffmpeg("-ss", 2, "-i", sources["one"], "-t", 5, "-vf", CROP, query)
    report = decompile(query, sources)
    assert any(e.kind is EditKind.CROPPED for e in report.timeline.edits)


@pytest.mark.parametrize("stage", ["_heard_out", "_reframed"])
def test_source_replaced_after_indexing_is_refused(sources, tmp_path, monkeypatch, stage):
    """Frames or sound of the new file must not be cited under the asset that was indexed."""
    path = tmp_path / "source.mp4"
    shutil.copyfile(sources["one"], path)
    query = tmp_path / "query.mp4"
    ffmpeg("-ss", 2, "-i", path, "-t", 5, "-vf", CROP, query)
    proceed = getattr(orchestrator, stage)

    def replaced_first(*args):
        shutil.copyfile(sources["two"], path)
        return proceed(*args)

    monkeypatch.setattr(orchestrator, stage, replaced_first)
    with pytest.raises(ValueError, match="'slot'.*changed after it was indexed"):
        decompile(query, {"slot": path})


def test_submission_replaced_midway_is_refused(sources, tmp_path, monkeypatch):
    query = tmp_path / "query.mp4"
    shutil.copyfile(sources["one"], query)
    proceed = orchestrator._reframed

    def replaced_first(*args):
        shutil.copyfile(sources["two"], query)
        return proceed(*args)

    monkeypatch.setattr(orchestrator, "_reframed", replaced_first)
    with pytest.raises(ValueError, match="submission changed"):
        decompile(query, sources)


def test_decoding_keeps_the_clock_of_the_file(sources, tmp_path):
    """Picture that starts late, in a container whose timestamps do not start at zero."""
    late = tmp_path / "late.ts"
    ffmpeg("-i", sources["one"], "-itsoffset", 0.6, "-i", sources["one"], "-map", "1:v", "-map", "0:a", "-t", 4, late)
    media = Media()
    asset = media.ingest(late)
    ours = list(read_stills(late, asset.duration))
    theirs = list(media.frames(asset, fps=FPS, max_side=320))
    assert [t for t, _ in ours] == pytest.approx([t for t, _ in theirs])
    assert ours[0][0] > 0.4
    for (_, grey), (_, colour) in zip(ours, theirs, strict=True):
        assert np.abs(grey.astype(float) - colour.mean(axis=2)).mean() < 3
    sound, reference = read_sound(late, asset.duration), media.audio(asset)
    size = min(len(sound), len(reference))
    assert size > 3.5 * 16000
    assert np.abs(sound[:size] - reference[:size]).max() < 0.01


def test_missing_hashes_do_not_hide_black_insert(sources, tmp_path):
    query = tmp_path / "insert.mp4"
    ffmpeg(
        "-i", sources["one"], "-t", 4, "-an", "-vf",
        "drawbox=color=black:t=fill:enable='gte(t,2)*lt(t,2.5)'", query,
    )  # fmt: skip
    report = decompile(query, {"one": sources["one"]})
    pictures = [m for m in report.correspondences if m.modality is Modality.VISUAL]
    assert len(pictures) == 2
    assert seconds(pictures, 2, 2.5) <= 0.05
    for match in pictures:
        (proof,) = [
            e
            for e in report.evidence
            if e.id in match.evidence_ids
            and e.producer == "orchestrator"
            and "unverified_query_seconds" in e.data
        ]
        assert proof.data["unverified_query_seconds"] == [2.0, 2.25]
        assert "could not be verified" in proof.summary
        assert "other_picture_at_query_seconds" not in proof.data
    through_ledger(report)


def test_audio_led_picture_stops_at_indexed_duration(sources, tmp_path):
    reference, query = tmp_path / "short.mp4", tmp_path / "long.mp4"
    ffmpeg("-i", sources["one"], "-t", 3.8, reference)
    ffmpeg("-i", sources["one"], "-t", 5, "-vf", CROP, query)
    duration = Media().ingest(reference).duration
    report = decompile(query, {"short": reference})
    (picture,) = [m for m in report.correspondences if m.modality is Modality.VISUAL]
    assert picture.reference.end == pytest.approx(duration, abs=1e-6)
    (audio,) = [m for m in report.correspondences if m.modality is Modality.AUDIO]
    rate = (audio.reference.end - audio.reference.start) / (audio.query.end - audio.query.start)
    expected_end = audio.query.start + (duration - audio.reference.start) / rate
    assert picture.query.end == pytest.approx(expected_end)
    assert all(m.reference.end <= duration + 1e-6 for m in report.correspondences)
    (crop,) = [e for e in report.timeline.edits if e.kind is EditKind.CROPPED]
    assert crop.reference.end <= duration + 1e-6
    (proof,) = [e for e in report.evidence if e.id in picture.evidence_ids and "crop_region" in e.data]
    assert proof.data["reference_seconds"][1] <= round(duration, 4)
    through_ledger(report)
