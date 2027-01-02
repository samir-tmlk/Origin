"""Cropped and letterboxed pictures, on synthetic clips. The regions deliberately differ from the benchmark's."""

import pytest

from origin.contracts import EditKind, Modality, Tier
from origin.orchestrator import decompile

from .conftest import HEIGHT, RATE, SECONDS, WIDTH, ffmpeg, through_ledger


def edited(path, out, filters, sound=None):
    """Seconds 2 to 7 of the picture, with its own sound or the same seconds of another file's."""
    ffmpeg(
        "-ss", 2, "-i", path, "-ss", 2, "-i", sound or path, "-map", "0:v", "-map", "1:a", "-t", 5,
        "-vf", filters, out,
    )  # fmt: skip
    return out


def crops(report):
    return [edit for edit in report.timeline.edits if edit.kind is EditKind.CROPPED]


@pytest.mark.parametrize(
    ("region", "mirrored"),
    [
        ((0.0, 0.0, 0.7, 0.7), False),
        ((0.35, 0.3, 0.95, 0.9), False),
        ((0.05, 0.05, 0.95, 0.95), False),
        ((0.2, 0.0, 0.8, 1.0), False),
        ((0.1, 0.25, 0.75, 0.9), True),
    ],
)
def test_crop_region_is_measured(sources, tmp_path, region, mirrored):
    left, top, right, bottom = region
    filters = f"crop=iw*{right - left:.2f}:ih*{bottom - top:.2f}:iw*{left}:ih*{top},scale={WIDTH}:{HEIGHT}"
    if mirrored:
        filters += ",hflip"
    report = decompile(edited(sources["one"], tmp_path / "query.mp4", filters), sources)

    assert {b.source_id for b in report.timeline.blocks} == {"one"}
    assert abs(report.timeline.blocks[0].reference.start - 2) < 0.3
    (edit,) = crops(report)
    (proof,) = [e for e in report.evidence if e.id in edit.evidence_ids and "crop_region" in e.data]
    assert proof.tier is Tier.MEASURED
    assert proof.data["crop_region"] == pytest.approx(region, abs=0.03)
    assert any(e.kind is EditKind.MIRRORED for e in report.timeline.edits) == mirrored
    assert through_ledger(report).timeline == report.timeline


@pytest.mark.parametrize(
    "filters",
    [
        f"scale={WIDTH}:{HEIGHT}",
        f"scale=iw*0.7:ih*0.7,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
    ],
)
def test_whole_picture_is_not_called_cropped(sources, tmp_path, filters):
    report = decompile(edited(sources["one"], tmp_path / "query.mp4", filters), sources)
    assert {b.source_id for b in report.timeline.blocks} == {"one"}
    assert not crops(report)
    through_ledger(report)


def test_sound_does_not_attribute_another_picture(sources, tmp_path):
    """The cropped picture of an unsearched source, over sound that is in the corpus."""
    filters = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
    query = edited(sources["one"], tmp_path / "query.mp4", filters, sound=sources["two"])
    report = decompile(query, {"two": sources["two"]})
    assert any(m.modality is Modality.AUDIO for m in report.correspondences)
    assert all(block.source_id is None for block in report.timeline.blocks)
    assert not crops(report)


def test_still_picture_is_not_placed_by_its_sound(sources, tmp_path):
    """A frozen frame fits every moment of a still source, so its pixels cannot say when it is from."""
    still = tmp_path / "still.mp4"
    freeze = f"[0:v]trim=end_frame=1,loop=loop=-1:size=1,setpts=N/{RATE}/TB[v]"
    ffmpeg(
        "-ss", 3, "-i", sources["one"], "-i", sources["one"], "-filter_complex", freeze,
        "-map", "[v]", "-map", "1:a", "-r", RATE, "-t", SECONDS, still,
    )  # fmt: skip
    filters = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
    report = decompile(edited(still, tmp_path / "query.mp4", filters), {"still": still})
    assert any(m.modality is Modality.AUDIO for m in report.correspondences)
    assert all(block.source_id is None for block in report.timeline.blocks)


@pytest.fixture(scope="module")
def paused(sources, tmp_path_factory):
    """Six seconds that stand still from 2 to 4, with moving footage before and after and its own sound."""
    path = tmp_path_factory.mktemp("paused") / "paused.mp4"
    first, count = 2 * RATE, 2 * RATE
    graph = (
        "[0:v]trim=0:2,setpts=PTS-STARTPTS[a];[0:v]trim=4:6,setpts=PTS-STARTPTS[c];"
        f"[0:v]trim=start_frame={first}:end_frame={first + 1},loop=loop={count - 1}:size=1,setpts=N/{RATE}/TB[b];"
        f"[a][b][c]concat=n=3:v=1,fps={RATE}[v]"
    )
    ffmpeg("-i", sources["one"], "-filter_complex", graph, "-map", "[v]", "-map", "0:a", "-t", 6, path)
    return path


@pytest.mark.parametrize(
    ("start", "end", "claimed"),
    [
        (2, 4, None),  # nothing but the frozen picture
        (0, 4, (0, 2)),  # it ends frozen
        (2, 6, (2, 4)),  # it starts frozen
        (0, 6, (0, 6)),  # placed on both sides of the frozen part
    ],
)
def test_frozen_picture_is_not_placed_by_what_surrounds_it_in_the_source(paused, tmp_path, start, end, claimed):
    query = tmp_path / "query.mp4"
    filters = f"crop=iw*0.7:ih*0.7,scale={WIDTH}:{HEIGHT}"
    ffmpeg("-ss", start, "-i", paused, "-t", end - start, "-vf", filters, query)
    report = decompile(query, {"paused": paused})
    assert any(m.modality is Modality.AUDIO for m in report.correspondences)
    shown = [b for b in report.timeline.blocks if b.source_id]
    if claimed is None:
        assert not shown
        assert not any(m.modality is Modality.VISUAL for m in report.correspondences)
    else:
        assert (shown[0].query.start, shown[-1].query.end) == pytest.approx(claimed, abs=0.3)
        assert sum(b.query.end - b.query.start for b in shown) == pytest.approx(claimed[1] - claimed[0], abs=0.3)
    through_ledger(report)
