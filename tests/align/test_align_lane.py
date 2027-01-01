"""Lane tests for origin.align. All footage is synthetic; see `synthetic.py`."""

import time
from datetime import UTC, datetime

import numpy as np
import pytest

from origin.align import Aligner
from origin.contracts import (
    Correspondence,
    EditKind,
    Fingerprint,
    Interval,
    Investigation,
    MediaAsset,
    Modality,
    Report,
    Tier,
)
from tests.align.synthetic import Cut, Footage, montage, to_hex

ABSENT = "3"  # indexed, never used in a montage


def decompile(footage, cuts, seed=0, **options):
    asset, query = montage(footage, cuts, seed, **options)
    aligner = Aligner()
    found, evidence = [], []
    for name, source in footage.items():
        correspondences, proof = aligner.align(query, name, source.fingerprints(name))
        found += correspondences
        evidence += proof
    timeline, proof = aligner.reconstruct(asset, found)
    Report(  # every citation must resolve
        investigation=Investigation(
            id="i", submission=asset, state="complete", created_at=datetime.now(UTC)
        ),
        timeline=timeline,
        correspondences=found,
        evidence=evidence + proof,
    )
    assert all(e.tier is Tier.MEASURED for e in evidence + proof)
    return timeline


def kinds(timeline):
    return [e.kind for e in timeline.edits]


def near(interval, start, end, tolerance=0.5):
    return abs(interval.start - start) <= tolerance and abs(interval.end - end) <= tolerance


def random_cuts(rng):
    cuts = []
    for _ in range(5):
        speed = float(rng.choice([1, 1, 1, 1.25, 0.75]))
        foreign = rng.random() < 0.25 or speed != 1
        audio = (str(rng.integers(3)), float(rng.uniform(0, 100))) if foreign else None
        source, start = str(rng.integers(3)), float(rng.uniform(0, 100))
        cuts.append(Cut(source, start, float(rng.uniform(3, 9)), speed, audio))
    return cuts


@pytest.mark.parametrize(("motion", "shot", "required"), [(1.0, 6, 58), (0.3, 6, 58), (0.12, 300, 52)])
def test_random_montages(motion, shot, required):
    """From busy shots to an almost still camera: 60 cuts, and how many must come back right."""
    footage = {name: Footage(200 + int(name), 120, motion, shot) for name in ("0", "1", "2", ABSENT)}
    recovered, sounds, speed_errors, boundary_errors = 0, 0, 0, []
    for seed in range(100, 112):  # thresholds were chosen on seeds 0 to 11 and other footage
        cuts = random_cuts(np.random.default_rng(seed))
        timeline = decompile(footage, cuts, seed)
        at = 0.0
        for cut in cuts:
            right = [
                b
                for b in timeline.blocks
                if b.source_id == cut.source
                and near(b.reference, cut.start, cut.start + cut.seconds * cut.speed)
            ]
            recovered += bool(right)
            boundary_errors += [abs(b.query.start - at) for b in right]
            name, start = cut.audio or (cut.source, cut.start)
            sounds += any(
                b.audio_source_id == name and abs(b.audio_reference.start - start) <= 0.5
                for b in timeline.blocks
            )
            at += cut.seconds
        speed_errors += abs(kinds(timeline).count(EditKind.SPEED) - sum(c.speed != 1 for c in cuts))
        assert not any(ABSENT in (b.source_id, b.audio_source_id) for b in timeline.blocks)
    print(f"motion {motion}: {recovered}/60 pictures, {sounds}/60 sounds, {speed_errors} speed miscounts")
    assert recovered >= required
    assert sounds >= 58
    assert np.median(boundary_errors) <= 0.25
    if motion >= 0.3:
        assert speed_errors <= 1


def test_noisy_still_picture_is_not_attributed():
    """Identical frames plus re-encoding noise: every offset fits, so no offset is established."""
    rng = np.random.default_rng(5)
    still = rng.normal(size=256)

    def frames(n):
        return to_hex(still + 0.08 * rng.normal(size=(n, 256)))

    query = Fingerprint(
        asset_id="q", modality=Modality.VISUAL, times=[i / 4 for i in range(80)], hashes=frames(80)
    )
    reference = Fingerprint(
        asset_id="r", modality=Modality.VISUAL, times=[i / 4 for i in range(240)], hashes=frames(240)
    )
    assert Aligner().align([query], "s", [reference]) == ([], [])


@pytest.mark.parametrize("omitted", [1.5, 4.0, 30.0])
def test_statement_cut_out_of_one_continuous_shot(omitted):
    """The picture barely changes across the cut, as with a speaker at a podium."""
    speech = {"speech": Footage(7, 90, motion=0.3, shot=500)}
    resume = 18 + omitted
    timeline = decompile(speech, [Cut("speech", 10, 8), Cut("speech", resume, 8)])
    assert kinds(timeline) == [EditKind.REMOVED]
    assert near(timeline.edits[0].reference, 18, resume, 0.3)
    assert near(timeline.edits[0].query, 8, 8, 0.4)


def test_sound_still_shows_the_cut_when_the_picture_is_unknown():
    footage = {"speech": Footage(8, 90)}
    asset, query = montage(footage, [Cut("speech", 10, 8), Cut("speech", 30, 8)])
    sound = [f for f in query if f.modality is Modality.AUDIO]
    aligner = Aligner()
    found, _ = aligner.align(sound, "speech", footage["speech"].fingerprints("speech"))
    timeline, _ = aligner.reconstruct(asset, found)
    assert all(b.source_id is None for b in timeline.blocks)
    assert [b.audio_source_id for b in timeline.blocks] == ["speech", "speech"]
    assert kinds(timeline) == [EditKind.REMOVED]
    assert near(timeline.edits[0].reference, 18, 30)


def test_half_a_block_with_foreign_sound_is_split_there():
    footage = {"a": Footage(20, 60), "b": Footage(21, 60)}
    timeline = decompile(footage, [Cut("a", 10, 6), Cut("a", 16, 6, audio=("b", 30))])
    assert [b.audio_source_id for b in timeline.blocks] == ["a", "b"]
    assert near(timeline.blocks[1].query, 6, 12)
    assert near(timeline.blocks[1].reference, 16, 22)
    assert kinds(timeline) == [EditKind.AUDIO_REPLACED]
    assert near(timeline.edits[0].query, 6, 12)


# --- reconstruct alone ---------------------------------------------------------------------------


def match(name, source, query, reference, modality=Modality.VISUAL, score=0.9, **extra):
    return Correspondence(
        id=name,
        source_id=source,
        modality=modality,
        query=Interval(start=query[0], end=query[1]),
        reference=Interval(start=reference[0], end=reference[1]),
        speed=(reference[1] - reference[0]) / (query[1] - query[0]),
        score=score,
        evidence_ids=[f"ev_{name}"],
        **extra,
    )


def rebuild(duration, *matches):
    asset = MediaAsset(id="q", path="synthetic", duration=duration, sha256="0" * 64)
    return Aligner().reconstruct(asset, list(matches))


def test_two_indexed_copies_are_not_a_sound_swap():
    """The best picture match and the only sound match come from different copies of one video."""
    timeline, _ = rebuild(
        10,
        match("v1", "copy1", (0, 10), (20, 30), score=0.97),
        match("v2", "copy2", (0, 10), (5, 15), score=0.7),
        match("a2", "copy2", (0, 10), (5, 15), Modality.AUDIO),
    )
    assert timeline.edits == []
    assert len(timeline.blocks) == 1


def test_sound_prefers_the_match_that_fits_the_picture():
    timeline, _ = rebuild(
        10,
        match("v", "a", (0, 10), (20, 30)),
        match("same", "a", (0, 10), (20, 30), Modality.AUDIO, score=0.7),
        match("other", "b", (0, 10), (0, 10), Modality.AUDIO, score=0.95),
    )
    assert timeline.blocks[0].audio_source_id == "a"
    assert timeline.edits == []


def test_cutaway_over_running_sound_removes_nothing():
    timeline, _ = rebuild(
        24,
        match("v1", "talk", (0, 8), (10, 18)),
        match("broll", "city", (8, 16), (0, 8)),
        match("v2", "talk", (16, 24), (26, 34)),
        match("a", "talk", (0, 24), (10, 34), Modality.AUDIO),
    )
    assert kinds(timeline) == [EditKind.AUDIO_REPLACED]  # talk is heard over city
    assert near(timeline.edits[0].query, 8, 16, 0.01)


def test_unattributed_time_might_hold_the_missing_span():
    """Seven source seconds are missing but ten submission seconds are unknown: nothing is proven."""
    timeline, _ = rebuild(26, match("v1", "a", (0, 8), (10, 18)), match("v2", "a", (18, 26), (25, 33)))
    assert timeline.edits == []


def test_span_shown_elsewhere_is_reordered_not_removed():
    timeline, _ = rebuild(
        24,
        match("v1", "a", (0, 8), (10, 18)),
        match("v2", "a", (8, 16), (30, 38)),
        match("v3", "a", (16, 24), (18, 26)),
    )
    removed = [e for e in timeline.edits if e.kind is EditKind.REMOVED]
    assert len(removed) == 1
    assert near(removed[0].reference, 26, 30, 0.01)
    assert kinds(timeline).count(EditKind.REORDERED) == 1


def test_one_sound_over_several_shots_is_one_swap():
    timeline, evidence = rebuild(
        16,
        match("v1", "a", (0, 8), (10, 18)),
        match("v2", "b", (8, 16), (0, 8)),
        match("m", "music", (0, 16), (40, 56), Modality.AUDIO),
    )
    assert kinds(timeline) == [EditKind.AUDIO_REPLACED]
    assert near(timeline.edits[0].query, 0, 16, 0.01)
    assert {"ev_v1", "ev_v2", "ev_m", evidence[0].id} == set(timeline.edits[0].evidence_ids)


def test_weak_matches_and_matches_past_the_end_attribute_nothing():
    timeline, evidence = rebuild(
        10, match("weak", "a", (0, 10), (0, 10), score=0.4), match("late", "a", (11, 15), (0, 4))
    )
    assert [b.source_id for b in timeline.blocks] == [None]
    assert evidence == []


def test_same_input_gives_same_ids():
    footage = {"a": Footage(40, 40)}
    _, query = montage(footage, [Cut("a", 10, 8)])
    reference = footage["a"].fingerprints("a")
    first, second = (Aligner().align(query, "a", reference) for _ in range(2))
    assert first[0] == second[0]
    assert [e.id for e in first[1]] == [e.id for e in second[1]]
    other = Aligner().align(query, "b", reference)
    assert {c.id for c in first[0]}.isdisjoint(c.id for c in other[0])


def test_malformed_hash_is_an_error_not_an_empty_result():
    good = Fingerprint(asset_id="r", modality=Modality.VISUAL, times=[0, 1], hashes=["0" * 64, "f" * 64])
    bad = Fingerprint(asset_id="q", modality=Modality.VISUAL, times=[0, 1], hashes=["abcd", "f" * 64])
    with pytest.raises(ValueError):
        Aligner().align([bad], "s", [good])


def test_two_minutes_against_half_an_hour_is_quick():
    source = Footage(60, 1800, motion=0.3, shot=60)
    rng = np.random.default_rng(1)
    cuts = [Cut("long", float(rng.uniform(0, 1700)), 12) for _ in range(10)]
    _, query = montage({"long": source}, cuts)
    reference = source.fingerprints("long")
    began = time.perf_counter()
    found, _ = Aligner().align(query, "long", reference)
    elapsed = time.perf_counter() - began
    print(f"{elapsed:.1f} s")
    assert elapsed < 30
    assert sum(c.modality is Modality.VISUAL for c in found) == len(cuts)
