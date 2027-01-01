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


def frames(asset_id, signal, fps=4):
    times = [i / fps for i in range(len(signal))]
    return Fingerprint(asset_id=asset_id, modality=Modality.VISUAL, times=times, hashes=to_hex(signal))


@pytest.mark.parametrize("noise", [0.0, 0.08, 0.15])
@pytest.mark.parametrize("held", [2, 3, 6, 20])
@pytest.mark.parametrize("asked", [1, 2, 3, 6, 12])
def test_static_run_between_other_shots_is_not_attributed(asked, held, noise):
    """A black intro or a held title: the surroundings differ, the matched frames do not."""
    rng = np.random.default_rng(asked * 100 + held)
    still = rng.normal(size=256)

    def run(seconds):
        return still + noise * rng.normal(size=(seconds * 4, 256))

    def other(seconds):
        return rng.normal(size=(seconds * 4, 256))

    reference = frames("r", np.vstack([other(5), run(held), other(1), run(held), other(5)]))
    for query in (run(asked), np.vstack([other(4), run(asked), other(4)])):
        assert Aligner().align([frames("q", query)], "s", [reference]) == ([], [])


@pytest.mark.parametrize("bad", [["", "0" * 128], ["0" * 62, "0" * 66], ["0" * 62 + "  ", "0" * 64]])
def test_hash_lengths_that_cancel_out_are_an_error(bad):
    good = Fingerprint(asset_id="r", modality=Modality.VISUAL, times=[0, 1], hashes=["0" * 64, "f" * 64])
    broken = Fingerprint(asset_id="q", modality=Modality.VISUAL, times=[0, 1], hashes=bad)
    for query, reference in ((broken, good), (good, broken)):
        with pytest.raises(ValueError, match="hash"):
            Aligner().align([query], "s", [reference])


def test_sound_edges_inside_a_picture_are_kept():
    timeline, _ = rebuild(
        10,
        match("v", "a", (0, 10), (20, 30)),
        match("s", "a", (4, 6), (24, 26), Modality.AUDIO),
    )
    assert [(b.query.start, b.query.end, b.audio_source_id) for b in timeline.blocks] == [
        (0, 4, None),
        (4, 6, "a"),
        (6, 10, None),
    ]
    assert [(b.reference.start, b.reference.end) for b in timeline.blocks] == [(20, 24), (24, 26), (26, 30)]
    assert near(timeline.blocks[1].audio_reference, 24, 26, 1e-6)
    assert timeline.edits == []


def test_sound_edge_within_sampling_error_reports_only_what_was_measured():
    timeline, _ = rebuild(
        10, match("v", "a", (0, 10), (20, 30)), match("s", "a", (0.1, 9.8), (20.1, 29.8), Modality.AUDIO)
    )
    assert len(timeline.blocks) == 1
    assert near(timeline.blocks[0].audio_reference, 20.1, 29.8, 1e-6)


def test_second_copy_excuses_foreign_sound_only_where_it_was_matched():
    timeline, _ = rebuild(
        10,
        match("v", "a", (0, 10), (20, 30)),
        match("copy", "b", (0, 5), (0, 5), score=0.6),
        match("s", "b", (0, 10), (0, 10), Modality.AUDIO),
    )
    assert kinds(timeline) == [EditKind.AUDIO_REPLACED]
    assert near(timeline.edits[0].query, 5, 10, 1e-6)
    assert near(timeline.edits[0].reference, 5, 10, 1e-6)


def test_removal_is_not_claimed_across_unknown_time():
    timeline, _ = rebuild(12, match("v1", "a", (0, 5), (0, 5)), match("v2", "a", (7, 12), (10, 15)))
    assert timeline.edits == []


def test_removal_across_one_lost_sample_states_its_bounds():
    timeline, evidence = rebuild(
        10.25, match("v1", "a", (0, 5), (0, 5)), match("v2", "a", (5.25, 10.25), (15, 20))
    )
    assert kinds(timeline) == [EditKind.REMOVED]
    data = evidence[0].data
    assert (data["omitted_seconds_at_least"], data["omitted_seconds_at_most"]) == (9.5, 10)
    assert data["unattributed_seconds_between"] == 0.25


def test_small_holes_stay_unattributed():
    timeline, _ = rebuild(
        10.45, match("v1", "a", (0.2, 5), (1, 5.8)), match("v2", "b", (5.25, 10.25), (3, 8))
    )
    assert [(b.query.start, b.query.end, b.source_id) for b in timeline.blocks] == [
        (0, 0.2, None),
        (0.2, 5, "a"),
        (5, 5.25, None),
        (5.25, 10.25, "b"),
        (10.25, 10.45, None),
    ]
    assert near(timeline.blocks[1].reference, 1, 5.8, 1e-6)


def test_sound_alone_shows_a_speed_change():
    timeline, evidence = rebuild(10, match("s", "a", (0, 10), (5, 25), Modality.AUDIO))
    assert kinds(timeline) == [EditKind.SPEED]
    assert evidence[0].data["speed"] == 2
    assert near(timeline.edits[0].query, 0, 10, 1e-6)
    assert near(timeline.edits[0].reference, 5, 25, 1e-6)


def test_picture_and_its_own_sound_share_one_speed_change():
    timeline, _ = rebuild(
        10, match("v", "a", (0, 10), (5, 25)), match("s", "a", (0, 10), (5, 25), Modality.AUDIO)
    )
    assert kinds(timeline) == [EditKind.SPEED]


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


# --- sound that recurs, and which asset a match came from ------------------------------------------


def landmarks(asset_id, times, hashes):
    return Fingerprint(
        asset_id=asset_id, modality=Modality.AUDIO, times=[float(t) for t in times], hashes=list(hashes)
    )


@pytest.mark.parametrize("spacing", [0.25, 2, 3.5, 4, 10])
@pytest.mark.parametrize("together", [1, 3, 10])
@pytest.mark.parametrize("longer", [0, 5])
def test_returning_sound_is_not_attributed(spacing, together, longer):
    """One beep, or one chord of landmarks, over and over: no offset is special, however far apart."""

    def beeps(asset_id, count):
        times = np.repeat(np.arange(count) * spacing, together)
        return landmarks(asset_id, times, [f"beep{i % together}" for i in range(len(times))])

    assert Aligner().align([beeps("q", 20)], "s", [beeps("r", 20 + longer)]) == ([], [])


def test_returning_sound_does_not_hide_unique_landmarks():
    unique, beeps = np.arange(0, 40, 0.5), np.arange(0, 40, 4)
    hashes = [f"u{t}" for t in unique] + ["beep"] * len(beeps)
    times = [*unique, *beeps]
    found, evidence = Aligner().align([landmarks("q", times, hashes)], "s", [landmarks("r", times, hashes)])
    assert len(found) == 1
    assert near(found[0].query, 0, 40)
    assert near(found[0].reference, 0, 40)
    assert evidence[0].data["informative_samples"] == len(unique)


def test_rare_beep_is_not_attributed():
    beeps = landmarks("r", np.arange(20) * 90, ["beep"] * 20)
    assert Aligner().align([beeps], "s", [beeps]) == ([], [])


def test_long_sound_survives_chance_recurrence():
    """Twenty minutes of landmarks from a small hash space: most hashes occur elsewhere too."""
    rng = np.random.default_rng(3)
    times = np.sort(rng.uniform(0, 1200, 24_000))
    sound = landmarks("r", times, [str(h) for h in rng.integers(0, 1 << 13, len(times))])
    found, _ = Aligner().align([sound], "s", [sound])
    assert len(found) == 1
    assert near(found[0].query, 0, 1200)
    assert near(found[0].reference, 0, 1200)


def test_repeated_query_landmarks_count_once():
    """Ten query copies of each of two reference landmarks are two observations, not twenty."""
    query = landmarks("q", [*np.linspace(0, 0.09, 10), *np.linspace(1, 1.09, 10)], ["a"] * 10 + ["b"] * 10)
    assert Aligner().align([query], "s", [landmarks("r", [0, 1, 30], ["a", "b", "c"])]) == ([], [])


@pytest.mark.parametrize("modality", list(Modality))
@pytest.mark.parametrize("matching_first", [True, False])
def test_evidence_names_the_assets_that_matched(modality, matching_first):
    def pair(names, seeds):
        prints = [
            f
            for name, seed in zip(names, seeds, strict=True)
            for f in Footage(seed, 30).fingerprints(name)
            if f.modality is modality
        ]
        return prints if matching_first else prints[::-1]

    query = pair(["matching_query", "unrelated_query"], [50, 52])
    reference = pair(["matching_reference", "unrelated_reference"], [50, 51])
    found, evidence = Aligner().align(query, "s", reference)
    assert len(found) == 1
    assert evidence[0].data["query_asset_id"] == "matching_query"
    assert evidence[0].data["reference_asset_id"] == "matching_reference"


# --- sound on its own clock ------------------------------------------------------------------------


def test_clip_heard_twice_over_unrelated_picture_is_a_repeat():
    timeline, _ = rebuild(
        10,
        match("v", "city", (0, 10), (40, 50)),
        match("s1", "talk", (0, 5), (20, 25), Modality.AUDIO),
        match("s2", "talk", (5, 10), (20, 25), Modality.AUDIO),
    )
    assert sorted(kinds(timeline)) == ["audio_replaced", "audio_replaced", "repeated"]
    repeat = next(e for e in timeline.edits if e.kind is EditKind.REPEATED)
    assert near(repeat.query, 5, 10, 1e-6)
    assert near(repeat.reference, 20, 25, 1e-6)
    assert {"ev_s1", "ev_s2"} <= set(repeat.evidence_ids)


@pytest.mark.parametrize("foreign_first", [True, False])
def test_sound_heard_once_with_and_once_without_its_picture_is_a_repeat(foreign_first):
    own, foreign = ((5, 10), (0, 5)) if foreign_first else ((0, 5), (5, 10))
    timeline, _ = rebuild(
        10,
        match("v1", "talk", own, (20, 25)),
        match("v2", "city", foreign, (40, 45)),
        match("s1", "talk", (0, 5), (20, 25), Modality.AUDIO),
        match("s2", "talk", (5, 10), (20, 25), Modality.AUDIO),
    )
    assert sorted(kinds(timeline)) == ["audio_replaced", "repeated"]
    assert near(next(e for e in timeline.edits if e.kind is EditKind.REPEATED).query, 5, 10, 1e-6)


def test_cuts_in_sound_over_unrelated_picture():
    timeline, _ = rebuild(
        24,
        match("v", "city", (0, 24), (40, 64)),
        match("s1", "talk", (0, 8), (20, 28), Modality.AUDIO),
        match("s2", "talk", (8, 16), (35, 43), Modality.AUDIO),
        match("s3", "talk", (16, 24), (5, 13), Modality.AUDIO),
    )
    edits = [e for e in timeline.edits if e.kind is not EditKind.AUDIO_REPLACED]
    assert [e.kind for e in edits] == [EditKind.REMOVED, EditKind.REORDERED]
    assert near(edits[0].reference, 28, 35, 1e-6)
    assert near(edits[1].query, 16, 24, 1e-6)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 8), (0, 8), EditKind.REPEATED),
        ((0, 8), (20, 28), EditKind.REMOVED),
        ((20, 28), (0, 8), EditKind.REORDERED),
    ],
)
def test_picture_and_its_own_sound_report_an_edit_once(first, second, expected):
    found = []
    for modality in Modality:
        found.append(match(f"{modality}1", "a", (0, 8), first, modality))
        found.append(match(f"{modality}2", "a", (8, 16), second, modality))
    timeline, _ = rebuild(16, *found)
    assert kinds(timeline) == [expected]


@pytest.mark.parametrize(("resumed", "expected"), [(5, EditKind.REORDERED), (50, EditKind.REMOVED)])
def test_cut_seen_in_picture_is_not_reported_again_between_cutaways(resumed, expected):
    """The sound runs on under two cutaways; the cut between them shows in picture and sound alike."""
    timeline, _ = rebuild(
        20,
        match("b1", "city", (0, 5), (0, 5)),
        match("v1", "talk", (5, 10), (25, 30)),
        match("v2", "talk", (10, 15), (resumed, resumed + 5)),
        match("b2", "town", (15, 20), (5, 10)),
        match("s1", "talk", (0, 10), (20, 30), Modality.AUDIO),
        match("s2", "talk", (10, 20), (resumed, resumed + 10), Modality.AUDIO),
    )
    assert [k for k in kinds(timeline) if k is not EditKind.AUDIO_REPLACED] == [expected]


@pytest.mark.parametrize("seed", range(8))
def test_sound_that_belongs_to_its_picture_adds_no_edits(seed):
    """Measured boundaries of picture and sound differ a little; that must not turn into edits."""
    rng = np.random.default_rng(seed)
    footage = {name: Footage(300 + int(name), 60) for name in ("0", "1")}
    cuts = [
        Cut(str(rng.integers(2)), float(rng.uniform(0, 50)), float(rng.uniform(3, 9))) for _ in range(6)
    ]
    asset, query = montage(footage, cuts, seed)
    aligner = Aligner()
    found = [c for name in footage for c in aligner.align(query, name, footage[name].fingerprints(name))[0]]
    assert {c.modality for c in found} == set(Modality)
    both, _ = aligner.reconstruct(asset, found)
    picture, _ = aligner.reconstruct(asset, [c for c in found if c.modality is Modality.VISUAL])
    assert kinds(both) == kinds(picture)


def test_foreign_sound_under_fast_cutting_is_one_swap():
    """No single shot lasts the minimum, but the sound disagrees with all of them."""
    shots = [
        match(f"v{i}", f"s{i}", (i * 0.75, (i + 1) * 0.75), (10, 10.75), score=0.95) for i in range(8)
    ]
    timeline, _ = rebuild(6, *shots, match("m", "music", (0, 6), (30, 36), Modality.AUDIO))
    assert kinds(timeline) == [EditKind.AUDIO_REPLACED]
    assert near(timeline.edits[0].query, 0, 6, 1e-6)
    assert {"ev_m", *(f"ev_v{i}" for i in range(8))} <= set(timeline.edits[0].evidence_ids)


def test_short_sound_overlap_at_a_cut_is_still_not_a_swap():
    timeline, _ = rebuild(
        10,
        match("v1", "a", (0, 5), (0, 5)),
        match("v2", "b", (5, 10), (0, 5)),
        match("s1", "a", (0, 5.6), (0, 5.6), Modality.AUDIO),
        match("s2", "b", (5.6, 10), (0.6, 5), Modality.AUDIO),
    )
    assert timeline.edits == []


@pytest.mark.parametrize("modality", list(Modality))
def test_repeat_cites_every_earlier_match_it_rests_on(modality):
    timeline, evidence = rebuild(
        12,
        match("first", "a", (0, 3), (10, 13), modality),
        match("second", "a", (3, 6), (13, 16), modality),
        match("again", "a", (6, 12), (10, 16), modality),
    )
    assert kinds(timeline) == [EditKind.REPEATED]
    assert near(timeline.edits[0].reference, 10, 16, 1e-6)
    assert {"ev_first", "ev_second", "ev_again"} <= set(timeline.edits[0].evidence_ids)
    data = evidence[0].data
    assert data["repeated_seconds"] == 6
    assert [u["reference_seconds"] for u in data["earlier_uses"]] == [[10, 13], [13, 16]]


@pytest.mark.parametrize("own_index", [0, 1])
@pytest.mark.parametrize("backwards", [False, True])
def test_sound_jump_across_change_of_picture(own_index, backwards):
    refs = [(0, 5), (20, 25)]
    if backwards:
        refs.reverse()
    spans = [(0, 5), (5, 10)]
    timeline, evidence = rebuild(
        10,
        match("own", "a", spans[own_index], refs[own_index]),
        match("other", "b", spans[1 - own_index], (0, 5)),
        match("first", "a", spans[0], refs[0], Modality.AUDIO),
        match("second", "a", spans[1], refs[1], Modality.AUDIO),
    )
    (jump,) = [e for e in timeline.edits if e.kind is not EditKind.AUDIO_REPLACED]
    assert jump.kind == (EditKind.REORDERED if backwards else EditKind.REMOVED)
    data = next(e.data for e in evidence if e.id == jump.evidence_ids[0])
    assert data["source_left_at"] == refs[0][1]
    assert data["source_resumes_at"] == refs[1][0]


def test_sound_jump_cites_intervening_intact_clip():
    timeline, evidence = rebuild(
        15,
        match("own", "a", (5, 10), (5, 10)),
        match("first", "a", (0, 5), (0, 5), Modality.AUDIO),
        match("middle", "a", (5, 10), (5, 10), Modality.AUDIO),
        match("last", "a", (10, 15), (20, 25), Modality.AUDIO),
    )
    assert kinds(timeline) == [EditKind.REMOVED]
    data = evidence[0].data
    assert data["from_correspondences"] == ["middle", "last"]
    assert data["source_left_at"] == 10
    assert data["query_seconds"] == [9.95, 10.05]


@pytest.mark.parametrize("silence", [False, True])
def test_only_silence_can_bridge_a_long_landmark_gap(silence):
    times = np.arange(0, 14, 0.25)
    a = landmarks("a", times, [f"a{i}" for i in range(len(times))])
    b = landmarks("b", times, [f"b{i}" for i in range(len(times))])
    indices = [i for i, t in enumerate(times) if not silence or not 5 <= t < 9]
    query = landmarks("q", times[indices], [(b if 5 <= times[i] < 9 else a).hashes[i] for i in indices])
    found = [c for ref in (a, b) for c in Aligner().align([query], ref.asset_id, [ref])[0]]
    timeline, _ = rebuild(14, match("picture", "a", (0, 14), (0, 14)), *found)
    if silence:
        assert len(found) == 1
        assert near(found[0].query, 0, 14, 1e-6)
        assert timeline.edits == []
    else:
        assert [(b.query.start, b.query.end, b.audio_source_id) for b in timeline.blocks] == [
            (0, 5, "a"),
            (5, 9, "b"),
            (9, 14, "a"),
        ]
        assert kinds(timeline) == [EditKind.AUDIO_REPLACED]
        assert near(timeline.edits[0].query, 5, 9, 1e-6)


@pytest.mark.parametrize(("before", "held", "after"), [(6, 10, 0), (6, 25, 0), (0, 10, 6), (6, 5, 6)])
def test_static_frames_do_not_borrow_support_from_motion(before, held, after):
    signal = np.random.default_rng(42).normal(size=((before + held + after) * 4, 256))
    signal[before * 4 : (before + held) * 4] = 0
    found, proof = Aligner().align([frames("q", signal)], "a", [frames("r", signal)])
    spans = [(0, before), (before + held, before + held + after)]
    assert [(c.query.start, c.query.end) for c in found] == [(a, b) for a, b in spans if b > a]
    assert sum(e.data["compared_samples"] for e in proof) == 4 * (before + after)


def test_overwrite_of_both_tracks_removes_equal_duration_source_gap():
    timeline, _ = rebuild(
        24,
        *[
            match(f"{modality.value}{start}", source, (start, start + 8), (ref, ref + 8), modality)
            for modality in Modality
            for source, start, ref in [("talk", 0, 10), ("city", 8, 0), ("talk", 16, 26)]
        ],
    )
    assert kinds(timeline) == [EditKind.REMOVED]
    assert timeline.edits[0].source_id == "talk"
    assert near(timeline.edits[0].reference, 18, 26, 0.01)


@pytest.mark.parametrize("period", [2, 20, 280])
def test_loop_has_no_unique_picture_clock(period):
    cycle = np.random.default_rng(42).normal(size=(period, 256))
    reference = frames("r", np.tile(cycle, (max(4, 40 // period), 1)))
    query = frames("q", np.tile(cycle, (10, 1))[:20])
    found, evidence = Aligner().align([query], "s", [reference])
    assert not found
    assert evidence[0].tier is Tier.MEASURED
    assert {0, period / 4} <= set(evidence[0].data["candidate_offsets_seconds"])


def test_audio_selects_one_of_several_picture_offsets():
    cycle = np.random.default_rng(42).normal(size=(20, 256))
    hashes = [str(i) for i in range(80)]
    query = [frames("q", cycle), landmarks("q", np.arange(20) / 4, hashes[40:60])]
    reference = [frames("r", np.tile(cycle, (4, 1))), landmarks("r", np.arange(80) / 4, hashes)]
    found, evidence = Aligner().align(query, "s", reference)
    (picture,) = [c for c in found if c.modality is Modality.VISUAL]
    (sound,) = [c for c in found if c.modality is Modality.AUDIO]
    assert near(picture.reference, 10, 15, 0.01)
    proof = next(e for e in evidence if e.id in picture.evidence_ids)
    assert proof.data["candidate_offsets_seconds"] == [0, 5, 10, 15]
    assert proof.data["audio_evidence_ids"] == sound.evidence_ids


def test_distinctive_ending_locates_loop_without_audio():
    rng = np.random.default_rng(50)
    cycle, ending = rng.normal(size=(20, 256)), rng.normal(size=(8, 256))
    reference = frames("r", np.vstack([cycle, cycle, cycle, ending]))
    query = frames("q", np.vstack([cycle, ending]))
    found, _ = Aligner().align([query], "s", [reference])
    assert len(found) == 1
    assert near(found[0].reference, 10, 17, 0.01)


def test_alternating_frames_filling_reference_do_not_establish_a_clock():
    cycle = np.random.default_rng(42).normal(size=(2, 256))
    loop = np.tile(cycle, (40, 1))
    found, _ = Aligner().align([frames("q", loop)], "s", [frames("r", loop)])
    assert not found


def test_repeated_sound_cannot_select_a_picture_offset():
    cycle = np.random.default_rng(42).normal(size=(20, 256))
    hashes = [str(i) for i in range(20)]
    query = [frames("q", cycle), landmarks("q", np.arange(20) / 4, hashes)]
    reference = [frames("r", np.tile(cycle, (4, 1))), landmarks("r", np.arange(80) / 4, hashes * 4)]
    found, evidence = Aligner().align(query, "s", reference)
    assert not found
    assert {e.data["modality"] for e in evidence} == {"audio", "visual"}
    for proof in evidence:
        assert proof.tier is Tier.MEASURED
        assert proof.data["candidate_offsets_seconds"] == [0, 5, 10, 15]


def test_distant_audio_offsets_survive_jitter_and_speed_change():
    times = np.arange(24) / 4
    hashes = [str(i) for i in range(len(times))]
    query = landmarks("q", times, hashes)
    jitter = np.tile([-0.02, 0.02], 12)
    reference = landmarks("r", np.r_[4 + 1.5 * times, 101 + 1.5 * times + jitter], hashes * 2)
    found, evidence = Aligner().align([query], "s", [reference])
    assert not found
    assert evidence[0].data["candidate_offsets_seconds"] == pytest.approx([4, 101], abs=0.05)


def test_distant_audio_loop_filling_reference_has_no_unique_time():
    hashes = [str(i) for i in range(280)] * 2
    sound = landmarks("r", np.arange(len(hashes)) / 4, hashes)
    found, evidence = Aligner().align([sound], "s", [sound])
    assert not found
    assert evidence[0].data["unique_samples"] == 0


@pytest.mark.parametrize("period", [20, 100])
def test_distinctive_audio_ending_locates_repeated_sound(period):
    hashes = [str(i) for i in range(period + 8)]
    query = landmarks("q", np.arange(len(hashes)) / 4, hashes)
    source = hashes[:period] * 2 + hashes
    reference = landmarks("r", np.arange(len(source)) / 4, source)
    found, _ = Aligner().align([query], "s", [reference])
    assert len(found) == 1
    assert near(found[0].reference, period / 2, len(source) / 4, 0.01)
