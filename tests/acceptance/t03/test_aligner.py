"""Offline acceptance tests for the Aligner port using synthetic Fingerprint objects."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime

import pytest

from origin.contracts import (
    EPSILON,
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Evidence,
    Fingerprint,
    Interval,
    Investigation,
    MediaAsset,
    Modality,
    Report,
    Tier,
    Timeline,
    ports,
)

NOW = datetime(2027, 1, 1, tzinfo=UTC)


def make_aligner() -> ports.Aligner:
    # The port specifies behavior but leaves construction to the adapter.
    from origin.align import Aligner

    return Aligner()


# ---------------------------------------------------------------------------
# Synthetic fingerprint and asset builders
# ---------------------------------------------------------------------------


def make_asset(asset_id: str, duration: float, *, has_audio: bool = True) -> MediaAsset:
    return MediaAsset(
        id=asset_id,
        path=f"synthetic/{asset_id}.mp4",
        duration=duration,
        sha256="0" * 64,
        has_audio=has_audio,
        width=320,
        height=180,
        fps=4.0,
    )


def random_visual_hashes(rng: random.Random, count: int) -> list[str]:
    return [f"{rng.getrandbits(256):064x}" for _ in range(count)]


def random_audio_hashes(rng: random.Random, prefix: str, count: int) -> list[str]:
    return [f"{prefix}_{i:04d}_{rng.getrandbits(32):08x}" for i in range(count)]


def flip_bits(hex_hash: str, n_bits: int, rng: random.Random) -> str:
    value = int(hex_hash, 16)
    for bit in rng.sample(range(256), n_bits):
        value ^= 1 << bit
    return f"{value:064x}"


def make_source_fingerprints(
    seed: int,
    asset_id: str,
    duration: float,
    *,
    visual_fps: float = 4.0,
    audio_rate: float = 4.0,
) -> tuple[Fingerprint, Fingerprint]:
    rng = random.Random(seed)
    n_visual = round(duration * visual_fps)
    visual_times = [round(i / visual_fps, 6) for i in range(n_visual)]
    visual = Fingerprint(
        asset_id=asset_id,
        modality=Modality.VISUAL,
        mirrored=False,
        times=visual_times,
        hashes=random_visual_hashes(rng, n_visual),
    )

    n_audio = round(duration * audio_rate)
    audio_times = [round(i / audio_rate, 6) for i in range(n_audio)]
    audio = Fingerprint(
        asset_id=asset_id,
        modality=Modality.AUDIO,
        mirrored=False,
        times=audio_times,
        hashes=random_audio_hashes(rng, f"aud_{asset_id}", n_audio),
    )
    return visual, audio


def sample_visual_segment(
    ref: Fingerprint,
    ref_start: float,
    ref_end: float,
    query_start: float,
    *,
    speed: float = 1.0,
    query_fps: float = 4.0,
    noise_bits: int = 0,
    rng: random.Random | None = None,
) -> tuple[list[float], list[str]]:
    """Sample query visual hashes from ref[ref_start:ref_end] at the given speed."""
    assert ref.modality is Modality.VISUAL
    ref_dt = ref.times[1] - ref.times[0]
    query_duration = (ref_end - ref_start) / speed
    n_frames = round(query_duration * query_fps)
    times: list[float] = []
    hashes: list[str] = []
    for i in range(n_frames):
        offset_q = i / query_fps
        q_t = round(query_start + offset_q, 6)
        r_t = ref_start + speed * offset_q
        ref_idx = min(max(round(r_t / ref_dt), 0), len(ref.hashes) - 1)
        h = ref.hashes[ref_idx]
        if noise_bits:
            assert rng is not None
            h = flip_bits(h, noise_bits, rng)
        times.append(q_t)
        hashes.append(h)
    return times, hashes


def sample_audio_segment(
    ref: Fingerprint,
    ref_start: float,
    ref_end: float,
    query_start: float,
    *,
    speed: float = 1.0,
) -> tuple[list[float], list[str]]:
    """Map reference audio landmarks in [ref_start, ref_end) onto query time at speed."""
    assert ref.modality is Modality.AUDIO
    times: list[float] = []
    hashes: list[str] = []
    for r_t, h in zip(ref.times, ref.hashes, strict=True):
        if ref_start - 1e-9 <= r_t < ref_end - 1e-9:
            q_t = round(query_start + (r_t - ref_start) / speed, 6)
            times.append(q_t)
            hashes.append(h)
    return times, hashes


def random_visual_padding(
    rng: random.Random, start: float, end: float, *, fps: float = 4.0
) -> tuple[list[float], list[str]]:
    n_frames = round((end - start) * fps)
    times = [round(start + i / fps, 6) for i in range(n_frames)]
    return times, random_visual_hashes(rng, n_frames)


def random_audio_padding(
    rng: random.Random, prefix: str, start: float, end: float, *, rate: float = 4.0
) -> tuple[list[float], list[str]]:
    n_items = round((end - start) * rate)
    times = [round(start + i / rate, 6) for i in range(n_items)]
    return times, random_audio_hashes(rng, prefix, n_items)


def merge_tracks(segments: list[tuple[list[float], list[str]]]) -> tuple[list[float], list[str]]:
    pairs = [
        (t, h)
        for seg_times, seg_hashes in segments
        for t, h in zip(seg_times, seg_hashes, strict=True)
    ]
    pairs.sort(key=lambda pair: pair[0])
    return [t for t, _ in pairs], [h for _, h in pairs]


# ---------------------------------------------------------------------------
# Contract and evidence assertion helpers
# ---------------------------------------------------------------------------


def has_finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, dict):
        return any(has_finite_number(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_finite_number(v) for v in value)
    return False


def assert_measured_evidence(evidence: list[Evidence]) -> None:
    seen: set[str] = set()
    for item in evidence:
        assert isinstance(item, Evidence)
        assert item.id and item.id not in seen, f"invalid or duplicate evidence id: {item.id!r}"
        seen.add(item.id)
        assert item.tier is Tier.MEASURED
        assert item.producer.strip()
        assert not item.producer.startswith("gemini")
        assert item.summary.strip()
        assert item.data, f"evidence {item.id} must carry measurement numbers in data"
        assert has_finite_number(item.data), f"evidence {item.id} data has no finite numbers: {item.data}"


def assert_align_output(
    correspondences: list[Correspondence],
    evidence: list[Evidence],
    source_id: str,
) -> None:
    assert_measured_evidence(evidence)
    ev_ids = {e.id for e in evidence}
    corr_ids: set[str] = set()
    for corr in correspondences:
        assert isinstance(corr, Correspondence)
        assert corr.id and corr.id not in corr_ids
        corr_ids.add(corr.id)
        assert corr.source_id == source_id
        assert corr.evidence_ids
        assert set(corr.evidence_ids) <= ev_ids, (
            f"correspondence {corr.id} cites unknown evidence {set(corr.evidence_ids) - ev_ids}"
        )


def assert_report_validates(
    asset: MediaAsset,
    timeline: Timeline,
    correspondences: list[Correspondence],
    evidence: list[Evidence],
) -> Report:
    assert isinstance(timeline, Timeline)
    assert timeline.submission_asset_id == asset.id
    assert timeline.duration == pytest.approx(asset.duration, abs=EPSILON)
    corr_ids = {c.id for c in correspondences}
    for block in timeline.blocks:
        assert set(block.correspondence_ids) <= corr_ids, (
            f"block cites unknown correspondences {set(block.correspondence_ids) - corr_ids}"
        )
    ev_by_id = {e.id: e for e in evidence}
    for edit in timeline.edits:
        assert isinstance(edit, EditOperation)
        assert edit.evidence_ids
        for eid in edit.evidence_ids:
            assert eid in ev_by_id, f"edit {edit.kind} cites unknown evidence {eid!r}"
            assert ev_by_id[eid].tier is Tier.MEASURED
            assert has_finite_number(ev_by_id[eid].data)

    return Report(
        investigation=Investigation(
            id="inv_test",
            submission=asset,
            state="complete",
            created_at=NOW,
        ),
        timeline=timeline,
        correspondences=correspondences,
        evidence=evidence,
    )


def intervals_overlap(a: Interval, b: Interval, min_overlap: float = 0.5) -> bool:
    return min(a.end, b.end) - max(a.start, b.start) >= min_overlap


def assert_interval_close(actual: Interval | None, start: float, end: float, tol: float = 0.5) -> None:
    assert actual is not None
    assert actual.start == pytest.approx(start, abs=tol)
    assert actual.end == pytest.approx(end, abs=tol)


# ---------------------------------------------------------------------------
# Flagship acceptance scenarios
# ---------------------------------------------------------------------------


def _build_three_source_montage():
    """40s montage from 3 sources (+ 1 distractor): one removal, one reorder, one audio swap.

    Blocks (8s each):
      [0,  8]: visual src_a [5, 13],  audio src_a [5, 13]
      [8, 16]: visual src_a [25, 33], audio src_a [25, 33]   -> REMOVED src_a [13, 25]
      [16, 24]: visual src_b [30, 38], audio src_b [30, 38]
      [24, 32]: visual src_b [22, 30], audio src_b [22, 30]  -> REORDERED src_b (no source gap)
      [32, 40]: visual src_c [10, 18], audio src_b [5, 13]   -> AUDIO_REPLACED
    """
    src_a_v, src_a_a = make_source_fingerprints(101, "asset_a", 60.0)
    src_b_v, src_b_a = make_source_fingerprints(102, "asset_b", 60.0)
    src_c_v, src_c_a = make_source_fingerprints(103, "asset_c", 60.0)
    dist_v, dist_a = make_source_fingerprints(104, "asset_distractor", 60.0)

    q_v_times, q_v_hashes = merge_tracks(
        [
            sample_visual_segment(src_a_v, 5.0, 13.0, 0.0),
            sample_visual_segment(src_a_v, 25.0, 33.0, 8.0),
            sample_visual_segment(src_b_v, 30.0, 38.0, 16.0),
            sample_visual_segment(src_b_v, 22.0, 30.0, 24.0),
            sample_visual_segment(src_c_v, 10.0, 18.0, 32.0),
        ]
    )
    q_a_times, q_a_hashes = merge_tracks(
        [
            sample_audio_segment(src_a_a, 5.0, 13.0, 0.0),
            sample_audio_segment(src_a_a, 25.0, 33.0, 8.0),
            sample_audio_segment(src_b_a, 30.0, 38.0, 16.0),
            sample_audio_segment(src_b_a, 22.0, 30.0, 24.0),
            sample_audio_segment(src_b_a, 5.0, 13.0, 32.0),
        ]
    )
    sub_asset = make_asset("sub_montage", 40.0)
    query_fps = [
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.VISUAL,
            mirrored=False,
            times=q_v_times,
            hashes=q_v_hashes,
        ),
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.AUDIO,
            mirrored=False,
            times=q_a_times,
            hashes=q_a_hashes,
        ),
    ]
    sources = {
        "src_a": [src_a_v, src_a_a],
        "src_b": [src_b_v, src_b_a],
        "src_c": [src_c_v, src_c_a],
        "src_distractor": [dist_v, dist_a],
    }
    return sub_asset, query_fps, sources


def test_three_source_montage_exact_recovery():
    aligner = make_aligner()
    sub_asset, query_fps, sources = _build_three_source_montage()

    all_corrs: list[Correspondence] = []
    all_evidence: list[Evidence] = []
    for source_id, ref_fps in sources.items():
        corrs, ev = aligner.align(query_fps, source_id, ref_fps)
        assert_align_output(corrs, ev, source_id)
        if source_id == "src_distractor":
            assert corrs == []
        all_corrs.extend(corrs)
        all_evidence.extend(ev)

    timeline, rec_ev = aligner.reconstruct(sub_asset, all_corrs)
    assert_measured_evidence(rec_ev)
    all_evidence.extend(rec_ev)
    assert_report_validates(sub_asset, timeline, all_corrs, all_evidence)

    attributed = [b for b in timeline.blocks if b.source_id is not None]
    expected_blocks = [
        ("src_a", 0.0, 8.0, 5.0, 13.0, "src_a", 5.0, 13.0),
        ("src_a", 8.0, 16.0, 25.0, 33.0, "src_a", 25.0, 33.0),
        ("src_b", 16.0, 24.0, 30.0, 38.0, "src_b", 30.0, 38.0),
        ("src_b", 24.0, 32.0, 22.0, 30.0, "src_b", 22.0, 30.0),
        ("src_c", 32.0, 40.0, 10.0, 18.0, "src_b", 5.0, 13.0),
    ]
    assert len(attributed) == len(expected_blocks)
    for block, (sid, qs, qe, rs, re_, asid, ars, are) in zip(attributed, expected_blocks, strict=True):
        assert block.source_id == sid
        assert_interval_close(block.query, qs, qe)
        assert_interval_close(block.reference, rs, re_)
        assert block.audio_source_id == asid
        assert_interval_close(block.audio_reference, ars, are)
        assert block.correspondence_ids

    attributed_duration = sum(b.query.end - b.query.start for b in attributed)
    assert attributed_duration >= 38.5

    # Edits: one removal on src_a [13, 25], one reorder on src_b, one audio swap on [32, 40].
    removed = [e for e in timeline.edits if e.kind is EditKind.REMOVED]
    src_a_removed = [e for e in removed if e.source_id == "src_a"]
    assert len(src_a_removed) == 1
    assert_interval_close(src_a_removed[0].reference, 13.0, 25.0)
    for other_rem in removed:
        if other_rem.source_id != "src_a" and other_rem.reference is not None:
            assert other_rem.reference.end - other_rem.reference.start < 1.0

    reordered = [e for e in timeline.edits if e.kind is EditKind.REORDERED]
    assert any(e.source_id == "src_b" for e in reordered)
    assert not any(e.source_id in {"src_a", "src_c"} for e in reordered)

    audio_replaced = [e for e in timeline.edits if e.kind is EditKind.AUDIO_REPLACED]
    assert len(audio_replaced) == 1
    assert_interval_close(audio_replaced[0].query, 32.0, 40.0)
    if audio_replaced[0].source_id is not None:
        assert audio_replaced[0].source_id in {"src_c", "src_b"}

    unexpected_kinds = {EditKind.SPEED, EditKind.MIRRORED, EditKind.REPEATED}
    assert not any(e.kind in unexpected_kinds for e in timeline.edits)


def test_missing_source_leaves_block_unattributed_despite_swapped_audio():
    """Removing src_c must leave [32, 40] visually unattributed even though src_b audio matches."""
    aligner = make_aligner()
    sub_asset, query_fps, sources = _build_three_source_montage()

    all_corrs: list[Correspondence] = []
    all_evidence: list[Evidence] = []
    for source_id in ("src_a", "src_b"):
        corrs, ev = aligner.align(query_fps, source_id, sources[source_id])
        assert_align_output(corrs, ev, source_id)
        all_corrs.extend(corrs)
        all_evidence.extend(ev)

    timeline, rec_ev = aligner.reconstruct(sub_asset, all_corrs)
    assert_measured_evidence(rec_ev)
    all_evidence.extend(rec_ev)
    assert_report_validates(sub_asset, timeline, all_corrs, all_evidence)

    # First 32s are still attributed to src_a and src_b; final [32, 40] must be unattributed.
    tail_interval = Interval(start=32.5, end=39.5)
    tail_blocks = [b for b in timeline.blocks if intervals_overlap(b.query, tail_interval, min_overlap=0.25)]
    assert tail_blocks
    assert all(b.source_id is None and b.reference is None for b in tail_blocks)

    attributed = [b for b in timeline.blocks if b.source_id is not None]
    assert [b.source_id for b in attributed] == ["src_a", "src_a", "src_b", "src_b"]


def test_random_hashes_yield_fully_unattributed_timeline():
    aligner = make_aligner()
    sub_asset = make_asset("sub_random", 20.0)
    rng = random.Random(2027)
    times = [round(i * 0.25, 6) for i in range(80)]
    query_fps = [
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.VISUAL,
            mirrored=False,
            times=times,
            hashes=random_visual_hashes(rng, 80),
        ),
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.VISUAL,
            mirrored=True,
            times=times,
            hashes=random_visual_hashes(rng, 80),
        ),
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.AUDIO,
            mirrored=False,
            times=times,
            hashes=random_audio_hashes(rng, "q_rand", 80),
        ),
    ]

    all_corrs: list[Correspondence] = []
    all_evidence: list[Evidence] = []
    for idx in range(3):
        source_id = f"rand_src_{idx}"
        ref_v, ref_a = make_source_fingerprints(300 + idx, f"asset_rand_{idx}", 40.0)
        corrs, ev = aligner.align(query_fps, source_id, [ref_v, ref_a])
        assert_align_output(corrs, ev, source_id)
        assert corrs == []
        all_corrs.extend(corrs)
        all_evidence.extend(ev)

    timeline, rec_ev = aligner.reconstruct(sub_asset, all_corrs)
    assert_measured_evidence(rec_ev)
    all_evidence.extend(rec_ev)
    assert_report_validates(sub_asset, timeline, all_corrs, all_evidence)

    assert all(b.source_id is None and b.reference is None and not b.correspondence_ids for b in timeline.blocks)
    assert timeline.edits == []


def test_static_visual_run_does_not_produce_confident_match():
    aligner = make_aligner()
    static_hash = "a5" * 32  # valid 64-char hex 256-bit hash
    q_times = [round(i * 0.25, 6) for i in range(48)]  # 12s
    r_times = [round(i * 0.25, 6) for i in range(120)]  # 30s

    query = [
        Fingerprint(
            asset_id="sub_static",
            modality=Modality.VISUAL,
            times=q_times,
            hashes=[static_hash] * len(q_times),
        )
    ]
    ref_all_static = [
        Fingerprint(
            asset_id="ref_static",
            modality=Modality.VISUAL,
            times=r_times,
            hashes=[static_hash] * len(r_times),
        )
    ]

    corrs, ev = aligner.align(query, "src_static", ref_all_static)
    assert_align_output(corrs, ev, "src_static")
    assert all(c.score < 0.5 for c in corrs), f"static visual run matched confidently: {corrs}"

    # Also when the static run is embedded inside random frames of the reference.
    rng = random.Random(404)
    embedded_hashes = (
        random_visual_hashes(rng, 20) + [static_hash] * 80 + random_visual_hashes(rng, 20)
    )
    ref_embedded = [
        Fingerprint(
            asset_id="ref_embedded_static",
            modality=Modality.VISUAL,
            times=r_times,
            hashes=embedded_hashes,
        )
    ]
    corrs2, ev2 = aligner.align(query, "src_embedded", ref_embedded)
    assert_align_output(corrs2, ev2, "src_embedded")
    assert all(c.score < 0.5 for c in corrs2), f"embedded static run matched confidently: {corrs2}"


def test_static_audio_run_does_not_produce_confident_match():
    aligner = make_aligner()
    static_landmark = "constant_tone_landmark_0000"
    q_times = [round(i * 0.25, 6) for i in range(48)]
    r_times = [round(i * 0.25, 6) for i in range(120)]

    query = [
        Fingerprint(
            asset_id="sub_static_audio",
            modality=Modality.AUDIO,
            times=q_times,
            hashes=[static_landmark] * len(q_times),
        )
    ]
    ref = [
        Fingerprint(
            asset_id="ref_static_audio",
            modality=Modality.AUDIO,
            times=r_times,
            hashes=[static_landmark] * len(r_times),
        )
    ]

    corrs, ev = aligner.align(query, "src_static_audio", ref)
    assert_align_output(corrs, ev, "src_static_audio")
    assert all(c.score < 0.5 for c in corrs), f"static audio run matched confidently: {corrs}"


def test_static_run_alongside_real_segment_matches_only_real_segment():
    aligner = make_aligner()
    static_hash = "3c" * 32

    ref_v, _ = make_source_fingerprints(506, "asset_mixed_ref", 50.0)
    # Replace [30, 46] of reference with a static run.
    ref_hashes = list(ref_v.hashes)
    for idx, t in enumerate(ref_v.times):
        if 30.0 <= t < 46.0:
            ref_hashes[idx] = static_hash
    ref_fp = Fingerprint(
        asset_id=ref_v.asset_id,
        modality=Modality.VISUAL,
        times=ref_v.times,
        hashes=ref_hashes,
    )

    real_t, real_h = sample_visual_segment(ref_fp, 10.0, 20.0, 0.0)
    static_t = [round(10.0 + i * 0.25, 6) for i in range(56)]  # [10, 24]
    static_h = [static_hash] * len(static_t)
    q_t, q_h = merge_tracks([(real_t, real_h), (static_t, static_h)])
    query_fp = Fingerprint(asset_id="sub_mixed", modality=Modality.VISUAL, times=q_t, hashes=q_h)

    corrs, ev = aligner.align([query_fp], "src_mixed", [ref_fp])
    assert_align_output(corrs, ev, "src_mixed")

    confident = [c for c in corrs if c.score >= 0.5]
    assert len(confident) == 1
    assert_interval_close(confident[0].query, 0.0, 10.0)
    assert_interval_close(confident[0].reference, 10.0, 20.0)
    assert not any(
        intervals_overlap(c.query, Interval(start=10.5, end=23.5), min_overlap=1.0)
        for c in confident
    )


# ---------------------------------------------------------------------------
# Modality alignment, Hamming distance, multi-segment & boundary refinement
# ---------------------------------------------------------------------------


def test_visual_hamming_distance_tolerates_small_bit_flips_and_rejects_heavy_noise():
    aligner = make_aligner()
    rng = random.Random(601)
    ref_v, _ = make_source_fingerprints(602, "asset_ham", 40.0)

    # 16 bit flips out of 256 (~6.25% Hamming distance): zero exact matches, still clearly same video.
    noisy_t, noisy_h = sample_visual_segment(ref_v, 12.0, 22.0, 2.0, noise_bits=16, rng=rng)
    assert set(noisy_h).isdisjoint(ref_v.hashes)
    q_t, q_h = merge_tracks(
        [
            random_visual_padding(rng, 0.0, 2.0),
            (noisy_t, noisy_h),
            random_visual_padding(rng, 12.0, 14.0),
        ]
    )
    query_noisy = [Fingerprint(asset_id="sub_noisy", modality=Modality.VISUAL, times=q_t, hashes=q_h)]
    corrs, ev = aligner.align(query_noisy, "src_ham", [ref_v])
    assert_align_output(corrs, ev, "src_ham")
    assert len(corrs) == 1
    assert corrs[0].modality is Modality.VISUAL
    assert corrs[0].score > 0.5
    assert_interval_close(corrs[0].query, 2.0, 12.0)
    assert_interval_close(corrs[0].reference, 12.0, 22.0)

    # 112 bit flips out of 256 (~44% Hamming distance): unrelated noise must not match confidently.
    heavy_t, heavy_h = sample_visual_segment(ref_v, 12.0, 22.0, 0.0, noise_bits=112, rng=rng)
    query_heavy = [
        Fingerprint(asset_id="sub_heavy", modality=Modality.VISUAL, times=heavy_t, hashes=heavy_h)
    ]
    corrs_bad, ev_bad = aligner.align(query_heavy, "src_ham", [ref_v])
    assert_align_output(corrs_bad, ev_bad, "src_ham")
    assert all(c.score < 0.5 for c in corrs_bad)


def test_independent_modalities_with_irregular_audio_and_same_source_desync():
    """Visual at 2 fps and irregular audio landmarks point to different offsets of the same source."""
    aligner = make_aligner()
    rng = random.Random(701)

    # Reference: visual at 2 fps, audio with irregular jittered timestamps (~6-7 landmarks/sec).
    ref_v, _ = make_source_fingerprints(702, "asset_desync", 60.0, visual_fps=2.0)
    ref_a_times: list[float] = []
    ref_a_hashes: list[str] = []
    for i in range(400):
        t = round(i * 0.15 + rng.uniform(0.0, 0.12), 4)
        ref_a_times.append(t)
        ref_a_hashes.append(f"lmk_{i:04d}_{rng.getrandbits(32):08x}")
        if i % 5 == 0:  # occasional simultaneous landmarks at the same timestamp
            ref_a_times.append(t)
            ref_a_hashes.append(f"lmk_dup_{i:04d}_{rng.getrandbits(32):08x}")
    order = sorted(range(len(ref_a_times)), key=ref_a_times.__getitem__)
    ref_a = Fingerprint(
        asset_id="asset_desync",
        modality=Modality.AUDIO,
        times=[ref_a_times[i] for i in order],
        hashes=[ref_a_hashes[i] for i in order],
    )

    # Query (16s): [0, 2] random, [2, 12] visual from ref [5, 15] & audio from ref [35, 45], [12, 16] random.
    qv_t, qv_h = merge_tracks(
        [
            random_visual_padding(rng, 0.0, 2.0, fps=2.0),
            sample_visual_segment(ref_v, 5.0, 15.0, 2.0, query_fps=2.0),
            random_visual_padding(rng, 12.0, 16.0, fps=2.0),
        ]
    )
    seg_at, seg_ah = sample_audio_segment(ref_a, 35.0, 45.0, 2.0)
    # Drop ~20% of interior landmarks and inject noise landmarks to mimic real audio extraction.
    kept = [
        (t, h)
        for idx, (t, h) in enumerate(zip(seg_at, seg_ah, strict=True))
        if idx in {0, len(seg_at) - 1} or rng.random() > 0.2
    ]
    noise = [(round(rng.uniform(0.0, 16.0), 4), f"noise_{i}") for i in range(25)]
    qa_t, qa_h = merge_tracks(
        [
            ([t for t, _ in kept], [h for _, h in kept]),
            ([t for t, _ in noise], [h for _, h in noise]),
        ]
    )

    sub_asset = make_asset("sub_desync", 16.0)
    query_fps = [
        Fingerprint(asset_id=sub_asset.id, modality=Modality.VISUAL, times=qv_t, hashes=qv_h),
        Fingerprint(asset_id=sub_asset.id, modality=Modality.AUDIO, times=qa_t, hashes=qa_h),
    ]

    corrs, ev = aligner.align(query_fps, "src_desync", [ref_v, ref_a])
    assert_align_output(corrs, ev, "src_desync")

    vis = [c for c in corrs if c.modality is Modality.VISUAL]
    aud = [c for c in corrs if c.modality is Modality.AUDIO]
    assert len(vis) == 1
    assert len(aud) == 1
    assert_interval_close(vis[0].query, 2.0, 12.0, tol=0.55)
    assert_interval_close(vis[0].reference, 5.0, 15.0, tol=0.55)
    assert_interval_close(aud[0].query, 2.0, 12.0, tol=0.55)
    assert_interval_close(aud[0].reference, 35.0, 45.0, tol=0.55)

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs, ev + rec_ev)

    attributed = [b for b in timeline.blocks if b.source_id is not None]
    assert len(attributed) == 1
    assert attributed[0].source_id == "src_desync"
    assert_interval_close(attributed[0].reference, 5.0, 15.0, tol=0.55)
    assert attributed[0].audio_source_id == "src_desync"
    assert_interval_close(attributed[0].audio_reference, 35.0, 45.0, tol=0.55)

    audio_replaced = [e for e in timeline.edits if e.kind is EditKind.AUDIO_REPLACED]
    assert len(audio_replaced) == 1
    assert_interval_close(audio_replaced[0].query, 2.0, 12.0, tol=0.55)


def test_multiple_segments_and_boundary_refinement_per_source():
    """Three segments from one source with non-integer cuts, adjacent cut, and surrounding noise."""
    aligner = make_aligner()
    rng = random.Random(801)
    ref_v, _ = make_source_fingerprints(802, "asset_multi", 50.0)

    q_t, q_h = merge_tracks(
        [
            random_visual_padding(rng, 0.0, 3.25),
            sample_visual_segment(ref_v, 25.25, 32.75, 3.25),  # [3.25, 10.75]
            sample_visual_segment(ref_v, 4.50, 12.25, 10.75),  # [10.75, 18.50] (hard cut at 10.75)
            random_visual_padding(rng, 18.50, 21.50),
            sample_visual_segment(ref_v, 40.00, 44.50, 21.50),  # [21.50, 26.00]
        ]
    )
    query = [Fingerprint(asset_id="sub_multi", modality=Modality.VISUAL, times=q_t, hashes=q_h)]

    corrs, ev = aligner.align(query, "src_multi", [ref_v])
    assert_align_output(corrs, ev, "src_multi")

    vis = sorted([c for c in corrs if c.modality is Modality.VISUAL], key=lambda c: c.query.start)
    expected = [
        (3.25, 10.75, 25.25, 32.75),
        (10.75, 18.50, 4.50, 12.25),
        (21.50, 26.00, 40.00, 44.50),
    ]
    assert len(vis) == len(expected)
    for corr, (qs, qe, rs, re_) in zip(vis, expected, strict=True):
        assert_interval_close(corr.query, qs, qe, tol=0.5)
        assert_interval_close(corr.reference, rs, re_, tol=0.5)
        assert corr.speed == pytest.approx(1.0, abs=0.1)


# ---------------------------------------------------------------------------
# Speed changes (0.5 to 2.0), mirrored clips, repeated clips, and intact clips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("speed", "ref_start", "ref_end", "query_start", "total_duration"),
    [
        (0.5, 10.0, 18.0, 2.0, 20.0),  # 8s ref -> 16s query [2, 18]
        (1.5, 6.0, 21.0, 2.0, 14.0),  # 15s ref -> 10s query [2, 12]
        (2.0, 10.0, 30.0, 2.0, 14.0),  # 20s ref -> 10s query [2, 12]
    ],
)
def test_visual_speed_change_alignment_and_edit(
    speed: float, ref_start: float, ref_end: float, query_start: float, total_duration: float
):
    aligner = make_aligner()
    rng = random.Random(int(speed * 1000))
    ref_v, _ = make_source_fingerprints(900 + int(speed * 10), "asset_speed", 45.0)
    query_end = query_start + (ref_end - ref_start) / speed

    q_t, q_h = merge_tracks(
        [
            random_visual_padding(rng, 0.0, query_start),
            sample_visual_segment(ref_v, ref_start, ref_end, query_start, speed=speed),
            random_visual_padding(rng, query_end, total_duration),
        ]
    )
    sub_asset = make_asset(f"sub_speed_{speed}", total_duration, has_audio=False)
    query = [Fingerprint(asset_id=sub_asset.id, modality=Modality.VISUAL, times=q_t, hashes=q_h)]

    corrs, ev = aligner.align(query, "src_speed", [ref_v])
    assert_align_output(corrs, ev, "src_speed")
    assert len(corrs) == 1
    corr = corrs[0]
    assert corr.modality is Modality.VISUAL
    assert corr.mirrored is False
    assert corr.speed == pytest.approx(speed, rel=0.1)
    assert_interval_close(corr.query, query_start, query_end, tol=0.5)
    # One query step at 2x speed spans 0.5s of reference time.
    ref_tol = max(0.5, 0.3 * speed)
    assert_interval_close(corr.reference, ref_start, ref_end, tol=ref_tol)

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs, ev + rec_ev)

    speed_edits = [e for e in timeline.edits if e.kind is EditKind.SPEED]
    assert len(speed_edits) == 1
    assert speed_edits[0].source_id == "src_speed"
    if speed_edits[0].query is not None:
        assert intervals_overlap(speed_edits[0].query, Interval(start=query_start, end=query_end))


def test_audio_speed_change_alignment():
    aligner = make_aligner()
    rng = random.Random(950)
    _, ref_a = make_source_fingerprints(951, "asset_aud_speed", 45.0)
    speed = 1.5
    q_t, q_h = merge_tracks(
        [
            random_audio_padding(rng, "pad_l", 0.0, 2.0),
            sample_audio_segment(ref_a, 10.0, 25.0, 2.0, speed=speed),  # 10s query [2, 12]
            random_audio_padding(rng, "pad_r", 12.0, 15.0),
        ]
    )
    query = [Fingerprint(asset_id="sub_aud_speed", modality=Modality.AUDIO, times=q_t, hashes=q_h)]

    corrs, ev = aligner.align(query, "src_aud_speed", [ref_a])
    assert_align_output(corrs, ev, "src_aud_speed")
    assert len(corrs) == 1
    assert corrs[0].modality is Modality.AUDIO
    assert corrs[0].speed == pytest.approx(speed, rel=0.1)
    assert_interval_close(corrs[0].query, 2.0, 12.0, tol=0.5)
    assert_interval_close(corrs[0].reference, 10.0, 25.0, tol=0.6)


def test_mirrored_visual_alignment_and_edit():
    aligner = make_aligner()
    rng = random.Random(1001)
    src_a_v, _ = make_source_fingerprints(1002, "asset_norm", 40.0)
    src_b_v, _ = make_source_fingerprints(1003, "asset_flip", 40.0)

    # [0, 10] is normal footage from src_a [5, 15]; [10, 20] is horizontally mirrored from src_b [20, 30].
    # Thus unmirrored query matches src_a on [0, 10] and has unrelated hashes on [10, 20];
    # mirrored query has unrelated hashes on [0, 10] and matches src_b on [10, 20].
    unmirrored_t, unmirrored_h = merge_tracks(
        [
            sample_visual_segment(src_a_v, 5.0, 15.0, 0.0),
            random_visual_padding(rng, 10.0, 20.0),
        ]
    )
    mirrored_t, mirrored_h = merge_tracks(
        [
            random_visual_padding(rng, 0.0, 10.0),
            sample_visual_segment(src_b_v, 20.0, 30.0, 10.0),
        ]
    )

    sub_asset = make_asset("sub_mirror", 20.0, has_audio=False)
    query_fps = [
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.VISUAL,
            mirrored=False,
            times=unmirrored_t,
            hashes=unmirrored_h,
        ),
        Fingerprint(
            asset_id=sub_asset.id,
            modality=Modality.VISUAL,
            mirrored=True,
            times=mirrored_t,
            hashes=mirrored_h,
        ),
    ]

    corrs_a, ev_a = aligner.align(query_fps, "src_norm", [src_a_v])
    assert_align_output(corrs_a, ev_a, "src_norm")
    assert len(corrs_a) == 1
    assert corrs_a[0].mirrored is False
    assert_interval_close(corrs_a[0].query, 0.0, 10.0)
    assert_interval_close(corrs_a[0].reference, 5.0, 15.0)

    corrs_b, ev_b = aligner.align(query_fps, "src_flip", [src_b_v])
    assert_align_output(corrs_b, ev_b, "src_flip")
    assert len(corrs_b) == 1
    assert corrs_b[0].mirrored is True
    assert_interval_close(corrs_b[0].query, 10.0, 20.0)
    assert_interval_close(corrs_b[0].reference, 20.0, 30.0)

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs_a + corrs_b)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs_a + corrs_b, ev_a + ev_b + rec_ev)

    mirrored_edits = [e for e in timeline.edits if e.kind is EditKind.MIRRORED]
    assert len(mirrored_edits) == 1
    assert mirrored_edits[0].source_id == "src_flip"
    assert mirrored_edits[0].query is not None
    assert_interval_close(mirrored_edits[0].query, 10.0, 20.0)


def test_repeated_clip_detection():
    aligner = make_aligner()
    src_a_v, src_a_a = make_source_fingerprints(1101, "asset_rep_a", 40.0)
    src_b_v, src_b_a = make_source_fingerprints(1102, "asset_rep_b", 40.0)

    # [0, 8]: src_a [12, 20], [8, 16]: src_b [5, 13], [16, 24]: src_a [12, 20] again.
    qv_t, qv_h = merge_tracks(
        [
            sample_visual_segment(src_a_v, 12.0, 20.0, 0.0),
            sample_visual_segment(src_b_v, 5.0, 13.0, 8.0),
            sample_visual_segment(src_a_v, 12.0, 20.0, 16.0),
        ]
    )
    qa_t, qa_h = merge_tracks(
        [
            sample_audio_segment(src_a_a, 12.0, 20.0, 0.0),
            sample_audio_segment(src_b_a, 5.0, 13.0, 8.0),
            sample_audio_segment(src_a_a, 12.0, 20.0, 16.0),
        ]
    )
    sub_asset = make_asset("sub_repeat", 24.0)
    query_fps = [
        Fingerprint(asset_id=sub_asset.id, modality=Modality.VISUAL, times=qv_t, hashes=qv_h),
        Fingerprint(asset_id=sub_asset.id, modality=Modality.AUDIO, times=qa_t, hashes=qa_h),
    ]

    corrs_a, ev_a = aligner.align(query_fps, "src_a", [src_a_v, src_a_a])
    assert_align_output(corrs_a, ev_a, "src_a")
    vis_a = sorted([c for c in corrs_a if c.modality is Modality.VISUAL], key=lambda c: c.query.start)
    assert len(vis_a) == 2
    assert_interval_close(vis_a[0].query, 0.0, 8.0)
    assert_interval_close(vis_a[0].reference, 12.0, 20.0)
    assert_interval_close(vis_a[1].query, 16.0, 24.0)
    assert_interval_close(vis_a[1].reference, 12.0, 20.0)

    corrs_b, ev_b = aligner.align(query_fps, "src_b", [src_b_v, src_b_a])
    assert_align_output(corrs_b, ev_b, "src_b")

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs_a + corrs_b)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs_a + corrs_b, ev_a + ev_b + rec_ev)

    repeated = [e for e in timeline.edits if e.kind is EditKind.REPEATED]
    assert any(e.source_id == "src_a" for e in repeated)
    assert not any(
        e.kind in {EditKind.REMOVED, EditKind.SPEED, EditKind.MIRRORED, EditKind.AUDIO_REPLACED}
        for e in timeline.edits
    )


def test_intact_clip_produces_no_spurious_edits():
    aligner = make_aligner()
    src_v, src_a = make_source_fingerprints(1201, "asset_intact", 40.0)
    qv_t, qv_h = sample_visual_segment(src_v, 10.0, 22.0, 0.0)
    qa_t, qa_h = sample_audio_segment(src_a, 10.0, 22.0, 0.0)

    sub_asset = make_asset("sub_intact", 12.0)
    query_fps = [
        Fingerprint(asset_id=sub_asset.id, modality=Modality.VISUAL, times=qv_t, hashes=qv_h),
        Fingerprint(asset_id=sub_asset.id, modality=Modality.AUDIO, times=qa_t, hashes=qa_h),
    ]

    corrs, ev = aligner.align(query_fps, "src_intact", [src_v, src_a])
    assert_align_output(corrs, ev, "src_intact")
    assert any(c.modality is Modality.VISUAL for c in corrs)
    assert any(c.modality is Modality.AUDIO for c in corrs)

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs, ev + rec_ev)

    attributed = [b for b in timeline.blocks if b.source_id is not None]
    assert len(attributed) == 1
    assert attributed[0].source_id == "src_intact"
    assert attributed[0].audio_source_id == "src_intact"
    assert_interval_close(attributed[0].reference, 10.0, 22.0)
    assert_interval_close(attributed[0].audio_reference, 10.0, 22.0)
    assert timeline.edits == []


# ---------------------------------------------------------------------------
# Reconstruction edge cases and adversarial inputs
# ---------------------------------------------------------------------------


def _synthetic_evidence(ev_id: str, score: float = 0.9) -> Evidence:
    return Evidence(
        id=ev_id,
        tier=Tier.MEASURED,
        producer="aligner",
        summary=f"synthetic measurement {ev_id}",
        data={"score": score, "matched_samples": 28},
        created_at=NOW,
    )


def test_reconstruct_fills_start_middle_and_end_holes():
    aligner = make_aligner()
    asset = make_asset("sub_holes", 30.0)
    ev1 = _synthetic_evidence("test_hole_ev_1")
    ev2 = _synthetic_evidence("test_hole_ev_2")
    corrs = [
        Correspondence(
            id="c_hole_1",
            source_id="src_a",
            modality=Modality.VISUAL,
            query=Interval(start=5.0, end=12.0),
            reference=Interval(start=10.0, end=17.0),
            score=0.92,
            evidence_ids=[ev1.id],
        ),
        Correspondence(
            id="c_hole_2",
            source_id="src_b",
            modality=Modality.VISUAL,
            query=Interval(start=18.0, end=25.0),
            reference=Interval(start=20.0, end=27.0),
            score=0.91,
            evidence_ids=[ev2.id],
        ),
    ]

    timeline, rec_ev = aligner.reconstruct(asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(asset, timeline, corrs, [ev1, ev2, *rec_ev])

    expected: list[tuple[float, float, str | None]] = [
        (0.0, 5.0, None),
        (5.0, 12.0, "src_a"),
        (12.0, 18.0, None),
        (18.0, 25.0, "src_b"),
        (25.0, 30.0, None),
    ]
    assert len(timeline.blocks) == len(expected)
    for block, (start, end, sid) in zip(timeline.blocks, expected, strict=True):
        assert isinstance(block, Block)
        assert block.source_id == sid
        assert_interval_close(block.query, start, end, tol=EPSILON)
        if sid is None:
            assert block.reference is None
            assert block.correspondence_ids == []
        else:
            assert block.correspondence_ids


def test_reconstruct_resolves_overlapping_and_competing_correspondences():
    aligner = make_aligner()
    asset = make_asset("sub_overlap", 20.0)
    ev_strong = _synthetic_evidence("test_ov_ev_strong", score=0.96)
    ev_weak = _synthetic_evidence("test_ov_ev_weak", score=0.35)
    ev_next = _synthetic_evidence("test_ov_ev_next", score=0.92)
    corrs = [
        Correspondence(
            id="c_weak",
            source_id="src_weak",
            modality=Modality.VISUAL,
            query=Interval(start=0.0, end=10.0),
            reference=Interval(start=0.0, end=10.0),
            score=0.35,
            evidence_ids=[ev_weak.id],
        ),
        Correspondence(
            id="c_strong",
            source_id="src_strong",
            modality=Modality.VISUAL,
            query=Interval(start=0.0, end=10.0),
            reference=Interval(start=15.0, end=25.0),
            score=0.96,
            evidence_ids=[ev_strong.id],
        ),
        Correspondence(
            id="c_next",
            source_id="src_next",
            modality=Modality.VISUAL,
            query=Interval(start=9.0, end=20.0),  # 1s overlap with c_strong
            reference=Interval(start=30.0, end=41.0),
            score=0.92,
            evidence_ids=[ev_next.id],
        ),
    ]

    timeline, rec_ev = aligner.reconstruct(asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(asset, timeline, corrs, [ev_strong, ev_weak, ev_next, *rec_ev])

    attributed = [b for b in timeline.blocks if b.source_id is not None]
    sources_used = [b.source_id for b in attributed]
    assert "src_weak" not in sources_used
    assert sources_used == ["src_strong", "src_next"]
    assert timeline.blocks[0].query.start == pytest.approx(0.0, abs=EPSILON)
    assert timeline.blocks[-1].query.end == pytest.approx(20.0, abs=EPSILON)
    # Reference intervals must stay aligned with any boundary trimming done to resolve the overlap.
    strong_block, next_block = attributed
    assert strong_block.reference is not None
    assert strong_block.reference.start == pytest.approx(15.0 + strong_block.query.start, abs=0.1)
    assert strong_block.reference.end == pytest.approx(15.0 + strong_block.query.end, abs=0.1)
    assert next_block.reference is not None
    assert next_block.reference.start == pytest.approx(30.0 + (next_block.query.start - 9.0), abs=0.1)
    assert next_block.reference.end == pytest.approx(30.0 + (next_block.query.end - 9.0), abs=0.1)


def test_audio_only_match_never_attributes_picture():
    aligner = make_aligner()
    rng = random.Random(1301)
    src_v, src_a = make_source_fingerprints(1302, "asset_music", 30.0)

    # Visual is completely unrelated; only audio matches src_music [5, 15].
    qv_t, qv_h = random_visual_padding(rng, 0.0, 10.0)
    qa_t, qa_h = sample_audio_segment(src_a, 5.0, 15.0, 0.0)
    sub_asset = make_asset("sub_music_only", 10.0)
    query_fps = [
        Fingerprint(asset_id=sub_asset.id, modality=Modality.VISUAL, times=qv_t, hashes=qv_h),
        Fingerprint(asset_id=sub_asset.id, modality=Modality.AUDIO, times=qa_t, hashes=qa_h),
    ]

    corrs, ev = aligner.align(query_fps, "src_music", [src_v, src_a])
    assert_align_output(corrs, ev, "src_music")
    assert not any(c.modality is Modality.VISUAL for c in corrs)
    assert any(c.modality is Modality.AUDIO for c in corrs)

    timeline, rec_ev = aligner.reconstruct(sub_asset, corrs)
    assert_measured_evidence(rec_ev)
    assert_report_validates(sub_asset, timeline, corrs, ev + rec_ev)

    assert all(b.source_id is None and b.reference is None for b in timeline.blocks)


def test_degenerate_empty_mismatched_and_sparse_collision_inputs():
    aligner = make_aligner()
    rng = random.Random(1401)
    ref_v, ref_a = make_source_fingerprints(1402, "asset_deg", 30.0)

    # Empty fingerprint lists.
    corrs, ev = aligner.align([], "src_deg", [ref_v, ref_a])
    assert corrs == []
    assert_align_output(corrs, ev, "src_deg")

    corrs, ev = aligner.align([ref_v], "src_deg", [])
    assert corrs == []
    assert_align_output(corrs, ev, "src_deg")

    # Empty times/hashes inside Fingerprint.
    empty_v = Fingerprint(asset_id="sub_empty", modality=Modality.VISUAL, times=[], hashes=[])
    corrs, ev = aligner.align([empty_v], "src_deg", [ref_v])
    assert corrs == []
    assert_align_output(corrs, ev, "src_deg")

    # Non-overlapping modalities (visual query vs audio-only reference).
    corrs, ev = aligner.align([ref_v], "src_deg", [ref_a])
    assert corrs == []
    assert_align_output(corrs, ev, "src_deg")

    # Single-frame identical hash cannot produce a confident segment match.
    single = Fingerprint(
        asset_id="sub_one",
        modality=Modality.VISUAL,
        times=[0.0],
        hashes=[ref_v.hashes[10]],
    )
    corrs, ev = aligner.align([single], "src_deg", [ref_v])
    assert_align_output(corrs, ev, "src_deg")
    assert all(c.score < 0.5 for c in corrs)

    # Two scattered coincidental frame collisions at unrelated offsets must not match.
    q_t, q_h = random_visual_padding(rng, 0.0, 20.0)
    q_h[12] = ref_v.hashes[80]  # t=3.0 matches ref t=20.0
    q_h[56] = ref_v.hashes[16]  # t=14.0 matches ref t=4.0
    scattered = Fingerprint(asset_id="sub_scatter", modality=Modality.VISUAL, times=q_t, hashes=q_h)
    corrs, ev = aligner.align([scattered], "src_deg", [ref_v])
    assert_align_output(corrs, ev, "src_deg")
    assert corrs == []

    # Empty correspondences into reconstruct yields an unattributed timeline covering the full asset.
    asset = make_asset("sub_none", 15.0)
    timeline, rec_ev = aligner.reconstruct(asset, [])
    assert_measured_evidence(rec_ev)
    assert_report_validates(asset, timeline, [], rec_ev)
    assert all(b.source_id is None and b.reference is None for b in timeline.blocks)
    assert timeline.edits == []
