"""Scripted offline end-to-end acceptance tests for the four demo steps in `docs/product.md`.

Runs against generated media with zero network and zero API keys, exercising the real HTTP API
(`origin.api:create_app`), SQLite ledger + SSE stream, real decompilation + edit detection,
recorded Gemini ports (`Perceiver`, `Interpreter`, `Skeptic`), byte-range media serving,
OpenTimelineIO export, source credit/licence metadata, and Step 4 source removal.
"""

from __future__ import annotations

import opentimelineio as otio
from fastapi.testclient import TestClient

from eval.montage import build_montage
from origin.api import create_app
from origin.contracts import ConnectorPolicy, EditKind, Status, Tier

from .conftest import (
    CORPUS_METADATA,
    DISTRACTOR_IDS,
    DemoRecordedInterpreter,
    DemoRecordedPerceiver,
    DemoRecordedSkeptic,
    active_findings,
    assert_no_model_measured_evidence,
    assert_timeline_covers,
    copy_corpus_to,
    file_sha256,
    matched_block_for,
    parse_sse_events,
    run_investigation_via_api,
)


def test_four_demo_steps_end_to_end_offline_against_generated_media(demo_sources, tmp_path):
    """Accept: scripted end-to-end test runs all four demo steps against generated media with no network.

    Step 1: Indexed corpus with licence metadata and distractors.
    Step 2: Judge picks clips and order; montage built live with crop, mirror/flip, speed change,
            swapped audio, and an omitted passage.
    Step 3: Submit ONLY the montage to the real API -> Origin decompiles it, every block opens its
            source at the matched second (byte-range verified), sources carry credits & licences,
            Gemini explains what the cuts changed, no fixture banner/header is set.
    Step 4: Remove one source (`demo_c`) from the index and submit the exact same montage again ->
            `demo_c`'s block turns unattributed, remaining blocks stay attributed, Origin does not guess.
    """
    # ------------------------------------------------------------------
    # Step 1: Corpus and licence list, including distractor videos
    # ------------------------------------------------------------------
    corpus_dir = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest.json"
    copied = copy_corpus_to(demo_sources, corpus_dir, manifest_path)
    assert DISTRACTOR_IDS < set(copied), "Corpus must include distractor videos"

    # ------------------------------------------------------------------
    # Step 2: Judge picks clips and order; montage built live with crop,
    #         mirror/flip, speed change, swapped audio, and removed span
    # ------------------------------------------------------------------
    recipe = [
        {"source_id": "demo_a", "start": 0.5, "end": 4.0},
        {"source_id": "demo_a", "start": 7.5, "end": 11.0},  # omits [4.0, 7.5] -> REMOVED
        {"source_id": "demo_b", "start": 1.0, "end": 5.0, "crop": True},
        {"source_id": "demo_c", "start": 1.0, "end": 5.0, "mirror": True},
        {"source_id": "demo_d", "start": 1.0, "end": 6.0, "speed": 1.25},
        {
            "source_id": "demo_b",
            "start": 6.0,
            "end": 10.0,
            "audio_source_id": "demo_d",
            "audio_start": 6.5,
        },
    ]
    montage = build_montage(copied, tmp_path / "judge_montage", recipe=recipe)
    montage_bytes = montage.video_path.read_bytes()
    montage_sha = file_sha256(montage.video_path)

    perceiver = DemoRecordedPerceiver(
        montage_sha256=montage_sha,
        source_sha256s={sid: file_sha256(p) for sid, p in copied.items()},
    )
    interpreter = DemoRecordedInterpreter()
    skeptic = DemoRecordedSkeptic()

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        fixture_mode=False,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )

    with TestClient(app) as client:
        # --------------------------------------------------------------
        # Step 3: Submit ONLY the montage -> real decompile, media, Gemini
        # --------------------------------------------------------------
        inv1, events1, report1 = run_investigation_via_api(
            client,
            montage.video_path,
            expect_fixture=False,
        )

        assert report1.investigation.state == "complete", (
            f"Expected complete real investigation, got {report1.investigation.state!r}; "
            f"unresolved={report1.unresolved}"
        )
        assert report1.timeline is not None
        assert report1.searched_scope, "Report must state the searched scope"
        assert_no_model_measured_evidence(report1)
        assert_timeline_covers(report1.timeline, montage.timeline.duration)

        # Resume SSE from the first event and verify no duplicates or gaps.
        resume = client.get(
            f"/investigations/{inv1.id}/events",
            headers={"Last-Event-ID": str(events1[0].seq)},
        )
        assert resume.status_code == 200
        assert "x-origin-fixture" not in resume.headers
        resumed_events = [ev for _, ev in parse_sse_events(resume.text)]
        assert resumed_events == events1[1:]

        # Distractors must never be attributed.
        attributed_ids = {b.source_id for b in report1.timeline.blocks if b.source_id is not None}
        assert attributed_ids.isdisjoint(DISTRACTOR_IDS), (
            f"Distractor source(s) falsely attributed: {attributed_ids & DISTRACTOR_IDS}"
        )

        # Every judge-picked clip must map to its true source and matched seconds.
        assert matched_block_for(
            report1.timeline, source_id="demo_a", q_start=0.0, q_end=3.5, r_start=0.5, r_end=4.0
        ), f"Missing demo_a clip 1:\n{report1.timeline}"
        assert matched_block_for(
            report1.timeline, source_id="demo_a", q_start=3.5, q_end=7.0, r_start=7.5, r_end=11.0
        ), f"Missing demo_a clip 2:\n{report1.timeline}"
        assert matched_block_for(
            report1.timeline, source_id="demo_b", q_start=7.0, q_end=11.0, r_start=1.0, r_end=5.0
        ), f"Missing cropped demo_b clip:\n{report1.timeline}"
        assert matched_block_for(
            report1.timeline, source_id="demo_c", q_start=11.0, q_end=15.0, r_start=1.0, r_end=5.0
        ), f"Missing mirrored demo_c clip:\n{report1.timeline}"
        assert matched_block_for(
            report1.timeline, source_id="demo_d", q_start=15.0, q_end=19.0, r_start=1.0, r_end=6.0
        ), f"Missing 1.25x demo_d clip:\n{report1.timeline}"
        swapped_block = matched_block_for(
            report1.timeline, source_id="demo_b", q_start=19.0, q_end=23.0, r_start=6.0, r_end=10.0
        )
        assert swapped_block is not None, f"Missing audio-swapped demo_b clip:\n{report1.timeline}"
        assert swapped_block.audio_source_id == "demo_d", (
            f"Expected swapped audio_source_id='demo_d', got {swapped_block}"
        )

        # Measured edits must include REMOVED, CROPPED, MIRRORED, SPEED, AUDIO_REPLACED.
        ev_by_id = {ev.id: ev for ev in report1.evidence}
        measured_kinds = {
            op.kind
            for op in report1.timeline.edits
            if any(ev_by_id[eid].tier is Tier.MEASURED for eid in op.evidence_ids)
        }
        assert {
            EditKind.REMOVED,
            EditKind.CROPPED,
            EditKind.MIRRORED,
            EditKind.SPEED,
            EditKind.AUDIO_REPLACED,
        } <= measured_kinds, f"Missing expected measured edits; got {measured_kinds}\n{report1.timeline.edits}"

        # Gemini (via recorded ports) must explain what the cuts changed, challenged by Skeptic.
        assert interpreter.explain_calls, "Interpreter was never invoked to explain measured edits"
        assert skeptic.challenge_calls, "Skeptic was never invoked to challenge interpretations"
        interp_findings = [f for f in active_findings(report1) if f.interpretation]
        assert interp_findings, f"Expected active interpretation findings in report:\n{report1.findings}"
        removed_demo_a_edits = [
            op for op in report1.timeline.edits if op.kind is EditKind.REMOVED and op.source_id == "demo_a"
        ]
        assert removed_demo_a_edits
        assert any(
            set(f.evidence_ids) & set(removed_demo_a_edits[0].evidence_ids)
            and f.status is Status.SUPPORTED
            and "RECORDED SKEPTIC" in f.statement
            for f in interp_findings
        ), f"Expected Skeptic-checked interpretation citing REMOVED edit on demo_a: {interp_findings}"

        # Credit each attributed source and its licence from the corpus manifest.
        sources_by_id = {s.id: s for s in report1.sources}
        for sid in ("demo_a", "demo_b", "demo_c", "demo_d"):
            assert sid in sources_by_id, f"Attributed source {sid!r} missing from report.sources"
            src = sources_by_id[sid]
            meta = CORPUS_METADATA[sid]
            assert src.licence == meta["licence"], (
                f"Source {sid!r} missing manifest licence {meta['licence']!r}; got {src.licence!r}"
            )
            assert src.title == meta["title"], (
                f"Source {sid!r} missing manifest title {meta['title']!r}; got {src.title!r}"
            )
            assert src.publisher == meta["author"], (
                f"Source {sid!r} missing manifest publisher/author {meta['author']!r}; got {src.publisher!r}"
            )
            assert src.asset_id, f"Attributed local source {sid!r} must have an asset_id for playback"

        # Every block opens its source (and submission opens) with byte-range seeking.
        sub_media = client.get(f"/investigations/{inv1.id}/media/{report1.investigation.submission.id}")
        assert sub_media.status_code == 200, (
            f"Submission media must be servable for side-by-side compare: {sub_media.status_code}"
        )
        assert "x-origin-fixture" not in sub_media.headers
        assert sub_media.content == montage_bytes

        demo_c_old_asset_id = sources_by_id["demo_c"].asset_id
        for sid in ("demo_a", "demo_b", "demo_c", "demo_d"):
            asset_id = sources_by_id[sid].asset_id
            expected_bytes = copied[sid].read_bytes()

            full_resp = client.get(f"/investigations/{inv1.id}/media/{asset_id}")
            assert full_resp.status_code == 200, (
                f"Source media {sid} ({asset_id}) not servable: {full_resp.status_code} {full_resp.text}"
            )
            assert "x-origin-fixture" not in full_resp.headers
            assert full_resp.content == expected_bytes

            part_resp = client.get(
                f"/investigations/{inv1.id}/media/{asset_id}",
                headers={"Range": "bytes=0-1023"},
            )
            assert part_resp.status_code == 206, (
                f"Expected 206 byte range for source {sid}, got {part_resp.status_code}"
            )
            assert part_resp.content == expected_bytes[:1024]

        # OpenTimelineIO export works on real report and is not marked as fixture.
        otio_resp = client.get(f"/investigations/{inv1.id}/export.otio")
        assert otio_resp.status_code == 200
        assert "x-origin-fixture" not in otio_resp.headers
        exported = otio.adapters.read_from_string(otio_resp.text, adapter_name="otio_json")
        assert not exported.metadata.get("origin", {}).get("fixture", False)
        assert list(exported.video_tracks()[0])

        # --------------------------------------------------------------
        # Step 4: Remove one source (`demo_c`) from the index and run again
        # --------------------------------------------------------------
        copied["demo_c"].unlink()

        inv2, _, report2 = run_investigation_via_api(
            client,
            montage.video_path,
            expect_fixture=False,
        )
        assert inv2.id != inv1.id
        assert report2.investigation.state == "complete"
        assert report2.timeline is not None
        assert_timeline_covers(report2.timeline, montage.timeline.duration)

        # `demo_c` must NOT be attributed anywhere (visual or audio) and must not be guessed.
        assert all(b.source_id != "demo_c" for b in report2.timeline.blocks), (
            f"Removed source demo_c leaked into Step 4 timeline:\n{report2.timeline}"
        )
        assert all(b.audio_source_id != "demo_c" for b in report2.timeline.blocks), (
            f"Removed source demo_c audio leaked into Step 4 timeline:\n{report2.timeline}"
        )
        attributed_ids_2 = {b.source_id for b in report2.timeline.blocks if b.source_id is not None}
        assert attributed_ids_2.isdisjoint(DISTRACTOR_IDS), (
            f"Step 4 falsely guessed a distractor for removed source: {attributed_ids_2 & DISTRACTOR_IDS}"
        )

        # The [11.0, 15.0] stretch where demo_c appeared must now be unattributed.
        unattributed_in_c_window = [
            b
            for b in report2.timeline.blocks
            if b.source_id is None
            and min(b.query.end, 15.0) - max(b.query.start, 11.0) >= 2.5
        ]
        assert unattributed_in_c_window, (
            f"Expected unattributed block covering removed demo_c [11.0, 15.0]s:\n{report2.timeline}"
        )
        for gap in unattributed_in_c_window:
            assert gap.reference is None
            assert gap.correspondence_ids == []

        # Remaining indexed sources stay accurately attributed and openable.
        assert matched_block_for(
            report2.timeline, source_id="demo_a", q_start=0.0, q_end=3.5, r_start=0.5, r_end=4.0
        )
        assert matched_block_for(
            report2.timeline, source_id="demo_a", q_start=3.5, q_end=7.0, r_start=7.5, r_end=11.0
        )
        assert matched_block_for(
            report2.timeline, source_id="demo_b", q_start=7.0, q_end=11.0, r_start=1.0, r_end=5.0
        )
        assert matched_block_for(
            report2.timeline, source_id="demo_d", q_start=15.0, q_end=19.0, r_start=1.0, r_end=6.0
        )
        assert matched_block_for(
            report2.timeline, source_id="demo_b", q_start=19.0, q_end=23.0, r_start=6.0, r_end=10.0
        )

        # Removed source is not in report2.sources and its media is not served on inv2.
        assert "demo_c" not in {s.id for s in report2.sources}
        missing_media = client.get(f"/investigations/{inv2.id}/media/{demo_c_old_asset_id}")
        assert missing_media.status_code == 404


def test_different_judge_clip_order_produces_different_reconstructed_timeline(demo_sources, tmp_path):
    """Proves demo decompilation is genuinely computed, not hardcoded to one montage order."""
    corpus_dir = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest.json"
    copied = copy_corpus_to(demo_sources, corpus_dir, manifest_path)

    # Different order and reordered clips from demo_c: later clip before earlier clip.
    alt_montage = build_montage(
        copied,
        tmp_path / "alt_judge_montage",
        recipe=[
            {"source_id": "demo_d", "start": 2.0, "end": 6.0},
            {"source_id": "demo_c", "start": 6.5, "end": 10.5},
            {"source_id": "demo_c", "start": 1.0, "end": 5.0},
        ],
    )

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        fixture_mode=False,
    )
    with TestClient(app) as client:
        _, _, report = run_investigation_via_api(client, alt_montage.video_path, expect_fixture=False)

    assert report.timeline is not None
    assert matched_block_for(
        report.timeline, source_id="demo_d", q_start=0.0, q_end=4.0, r_start=2.0, r_end=6.0
    )
    assert matched_block_for(
        report.timeline, source_id="demo_c", q_start=4.0, q_end=8.0, r_start=6.5, r_end=10.5
    )
    assert matched_block_for(
        report.timeline, source_id="demo_c", q_start=8.0, q_end=12.0, r_start=1.0, r_end=5.0
    )
    assert any(
        op.kind is EditKind.REORDERED and op.source_id == "demo_c" for op in report.timeline.edits
    ), f"Expected REORDERED edit for demo_c:\n{report.timeline.edits}"


def test_real_api_without_gemini_key_still_decompiles_and_reports_uninterpreted_honestly(
    demo_sources, tmp_path
):
    """Offline without GEMINI_API_KEY and without injected ports: measures honestly, invents nothing."""
    corpus_dir = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest.json"
    copied = copy_corpus_to(demo_sources, corpus_dir, manifest_path)
    montage = build_montage(
        copied,
        tmp_path / "no_key_montage",
        recipe=[
            {"source_id": "demo_a", "start": 0.5, "end": 4.0},
            {"source_id": "demo_a", "start": 7.5, "end": 11.0},
        ],
    )

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        fixture_mode=False,
    )
    with TestClient(app) as client:
        _, _, report = run_investigation_via_api(client, montage.video_path, expect_fixture=False)

    assert report.investigation.state == "complete"
    assert report.timeline is not None
    assert any(op.kind is EditKind.REMOVED for op in report.timeline.edits)
    assert not any(ev.producer.startswith("gemini") for ev in report.evidence)
    assert not any(f.interpretation for f in report.findings)
    assert report.unresolved, (
        "Without a Gemini key, report.unresolved must state that the edit was not interpreted"
    )


def test_real_api_enforces_connector_policy_path_traversal_and_corrupt_upload(
    demo_sources, tmp_path
):
    """Negative/adversarial: media policy, path traversal, and corrupt video uploads stay protected."""
    corpus_dir = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest.json"
    copied = copy_corpus_to(demo_sources, corpus_dir, manifest_path)
    montage = build_montage(
        copied,
        tmp_path / "policy_montage",
        recipe=[{"source_id": "demo_a", "start": 1.0, "end": 4.5}],
    )

    # Explicit restrictive policy must forbid serving corpus media even in real mode.
    restrictive_policies = {
        "submission": ConnectorPolicy(connector="submission", may_fetch_media=True, may_persist=True),
        "local": ConnectorPolicy(connector="local", may_fetch_media=False, may_persist=False),
        "corpus": ConnectorPolicy(connector="corpus", may_fetch_media=False, may_persist=False),
    }
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        policies=restrictive_policies,
        fixture_mode=False,
    )

    with TestClient(app) as client:
        inv, _, report = run_investigation_via_api(client, montage.video_path, expect_fixture=False)
        demo_a_src = next(s for s in report.sources if s.id == "demo_a")
        assert demo_a_src.asset_id is not None

        # Policy forbids serving source media -> 403.
        forbidden = client.get(f"/investigations/{inv.id}/media/{demo_a_src.asset_id}")
        assert forbidden.status_code == 403, (
            f"Restrictive ConnectorPolicy must return 403, got {forbidden.status_code}"
        )

        # Path traversal must be refused.
        for bad_id in ("..%2F..%2Fetc%2Fpasswd", "../secret", "a/../../etc/passwd"):
            resp = client.get(f"/investigations/{inv.id}/media/{bad_id}")
            assert resp.status_code in (400, 404), (
                f"Path traversal {bad_id!r} was not refused: {resp.status_code}"
            )

        # Corrupt non-video upload must fail cleanly without falling back to fixture data.
        corrupt = client.post(
            "/investigations",
            files=[("file", ("broken.mp4", b"not a valid video file", "video/mp4"))],
        )
        assert "x-origin-fixture" not in corrupt.headers
        if corrupt.status_code == 202:
            bad_inv_id = corrupt.json()["id"]
            sse = client.get(f"/investigations/{bad_inv_id}/events")
            assert "x-origin-fixture" not in sse.headers
            rep = client.get(f"/investigations/{bad_inv_id}")
            assert "x-origin-fixture" not in rep.headers
            assert rep.json()["investigation"]["state"] == "failed"
        else:
            assert corrupt.status_code in (400, 422)
