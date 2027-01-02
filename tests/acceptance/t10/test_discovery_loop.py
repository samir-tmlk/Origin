"""Offline acceptance tests for the T10 recursive investigation loop, lead ranking, policies, and stops."""

from __future__ import annotations

from origin.contracts import Hypothesis, Interval, Lead, Observation, Source, Tier

from .conftest import (
    STOP_ALL_ATTRIBUTED_RE,
    STOP_EXHAUSTED_OR_NO_MATCH_RE,
    STOP_STAGNATION_RE,
    RecordingLedger,
    ScriptedConnector,
    ScriptedPerceiver,
    ScriptedSkeptic,
    assert_ledger_valid,
    assert_report_valid,
    call_investigate,
    make_budget,
    make_source,
    matched_block_for,
    unattributed_blocks,
)

# ---------------------------------------------------------------------------
# Core acceptance: missing source recovered via connector, or honest refusal
# ---------------------------------------------------------------------------


def test_missing_source_found_through_fetchable_connector(three_clip_montage, rich_sources):
    """Starting from a corpus missing src_b, the loop discovers, fetches, aligns, and attributes it."""
    local_corpus = {
        "src_a": rich_sources["src_a"],
        "src_c": rich_sources["src_c"],
        "src_d": rich_sources["src_d"],
    }
    remote_src_b = make_source(
        "archive_src_b",
        connector="open_archive",
        title="Harbor Crane Dispatch Clip",
        publisher="Civic Media Archive",
    )
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        may_persist=True,
        search_fn=lambda lead: [remote_src_b] if "crane" in lead.value.lower() else [],
        media_by_source_id={"archive_src_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver(
        leads_list=[
            Lead(
                id="lead_crane",
                kind="speech_quote",
                value="harbor crane dispatch",
                priority=0.9,
            )
        ]
    )
    skeptic = ScriptedSkeptic()
    ledger = RecordingLedger()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=skeptic,
        ledger=ledger,
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert STOP_ALL_ATTRIBUTED_RE.search(report.stop_reason or ""), (
        f"Expected all-attributed stop_reason, got {report.stop_reason!r}"
    )

    # All three intervals must now be attributed with MEASURED evidence, and distractor src_d untouched.
    assert matched_block_for(
        report.timeline, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0
    )
    assert matched_block_for(
        report.timeline, source_id="archive_src_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    ), f"Connector-recovered src_b was not attributed on timeline:\n{report.timeline}"
    assert matched_block_for(
        report.timeline, source_id="src_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0
    )
    assert all(b.source_id != "src_d" for b in report.timeline.blocks)
    assert not unattributed_blocks(report.timeline), (
        f"Expected no unattributed blocks after recovery:\n{report.timeline}"
    )

    # Recovered source metadata & fetched asset_id must be present in report.sources.
    recovered = next((s for s in report.sources if s.id == "archive_src_b"), None)
    assert recovered is not None and recovered.connector == "open_archive"
    assert recovered.asset_id is not None, "Fetched source must carry asset_id"

    # Searched scope must report both local corpus and the connector queried.
    scope_text = " ".join(report.searched_scope).lower()
    assert "open_archive" in scope_text, (
        f"searched_scope must list searched connector 'open_archive': {report.searched_scope}"
    )

    # Evidence backing archive_src_b alignment must be MEASURED and non-model.
    ev_by_id = {ev.id: ev for ev in report.evidence}
    b_corrs = [c for c in report.correspondences if c.source_id == "archive_src_b"]
    assert b_corrs, "Expected correspondences for recovered source archive_src_b"
    for corr in b_corrs:
        assert any(
            ev_by_id[eid].tier is Tier.MEASURED and not ev_by_id[eid].producer.startswith("gemini")
            for eid in corr.evidence_ids
        )

    assert_ledger_valid(
        ledger,
        report.investigation.id,
        required_kinds={
            "stage",
            "hypothesis",
            "lead",
            "source",
            "evidence",
            "correspondence",
            "timeline",
            "finding",
        },
    )


def test_missing_source_not_found_by_connector_stays_unattributed_and_explains_why(
    three_clip_montage, rich_sources
):
    """When connectors return nothing for the missing source, the gap stays unattributed with a reason."""
    local_corpus = {
        "src_a": rich_sources["src_a"],
        "src_c": rich_sources["src_c"],
        "src_d": rich_sources["src_d"],
    }
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [],
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="lead_1", kind="event", value="unknown briefing", priority=0.8)]
    )
    skeptic = ScriptedSkeptic()
    ledger = RecordingLedger()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=skeptic,
        ledger=ledger,
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert connector.search_calls, "Loop must actually search the connector before giving up"

    assert matched_block_for(
        report.timeline, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0
    )
    assert matched_block_for(
        report.timeline, source_id="src_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0
    )

    gaps = unattributed_blocks(report.timeline)
    assert gaps, f"Missing source interval must remain unattributed:\n{report.timeline}"
    assert any(b.query.start <= 4.6 and b.query.end >= 7.4 for b in gaps), (
        f"Expected unattributed gap covering ~4-8s, got {gaps}"
    )
    assert all(b.source_id != "src_d" for b in report.timeline.blocks)

    scope_text = " ".join(report.searched_scope).lower()
    assert "open_archive" in scope_text
    assert report.unresolved, (
        "Report must state in `unresolved` that an interval could not be attributed and why"
    )
    assert STOP_EXHAUSTED_OR_NO_MATCH_RE.search(report.stop_reason or ""), (
        f"Unexpected stop_reason when leads find nothing: {report.stop_reason!r}"
    )
    assert_ledger_valid(ledger, report.investigation.id, required_kinds={"stage", "hypothesis", "lead"})


def test_connector_returning_only_unrelated_distractors_does_not_falsely_attribute(
    three_clip_montage, rich_sources
):
    """Fetched distractor clips that do not align must never be falsely attributed to the missing gap."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    distractor_src = make_source("remote_distractor_e", connector="open_archive", title="Wrong Clip")
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [distractor_src],
        media_by_source_id={"remote_distractor_e": rich_sources["src_e"]},
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="lead_wrong", kind="event", value="wrong clip query", priority=0.8)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert all(b.source_id != "remote_distractor_e" for b in report.timeline.blocks), (
        f"Unrelated distractor fetched from connector was falsely attributed:\n{report.timeline}"
    )
    assert any(b.query.start <= 4.6 and b.query.end >= 7.4 for b in unattributed_blocks(report.timeline))
    assert report.unresolved, "Unattributed interval must be explained in report.unresolved"


def test_already_attributed_corpus_stops_without_searching_connectors(
    three_clip_montage, rich_sources
):
    """When the local corpus covers every interval, stop immediately and do not waste connector calls."""
    local_corpus = {
        "src_a": rich_sources["src_a"],
        "src_b": rich_sources["src_b"],
        "src_c": rich_sources["src_c"],
    }
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [],
    )
    perceiver = ScriptedPerceiver()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert not unattributed_blocks(report.timeline)
    assert connector.search_calls == [], (
        f"No connector searches should run when all intervals are already attributed: {connector.search_calls}"
    )
    assert STOP_ALL_ATTRIBUTED_RE.search(report.stop_reason or ""), (
        f"Expected all-attributed stop_reason, got {report.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# Connector policy enforcement: search-only -> OBSERVED or REPORTED, never MEASURED
# ---------------------------------------------------------------------------


def test_search_only_connector_uses_observed_tier_and_never_fetches_or_measures(
    three_clip_montage, rich_sources
):
    """A connector with may_fetch_media=False (e.g. YouTube) must never fetch media or claim MEASURED."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_url = "https://www.youtube.com/watch?v=fixture0001"
    yt_source = make_source(
        "yt_fixture_b",
        connector="youtube",
        url=yt_url,
        title="Harbor Press Briefing Clip",
        publisher="Fixture Channel",
        licence=None,
        asset_id=None,
    )
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        may_persist=False,
        daily_quota=100,
        search_fn=lambda lead: [yt_source],
        media_by_source_id={"yt_fixture_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver(
        observations_by_ref={
            "yt_fixture_b": [
                Observation(
                    asset_or_source_id="yt_fixture_b",
                    interval=Interval(start=2.0, end=6.0),
                    kind="scene",
                    text="Matches the harbor crane segment shown at 4-8s of the submission.",
                    producer="gemini:fixture",
                )
            ]
        },
        leads_list=[Lead(id="lead_yt", kind="speech_quote", value="harbor crane", priority=0.9)],
    )
    skeptic = ScriptedSkeptic()
    ledger = RecordingLedger()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector],
        perceiver=perceiver,
        skeptic=skeptic,
        ledger=ledger,
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert yt_connector.fetch_calls == [], (
        f"Orchestrator bypassed policy.may_fetch_media=False and called fetch(): {yt_connector.fetch_calls}"
    )
    assert any(c.asset_or_url == yt_url for c in perceiver.observe_calls), (
        f"Expected Perceiver.observe to watch candidate URL {yt_url!r}; calls={perceiver.observe_calls}"
    )

    yt_in_report = next((s for s in report.sources if s.id == "yt_fixture_b"), None)
    assert yt_in_report is not None, f"YouTube candidate missing from report.sources: {report.sources}"
    assert yt_in_report.asset_id is None, "Search-only source must never have asset_id set"

    # Must produce OBSERVED evidence for the watched YouTube URL, and NEVER MEASURED evidence for it.
    observed_ev = [ev for ev in report.evidence if ev.tier is Tier.OBSERVED]
    assert observed_ev, f"Expected Tier.OBSERVED evidence from watching YouTube URL: {report.evidence}"

    ev_by_id = {ev.id: ev for ev in report.evidence}
    for corr in report.correspondences:
        if corr.source_id == "yt_fixture_b":
            assert all(ev_by_id[eid].tier is not Tier.MEASURED for eid in corr.evidence_ids), (
                f"Search-only source yt_fixture_b cannot have MEASURED correspondence: {corr}"
            )
    for ev in report.evidence:
        if "yt_fixture_b" in ev.summary or ev.data.get("source_id") == "yt_fixture_b":
            assert ev.tier is not Tier.MEASURED, (
                f"Search-only source yt_fixture_b must never produce MEASURED evidence: {ev}"
            )


def test_search_only_connector_without_perceiver_keeps_reported_metadata_only(
    three_clip_montage, rich_sources
):
    """When Perceiver cannot watch a search-only URL, keep metadata as Tier.REPORTED (never MEASURED)."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_url = "https://www.youtube.com/watch?v=fixture_reported_only"
    yt_source = make_source(
        "yt_reported_b",
        connector="youtube",
        url=yt_url,
        title="Harbor Press Briefing Metadata Only",
        publisher="Fixture News",
        licence=None,
    )
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        may_persist=False,
        daily_quota=100,
        search_fn=lambda lead: [yt_source],
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="lead_rep", kind="event", value="harbor briefing", priority=0.85)],
        fail_observe_on={"yt_reported_b", yt_url},
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="partial")
    assert yt_connector.fetch_calls == []
    yt_in_report = next((s for s in report.sources if s.id == "yt_reported_b"), None)
    assert yt_in_report is not None and yt_in_report.asset_id is None
    assert any(ev.tier is Tier.REPORTED for ev in report.evidence), (
        f"Expected Tier.REPORTED metadata evidence when URL observation fails: {report.evidence}"
    )
    for ev in report.evidence:
        if "yt_reported_b" in ev.summary or ev.data.get("source_id") == "yt_reported_b":
            assert ev.tier is not Tier.MEASURED


# ---------------------------------------------------------------------------
# Step 7: Recursive follow-up leads from confirmed sources
# ---------------------------------------------------------------------------


def test_confirmed_source_spawns_followup_lead_to_find_chained_source(
    three_clip_montage, rich_sources
):
    """Round 1 confirms src_b; confirmed src_b generates a follow-up lead that finds src_c in Round 2."""
    # Local corpus only has src_a; both src_b and src_c are missing.
    local_corpus = {"src_a": rich_sources["src_a"]}

    remote_b = make_source(
        "remote_b",
        connector="open_archive",
        title="Harbor Press Briefing Part 1",
        publisher="Harbor Civic Archive",
    )
    remote_c = make_source(
        "remote_c",
        connector="open_archive",
        title="Harbor Press Briefing Part 2",
        publisher="Harbor Civic Archive",
    )

    def chained_search(lead: Lead) -> list[Source]:
        q = lead.value.lower()
        if "pier seven crane" in q:
            return [remote_b]
        if "harbor press briefing" in q or "harbor civic archive" in q:
            return [remote_c]
        return []

    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=chained_search,
        media_by_source_id={
            "remote_b": rich_sources["src_b"],
            "remote_c": rich_sources["src_c"],
        },
    )

    def chained_leads(observations: list[Observation]) -> list[Lead]:
        if any(obs.asset_or_source_id == "remote_b" for obs in observations):
            return [
                Lead(
                    id="lead_followup_c",
                    kind="event",
                    value="Harbor Press Briefing Part 2",
                    priority=0.85,
                )
            ]
        return [
            Lead(
                id="lead_initial_b",
                kind="on_screen_text",
                value="Pier Seven Crane",
                priority=0.9,
            )
        ]

    perceiver = ScriptedPerceiver(leads_fn=chained_leads)
    ledger = RecordingLedger()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        ledger=ledger,
        budget=make_budget(recursion_depth=3),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert matched_block_for(
        report.timeline, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0
    )
    assert matched_block_for(
        report.timeline, source_id="remote_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    ), f"Round 1 source remote_b was not attributed:\n{report.timeline}"
    assert matched_block_for(
        report.timeline, source_id="remote_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0
    ), f"Round 2 follow-up source remote_c was not discovered/attributed:\n{report.timeline}"
    assert not unattributed_blocks(report.timeline)
    assert STOP_ALL_ATTRIBUTED_RE.search(report.stop_reason or "")


# ---------------------------------------------------------------------------
# Hypothesis queue, deduplication, and lead ranking (value over cost)
# ---------------------------------------------------------------------------


def test_lead_ranking_executes_highest_priority_leads_first(three_clip_montage, rich_sources):
    """Leads returned unsorted must be ranked by priority before dispatching to connectors."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        daily_quota=100,
        search_fn=lambda lead: [],
    )
    unsorted_leads = [
        Lead(id="l_low", kind="event", value="low priority query", priority=0.10),
        Lead(id="l_top", kind="speech_quote", value="top priority query", priority=0.95),
        Lead(id="l_mid", kind="on_screen_text", value="mid priority query", priority=0.55),
        Lead(id="l_second", kind="entity", value="second priority query", priority=0.80),
        Lead(id="l_tiny", kind="event", value="tiny priority query", priority=0.05),
    ]
    perceiver = ScriptedPerceiver(leads_list=unsorted_leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(youtube_searches=2, recursion_depth=5),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    searched_values = [c.lead.value for c in yt_connector.search_calls]
    assert searched_values == ["top priority query", "second priority query"], (
        f"Expected top-2 leads in descending priority order, got {searched_values}"
    )


def test_value_over_cost_prefers_fetchable_open_connector_over_scarce_youtube(
    three_clip_montage, rich_sources
):
    """A free fetchable archive yields higher value/cost than quota-limited search-only YouTube."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    remote_b = make_source("archive_b", connector="open_archive", title="Harbor Dispatch")

    # Deliberately pass YouTube FIRST in the connectors list to verify ranking, not list order.
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        may_persist=False,
        daily_quota=100,
        search_fn=lambda lead: [
            make_source("yt_b", connector="youtube", url="https://www.youtube.com/watch?v=x1")
        ],
    )
    open_connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        may_persist=True,
        daily_quota=None,
        search_fn=lambda lead: [remote_b],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="lead_1", kind="event", value="harbor dispatch", priority=0.9)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector, open_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert matched_block_for(
        report.timeline, source_id="archive_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    )
    assert open_connector.search_calls, "Open fetchable connector should have been searched"
    assert yt_connector.search_calls == [], (
        "Orchestrator should prefer free fetchable open_archive before spending scarce YouTube quota; "
        f"YouTube was called with {yt_connector.search_calls}"
    )


def test_duplicate_leads_are_deduplicated_and_hypothesis_lifecycle_logged(
    three_clip_montage, rich_sources
):
    """Duplicate leads (ignoring case/whitespace) must not repeat identical connector searches."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [],
    )
    duplicate_leads = [
        Lead(id="d1", kind="speech_quote", value="Harbor Crane", priority=0.9),
        Lead(id="d2", kind="speech_quote", value="  harbor crane  ", priority=0.8),
        Lead(id="d3", kind="speech_quote", value="HARBOR CRANE", priority=0.7),
        Lead(id="u1", kind="event", value="Distinct Second Query", priority=0.6),
    ]
    perceiver = ScriptedPerceiver(leads_list=duplicate_leads)
    ledger = RecordingLedger()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        ledger=ledger,
        budget=make_budget(recursion_depth=4),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    normalized = [c.lead.value.strip().lower() for c in connector.search_calls]
    assert normalized.count("harbor crane") == 1, (
        f"Duplicate lead 'harbor crane' was searched multiple times: {normalized}"
    )

    hyp_events = ledger.by_kind(report.investigation.id, "hypothesis")
    assert hyp_events, "Expected hypothesis events in ledger for unattributed interval"
    # Validate that hypothesis payloads conform to Hypothesis contract (or contain valid state).
    states = set()
    for ev in hyp_events:
        if {"id", "statement"} <= set(ev.payload):
            hyp = Hypothesis.model_validate(ev.payload)
            states.add(hyp.state)
        elif "state" in ev.payload:
            states.add(ev.payload["state"])
    assert "supported" not in states, (
        f"Unresolved hypothesis was falsely marked supported: {hyp_events}"
    )


# ---------------------------------------------------------------------------
# Stop condition: two consecutive unproductive rounds add nothing
# ---------------------------------------------------------------------------


def test_stops_when_two_consecutive_rounds_add_nothing(three_clip_montage, rich_sources):
    """With a deep lead queue and generous recursion_depth, stop after two unproductive rounds."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [],
    )
    many_leads = [
        Lead(
            id=f"lead_{i:02d}",
            kind="event",
            value=f"unproductive query number {i:02d}",
            priority=round(0.99 - i * 0.02, 2),
        )
        for i in range(25)
    ]
    perceiver = ScriptedPerceiver(leads_list=many_leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(
            wall_seconds=60.0,
            model_tokens=500_000,
            youtube_searches=100,
            downloaded_bytes=500 * 1024 * 1024,
            recursion_depth=10,
        ),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert 2 <= len(connector.search_calls) < len(many_leads), (
        f"Expected loop to stop after 2 unproductive rounds (not 0 and not all {len(many_leads)} leads); "
        f"got {len(connector.search_calls)} searches"
    )
    assert STOP_STAGNATION_RE.search(report.stop_reason or ""), (
        f"Expected stagnation / two-rounds-add-nothing stop_reason, got {report.stop_reason!r}"
    )


def test_progress_in_round_one_allows_following_rounds_before_stagnation_stop(
    three_clip_montage, rich_sources
):
    """Progress resets stagnation; after recovering src_b, two unproductive rounds stop cleanly."""
    local_corpus = {"src_a": rich_sources["src_a"]}
    remote_b = make_source("archive_b", connector="open_archive", title="Found Clip B")
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [remote_b] if lead.value == "winning lead for b" else [],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    leads = [
        Lead(id="lead_win", kind="speech_quote", value="winning lead for b", priority=0.99),
        *(
            Lead(
                id=f"dead_{i:02d}",
                kind="event",
                value=f"dead end lead {i:02d}",
                priority=round(0.60 - i * 0.02, 2),
            )
            for i in range(25)
        ),
    ]
    perceiver = ScriptedPerceiver(leads_list=leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(recursion_depth=10),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert matched_block_for(
        report.timeline, source_id="archive_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    )
    assert any(b.query.start <= 8.6 and b.query.end >= 11.4 for b in unattributed_blocks(report.timeline))
    assert len(connector.search_calls) < len(leads), (
        f"Loop burned all {len(leads)} leads instead of stopping after two unproductive rounds"
    )
    assert STOP_STAGNATION_RE.search(report.stop_reason or ""), (
        f"Expected stagnation stop_reason after two unproductive rounds, got {report.stop_reason!r}"
    )


def test_offline_investigate_without_models_or_connectors_degrades_honestly(
    three_clip_montage, rich_sources
):
    """With no API keys, no models, and no connectors, investigate still returns a valid measured Report."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}

    report = call_investigate(three_clip_montage.video_path, local_corpus)

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert matched_block_for(
        report.timeline, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0
    )
    assert matched_block_for(
        report.timeline, source_id="src_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0
    )
    assert unattributed_blocks(report.timeline)
    assert report.unresolved
    assert not any(ev.producer.startswith("gemini") for ev in report.evidence)
