"""Offline acceptance tests enforcing every investigation budget in `docs/architecture.md`.

Budgets verified:
1. wall time (`wall_seconds`)
2. model tokens (`model_tokens`)
3. YouTube searches (`youtube_searches`) + connector `daily_quota`
4. downloaded bytes (`downloaded_bytes`)
5. recursion depth (`recursion_depth`)
Plus negative-budget validation.
"""

from __future__ import annotations

import pytest

from origin.contracts import Interval, Lead, Observation, Source

from .conftest import (
    STOP_DOWNLOADED_BYTES_RE,
    STOP_MODEL_TOKENS_RE,
    STOP_RECURSION_DEPTH_RE,
    STOP_WALL_TIME_RE,
    STOP_YOUTUBE_SEARCHES_RE,
    ScriptedConnector,
    ScriptedInterpreter,
    ScriptedPerceiver,
    ScriptedSkeptic,
    assert_report_valid,
    call_investigate,
    make_budget,
    make_source,
    make_verbose_text,
    matched_block_for,
    unattributed_blocks,
)

# ---------------------------------------------------------------------------
# 1. Wall time budget (`wall_seconds`)
# ---------------------------------------------------------------------------


def test_wall_time_budget_stops_slow_discovery_early(three_clip_montage, rich_sources):
    """When wall_seconds elapses during discovery, stop before exhausting queued leads and report why."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    slow_connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_delay_s=0.45,
        search_fn=lambda lead: [],
    )
    leads = [
        Lead(id=f"w_{i}", kind="event", value=f"slow query {i}", priority=round(0.95 - i * 0.05, 2))
        for i in range(10)
    ]
    perceiver = ScriptedPerceiver(leads_list=leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[slow_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(wall_seconds=2.0, recursion_depth=10),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert len(slow_connector.search_calls) <= 5, (
        f"Wall time budget (2.0s) was not enforced: ran {len(slow_connector.search_calls)} slow searches"
    )
    assert STOP_WALL_TIME_RE.search(report.stop_reason or ""), (
        f"Expected wall-time budget stop_reason, got {report.stop_reason!r}"
    )


def test_zero_wall_time_budget_skips_connector_discovery(three_clip_montage, rich_sources):
    """wall_seconds=0 stops before running connector searches and reports wall-time budget spent."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [make_source("archive_b", connector="open_archive")],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(wall_seconds=0.0),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert connector.search_calls == [], (
        f"wall_seconds=0 must not run connector searches; ran {connector.search_calls}"
    )
    assert STOP_WALL_TIME_RE.search(report.stop_reason or ""), (
        f"Expected wall-time stop_reason for wall_seconds=0, got {report.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# 2. Model tokens budget (`model_tokens`)
# ---------------------------------------------------------------------------


def test_zero_model_tokens_budget_blocks_all_model_calls(three_clip_montage, rich_sources):
    """model_tokens=0 must prevent any call to Perceiver, Interpreter, or Skeptic."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    connector = ScriptedConnector(name="open_archive", may_fetch_media=True, search_fn=lambda lead: [])
    perceiver = ScriptedPerceiver()
    interpreter = ScriptedInterpreter()
    skeptic = ScriptedSkeptic()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
        budget=make_budget(model_tokens=0),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert perceiver.observe_calls == [], (
        f"model_tokens=0 must not invoke Perceiver.observe: {perceiver.observe_calls}"
    )
    assert perceiver.leads_calls == [], (
        f"model_tokens=0 must not invoke Perceiver.leads: {perceiver.leads_calls}"
    )
    assert interpreter.explain_calls == []
    assert skeptic.challenge_calls == []
    assert STOP_MODEL_TOKENS_RE.search(report.stop_reason or ""), (
        f"Expected model-tokens budget stop_reason, got {report.stop_reason!r}"
    )


def test_tight_model_tokens_budget_halts_candidate_observations_and_reports_reason(
    three_clip_montage, rich_sources
):
    """A tight positive model_tokens budget stops before observing all returned candidate URLs."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_candidates = [
        make_source(
            f"yt_cand_{i}",
            connector="youtube",
            url=f"https://www.youtube.com/watch?v=tokencap{i:02d}",
            title=f"Candidate Video {i}",
            licence=None,
        )
        for i in range(8)
    ]
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        daily_quota=100,
        search_fn=lambda lead: yt_candidates,
    )

    def verbose_observe(asset_or_url, ref_id: str) -> list[Observation]:
        return [
            Observation(
                asset_or_source_id=ref_id,
                interval=Interval(start=0.0, end=4.0),
                kind="speech",
                text=make_verbose_text(450, prefix=f"tok_{ref_id}"),
                producer="gemini:fixture",
            )
        ]

    perceiver = ScriptedPerceiver(
        observe_fn=verbose_observe,
        leads_list=[Lead(id="l_tok", kind="event", value="harbor briefing", priority=0.9)],
        tokens_per_observe=450,
        tokens_per_leads=150,
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(model_tokens=1000, recursion_depth=5),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    # 1 submission observe (~450) + 1 leads (~150) + 1-2 candidate observes (~450 each) exceeds 1000.
    # It must NOT observe all 8 candidates (+1 submission = 9).
    assert len(perceiver.observe_calls) <= 4, (
        f"model_tokens=1000 was not enforced: Perceiver.observe called {len(perceiver.observe_calls)} times"
    )
    assert STOP_MODEL_TOKENS_RE.search(report.stop_reason or ""), (
        f"Expected model-tokens budget stop_reason, got {report.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# 3. YouTube searches budget (`youtube_searches`) & connector `daily_quota`
# ---------------------------------------------------------------------------


def test_youtube_searches_budget_caps_calls_and_reports_reason(three_clip_montage, rich_sources):
    """youtube_searches=2 allows at most 2 searches on the YouTube connector across 6 queued leads."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        daily_quota=100,
        search_fn=lambda lead: [],
    )
    leads = [
        Lead(id=f"yt_l_{i}", kind="speech_quote", value=f"quote {i}", priority=round(0.9 - i * 0.1, 2))
        for i in range(6)
    ]
    perceiver = ScriptedPerceiver(leads_list=leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(youtube_searches=2, recursion_depth=6),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert len(yt_connector.search_calls) == 2, (
        f"Expected exactly 2 YouTube searches under budget=2, got {len(yt_connector.search_calls)}"
    )
    assert STOP_YOUTUBE_SEARCHES_RE.search(report.stop_reason or ""), (
        f"Expected YouTube search budget stop_reason, got {report.stop_reason!r}"
    )


def test_zero_youtube_searches_blocks_youtube_but_allows_open_archive(
    three_clip_montage, rich_sources
):
    """youtube_searches=0 blocks YouTube searches while still letting an open archive recover src_b."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    yt_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        daily_quota=100,
        search_fn=lambda lead: [],
    )
    remote_b = make_source("archive_b", connector="open_archive", title="Harbor Clip")
    open_connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [remote_b],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="l1", kind="event", value="harbor clip", priority=0.9)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[yt_connector, open_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(youtube_searches=0),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert yt_connector.search_calls == [], (
        f"youtube_searches=0 must make 0 YouTube searches; got {yt_connector.search_calls}"
    )
    assert matched_block_for(
        report.timeline, source_id="archive_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    )


def test_connector_policy_daily_quota_is_enforced_even_with_higher_budget(
    three_clip_montage, rich_sources
):
    """ConnectorPolicy.daily_quota must never be exceeded even if investigation budget is larger."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    quota_connector = ScriptedConnector(
        name="youtube",
        may_fetch_media=False,
        daily_quota=2,
        search_fn=lambda lead: [],
    )
    leads = [
        Lead(id=f"q_{i}", kind="event", value=f"quota query {i}", priority=round(0.9 - i * 0.1, 2))
        for i in range(6)
    ]
    perceiver = ScriptedPerceiver(leads_list=leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[quota_connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(youtube_searches=20, recursion_depth=6),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert len(quota_connector.search_calls) <= 2, (
        f"Connector daily_quota=2 was exceeded: {len(quota_connector.search_calls)} calls"
    )


# ---------------------------------------------------------------------------
# 4. Downloaded bytes budget (`downloaded_bytes`)
# ---------------------------------------------------------------------------


def test_zero_downloaded_bytes_prevents_all_media_fetches(three_clip_montage, rich_sources):
    """downloaded_bytes=0 must perform 0 connector.fetch() calls and report budget spent."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    remote_b = make_source("archive_b", connector="open_archive", title="Harbor Clip")
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [remote_b],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="dl0", kind="event", value="harbor clip", priority=0.9)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(downloaded_bytes=0),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert connector.fetch_calls == [], (
        f"downloaded_bytes=0 must never call connector.fetch(): {connector.fetch_calls}"
    )
    assert all(b.source_id != "archive_b" for b in report.timeline.blocks)
    assert STOP_DOWNLOADED_BYTES_RE.search(report.stop_reason or ""), (
        f"Expected downloaded-bytes budget stop_reason, got {report.stop_reason!r}"
    )


def test_downloaded_bytes_budget_caps_fetches_after_first_file(three_clip_montage, rich_sources):
    """With downloaded_bytes equal to candidate 1's size, candidates 2 and 3 must not be fetched."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    size_d = rich_sources["src_d"].stat().st_size
    assert size_d > 1000

    cand_1 = make_source("cand_d", connector="open_archive", title="Distractor D")
    cand_2 = make_source("cand_e", connector="open_archive", title="Distractor E")
    cand_3 = make_source("cand_b", connector="open_archive", title="True Source B")

    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [cand_1, cand_2, cand_3],
        media_by_source_id={
            "cand_d": rich_sources["src_d"],
            "cand_e": rich_sources["src_e"],
            "cand_b": rich_sources["src_b"],
        },
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="dl1", kind="event", value="harbor clip", priority=0.9)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(downloaded_bytes=size_d, recursion_depth=5),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert len(connector.fetch_calls) == 1, (
        f"Expected exactly 1 fetch within downloaded_bytes={size_d}, got {len(connector.fetch_calls)}: "
        f"{[c.source.id for c in connector.fetch_calls]}"
    )
    assert all(b.source_id != "cand_b" for b in report.timeline.blocks)
    assert STOP_DOWNLOADED_BYTES_RE.search(report.stop_reason or ""), (
        f"Expected downloaded-bytes stop_reason, got {report.stop_reason!r}"
    )


def test_oversized_first_download_halts_further_fetches(three_clip_montage, rich_sources):
    """If the first fetched file exceeds downloaded_bytes, no further downloads may occur."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    half_size = max(1, rich_sources["src_d"].stat().st_size // 2)

    candidates = [
        make_source("big_1", connector="open_archive", title="Big 1"),
        make_source("big_2", connector="open_archive", title="Big 2"),
        make_source("big_3", connector="open_archive", title="Big 3"),
    ]
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: candidates,
        media_by_source_id={
            "big_1": rich_sources["src_d"],
            "big_2": rich_sources["src_e"],
            "big_3": rich_sources["src_b"],
        },
    )
    perceiver = ScriptedPerceiver(
        leads_list=[Lead(id="dl_half", kind="event", value="harbor clip", priority=0.9)]
    )

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(downloaded_bytes=half_size, recursion_depth=5),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert len(connector.fetch_calls) <= 1, (
        f"Oversized first file must halt subsequent fetches; fetched {[c.source.id for c in connector.fetch_calls]}"
    )
    assert STOP_DOWNLOADED_BYTES_RE.search(report.stop_reason or ""), (
        f"Expected downloaded-bytes stop_reason, got {report.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# 5. Recursion depth budget (`recursion_depth`)
# ---------------------------------------------------------------------------


def test_zero_recursion_depth_runs_local_only_without_connector_rounds(
    three_clip_montage, rich_sources
):
    """recursion_depth=0 runs local corpus matching only and executes 0 connector search rounds."""
    local_corpus = {"src_a": rich_sources["src_a"], "src_c": rich_sources["src_c"]}
    connector = ScriptedConnector(
        name="open_archive",
        may_fetch_media=True,
        search_fn=lambda lead: [make_source("archive_b", connector="open_archive")],
        media_by_source_id={"archive_b": rich_sources["src_b"]},
    )
    perceiver = ScriptedPerceiver()

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(recursion_depth=0),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert connector.search_calls == [], (
        f"recursion_depth=0 must run 0 connector searches; ran {connector.search_calls}"
    )
    assert matched_block_for(
        report.timeline, source_id="src_a", q_start=0.0, q_end=4.0, r_start=1.0, r_end=5.0
    )
    assert matched_block_for(
        report.timeline, source_id="src_c", q_start=8.0, q_end=12.0, r_start=4.0, r_end=8.0
    )
    assert unattributed_blocks(report.timeline)
    assert STOP_RECURSION_DEPTH_RE.search(report.stop_reason or ""), (
        f"Expected recursion-depth budget stop_reason, got {report.stop_reason!r}"
    )


def test_recursion_depth_one_stops_before_second_hop_followup(three_clip_montage, rich_sources):
    """With recursion_depth=1, Round 1 finds remote_b, then stops before Round 2 can find remote_c."""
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
                    id="lead_hop2",
                    kind="event",
                    value="Harbor Press Briefing Part 2",
                    priority=0.9,
                )
            ]
        return [
            Lead(
                id="lead_hop1",
                kind="on_screen_text",
                value="Pier Seven Crane",
                priority=0.9,
            )
        ]

    perceiver = ScriptedPerceiver(leads_fn=chained_leads)

    report = call_investigate(
        three_clip_montage.video_path,
        local_corpus,
        connectors=[connector],
        perceiver=perceiver,
        skeptic=ScriptedSkeptic(),
        budget=make_budget(recursion_depth=1),
    )

    assert_report_valid(report, montage_path=three_clip_montage.video_path, expected_state="complete")
    assert matched_block_for(
        report.timeline, source_id="remote_b", q_start=4.0, q_end=8.0, r_start=2.0, r_end=6.0
    ), "Round 1 should still recover remote_b under recursion_depth=1"
    assert all(b.source_id != "remote_c" for b in report.timeline.blocks), (
        "recursion_depth=1 must stop before executing Round 2 follow-up lead for remote_c"
    )
    assert any(b.query.start <= 8.6 and b.query.end >= 11.4 for b in unattributed_blocks(report.timeline))
    assert STOP_RECURSION_DEPTH_RE.search(report.stop_reason or ""), (
        f"Expected recursion-depth stop_reason, got {report.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# Negative budget validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("wall_seconds", -0.1),
        ("model_tokens", -1),
        ("youtube_searches", -1),
        ("downloaded_bytes", -100),
        ("recursion_depth", -1),
    ],
)
def test_negative_budget_values_are_rejected(field_name: str, bad_value: float):
    """Negative budget values must raise ValueError rather than acting as unlimited."""
    with pytest.raises(ValueError):
        make_budget(**{field_name: bad_value})
