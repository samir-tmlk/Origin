"""Offline acceptance tests for T13 public limits: upload size, duration, per-visitor & global daily quotas.

Accept criterion: "tests show each limit refusing the request past it."
Covers positive, boundary, negative, and adversarial cases through `origin.api:create_app` and
`origin.contracts.ports` with zero network access and zero real API keys.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from origin.api import create_app
from origin.contracts import EditKind, EditOperation, Interval, Investigation, Report

from .conftest import (
    MutableClock,
    SpyInterpreter,
    SpyPerceiver,
    SpySkeptic,
    build_synthetic_report,
    file_sha256,
)

VISITOR_A = {"X-Forwarded-For": "203.0.113.10"}
VISITOR_B = {"X-Forwarded-For": "203.0.113.20"}
VISITOR_C = {"X-Forwarded-For": "203.0.113.30"}


def _make_open_corpus(tmp_path: Path, sample_video: Path) -> tuple[Path, Path]:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    target = corpus_dir / "src_open.mp4"
    target.write_bytes(sample_video.read_bytes())
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        '{"videos": [{"id": "src_open", "split": "tune", "title": "Open Speech", '
        '"author": "Public Archive", "licence": "Public domain", '
        '"page_url": "https://commons.wikimedia.org/wiki/File:Src_open.mp4", '
        f'"url": "https://upload.wikimedia.org/wikipedia/commons/0/00/Src_open.mp4", '
        f'"sha256": "{file_sha256(target)}", "duration_s": 2.0}}]}}',
        encoding="utf-8",
    )
    return corpus_dir, manifest_path


def _post_video(client: TestClient, video_path: Path, headers: dict[str, str] | None = None):
    return client.post(
        "/investigations",
        files=[("file", (video_path.name, video_path.read_bytes(), "video/mp4"))],
        headers=headers or {},
    )


# ---------------------------------------------------------------------------
# Upload size limit (positive, negative, adversarial)
# ---------------------------------------------------------------------------


def test_upload_size_limit_refuses_past_limit_without_running_pipeline_or_burning_quota(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    video_size = video.stat().st_size
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    perceiver = SpyPerceiver()
    pipeline_calls: list[Path] = []

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        pipeline_calls.append(montage_path)
        return build_synthetic_report(montage_path, sources, duration_s=2.0)

    # Set limit strictly smaller than a padded upload, larger than `video`? Better:
    # make limit slightly above `video` + multipart overhead, then upload a larger payload past it.
    limit_bytes = video_size + 4096
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=perceiver,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        max_upload_bytes=limit_bytes,
        visitor_daily_model_limit=1,
        global_daily_model_limit=10,
    )

    with TestClient(app) as client:
        # Adversarial oversized file past limit -> refused with 413.
        oversized_bytes = b"0" * (limit_bytes + 512)
        r_big = client.post(
            "/investigations",
            files=[("file", ("too_big.mp4", oversized_bytes, "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_big.status_code == 413, (
            f"Expected 413 for upload past max_upload_bytes, got {r_big.status_code}: {r_big.text}"
        )
        assert not pipeline_calls, "Refused oversized upload must never invoke pipeline"
        assert not perceiver.observe_calls, "Refused oversized upload must never invoke model"

        # Adversarial oversized payload smuggled in `claim` field -> also refused with 413.
        r_claim_big = client.post(
            "/investigations",
            files=[
                ("url", (None, "https://93.184.216.34/clip.mp4")),
                ("claim", ("big.txt", b"z" * (limit_bytes + 512))),
            ],
            headers=VISITOR_A,
        )
        assert r_claim_big.status_code == 413

        # Visitor A's valid upload under limit MUST STILL succeed (refused 413s did not burn quota!).
        r_ok = _post_video(client, video, headers=VISITOR_A)
        assert r_ok.status_code == 202, (
            f"Valid upload after refused 413 should succeed (202), got {r_ok.status_code}: {r_ok.text}"
        )
        Investigation.model_validate(r_ok.json())


def test_upload_size_limit_refuses_chunked_streaming_body_without_content_length(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    """Adversarial: omitting Content-Length (Transfer-Encoding: chunked) cannot bypass size limit."""
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        max_upload_bytes=128,
    )

    def chunks():
        yield b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp4\"\r\n\r\n"
        for _ in range(16):
            yield b"A" * 64
        yield b"\r\n--boundary--\r\n"

    with TestClient(app) as client:
        resp = client.post(
            "/investigations",
            content=chunks(),
            headers={**VISITOR_A, "Content-Type": "multipart/form-data; boundary=boundary"},
        )
    assert resp.status_code == 413, (
        f"Chunked upload exceeding max_upload_bytes must return 413, got {resp.status_code}"
    )


# ---------------------------------------------------------------------------
# Upload duration limit (positive, negative, adversarial, default bound)
# ---------------------------------------------------------------------------


def test_upload_duration_limit_refuses_over_limit_and_allows_within_limit(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    short_vid = sample_videos["short_2s"]
    long_vid = sample_videos["long_7s"]
    overrun_vid = sample_videos["audio_overrun"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, short_vid)
    data_dir = tmp_path / "data"

    perceiver = SpyPerceiver()
    pipeline_calls: list[Path] = []

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        pipeline_calls.append(montage_path)
        return build_synthetic_report(montage_path, sources, duration_s=2.0)

    app = create_app(
        data_dir=data_dir,
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=perceiver,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        max_duration_seconds=4.0,
        visitor_daily_model_limit=1,
        global_daily_model_limit=10,
    )

    with TestClient(app) as client:
        # 1. Over-duration video (7s > 4s) -> refused at submission.
        r_long = _post_video(client, long_vid, headers=VISITOR_A)
        assert r_long.status_code in (400, 413, 422), (
            f"Expected 400/413/422 for 7s video past 4s limit, got {r_long.status_code}: {r_long.text}"
        )
        assert not pipeline_calls, "Over-duration video must never reach the pipeline"
        assert not perceiver.observe_calls, "Over-duration video must never invoke models"

        # 2. Adversarial: 2s video track paired with 7s audio track (container duration 7s > 4s) -> refused.
        r_audio = _post_video(client, overrun_vid, headers=VISITOR_A)
        assert r_audio.status_code in (400, 413, 422), (
            f"Expected 400/413/422 for 7s audio overrun past 4s limit, got {r_audio.status_code}: {r_audio.text}"
        )
        assert not pipeline_calls

        # 3. Adversarial: corrupt/non-media bytes pretending to be MP4 -> refused cleanly (never 500).
        r_corrupt = client.post(
            "/investigations",
            files=[("file", ("fake.mp4", b"not-a-valid-video-container" * 20, "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_corrupt.status_code in (400, 415, 422), (
            f"Corrupt media must be refused with 4xx when duration check is active, got {r_corrupt.status_code}"
        )
        assert not pipeline_calls

        # Ensure refused over-duration bytes were not left persisted in data_dir.
        long_sha = file_sha256(long_vid)
        for leftover in data_dir.rglob("*"):
            if leftover.is_file() and leftover.stat().st_size == long_vid.stat().st_size:
                assert file_sha256(leftover) != long_sha, (
                    f"Refused over-duration upload was left on disk at {leftover}"
                )

        # 4. Valid 2s video (<= 4s) still succeeds for Visitor A (refused attempts did not burn quota).
        r_ok = _post_video(client, short_vid, headers=VISITOR_A)
        assert r_ok.status_code == 202, (
            f"Valid 2s video should be accepted (202), got {r_ok.status_code}: {r_ok.text}"
        )
        Investigation.model_validate(r_ok.json())


def test_public_mode_default_enforces_finite_duration_limit(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    """Public mode must enforce a finite default duration limit even when not overridden."""
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, sample_videos["short_2s"])
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
    )
    with TestClient(app) as client:
        # 20-minute (1200s) tiny video (< 1 MB) exceeds any public Cloud Run demo duration cap
        # while staying well below typical upload-size limits.
        long_video = sample_videos["very_long_20m"]
        assert long_video.stat().st_size < 1_000_000
        resp = _post_video(client, long_video, headers=VISITOR_A)
    assert resp.status_code in (400, 413, 422), (
        f"Public mode default must refuse a 20-minute video, got {resp.status_code}: {resp.text}"
    )


# ---------------------------------------------------------------------------
# Per-visitor and global daily limits on model calls
# ---------------------------------------------------------------------------


def test_per_visitor_daily_model_limit_refuses_past_limit_and_isolates_visitors(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    clock = MutableClock(datetime(2027, 1, 5, 10, 0, 0, tzinfo=UTC))
    perceiver = SpyPerceiver()

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        return build_synthetic_report(montage_path, sources, duration_s=2.0)

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=perceiver,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=1,
        global_daily_model_limit=10,
        clock=clock,
    )

    with TestClient(app) as client_a, TestClient(app) as client_b:
        # Visitor A's first request succeeds and consumes daily model budget.
        r_a1 = _post_video(client_a, video, headers=VISITOR_A)
        assert r_a1.status_code == 202, f"Visitor A first request failed: {r_a1.status_code} {r_a1.text}"
        inv_a = Investigation.model_validate(r_a1.json())
        calls_after_a1 = len(perceiver.observe_calls)
        assert calls_after_a1 >= 1, "Expected model port (Perceiver) to be invoked during investigation"

        # Visitor A's second request past per-visitor limit -> refused with 429, model NOT called.
        r_a2 = _post_video(client_a, video, headers=VISITOR_A)
        assert r_a2.status_code == 429, (
            f"Expected 429 when Visitor A exceeds per-visitor daily limit, got {r_a2.status_code}: {r_a2.text}"
        )
        assert len(perceiver.observe_calls) == calls_after_a1, (
            "Refused 429 request must not invoke model ports"
        )

        # Questions endpoint must also respect the per-visitor daily model limit.
        r_aq = client_a.post(
            f"/investigations/{inv_a.id}/questions",
            json={"question": "What changed in this edit?"},
            headers=VISITOR_A,
        )
        assert r_aq.status_code == 429, (
            f"POST /questions past per-visitor daily limit must return 429, got {r_aq.status_code}"
        )

        # Visitor B (different visitor) is NOT blocked by Visitor A's per-visitor limit.
        r_b1 = _post_video(client_b, video, headers=VISITOR_B)
        assert r_b1.status_code == 202, (
            f"Visitor B should still be allowed within global limit, got {r_b1.status_code}: {r_b1.text}"
        )

        # Visitor B's next request past per-visitor limit -> also refused with 429.
        r_b2 = _post_video(client_b, video, headers=VISITOR_B)
        assert r_b2.status_code == 429


def test_global_daily_model_limit_refuses_fresh_visitor_once_exhausted(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    clock = MutableClock(datetime(2027, 1, 5, 10, 0, 0, tzinfo=UTC))
    perceiver = SpyPerceiver()

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        return build_synthetic_report(montage_path, sources, duration_s=2.0)

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=perceiver,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=10,
        global_daily_model_limit=1,
        clock=clock,
    )

    with TestClient(app) as client_a, TestClient(app) as client_b:
        # Visitor A consumes the global daily budget (1).
        r_a1 = _post_video(client_a, video, headers=VISITOR_A)
        assert r_a1.status_code == 202
        inv_a = Investigation.model_validate(r_a1.json())
        calls_after_a1 = len(perceiver.observe_calls)

        # Brand-new Visitor B (0 personal calls, well below per-visitor limit 10) -> refused with 429!
        r_b1 = _post_video(client_b, video, headers=VISITOR_B)
        assert r_b1.status_code == 429, (
            f"Expected 429 when global daily limit is exhausted, got {r_b1.status_code}: {r_b1.text}"
        )
        assert len(perceiver.observe_calls) == calls_after_a1

        # Questions endpoint also refused when global daily limit is exhausted.
        r_aq = client_a.post(
            f"/investigations/{inv_a.id}/questions",
            json={"question": "Summarize the timeline."},
            headers=VISITOR_A,
        )
        assert r_aq.status_code == 429


def test_model_call_budget_caps_multi_call_investigation_in_flight(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    """A single investigation with many edits cannot exceed the daily model-call cap."""
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    perceiver = SpyPerceiver()
    interpreter = SpyInterpreter()
    skeptic = SpySkeptic()

    # Build a report with 5 edit operations (which would normally trigger many interpreter+skeptic calls).
    many_edits = [
        EditOperation(
            kind=EditKind.SPEED,
            query=Interval(start=0.0, end=0.3 + i * 0.3),
            source_id="src_open",
            reference=Interval(start=0.0, end=0.3 + i * 0.3),
            evidence_ids=["ev-align-1"],
        )
        for i in range(5)
    ]

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        return build_synthetic_report(montage_path, sources, duration_s=2.0, edits=many_edits)

    cap = 2
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=cap,
        global_daily_model_limit=10,
    )

    with TestClient(app) as client:
        r1 = _post_video(client, video, headers=VISITOR_A)
        assert r1.status_code == 202
        total_model_calls = (
            len(perceiver.observe_calls) + len(interpreter.calls) + len(skeptic.calls)
        )
        assert total_model_calls <= cap, (
            f"Daily model-call limit ({cap}) was exceeded inside one investigation: "
            f"perceiver={len(perceiver.observe_calls)}, interpreter={len(interpreter.calls)}, "
            f"skeptic={len(skeptic.calls)}"
        )

        # After hitting the cap, the next request is refused with 429.
        r2 = _post_video(client, video, headers=VISITOR_A)
        assert r2.status_code == 429


def test_daily_limits_reset_next_utc_day_persist_across_restart_and_resist_xff_spoofing(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path = _make_open_corpus(tmp_path, video)
    data_dir = tmp_path / "data"
    clock = MutableClock(datetime(2027, 1, 5, 23, 50, 0, tzinfo=UTC))

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        return build_synthetic_report(montage_path, sources, duration_s=2.0)

    def make_app():
        return create_app(
            data_dir=data_dir,
            corpus_dir=corpus_dir,
            manifest_path=manifest_path,
            pipeline=pipeline,
            perceiver=SpyPerceiver(),
            public_mode=True,
            require_gemini_key=False,
            fixture_mode=False,
            visitor_daily_model_limit=1,
            global_daily_model_limit=2,
            clock=clock,
        )

    app1 = make_app()
    with TestClient(app1) as client_a:
        assert _post_video(client_a, video, headers=VISITOR_A).status_code == 202
        assert _post_video(client_a, video, headers=VISITOR_A).status_code == 429

        # Adversarial: client prepends fake IPs before Cloud Run's appended client IP (203.0.113.10).
        spoofed_1 = {"X-Forwarded-For": "198.51.100.77, 203.0.113.10"}
        spoofed_2 = {"X-Forwarded-For": "192.0.2.55, 198.51.100.77, 203.0.113.10"}
        assert _post_video(client_a, video, headers=spoofed_1).status_code == 429, (
            "Prepending a fake IP to X-Forwarded-For must NOT bypass per-visitor daily limit"
        )
        assert _post_video(client_a, video, headers=spoofed_2).status_code == 429

    # Persistence: recreating app against the same data_dir on the same UTC day keeps the limit active.
    app2 = make_app()
    with TestClient(app2) as client_a2, TestClient(app2) as client_b2:
        assert _post_video(client_a2, video, headers=VISITOR_A).status_code == 429, (
            "Per-visitor daily count must persist across container restarts on the same UTC day"
        )
        # Global limit is 2, so Visitor B gets 1, exhausting global limit (2/2).
        assert _post_video(client_b2, video, headers=VISITOR_B).status_code == 202
        assert _post_video(client_b2, video, headers=VISITOR_C).status_code == 429

    # Daily reset: advance clock across UTC midnight (2027-01-06T00:05:00Z) -> quotas reset.
    clock.advance(seconds=15 * 60)
    assert clock().date() > datetime(2027, 1, 5, tzinfo=UTC).date()
    with TestClient(app2) as client_a3, TestClient(app2) as client_c3:
        assert _post_video(client_a3, video, headers=VISITOR_A).status_code == 202, (
            "Per-visitor daily limit should reset on the next UTC day"
        )
        assert _post_video(client_c3, video, headers=VISITOR_C).status_code == 202, (
            "Global daily limit should reset on the next UTC day"
        )
