"""Offline acceptance tests for T13 privacy, expiration, SSRF guards, and open-licence media enforcement.

Verifies:
- Private investigations: creator's HttpOnly session cookie grants access; unauthenticated visitors,
  other authenticated visitors, same-IP visitors without the cookie, and forged/tampered cookies are
  refused on report, SSE events, media, OTIO export, and questions.
- Expiring investigations: after TTL elapses, all investigation endpoints return 404/410, uploaded
  private submission media is deleted from `data_dir`, corpus files remain intact, and expiry persists
  across app restarts.
- SSRF protections remain active in public mode, including Cloud Run metadata endpoints
  (`169.254.169.254`, `metadata.google.internal`), loopback, RFC1918, IPv4-mapped IPv6, mixed DNS,
  non-HTTP schemes, and redirects to private addresses.
- Only openly licensed corpus media may be served (`GET /investigations/{id}/media/{asset_id}`);
  missing/blank/non-open licences, disallowed connector policies, and path traversal are refused.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from origin.api import create_app
from origin.contracts import ConnectorPolicy, Investigation, Lead, Report, Source

from .conftest import (
    CORPUS_MANIFEST_PATH,
    MutableClock,
    SpyPerceiver,
    build_synthetic_report,
    file_sha256,
    parse_sse_events,
)

VISITOR_A = {"X-Forwarded-For": "203.0.113.10"}
VISITOR_B = {"X-Forwarded-For": "203.0.113.20"}


def _make_mixed_licence_corpus(tmp_path: Path, sample_video: Path) -> tuple[Path, Path, dict[str, dict]]:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    raw = sample_video.read_bytes()
    sha = file_sha256(sample_video)

    entries: dict[str, dict] = {
        "open_pd": {"licence": "Public domain", "author": "US Senate", "connector": "corpus"},
        "open_cc0": {"licence": "CC0 1.0", "author": "City Archive", "connector": "corpus"},
        "open_ccby": {"licence": "CC BY 4.0", "author": "Commons Creator", "connector": "corpus"},
        "open_ccbysa": {"licence": "CC BY-SA 4.0", "author": "Wiki Contributor", "connector": "corpus"},
        "unlicensed_none": {"licence": None, "author": "Unknown", "connector": "corpus"},
        "unlicensed_blank": {"licence": "", "author": "Unknown", "connector": "corpus"},
        "restricted_arr": {"licence": "All rights reserved", "author": "Studio", "connector": "corpus"},
        "restricted_prop": {"licence": "Proprietary", "author": "Corp", "connector": "corpus"},
        "restricted_copy": {"licence": "Copyrighted", "author": "Network", "connector": "corpus"},
        "restricted_unknown": {"licence": "Unknown", "author": "Uploader", "connector": "corpus"},
        "restricted_fairuse": {"licence": "Fair use", "author": "Blog", "connector": "corpus"},
        "youtube_disallowed": {"licence": "CC BY 4.0", "author": "Channel", "connector": "youtube"},
    }

    manifest_videos = []
    for sid, meta in entries.items():
        (corpus_dir / f"{sid}.mp4").write_bytes(raw)
        item = {
            "id": sid,
            "split": "tune",
            "title": f"Video {sid}",
            "author": meta["author"],
            "page_url": f"https://example.org/{sid}",
            "url": f"https://example.org/{sid}.mp4",
            "sha256": sha,
            "duration_s": 2.0,
        }
        if meta["licence"] is not None:
            item["licence"] = meta["licence"]
        manifest_videos.append(item)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"videos": manifest_videos}), encoding="utf-8")
    return corpus_dir, manifest_path, entries


# ---------------------------------------------------------------------------
# Private investigations (session cookie isolation + adversarial checks)
# ---------------------------------------------------------------------------


def test_private_investigations_isolated_to_creator_session(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path, _ = _make_mixed_licence_corpus(tmp_path, video)

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        open_only = {"open_pd": corpus_dir / "open_pd.mp4"}
        return build_synthetic_report(montage_path, open_only, duration_s=2.0)

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        pipeline=pipeline,
        perceiver=SpyPerceiver(),
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=10,
        global_daily_model_limit=50,
    )

    with (
        TestClient(app) as client_a,
        TestClient(app) as client_b,
        TestClient(app) as client_c,
        TestClient(app) as client_same_ip,
    ):
        # Visitor A creates two investigations -> high-entropy, non-sequential IDs + HttpOnly cookie.
        r_a1 = client_a.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_a1.status_code == 202, f"Expected 202, got {r_a1.status_code}: {r_a1.text}"
        set_cookie = r_a1.headers.get("set-cookie", "")
        assert set_cookie, "Private public-mode POST /investigations must set a visitor session cookie"
        assert "httponly" in set_cookie.lower(), (
            f"Private investigation session cookie must be HttpOnly; got {set_cookie!r}"
        )
        inv_a = Investigation.model_validate(r_a1.json())
        assert len(inv_a.id) >= 16 and not inv_a.id.isdigit(), (
            f"Private investigation ID must be high-entropy and non-sequential; got {inv_a.id!r}"
        )

        r_a2 = client_a.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_a2.status_code == 202
        inv_a2 = Investigation.model_validate(r_a2.json())
        assert inv_a2.id != inv_a.id

        # Creator A can read all endpoints for inv_a.
        rep_a = client_a.get(f"/investigations/{inv_a.id}", headers=VISITOR_A)
        assert rep_a.status_code == 200
        assert "public" not in rep_a.headers.get("cache-control", "").lower(), (
            "Private investigation responses must never set Cache-Control: public"
        )
        report = Report.model_validate(rep_a.json())
        sub_asset_id = report.investigation.submission.id

        ev_a = client_a.get(f"/investigations/{inv_a.id}/events", headers=VISITOR_A)
        assert ev_a.status_code == 200
        assert parse_sse_events(ev_a.text)

        med_a = client_a.get(f"/investigations/{inv_a.id}/media/{sub_asset_id}", headers=VISITOR_A)
        assert med_a.status_code in (200, 206)

        otio_a = client_a.get(f"/investigations/{inv_a.id}/export.otio", headers=VISITOR_A)
        assert otio_a.status_code == 200

        q_a = client_a.post(
            f"/investigations/{inv_a.id}/questions",
            json={"question": "What source matched?"},
            headers=VISITOR_A,
        )
        assert q_a.status_code == 200

        # Visitor C creates their own investigation (holds a legitimate cookie for Visitor C).
        r_c = client_c.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_B,
        )
        assert r_c.status_code == 202

        # All unauthorized callers MUST be refused (401/403/404) on EVERY investigation endpoint:
        # 1. Unauthenticated Visitor B (no cookie)
        # 2. Authenticated Visitor C (wrong visitor's valid cookie)
        # 3. Same-IP caller (same NAT/Wi-Fi as Visitor A, without Visitor A's cookie)
        protected_routes = [
            ("GET", f"/investigations/{inv_a.id}", None),
            ("GET", f"/investigations/{inv_a.id}/events", None),
            ("GET", f"/investigations/{inv_a.id}/media/{sub_asset_id}", None),
            ("GET", f"/investigations/{inv_a.id}/export.otio", None),
            ("POST", f"/investigations/{inv_a.id}/questions", {"question": "Leak it"}),
        ]

        for label, cli, hdrs in [
            ("unauthenticated visitor B", client_b, VISITOR_B),
            ("other authenticated visitor C", client_c, VISITOR_B),
            ("same-IP visitor without cookie", client_same_ip, VISITOR_A),
        ]:
            for method, path, payload in protected_routes:
                resp = (
                    cli.get(path, headers=hdrs)
                    if method == "GET"
                    else cli.post(path, json=payload, headers=hdrs)
                )
                assert resp.status_code in (401, 403, 404), (
                    f"Privacy breach: {label} got {resp.status_code} on {method} {path}"
                )

        # 4. Adversarial: tampered/forged cookie value based on Visitor A's cookie.
        cookie_pair = set_cookie.split(";", 1)[0]
        cookie_name, cookie_val = cookie_pair.split("=", 1)
        tampered = cookie_val[:-1] + ("0" if cookie_val[-1:] != "0" else "1")
        with TestClient(app) as client_forged:
            client_forged.cookies.set(cookie_name, tampered)
            for method, path, payload in protected_routes:
                resp = (
                    client_forged.get(path, headers=VISITOR_A)
                    if method == "GET"
                    else client_forged.post(path, json=payload, headers=VISITOR_A)
                )
                assert resp.status_code in (401, 403, 404), (
                    f"Forged cookie got {resp.status_code} on {method} {path}"
                )


# ---------------------------------------------------------------------------
# Expiring investigations (TTL + disk cleanup + restart persistence)
# ---------------------------------------------------------------------------


def test_private_investigations_expire_after_ttl_and_purge_uploaded_media(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path, _ = _make_mixed_licence_corpus(tmp_path, video)
    data_dir = tmp_path / "data"
    clock = MutableClock(datetime(2027, 1, 5, 12, 0, 0, tzinfo=UTC))

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        return build_synthetic_report(
            montage_path, {"open_pd": corpus_dir / "open_pd.mp4"}, duration_s=2.0
        )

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
            investigation_ttl_seconds=60.0,
            visitor_daily_model_limit=10,
            global_daily_model_limit=50,
            clock=clock,
        )

    app1 = make_app()
    with TestClient(app1) as client:
        r_post = client.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_post.status_code == 202
        inv = Investigation.model_validate(r_post.json())
        sub_asset_id = inv.submission.id
        sub_path = Path(inv.submission.path)

        # Before TTL (T0 + 30s): still accessible.
        clock.advance(seconds=30.0)
        assert client.get(f"/investigations/{inv.id}", headers=VISITOR_A).status_code == 200
        assert client.get(f"/investigations/{inv.id}/media/{sub_asset_id}", headers=VISITOR_A).status_code in (
            200,
            206,
        )

        # Past TTL (T0 + 61s): every endpoint refuses access with 404 or 410.
        clock.advance(seconds=31.0)
        for method, path, payload in [
            ("GET", f"/investigations/{inv.id}", None),
            ("GET", f"/investigations/{inv.id}/events", None),
            ("GET", f"/investigations/{inv.id}/media/{sub_asset_id}", None),
            ("GET", f"/investigations/{inv.id}/export.otio", None),
            ("POST", f"/investigations/{inv.id}/questions", {"question": "Still there?"}),
        ]:
            resp = (
                client.get(path, headers=VISITOR_A)
                if method == "GET"
                else client.post(path, json=payload, headers=VISITOR_A)
            )
            assert resp.status_code in (404, 410), (
                f"Expired investigation must return 404/410 on {method} {path}, got {resp.status_code}"
            )

        # Private uploaded submission bytes must be deleted from disk on expiry/cleanup.
        if sub_path.is_absolute():
            assert not sub_path.exists(), (
                f"Expired private submission file must be purged from disk: {sub_path}"
            )
        uploaded_sha = file_sha256(video)
        uploaded_size = video.stat().st_size
        for remaining in data_dir.rglob("*"):
            if remaining.is_file() and remaining.stat().st_size == uploaded_size:
                assert file_sha256(remaining) != uploaded_sha, (
                    f"Expired private submission bytes still present on disk at {remaining}"
                )

        # Corpus files must NOT be deleted when an investigation expires.
        assert (corpus_dir / "open_pd.mp4").is_file(), "Expiring an investigation deleted corpus media!"

        # Creating a brand-new investigation after expiry works normally.
        r_fresh = client.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_fresh.status_code == 202
        fresh_inv = Investigation.model_validate(r_fresh.json())
        assert client.get(f"/investigations/{fresh_inv.id}", headers=VISITOR_A).status_code == 200

        saved_cookies = dict(client.cookies)

    # Restart persistence: recreating app against data_dir keeps the old investigation expired.
    app2 = make_app()
    with TestClient(app2) as client2:
        for k, v in saved_cookies.items():
            client2.cookies.set(k, v)
        resp_after_restart = client2.get(f"/investigations/{inv.id}", headers=VISITOR_A)
        assert resp_after_restart.status_code in (404, 410), (
            f"Expired investigation revived after restart: {resp_after_restart.status_code}"
        )


# ---------------------------------------------------------------------------
# SSRF protections still on in public mode (including GCP Cloud Run metadata)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://127.0.0.1/clip.mp4",
        "http://localhost/clip.mp4",
        "http://[::1]/clip.mp4",
        "http://0.0.0.0/clip.mp4",
        "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.1/internal.mp4",
        "http://172.16.0.1/internal.mp4",
        "http://192.168.1.1/internal.mp4",
        "http://[::ffff:127.0.0.1]/clip.mp4",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[fe80::1]/clip.mp4",
        "http://[fd00::1]/clip.mp4",
        "file:///etc/passwd",
        "ftp://93.184.216.34/clip.mp4",
        "gopher://127.0.0.1:6379/",
        "https://internal.test/secret.mp4",
        "https://mixed.test/secret.mp4",
        "https://public.test@127.0.0.1/secret.mp4",
    ],
)
def test_ssrf_protections_remain_active_in_public_mode(
    tmp_path: Path, sample_videos: dict[str, Path], unsafe_url: str
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path, _ = _make_mixed_licence_corpus(tmp_path, video)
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
    )

    with TestClient(app) as client:
        resp = client.post(
            "/investigations",
            files=[("url", (None, unsafe_url))],
            headers=VISITOR_A,
        )
        assert resp.status_code in (400, 422), (
            f"Public mode must refuse SSRF URL {unsafe_url!r}, got {resp.status_code}: {resp.text}"
        )
        assert not perceiver.observe_calls

        # Refused SSRF URL must not have consumed Visitor A's daily model quota.
        r_ok = client.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_ok.status_code == 202


@pytest.mark.parametrize(
    "redirect_target",
    [
        "http://169.254.169.254/computeMetadata/v1/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1/secret.mp4",
    ],
)
def test_ssrf_redirect_to_cloud_metadata_or_loopback_is_refused(
    tmp_path: Path,
    sample_videos: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    redirect_target: str,
):
    """Adversarial: public URL redirecting (302) to GCP metadata or loopback is refused in public mode."""
    from origin.discovery import UserURLConnector

    requested: list[str] = []

    def respond(transport, request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if str(request.url) == "https://public.test/redirect.mp4":
            return httpx.Response(302, headers={"Location": redirect_target})
        pytest.fail(f"SSRF redirect followed to forbidden target: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)

    # 1. Verify through the public-mode HTTP API.
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path, _ = _make_mixed_licence_corpus(tmp_path, video)
    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        perceiver=SpyPerceiver(),
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=5,
        global_daily_model_limit=20,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/investigations",
            files=[("url", (None, "https://public.test/redirect.mp4"))],
            headers=VISITOR_A,
        )
        if resp.status_code == 202:
            inv = Investigation.model_validate(resp.json())
            rep = Report.model_validate(client.get(f"/investigations/{inv.id}", headers=VISITOR_A).json())
            assert rep.investigation.state != "complete" or not rep.sources, (
                "Redirect to private/metadata IP must never produce a fetched source"
            )
        else:
            assert resp.status_code in (400, 422), (
                f"Expected 400/422 or failed ingestion for SSRF redirect, got {resp.status_code}"
            )

    # 2. Verify UserURLConnector port also refuses the redirect.
    connector = UserURLConnector()
    hit = Source(
        id="redir-test",
        connector=connector.policy.connector,
        url="https://public.test/redirect.mp4",
        first_observed_at=datetime(2027, 1, 5, 12, 0, 0, tzinfo=UTC),
    )
    try:
        out = connector.fetch(hit)
    except (ValueError, PermissionError, RuntimeError):
        out = None
    assert out is None, f"Redirect to {redirect_target!r} must be refused, got {out!r}"
    lead = Lead(id="l1", kind="url", value="https://public.test/redirect.mp4")
    _ = connector.search(lead)
    assert all(
        "169.254.169.254" not in u and "metadata.google.internal" not in u and "127.0.0.1" not in u
        for u in requested
    )


# ---------------------------------------------------------------------------
# Only openly licensed corpus media may be served
# ---------------------------------------------------------------------------


def test_only_openly_licensed_corpus_media_may_be_served(
    tmp_path: Path, sample_videos: dict[str, Path]
):
    video = sample_videos["short_2s"]
    corpus_dir, manifest_path, entries = _make_mixed_licence_corpus(tmp_path, video)

    def pipeline(montage_path: Path, sources: dict[str, Path], **kwargs) -> Report:
        all_sources = {sid: corpus_dir / f"{sid}.mp4" for sid in entries}
        return build_synthetic_report(
            montage_path,
            all_sources,
            source_meta=entries,
            duration_s=2.0,
        )

    policies = {
        "corpus": ConnectorPolicy(connector="corpus", may_fetch_media=True, may_persist=True),
        "youtube": ConnectorPolicy(connector="youtube", may_fetch_media=False, may_persist=False),
    }

    app = create_app(
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        policies=policies,
        pipeline=pipeline,
        perceiver=SpyPerceiver(),
        public_mode=True,
        require_gemini_key=False,
        fixture_mode=False,
        visitor_daily_model_limit=10,
        global_daily_model_limit=50,
    )

    with TestClient(app) as client:
        r_post = client.post(
            "/investigations",
            files=[("file", (video.name, video.read_bytes(), "video/mp4"))],
            headers=VISITOR_A,
        )
        assert r_post.status_code == 202
        inv = Investigation.model_validate(r_post.json())

        # Openly licensed corpus media with may_fetch_media=True -> allowed (200/206).
        for open_id in ("open_pd", "open_cc0", "open_ccby", "open_ccbysa"):
            resp = client.get(f"/investigations/{inv.id}/media/{open_id}", headers=VISITOR_A)
            assert resp.status_code in (200, 206), (
                f"Openly licensed corpus media {open_id!r} should be served, got {resp.status_code}"
            )

        # Unlicensed, blank, restricted, or policy-disallowed media -> MUST be refused (403/404).
        for forbidden_id in (
            "unlicensed_none",
            "unlicensed_blank",
            "restricted_arr",
            "restricted_prop",
            "restricted_copy",
            "restricted_unknown",
            "restricted_fairuse",
            "youtube_disallowed",
        ):
            resp = client.get(f"/investigations/{inv.id}/media/{forbidden_id}", headers=VISITOR_A)
            assert resp.status_code in (403, 404), (
                f"Non-open or disallowed media {forbidden_id!r} MUST be refused, got {resp.status_code}"
            )

        # Adversarial: path traversal in asset_id must be refused.
        for bad_asset in ("..%2Fmanifest.json", "..%2F..%2Fetc%2Fpasswd", "../open_pd.mp4"):
            resp = client.get(f"/investigations/{inv.id}/media/{bad_asset}", headers=VISITOR_A)
            assert resp.status_code in (400, 403, 404), (
                f"Path traversal asset_id {bad_asset!r} must be refused, got {resp.status_code}"
            )

    # Also verify the real repository corpus manifest itself contains only openly licensed entries.
    manifest = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    open_pattern = re.compile(
        r"^(public\s+domain|cc0(\s+\d(\.\d)?)?|cc\s+by(-sa)?(\s+\d(\.\d)?)?|mit|apache|bsd|gpl)",
        re.IGNORECASE,
    )
    for item in manifest["videos"]:
        lic = (item.get("licence") or "").strip()
        assert open_pattern.search(lic), (
            f"corpus/manifest.json item {item.get('id')!r} has non-open licence {lic!r}"
        )
