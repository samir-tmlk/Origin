"""Offline acceptance tests for the T11 `demo/` one-command entrypoint, corpus credits, and `web/` wiring.

These tests stay strictly offline (no network, no `npm ci`, no API keys) and verify:
- `demo/` exists with a runnable one-command entrypoint that works without T10 and has valid syntax.
- `corpus/manifest.json` provides openly licensed sources and look-alike distractors for Step 1.
- `web/` wires to the real API, removes the fixture banner only when real data flows (preserving the
  fixture warning for offline/fixture responses), credits each source and licence on screen, and gives
  a judge with no files a one-button corpus demo flow.
"""

from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
from pathlib import Path

from .conftest import CORPUS_MANIFEST_PATH, DEMO_DIR, WEB_DIR


def _web_tsx_sources() -> dict[Path, str]:
    app_dir = WEB_DIR / "app"
    files = sorted(app_dir.rglob("*.tsx"))
    assert files, f"No .tsx files found under {app_dir}"
    return {p: p.read_text(encoding="utf-8") for p in files}


# ---------------------------------------------------------------------------
# `demo/` one-command entrypoint
# ---------------------------------------------------------------------------


def test_demo_directory_has_valid_runnable_one_command_entrypoint():
    """Brief: 'One command in `demo/` starts everything. Use T10 if it has merged; work without it if not.'"""
    assert DEMO_DIR.is_dir(), f"Missing demo/ directory at {DEMO_DIR}"
    entries = [p for p in DEMO_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")]
    assert entries, "demo/ directory is empty"

    shell_scripts = [p for p in entries if p.suffix == ".sh"]
    py_scripts = [p for p in entries if p.suffix == ".py"]
    executables = [p for p in entries if os.access(p, os.X_OK)]

    assert executables or shell_scripts or (DEMO_DIR / "__main__.py").is_file() or py_scripts, (
        f"demo/ must contain a runnable command script or Python entrypoint; found {[p.name for p in entries]}"
    )

    for script in py_scripts:
        py_compile.compile(str(script), doraise=True)

    for script in shell_scripts:
        first_line = script.read_text(encoding="utf-8").splitlines()[:1]
        shell = "bash" if first_line and "bash" in first_line[0] else "sh"
        check = subprocess.run([shell, "-n", str(script)], capture_output=True, text=True, check=False)
        assert check.returncode == 0, f"Syntax error in {script}: {check.stderr}"


def test_demo_does_not_hardcode_fixture_mode_as_the_demo_result():
    """Product rule: demo must run real investigations, never silently serve fixture results."""
    assert DEMO_DIR.is_dir(), f"Missing demo/ directory at {DEMO_DIR}"
    for path in DEMO_DIR.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".sh", ".mjs", ".js", ".ts"}:
            continue
        lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        code = "\n".join(lines)
        assert "tests/fixtures/report.json" not in code, (
            f"{path} must not serve tests/fixtures/report.json as the demo result"
        )


# ---------------------------------------------------------------------------
# Corpus readiness for Step 1 (licences & distractors)
# ---------------------------------------------------------------------------


def test_corpus_manifest_has_licences_credits_and_distractors_for_demo_step_1():
    raw = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    videos = raw["videos"]
    assert len(videos) >= 10, f"Demo corpus should include many distractor videos; found {len(videos)}"
    for item in videos:
        assert item.get("title"), f"Corpus item missing title: {item}"
        assert item.get("licence"), f"Corpus item missing licence: {item}"
        assert item.get("page_url") or item.get("url"), f"Corpus item missing source URL: {item}"
    groups = [item["lookalike_group"] for item in videos if item.get("lookalike_group")]
    assert len(groups) >= 4, "Corpus manifest should contain lookalike distractor groups"


# ---------------------------------------------------------------------------
# Web app: real API wiring, fixture banner discipline, source & licence credits,
# and one-button judge demo
# ---------------------------------------------------------------------------


def test_web_app_credits_each_source_and_licence_on_screen():
    """Brief: 'Credit each source and licence on screen.'"""
    sources = _web_tsx_sources()
    combined = "\n".join(sources.values())
    assert re.search(r"\.licence\b", combined), (
        "Web UI must render each source's `licence` field from the contract (`web/app/contracts.ts`) on screen"
    )
    assert re.search(r"\.(publisher|author)\b", combined), (
        "Web UI must render each source's credit (`publisher`/`author`) on screen"
    )


def test_web_app_preserves_fixture_banner_for_fixture_data_and_hides_it_for_real_data():
    """Brief: 'Wire the web app to the real API and remove the fixture banner only when real data flows.'"""
    sources = _web_tsx_sources()
    combined = "\n".join(sources.values())

    # Must NOT remove the fixture banner unconditionally; must still detect X-Origin-Fixture.
    assert re.search(r"X-Origin-Fixture", combined, re.IGNORECASE), (
        "Web UI must continue checking the X-Origin-Fixture response header"
    )
    assert re.search(r"Fixture data", combined, re.IGNORECASE), (
        "Web UI must keep a visible 'Fixture data' banner when displaying fixture/recorded data"
    )

    # Next.js config must wire real API proxy via ORIGIN_API.
    next_cfg = (WEB_DIR / "next.config.mjs").read_text(encoding="utf-8")
    assert "ORIGIN_API" in next_cfg and "/investigations" in next_cfg, (
        "web/next.config.mjs must proxy /investigations to ORIGIN_API"
    )


def test_web_app_provides_one_button_judge_demo_flow_without_files():
    """Brief: 'A judge with no files presses one button and gets a real investigation ... on media built from the corpus.'"""
    sources = _web_tsx_sources()
    combined = "\n".join(sources.values())

    assert re.search(r"\b(demo|corpus|montage)\b", combined, re.IGNORECASE), (
        "Web UI must expose the corpus/demo montage flow so a judge with no files can run a real investigation"
    )
    # The home/demo flow must allow launching without manually providing a file or URL.
    buttons = re.findall(r"<button\b", combined)
    assert len(buttons) >= 4, (
        "Web UI appears to lack interactive controls for the judge demo flow (one-button run / clip selection / source removal)"
    )
