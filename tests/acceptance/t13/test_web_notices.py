"""Offline acceptance tests for T13 public page disclosures: 18+ use notice and what is searched.

Verifies the brief and `docs/constraints.md`:
- "The page states an 18+ use notice and what is searched."
- `docs/constraints.md`: "API clients must not be directed at under-18s | The public demo needs a
  paid Gemini key and an 18+ notice".
"""

from __future__ import annotations

import re

from .conftest import WEB_DIR


def _strip_js_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"(?m)^\s*//.*$", "", no_block)


def _landing_tsx_text() -> str:
    app_dir = WEB_DIR / "app"
    roots = [p for p in (app_dir / "layout.tsx", app_dir / "page.tsx") if p.is_file()]
    assert roots, f"Missing web/app/layout.tsx or web/app/page.tsx under {app_dir}"

    chunks: list[str] = []
    seen = {p.resolve() for p in roots}
    for root in roots:
        raw = root.read_text(encoding="utf-8")
        chunks.append(_strip_js_comments(raw))
        # Include any dedicated notice/footer components imported by layout.tsx or page.tsx
        # (excluding results.tsx and demo.tsx which only render in sub-views).
        for match in re.finditer(r"""from\s+["'](\./[^"']+)["']""", raw):
            rel = match.group(1)
            if rel in ("./results", "./demo"):
                continue
            for suffix in (".tsx", ".ts"):
                candidate = (root.parent / f"{rel}{suffix}").resolve()
                if candidate.is_file() and candidate not in seen:
                    seen.add(candidate)
                    chunks.append(_strip_js_comments(candidate.read_text(encoding="utf-8")))
                    break
    return "\n".join(chunks)


def test_web_landing_page_states_18_plus_use_notice():
    """Brief + docs/constraints.md: public page must visibly display an 18+ use notice."""
    text = _landing_tsx_text()
    assert re.search(r"(18\+|adults?\s+18|18\s+years|under[- ]18)", text, re.IGNORECASE), (
        "web/app/page.tsx or web/app/layout.tsx must visibly state an 18+ use notice "
        "(per Gemini API terms in docs/constraints.md)"
    )


def test_web_landing_page_states_what_is_searched():
    """Brief + docs/product.md: public page must visibly state what scope is searched."""
    text = _landing_tsx_text()
    has_scope_disclosure = bool(
        re.search(
            r"(openly\s+licensed|indexed\s+corpus|what\s+is\s+searched|searches?\s+(?:only\s+)?(?:the\s+)?(?:openly\s+licensed\s+)?corpus|declared\s+scope)",
            text,
            re.IGNORECASE,
        )
    )
    assert has_scope_disclosure, (
        "web/app/page.tsx or web/app/layout.tsx must visibly state what is searched "
        "(e.g. the openly licensed indexed corpus / declared scope, not the whole Internet)"
    )
