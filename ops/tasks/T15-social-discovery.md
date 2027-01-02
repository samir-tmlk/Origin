# T15 Social context discovery
Wave 4 · Needs: T10

Add two `ports.Connector` implementations in `src/origin/discovery/` so Origin can trace social media clips back to YouTube shows and open-web publications even when titles and descriptions do not match:

1. **`FilmotConnector`** (global YouTube subtitle/quote search):
   - Inherits `BaseConnector` with `ConnectorPolicy(connector="filmot", may_fetch_media=False, may_persist=False, daily_quota=100)`.
   - Reads `FILMOT_API_KEY` (or explicit `api_key` argument), raising `ValueError` if missing, matching `YouTubeConnector`.
   - Responds to `Lead(kind="speech_quote")`; ignores unrelated lead kinds by returning `[]`.
   - Queries Filmot's subtitle search endpoint (`getsubtitlesearch`) for the spoken quote, parses matching YouTube video IDs and matched timestamps (`start`), and returns `Source` objects whose `url` includes the matched timestamp (`https://www.youtube.com/watch?v=<id>&t=<int_seconds>s`), with `published_at_basis="filmot_api"` when a date is present.
   - `fetch()` always returns `None` (no YouTube downloads; see `docs/constraints.md`).

2. **`CloudVisionFrameConnector`** (visual reverse frame search via Google Cloud Vision Web Detection):
   - Inherits `BaseConnector` with `ConnectorPolicy(connector="cloud_vision", may_fetch_media=False, may_persist=False, daily_quota=30)`.
   - Reads `GOOGLE_VISION_API_KEY` (or explicit `api_key` argument) and an explicit allowed `media_root: Path` (so only keyframes inside that directory can be read). Raises `ValueError` if the key is missing.
   - Responds to `Lead(kind="keyframe")` where `lead.value` is a path to an image file (`.jpg`, `.jpeg`, `.png`, `.webp`) inside `media_root` (rejecting symlinks, path traversal, non-image files, or files over 4 MB before reading). Ignores unrelated lead kinds by returning `[]`.
   - Sends base64 image bytes to `https://vision.googleapis.com/v1/images:annotate` requesting `WEB_DETECTION` (never Gemini Search Grounding).
   - Returns `Source` objects from `pagesWithMatchingImages` (and `fullMatchingImages` / `partialMatchingImages` URLs only if public HTTP/HTTPS, skipping private/blocked addresses), with `published_at_basis=None` and `licence=None`.
   - `fetch()` always returns `None`.

- Read `docs/constraints.md`. Enforce quotas and SSRF checks in `BaseConnector` / `_http.py`; never log or leak API keys.
- Export both connectors from `origin.discovery`.

Accept: offline unit tests on labelled fixture HTTP responses verify quote-to-YouTube-timestamp parsing, keyframe web detection parsing, quota refusal before any HTTP call, missing-key refusal, `fetch()` returning `None`, and path-traversal/oversized-frame rejection.
