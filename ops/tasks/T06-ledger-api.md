# T06 Ledger and API
Wave 2 (can start early) · Needs: T00

- `ports.Ledger` on SQLite, append-only; a function that folds events into a `Report`.
- The endpoints in `docs/architecture.md`, with SSE that resumes from `Last-Event-ID`.
- Media served by byte range only when the connector policy allows it. Size limits on upload.
- A fake pipeline that replays `tests/fixtures/report.json`, marked as fixture in every response.

Accept: replaying events rebuilds an identical report; a dropped stream resumes without loss or duplicates; path traversal on media is refused.
