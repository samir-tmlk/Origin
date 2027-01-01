# T09 Web app
Wave 2 (can start early) · Needs: T00

Next.js in `web/`. Types generated from `python ops/export_schema.py`; do not hand-write them.
Build against the fixture report until the API lands, and show a visible "fixture data" banner while doing so.

1. Home: URL or file, one Investigate button.
2. Live view: only what ledger events report.
3. Timeline: submission track over source tracks; unattributed is visibly distinct.
4. Compare: two players, synchronized through the block mapping.
5. Evidence drawer on every claim, showing tier and searched scope.

This is a search engine and decompiler, **not a dashboard** (a disqualifying pattern): one input, then the
decompiled video. No invented progress bars or percentages. Keyboard usable; status never by colour alone.

Accept: production build and type check pass; the fixture report renders all five.

Sandbox: the home folder is not writable, so run npm with `--cache "$PWD/.conductor/npm"`. Commit `package-lock.json`.
