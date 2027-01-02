# Origin web

Run from `web/` with Node 24 and npm.

```sh
export npm_config_cache="$PWD/.conductor/npm"
npm ci
npm run typecheck
npm run build
npm start
```

By default Investigate opens a recorded ledger. View timeline opens its report.
The URL and file stay local in this mode. The silent landscapes illustrate the
recorded mapping and are not evidence.

Set `ORIGIN_API=http://127.0.0.1:8000` before building and starting, or before
`npm run dev`, to submit to the service instead. The Next.js rewrite proxies
uploads, SSE, report and media requests. The server must allow the requested
media. The fixture API denies media by default. The "Fixture data" banner shows
whenever the recording is displayed or the API marks a response as a fixture.

`demo/start.sh` in the repository root does all of this for the judge demo. Its
server has extra `/demo` routes; without them the page leaves the demo out.

## Refreshing generated files

- Run `npm run generate` after contract changes. This calls the repository
  schema exporter with `../.venv/bin/python` (override with `PYTHON`).
- To update the recording, run the local fixture API on port 18593 and run
  `node record.mjs`. It uploads a dummy file and records the actual SSE
  events and the resulting report.
- Run `../.venv/bin/python preview.py` with FFmpeg on PATH to render the
  illustrative videos for that recording.
