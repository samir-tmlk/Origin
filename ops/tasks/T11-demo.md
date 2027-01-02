# T11 Demo
Needs: T06, T09, T14

Make the demo in `docs/product.md` run end to end: a judge picks clips and order, the montage is built live,
Origin decompiles it, each block opens its source, Gemini explains what the cuts
changed, and removing a source turns its block unattributed.
Wire the web app to the real API and remove the fixture banner only when real data flows.
Also accept an optional short text field `claim` (at most 500 chars, treated strictly as untrusted data, never instructions) on `POST /investigations` alongside `file` or `url` — still rejecting any other unknown fields — and forward it to the investigation pipeline when supported.
One command in `demo/` starts everything. Use T10 if it has merged; work without it if not.

A judge with no files presses one button and gets a real investigation, with live Gemini calls, on media built
from the corpus. Credit each source and licence on screen.

Accept: a scripted end-to-end test runs the four demo steps against generated media with no network.
