# T13 Public demo deployment
Needs: T11. The rules require a public live app judges can test immediately, up until Jan 16.

Package the app for Google Cloud Run: a `Dockerfile` with FFmpeg, and one script in `deploy/` that a person runs
after `gcloud auth login`. You cannot deploy from the sandbox and must not claim it is deployed.

The URL is public, so: upload size and duration limits, per-visitor and global daily limits on model calls, private
investigations that expire, the SSRF protections still on, the API key from Secret Manager, a maximum instance count.
Only openly licensed corpus media may be served. The page states an 18+ use notice and what is searched.

Read `docs/constraints.md`: serving users in Europe requires a paid Gemini key.

Accept: tests show each limit refusing the request past it; `deploy/README.md` lists every manual step and the
expected cost controls; the deployed service cannot start without a Gemini key.
