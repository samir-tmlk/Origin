# Origin

**Every video has a story. Find the original.**

Submit an edited video. Origin traces its parts to indexed sources, shows what was cut or changed, and cites the
evidence. Parts it cannot find read **unattributed**.

Built for the Gemini API New Year Virtual Hackathon. Focus area: Communities and daily life. There is no public
deployment yet.

## What works

- Matching by sound and picture against a local collection, including mirrored and re-timed clips.
- A timeline of the whole submission: removed passages, reordering, speed, mirroring, crops and replaced sound.
- Gemini explains what removals, reorders and replaced sound change, and checks subtitles against speech. A second
  Gemini role tries to refute each explanation.
- A web app with side-by-side compare, timeline, evidence and OpenTimelineIO export.
- A judge demo: build a montage from openly licensed videos, investigate it, remove a source and search again.

## What does not

- The web app searches only its local collection, not the Internet.
- Searching Wikimedia Commons, the Internet Archive and YouTube for missing parts works only from the command line
  (`python -m origin.orchestrator investigate`). The web app does not use it.
- A `claim` sent with a video is accepted but not checked. Questions about a report are not answered by a model.
- Cropped and captioned parts are usually missed (see below).

## Run the demo

Needs `uv`, Node 24 with npm, and FFmpeg.

```sh
cp -n .env.example .env   # then set GEMINI_API_KEY in .env
demo/start.sh
```

Open http://127.0.0.1:3000. The first start downloads about 260 MB of video and builds the web app. Without a key,
edits are measured but not explained. More in [demo/README.md](demo/README.md).

For users in the EEA, Switzerland or the UK, the Gemini API terms require a paid key.

## Other commands

```sh
uv sync
uv run pytest -q                                    # more than ten minutes
uv run ruff check .
uv run python corpus/fetch.py                       # all 34 videos, about 0.75 GB
uv run python -m eval.score --split gate --json     # the benchmark; needs the videos
uv run python -m origin.orchestrator decompile video.mp4
```

`decompile` searches every video in `$ORIGIN_DATA_DIR/corpus` (default `data/corpus`). It currently stops if that
folder holds `obama-weekly-2013-07-20`, which the full download includes, because the file reads as truncated.

## Measured

Gate split: 20 generated montages from 10 videos, run without any model. This split was also used during
development, so read these as development results. Details in [eval/results.md](eval/results.md).

| Metric | Result |
| --- | ---: |
| Segments wrongly given a source when theirs was withheld | 1 of 39 |
| Mean segment precision | 0.57 |
| Mean segment recall | 0.35 |
| Mean segment F1 | 0.42 |
| Median error in cut positions | 0.012 s |

## Built during the event

The first commit is dated 1 January 2027. Written for this project: the engine (`src/origin/`), the web app (`web/`),
the demo, the deployment files, the benchmark and corpus tools (`eval/`, `corpus/`), the tests, and the build runner
(`ops/`).

The code and tests were written by AI agents run by that runner: Claude Code (Claude Opus 5.6 and Sonnet 5.6), OpenAI
Codex CLI (GPT-6.3 Astra) and Google Antigravity CLI (Gemini 4 Neon).

## Third-party

| What | Used for |
|---|---|
| Gemini API (`gemini-helium`, set in `.env`) through `google-genai` | Watching, explaining and challenging |
| FFmpeg, OpenCV, PySceneDetect, pdqhash, NumPy, SciPy, Pillow | Media and fingerprinting |
| FastAPI, Uvicorn, Pydantic, python-multipart, HTTPX, OpenTimelineIO | Service, data and export |
| Next.js, React, TypeScript, Lucide, json-schema-to-typescript | Web app |
| uv, pytest, Ruff | Development |
| 34 public-domain and CC0 videos from Wikimedia Commons and the Internet Archive | Corpus and benchmark |

The videos are not in this repository. [corpus/manifest.json](corpus/manifest.json) gives each one's page, author and
licence as stated there; nobody has checked those claims independently. The public demo is set up to use 13 of them.

## Read

| Document | For |
|---|---|
| [docs/product.md](docs/product.md) | The idea, scope and evaluation (includes plans not yet built) |
| [docs/architecture.md](docs/architecture.md) | Components and trust rules (includes plans not yet built) |
| [docs/constraints.md](docs/constraints.md) | Platform and API limits, with sources |
| [deploy/README.md](deploy/README.md) | Deploying the public demo |
| [ops/ORCHESTRATION.md](ops/ORCHESTRATION.md) | The autonomous multi-agent build |
| [submission/](submission/) | Hackathon submission texts and checklist |
