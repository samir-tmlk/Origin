# Architecture

## Shape

One Python service, one web app, one database file. No queue broker, graph database or agent framework until a measurement calls for one.

| Part | Choice | Move on when |
|---|---|---|
| Backend | Python 3.12, FastAPI, a worker in the same codebase | — |
| Media | FFmpeg, shot detection (PySceneDetect first) | Boundary error is too high: try TransNetV2 |
| Visual fingerprint | Perceptual hash per sampled frame, mirrored query for flips, local-feature check for crops | Recall is low on crops and overlays: try SSCD embeddings |
| Audio fingerprint | Spectral-peak landmark hashes (matches short excerpts) | — |
| Alignment | Offset voting across candidate speeds, then boundary refinement | Many short segments fail: add a temporal network |
| Storage | SQLite ledger, in-memory vector search, files on disk | Concurrent users or a large corpus: Postgres with pgvector |
| Models | `google-genai` SDK, structured output | — |
| Web | Next.js, Server-Sent Events for progress | — |

## Data flow

```mermaid
flowchart LR
  S[Submission] --> M[media: shots, frames, audio]
  M --> F[fingerprint: hashes and index]
  M --> P[perception: Gemini observations]
  P --> H[hypotheses and leads]
  H --> D[discovery: connectors]
  D --> F
  F --> A[align: correspondences]
  A --> R[align: timeline, gaps, edits]
  R --> K[perception: skeptic]
  K --> L[(ledger)]
  L --> API[api] --> W[web]
  L --> H
```

## Who decides what

The orchestrator is plain code. There are four model roles and everything else is deterministic.

| Role | Input | Output | Cannot |
|---|---|---|---|
| Perceiver | Submission or candidate video | Timestamped observations: speech, on-screen text, places, events | Declare a source |
| Investigator | Ledger summary, open hypotheses, remaining budget | Next tool calls from a fixed list | Write findings |
| Skeptic | One proposed finding and its evidence | Upheld, downgraded or rejected, with reason | Raise a status |
| Assistant | User question and ledger | Answer citing evidence IDs, or a request to investigate | Change evidence |

## The investigation loop

1. Perceive the submission; split into shots; fingerprint.
2. Match against the local index.
3. For each unattributed interval, create hypotheses and leads (quoted speech, visible text, named event).
4. Rank leads by expected value over cost. Run the best ones through connectors.
5. For each new candidate: fetch if its policy allows (`measured`), otherwise let Gemini watch it (`observed`) or keep its metadata (`reported`).
6. Align, reconstruct, let the Skeptic challenge, append to the ledger.
7. A confirmed source is a new lead: its neighbours, earlier uploads, longer versions.
8. Stop when every interval is attributed, the budget is spent, or two rounds add nothing. Report which.

Budgets per investigation: wall time, model tokens, YouTube searches, downloaded bytes, recursion depth.

## Ledger and invariants

The ledger is append-only. Each entry is also a progress event, so the live view can only show things that happened. Corrections append a new entry that supersedes the old one.

Enforced by `origin.contracts`, not by prompts:

- A finding has at least one evidence item.
- `measured` evidence cannot be produced by a model.
- A timeline covers the whole submission; gaps are explicit `unattributed` blocks.
- A directed provenance edge cites evidence for its direction.

## Connector policy

Each connector declares what Origin may do with its results (`may_fetch_media`, `may_persist`, daily quota). The orchestrator reads the policy; connectors cannot be bypassed. See [constraints](constraints.md).

## API

| Method and path | Returns |
|---|---|
| `POST /investigations` (file or URL) | `Investigation` |
| `GET /investigations/{id}` | `Report` |
| `GET /investigations/{id}/events` | SSE stream of `LedgerEvent` |
| `GET /investigations/{id}/media/{asset_id}` | Byte-range media, only where policy allows |
| `GET /investigations/{id}/export.otio` | Timeline |
| `POST /investigations/{id}/questions` | Cited answer |

## Security

- Speech, on-screen text, pages and metadata are data, never instructions. The Investigator can only call listed tools with validated arguments.
- URL fetching refuses private and link-local addresses, including after redirects.
- FFmpeg runs with a protocol allow-list, size and duration limits and a timeout.
- Submissions are private by default and deletable with their derived data.

## Known failure modes

| Failure | Response |
|---|---|
| Source not in scope | `unattributed`, with the searched scope listed |
| Static or repetitive footage matches many places | Require audio agreement or longer spans; list the alternatives |
| Heavy overlays or picture-in-picture | Region proposals later; report low coverage now |
| Common music matches unrelated videos | Audio alone never attributes the picture |
| A model or connector fails | Record the failure; return a partial report |
