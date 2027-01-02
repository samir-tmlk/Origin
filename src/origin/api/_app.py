"""Routes. Every answer is built from ledger events; nothing is held in memory between requests."""

import asyncio
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders, UploadFile

from origin.contracts import ConnectorPolicy, Investigation, LedgerEvent, Report, ports
from origin.ledger import FIXTURE_DIGEST, Ledger, fold_report

from . import _counts, _fixture, _media, _otio, _public, _run
from ._guards import LimitBody, check_public_url

DEFAULT_MAX_UPLOAD = 200 * 1024 * 1024
MAX_CLAIM = 500  # characters
HEARTBEAT = 10.0  # seconds; proxies drop a stream that stays silent for too long

# What a public app allows unless it is told otherwise.
PUBLIC_UPLOAD = 30 * 1024 * 1024  # Cloud Run refuses requests over 32 MiB before they get here
PUBLIC_DURATION = 180.0  # seconds
PUBLIC_VISITOR_CALLS = 60  # a day
PUBLIC_GLOBAL_CALLS = 400  # a day
PUBLIC_TTL = 24 * 3600.0  # seconds
PUBLIC_STORED = 1024**3  # bytes of uploads kept: on Cloud Run, files take up memory
PUBLIC_DECODING = 120.0  # seconds
PUBLIC_INTAKE = 3
PUBLIC_WAITING = 8

_TERMINAL = ("complete", "partial", "failed")
_EVENT_ID = re.compile(r"[0-9]{1,18}")


class Question(BaseModel):
    question: str = Field(max_length=2000)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Answer(BaseModel):
    answer: str
    evidence_ids: list[str]


class _MarkFixture:
    """Label responses that come from the fake pipeline with `X-Origin-Fixture: true`.

    A route that loads an investigation says whether that one is a fixture; other responses
    follow the mode of the app.
    """

    def __init__(self, app, default: bool):
        self.app = app
        self.default = default

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        state = scope.setdefault("state", {})

        async def labelled(message):
            if message["type"] == "http.response.start" and state.get("fixture", self.default):
                MutableHeaders(scope=message)["X-Origin-Fixture"] = "true"
            await send(message)

        await self.app(scope, receive, labelled)


def _is_fixture(events: list[LedgerEvent]) -> bool:
    """Marked by the fake pipeline, or about the recorded submission, which the fold makes allowance for."""
    return any(
        e.payload.get("fixture") is True
        or e.payload.get("investigation", {}).get("submission", {}).get("sha256") == FIXTURE_DIGEST
        for e in events
        if e.kind == "stage"
    )


def _latest_state(events: list[LedgerEvent], state: str | None = None) -> str | None:
    """The state the run last declared. Unlike a folded report, a mid-run failure does not end it."""
    for event in events:
        if event.kind == "stage":
            state = event.payload.get("investigation", {}).get("state", state)
            state = event.payload.get("state", state)
    return state


def _answer(report: Report, fixture: bool) -> Answer:
    """No assistant model is wired in yet, so say so and list what is recorded, with its evidence."""
    lines = ["FIXTURE replay, not a real result."] if fixture else []
    lines.append("No assistant is available, so your question was not interpreted.")
    cited: list[str] = []
    if report.findings:
        lines.append("Recorded findings:")
        for finding in report.findings:
            label = "[Interpretation by a model, not a measurement] " if finding.interpretation else ""
            statement = " ".join(finding.statement.split())  # a line break must not shed the label
            lines.append(f"- {label}{statement} ({finding.status.value})")
            cited += finding.evidence_ids
    if report.timeline and report.timeline.edits:
        lines.append("Detected edits: " + ", ".join(e.kind.value for e in report.timeline.edits) + ".")
        for edit in report.timeline.edits:
            cited += edit.evidence_ids
    if not cited:
        lines.append("No findings or edits with evidence have been recorded.")
    return Answer(answer="\n".join(lines), evidence_ids=list(dict.fromkeys(cited)))


def _is_set(variable: str) -> bool:
    return bool(os.environ.get(variable, "").strip())


def _daily(variable: str, default: int) -> int:
    """A daily limit that the operator of a public app can change without a new build."""
    if not _is_set(variable):
        return default
    value = os.environ[variable].strip()
    if not re.fullmatch(r"[0-9]{1,9}", value):
        raise ValueError(f"{variable} must be a whole number")
    return int(value)


def _quota_roles(roles: dict[str, object]) -> dict[str, object]:
    """Identify Gemini roles, including the defaults, for a quota check at generation time."""
    from origin.orchestrator import GEMINI_SETTINGS

    if not roles and not all(map(_is_set, GEMINI_SETTINGS)):
        return {}  # then the pipeline asks no model either
    from origin.perception import GeminiInterpreter, GeminiPerceiver, GeminiSkeptic

    classes = (GeminiPerceiver, GeminiInterpreter, GeminiSkeptic)
    if not roles:
        roles = {"perceiver": GeminiPerceiver(), "interpreter": GeminiInterpreter(), "skeptic": GeminiSkeptic()}
    return {name: _public.Gemini(role) if isinstance(role, classes) else role for name, role in roles.items()}


def create_app(
    *,
    data_dir: Path | str | None = None,
    ledger: ports.Ledger | None = None,
    media_dir: Path | str | None = None,
    policies: Mapping[str, ConnectorPolicy] | None = None,
    max_upload_bytes: int | None = None,
    fixture_mode: bool = True,
    sse_idle_seconds: float = 2.0,
    corpus_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    pipeline: _run.Pipeline | None = None,
    perceiver: ports.Perceiver | None = None,
    interpreter: ports.Interpreter | None = None,
    skeptic: ports.Skeptic | None = None,
    public_mode: bool | None = None,
    require_gemini_key: bool | None = None,
    max_duration_seconds: float | None = None,
    visitor_daily_model_limit: int | None = None,
    global_daily_model_limit: int | None = None,
    investigation_ttl_seconds: float | None = None,
    private_investigations: bool | None = None,
    open_licence_only: bool | None = None,
    quota_dir: Path | str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """`fixture_mode` replays a recorded report for every submission. Without it, submissions are
    investigated if there is a `corpus_dir` or a `pipeline`, and refused if there is neither.

    `corpus_dir` is read again for every run. `manifest_path` limits it to the files listed there and
    supplies their credits. `pipeline` is called as `pipeline(file, sources)`, by default
    `origin.orchestrator.decompile`, with the model roles given here and, if it takes one, the `claim`.

    `media_dir` holds source media as files named by asset id. It must not be a symlink itself: then
    nothing in it is served. Media is served only for connectors listed in `policies` (the user's
    upload counts as connector "submission"). By default that is none, except that real investigations
    serve the submission and the local corpus.

    `public_mode` is for an app that strangers can reach. By default it is on if $ORIGIN_PUBLIC_MODE is
    set to anything but 0. It switches on the following, each of which can also be given separately:

    - `require_gemini_key`: without GEMINI_API_KEY there is no app.
    - `max_upload_bytes` and `max_duration_seconds` for a submission, whether uploaded or fetched.
    - `visitor_daily_model_limit` and `global_daily_model_limit`: model calls per UTC day, by default from
      $ORIGIN_VISITOR_DAILY_MODEL_CALLS and $ORIGIN_GLOBAL_DAILY_MODEL_CALLS. They are counted in
      `quota_dir`, by default the Cloud Storage bucket $ORIGIN_QUOTA_BUCKET, the folder $ORIGIN_QUOTA_DIR
      or else `data_dir`. Instances on several machines need the bucket to share their counts. A `pipeline`
      of your own is counted only for the calls it makes through the roles it is given.
    - `private_investigations`: only the browser that submitted a video can open its investigation.
    - `investigation_ttl_seconds`: after this, an investigation is deleted with its upload. In public mode
      the oldest may be deleted earlier, to make room.
    - `open_licence_only`: corpus files without an open licence in the manifest are not searched or served.

    Visitors are told apart by the last address in X-Forwarded-For. That is right directly behind Cloud
    Run, which adds it. Elsewhere, check what the proxy does.
    """
    public = _is_set("ORIGIN_PUBLIC_MODE") and os.environ["ORIGIN_PUBLIC_MODE"].strip() != "0"
    public = public if public_mode is None else public_mode
    if (public if require_gemini_key is None else require_gemini_key) and not _is_set("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set, and this app must not run without a Gemini key")
    if public and fixture_mode:
        raise ValueError("a public app must not replay a recording as if it were an investigation")
    private = public if private_investigations is None else private_investigations
    open_only = public if open_licence_only is None else open_licence_only
    clock = clock or (lambda: datetime.now(UTC))
    if public:
        if max_upload_bytes is None:
            max_upload_bytes = PUBLIC_UPLOAD
        if max_duration_seconds is None:
            max_duration_seconds = PUBLIC_DURATION
        if visitor_daily_model_limit is None:
            visitor_daily_model_limit = _daily("ORIGIN_VISITOR_DAILY_MODEL_CALLS", PUBLIC_VISITOR_CALLS)
        if global_daily_model_limit is None:
            global_daily_model_limit = _daily("ORIGIN_GLOBAL_DAILY_MODEL_CALLS", PUBLIC_GLOBAL_CALLS)
        if investigation_ttl_seconds is None:
            investigation_ttl_seconds = PUBLIC_TTL
    limits = _run.Limits(
        upload_bytes=max_upload_bytes,
        duration=max_duration_seconds,
        decoding=PUBLIC_DECODING if public else None,
        intake=PUBLIC_INTAKE if public else None,
        waiting=PUBLIC_WAITING if public else None,
    )

    data_dir = Path(data_dir or os.environ.get("ORIGIN_DATA_DIR") or "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    media_dir = Path(media_dir) if media_dir else data_dir / "media"
    own = None
    if private or investigation_ttl_seconds is not None:
        if ledger is not None or fixture_mode:
            raise ValueError("private and expiring investigations need a ledger that can delete them")
        own = ledger = _public.PrivateLedger(
            data_dir, clock, investigation_ttl_seconds, private, PUBLIC_STORED if public else None
        )
    ledger = ledger or Ledger(data_dir / "ledger.sqlite")
    quota = None
    if visitor_daily_model_limit is not None or global_daily_model_limit is not None:
        counts = _counts.counts_in("model-calls.json", data_dir, quota_dir)
        quota = _public.Quota(counts, clock, visitor_daily_model_limit, global_daily_model_limit)
    corpus = investigations = None
    if corpus_dir is not None or pipeline is not None:
        if fixture_mode:
            raise ValueError("fixture_mode replays a recording; it cannot be combined with a real pipeline")
        given = {"perceiver": perceiver, "interpreter": interpreter, "skeptic": skeptic}
        roles = {name: role for name, role in given.items() if role is not None}
        if quota is not None and (pipeline is None or roles):
            roles = _quota_roles(roles)
        corpus = _run.Corpus(corpus_dir, manifest_path, open_only) if corpus_dir is not None else None
        investigations = _run.Investigations(
            ledger, data_dir, pipeline, corpus, roles, limits, quota, clock
        )
        if policies is None:
            policies = {
                name: ConnectorPolicy(connector=name, may_fetch_media=True, may_persist=True)
                for name in (_media.SUBMISSION_CONNECTOR, "local")
            }
    policies = dict(policies or {})
    max_upload = DEFAULT_MAX_UPLOAD if max_upload_bytes is None else max_upload_bytes
    recorded = _fixture.load() if fixture_mode else None

    app = FastAPI(title="Origin")
    app.state.investigations = investigations  # the demo starts its runs through this too
    app.state.public = public
    if own is not None or quota is not None:
        app.add_middleware(_public.Identify, sessions=private, lifetime=investigation_ttl_seconds)
    app.add_middleware(LimitBody, upload_limit=max_upload)
    app.add_middleware(_MarkFixture, default=fixture_mode)  # added last, so it wraps the limit too

    @app.exception_handler(_public.Exhausted)
    def exhausted(_: Request, error: _public.Exhausted) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 429)

    @app.exception_handler(_public.Busy)
    def busy(_: Request, error: _public.Busy) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 503, headers={"Retry-After": "60"})

    def events_of(request: Request, investigation_id: str) -> list[LedgerEvent]:
        if own is not None:
            sender = _public.visitor()
            if not own.admits(investigation_id, sender.session if sender else None):
                if investigations is not None:
                    investigations.clean()
                raise HTTPException(404, "no such investigation, or it has expired")
        events = list(ledger.read(investigation_id))
        if not events:
            raise HTTPException(404, "no such investigation")
        request.state.fixture = _is_fixture(events)
        return events

    def read_after(investigation_id: str, seq: int) -> list[LedgerEvent]:
        return list(ledger.read(investigation_id, seq))

    def report_of(request: Request, investigation_id: str) -> Report:
        events = events_of(request, investigation_id)
        try:
            return fold_report(events)
        except ValueError as error:
            raise HTTPException(500, f"the recorded events do not make a valid report: {error}") from error

    @app.post("/investigations", status_code=202)
    async def submit(request: Request, background: BackgroundTasks) -> Investigation:
        async with request.form(max_files=1, max_fields=4) as form:
            fields = form.multi_items()
            # Whatever its field is called, an upload counts against the limit.
            if any(isinstance(value, UploadFile) and value.size > max_upload for _, value in fields):
                raise HTTPException(413, f"upload is larger than {max_upload} bytes")
            claims = [value for name, value in fields if name == "claim"]
            media = [(name, value) for name, value in fields if name != "claim"]
            if len(claims) > 1 or len(media) != 1 or media[0][0] not in ("file", "url"):
                raise HTTPException(400, "send one `file` or `url`, optionally one `claim`, and nothing else")
            claim = claims[0] if claims else ""
            if not isinstance(claim, str) or len(claim) > MAX_CLAIM:
                raise HTTPException(400, f"`claim` must be text of at most {MAX_CLAIM} characters")
            claim = claim if claim.strip() else None
            name, value = media[0]
            if name == "file":
                if not isinstance(value, UploadFile) or not value.size:
                    raise HTTPException(400, "`file` must be a non-empty upload")
            elif not isinstance(value, str):
                raise HTTPException(400, "`url` must be text")
            else:
                try:
                    await run_in_threadpool(check_public_url, value)
                except ValueError as error:
                    raise HTTPException(400, str(error)) from error
            if investigations is not None:
                try:
                    if name == "file":
                        job = await run_in_threadpool(investigations.receive, value.file, claim)
                    else:
                        job = await run_in_threadpool(investigations.receive_url, value, claim)
                except _run.Refused as error:
                    raise HTTPException(422, str(error)) from error
                background.add_task(investigations.run, job)
                return job.investigation
        if recorded is None:
            raise HTTPException(503, "no investigation pipeline is available; nothing was analysed")
        investigation = await run_in_threadpool(_fixture.start, ledger, recorded)
        background.add_task(_fixture.replay, ledger, investigation.id, recorded)
        return investigation

    @app.get("/investigations/{investigation_id}")
    def report(request: Request, investigation_id: str) -> Report:
        return report_of(request, investigation_id)

    @app.get("/investigations/{investigation_id}/events")
    def events(request: Request, investigation_id: str) -> StreamingResponse:
        """Sends what follows `Last-Event-ID`, then follows the run. The stream closes when the run
        has ended, or has been quiet for a while and is not running in this process. Reconnecting with
        the last id loses nothing."""
        last = request.headers.get("last-event-id") or None
        if last is not None and not _EVENT_ID.fullmatch(last):
            raise HTTPException(400, "Last-Event-ID must be a non-negative integer")
        history = events_of(request, investigation_id)
        after = -1 if last is None else int(last)

        async def stream():
            cursor, state = after, _latest_state(history)
            batch = [e for e in history if e.seq > cursor]
            quiet_since = beat = time.monotonic()
            yield "retry: 1000\n\n"
            while True:
                for event in batch:
                    # ASCII JSON keeps each event on one line for every SSE parser.
                    yield f"id: {event.seq}\ndata: {json.dumps(event.model_dump(mode='json'))}\n\n"
                if batch:
                    cursor, quiet_since = batch[-1].seq, time.monotonic()
                    state = _latest_state(batch, state)
                elif state in _TERMINAL:
                    return
                elif investigations is not None and investigation_id in investigations.active:
                    if time.monotonic() - max(beat, quiet_since) >= HEARTBEAT:
                        beat = time.monotonic()
                        yield ": still running\n\n"
                    await asyncio.sleep(0.25)
                elif time.monotonic() - quiet_since >= sse_idle_seconds:
                    return
                else:
                    await asyncio.sleep(0.1)
                batch = await run_in_threadpool(read_after, investigation_id, cursor)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/investigations/{investigation_id}/media/{asset_id}")
    def media(request: Request, investigation_id: str, asset_id: str) -> Response:
        found = report_of(request, investigation_id)
        file = _media.locate(found, asset_id, policies, data_dir, media_dir, corpus, open_only)
        return _media.serve(file, request.headers.get("range"))

    @app.get("/investigations/{investigation_id}/export.otio")
    def export(request: Request, investigation_id: str) -> Response:
        found = report_of(request, investigation_id)
        if found.timeline is None:
            raise HTTPException(409, "this investigation has no timeline yet")
        return Response(
            _otio.to_otio(found, request.state.fixture),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="origin.otio"'},
        )

    @app.post("/investigations/{investigation_id}/questions")
    def ask(request: Request, investigation_id: str, body: Question) -> Answer:
        found = report_of(request, investigation_id)
        if quota is not None:
            # Answering asks no model yet, so it is refused past the limit but not counted.
            quota.check(_public.visitor().address)
        return _answer(found, request.state.fixture)

    return app
