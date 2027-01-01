"""Routes. Every answer is built from ledger events; nothing is held in memory between requests."""

import asyncio
import json
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders, UploadFile

from origin.contracts import ConnectorPolicy, Investigation, LedgerEvent, Report, ports
from origin.ledger import FIXTURE_DIGEST, Ledger, fold_report

from . import _fixture, _media, _otio
from ._guards import LimitBody, check_public_url

DEFAULT_MAX_UPLOAD = 200 * 1024 * 1024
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


def create_app(
    *,
    data_dir: Path | str | None = None,
    ledger: ports.Ledger | None = None,
    media_dir: Path | str | None = None,
    policies: Mapping[str, ConnectorPolicy] | None = None,
    max_upload_bytes: int | None = None,
    fixture_mode: bool = True,
    sse_idle_seconds: float = 2.0,
) -> FastAPI:
    """`fixture_mode` replays a recorded report for every submission; without it, submissions are
    refused because no real pipeline is wired yet.

    `media_dir` holds source media as files named by asset id. It must not be a symlink itself: then
    nothing in it is served. Media is served only for connectors listed in `policies` (the user's
    upload counts as connector "submission"); none are by default.
    """
    data_dir = Path(data_dir or os.environ.get("ORIGIN_DATA_DIR") or "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    media_dir = Path(media_dir) if media_dir else data_dir / "media"
    ledger = ledger or Ledger(data_dir / "ledger.sqlite")
    policies = dict(policies or {})
    max_upload = DEFAULT_MAX_UPLOAD if max_upload_bytes is None else max_upload_bytes
    recorded = _fixture.load() if fixture_mode else None

    app = FastAPI(title="Origin")
    app.add_middleware(LimitBody, upload_limit=max_upload)
    app.add_middleware(_MarkFixture, default=fixture_mode)  # added last, so it wraps the limit too

    def events_of(request: Request, investigation_id: str) -> list[LedgerEvent]:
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
            if len(fields) != 1 or fields[0][0] not in ("file", "url"):
                raise HTTPException(400, "send exactly one of `file` or `url`, and nothing else")
            name, value = fields[0]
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
        has ended or has been quiet for a while; reconnecting with the last id loses nothing."""
        last = request.headers.get("last-event-id") or None
        if last is not None and not _EVENT_ID.fullmatch(last):
            raise HTTPException(400, "Last-Event-ID must be a non-negative integer")
        history = events_of(request, investigation_id)
        after = -1 if last is None else int(last)

        async def stream():
            cursor, state = after, _latest_state(history)
            batch = [e for e in history if e.seq > cursor]
            quiet_since = time.monotonic()
            yield "retry: 1000\n\n"
            while True:
                for event in batch:
                    # ASCII JSON keeps each event on one line for every SSE parser.
                    yield f"id: {event.seq}\ndata: {json.dumps(event.model_dump(mode='json'))}\n\n"
                if batch:
                    cursor, quiet_since = batch[-1].seq, time.monotonic()
                    state = _latest_state(batch, state)
                elif state in _TERMINAL or time.monotonic() - quiet_since >= sse_idle_seconds:
                    return
                else:
                    await asyncio.sleep(0.1)
                batch = await run_in_threadpool(read_after, investigation_id, cursor)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/investigations/{investigation_id}/media/{asset_id}")
    def media(request: Request, investigation_id: str, asset_id: str) -> Response:
        found = report_of(request, investigation_id)
        file = _media.locate(found, asset_id, policies, data_dir, media_dir)
        return _media.serve(file,request.headers.get("range"))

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
        return _answer(found, request.state.fixture)

    return app
