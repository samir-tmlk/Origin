"""Real investigations: store what was submitted, run the pipeline on it, record what it returns.

The pipeline is given the submitted file and the corpus files, and nothing else. Everything it returns is
folded before any of it is written, so a result the ledger would refuse is recorded as a failure.
"""

import inspect
import json
import logging
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import httpx

from origin.contracts import Investigation, Lead, LedgerEvent, Report, Source, ports
from origin.ledger import fold_report

from ._fetch import url_connector
from ._public import Allowance, Busy, Metered, PrivateLedger, Quota, is_open_licence, visitor

CLAIM_UNCHECKED = "The claim sent with the video was not checked: this pipeline does not examine claims."
_log = logging.getLogger(__name__)

Pipeline = Callable[..., Report]


class Refused(ValueError):
    """The submission could not be taken in, so there is no investigation."""


def reason(error: BaseException) -> str:
    """What went wrong, without the folders of this machine: reports are shown to users."""
    text = re.sub(r"(?<![\w/])/(?:[^\s/]+/)+", "", " ".join(str(error).split()))
    return f"{type(error).__name__}: {text[:300]}" if text else type(error).__name__


def accepts(function: Callable, name: str) -> bool:
    parameters = inspect.signature(function).parameters
    return name in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


class Corpus:
    """The files to search, read from disk for every run, and who to credit for them.

    With a manifest, only the files it lists are searched. With `open_only`, only those it lists under an
    open licence: the others are treated as if they were not there.
    """

    def __init__(self, folder: Path | str, manifest: Path | str | None = None, open_only: bool = False):
        if open_only and manifest is None:
            raise ValueError("without a manifest, no corpus file is known to be openly licensed")
        self.folder = Path(folder)
        self.listed: dict[str, dict] | None = None
        if manifest is not None:
            videos = json.loads(Path(manifest).read_text(encoding="utf-8"))["videos"]
            self.listed = {
                video["id"]: video
                for video in videos
                if not open_only or is_open_licence(video.get("licence"))
            }

    def files(self) -> dict[str, Path]:
        from origin.orchestrator.__main__ import local_sources

        found = local_sources(self.folder)
        return {name: path for name, path in found.items() if self.listed is None or name in self.listed}

    def checksum(self, source_id: str) -> str | None:
        """The SHA-256 the manifest gives for this source."""
        return (self.listed or {}).get(source_id, {}).get("sha256")

    def credited(self, source: Source) -> Source:
        """With the manifest's credit, if the file searched is the one the manifest describes."""
        entry = (self.listed or {}).get(source.id)
        if entry is None or source.asset_id != f"asset-{entry['sha256'][:16]}":
            return source
        credit = {
            "title": entry.get("title"),
            "publisher": entry.get("author"),
            "licence": entry.get("licence"),
            "url": entry.get("page_url") or entry.get("url"),
        }
        return source.model_copy(update={key: value for key, value in credit.items() if value})


@dataclass(frozen=True)
class Job:
    investigation: Investigation
    file: Path
    claim: str | None
    without: tuple[str, ...]
    keep: bool  # False: the submission's own policy forbids storing it once the run has ended
    address: str | None = None  # whose daily limit its model calls count against
    paid_on: str | None = None  # the day on which accepting it was counted as its first model call


@dataclass(frozen=True)
class Limits:
    """What is accepted. By default no more is refused than the media lane itself refuses."""

    upload_bytes: int | None = None
    duration: float | None = None  # seconds
    decoding: float | None = None  # seconds that downloading or a step of checking may take
    intake: int | None = None  # submissions being fetched or checked at once
    waiting: int | None = None  # investigations being taken in, queued or running at once


class Investigations:
    """Runs one investigation at a time; the others wait in state `queued`."""

    def __init__(
        self,
        ledger: ports.Ledger,
        data_dir: Path,
        pipeline: Pipeline | None,
        corpus: Corpus | None,
        roles: Mapping[str, object],
        limits: Limits = Limits(),
        quota: Quota | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        if pipeline is None:
            # Imported here so that the fixture server needs neither OpenCV nor the other lanes.
            from origin.orchestrator import decompile as pipeline
        if refused := [name for name in roles if not accepts(pipeline, name)]:
            raise ValueError(f"the pipeline does not accept: {', '.join(refused)}")
        self.ledger = ledger
        self.data_dir = data_dir
        self.pipeline = pipeline
        self.corpus = corpus
        self.roles = dict(roles)
        self.limits = limits
        self.quota = quota
        self.clock = clock
        self.private = ledger if isinstance(ledger, PrivateLedger) else None
        self.turn = threading.Lock()
        self.active: set[str] = set()  # from before a submission is taken in until its run has ended
        self._admitting = threading.Lock()
        self._taking_in = threading.Semaphore(limits.intake) if limits.intake else None

    @contextmanager
    def _admit(self) -> Iterator[str]:
        """The id of a new investigation, which has its place among the active ones from here on, and loses
        it if the submission is not accepted after all. Refuse rather than queue: whoever waits here holds
        a thread and a file."""
        investigation_id = f"inv_{uuid.uuid4().hex}"
        with self._admitting:  # so that no two take the last place
            if self.limits.waiting is not None and len(self.active) >= self.limits.waiting:
                raise Busy("too many investigations are waiting; try again in a few minutes")
            self.active.add(investigation_id)
        try:
            if self._taking_in is None:
                yield investigation_id
            elif not self._taking_in.acquire(blocking=False):
                raise Busy("too many videos are being checked; try again in a moment")
            else:
                try:
                    yield investigation_id
                finally:
                    self._taking_in.release()
        except BaseException:
            self.active.discard(investigation_id)
            raise

    def _require_quota(self) -> None:
        """Refuse a visitor who has no model calls left before doing any work for them."""
        if self.quota is None:
            return
        sender = visitor()
        if sender is None:
            raise RuntimeError("model calls are limited per visitor, and there is none")
        self.quota.check(sender.address)

    def clean(self) -> None:
        """Delete private investigations that have expired."""
        if self.private is not None:
            self.private.clean(set(self.active))

    def receive(
        self, stream: BinaryIO, claim: str | None = None, without: Iterable[str] = (), keep: bool = True
    ) -> Job:
        """Store and check a submission. `without` names corpus sources to leave out of the search.

        With a quota, accepting it counts as one model call, which pays for the first that the investigation
        makes. So submissions that never reach a model are limited too, and refused ones cost nothing.
        """
        self._require_quota()
        self.clean()
        without = tuple(dict.fromkeys(without))
        indexed = self.corpus.files() if without and self.corpus else {}
        if unknown := [name for name in without if name not in indexed]:
            raise Refused(f"not in the corpus: {', '.join(unknown)}")
        with self._admit() as investigation_id:
            return self._take_in(investigation_id, stream, claim, without, keep)

    def _take_in(
        self, investigation_id: str, stream: BinaryIO, claim: str | None, without: tuple[str, ...], keep: bool
    ) -> Job:
        from origin.media import Media

        folder = self.data_dir / "uploads" / investigation_id
        file = folder / "submission"
        given = {
            "max_bytes": self.limits.upload_bytes,
            "max_duration": self.limits.duration,
            "timeout": self.limits.decoding,
        }
        media = Media(**{name: value for name, value in given.items() if value is not None})
        try:
            folder.mkdir(parents=True)
            with file.open("wb") as out:
                shutil.copyfileobj(stream, out)
            try:
                asset = media.ingest(file)
            except (ValueError, OSError) as error:
                raise Refused(f"this is not a video that can be examined: {reason(error)}") from error
            investigation = Investigation(
                id=investigation_id,
                # Relative to the data directory: reports should not show where that is.
                submission=asset.model_copy(update={"path": f"uploads/{investigation_id}/submission"}),
                state="queued",
                created_at=self.clock(),
            )
            address = paid_on = None
            if self.quota is not None:
                address = visitor().address
                paid_on = self.quota.spend(address)
            opening: dict = {"investigation": investigation.model_dump(mode="json")}
            if claim:
                opening["claim"] = claim
            if self.private is not None:
                sender = visitor()
                self.private.open(investigation_id, sender.session if sender else None)
            self.ledger.append(investigation_id, "stage", opening)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            if self.private is not None:
                self.private.delete(investigation_id)
            raise
        return Job(investigation, file, claim, without, keep, address, paid_on)

    def receive_url(self, url: str, claim: str | None = None) -> Job:
        """Fetch a submitted address. The connector checks every address it connects to, and its policy
        decides whether the video may be kept after the run."""
        self._require_quota()  # before fetching anything
        self.clean()
        connector = url_connector(self.limits.upload_bytes, self.limits.decoding)
        with self._admit() as investigation_id:
            path = None
            try:
                for source in connector.search(Lead(id="submission", kind="url", value=url)):
                    path = connector.fetch(source)
            except Exception as error:  # noqa: BLE001 - any connector failure refuses the submission
                # HTTPX exception messages can include a signed URL, including after a redirect.
                kind = type(error).__name__
                _log.info("could not fetch a submitted address (%s)", kind)
                detail = kind if isinstance(error, httpx.HTTPError) else reason(error)
                raise Refused(f"the address could not be fetched: {detail}") from None
            if path is None:
                raise Refused("the address does not lead to a video file")
            try:
                with path.open("rb") as stream:
                    return self._take_in(investigation_id, stream, claim, (), connector.policy.may_persist)
            finally:
                path.unlink(missing_ok=True)

    def run(self, job: Job) -> None:
        investigation_id = job.investigation.id
        try:
            with self.turn:
                for kind, payload in self._examine(job):
                    self.ledger.append(investigation_id, kind, payload)
        except Exception as error:  # noqa: BLE001 - whatever broke must be recorded as a failure
            _log.exception("investigation %s failed", investigation_id)
            failure = {"component": "investigation", "message": reason(error)}
            self.ledger.append(investigation_id, "failure", failure)
            self.ledger.append(investigation_id, "stage", {"state": "failed"})
        finally:
            self.active.discard(investigation_id)
            if not job.keep:
                shutil.rmtree(job.file.parent, ignore_errors=True)

    def _examine(self, job: Job) -> list[tuple[str, dict]]:
        """Run the pipeline and turn its report into events, which are returned only if they fold."""
        files = self.corpus.files() if self.corpus else {}
        left_out = [name for name in job.without if files.pop(name, None)]
        running = {"state": "running", "note": f"Searching {len(files)} corpus sources"}
        self.ledger.append(job.investigation.id, "stage", running)

        options = dict(self.roles)
        if self.quota is not None:
            allowance = Allowance(self.quota, job.address, job.paid_on)
            options = {name: Metered(role, allowance) for name, role in options.items()}
        unchecked = []
        if job.claim and accepts(self.pipeline, "claim"):
            options["claim"] = job.claim
        elif job.claim:
            unchecked = [CLAIM_UNCHECKED]
        report = self.pipeline(job.file, files, **options)

        if report.investigation.submission.sha256 != job.investigation.submission.sha256:
            raise ValueError("the pipeline examined a different file")
        if report.investigation.state not in ("complete", "partial", "failed"):
            raise ValueError(f"the pipeline stopped in state {report.investigation.state!r}")
        sources = [self.corpus.credited(s) if self.corpus else s for s in report.sources]
        timeline = report.timeline
        if timeline and timeline.submission_asset_id == report.investigation.submission.id:
            # The same bytes, as checked above, whatever the pipeline calls them.
            own_id = {"submission_asset_id": job.investigation.submission.id}
            timeline = timeline.model_copy(update=own_id)
        events = [
            (kind, item.model_dump(mode="json"))
            for kind, items in (
                ("source", sources),
                ("evidence", report.evidence),
                ("correspondence", report.correspondences),
                ("timeline", [timeline] if timeline else []),
                ("finding", report.findings),
                ("edge", report.edges),
            )
            for item in items
        ]
        closing = {
            "state": report.investigation.state,
            "searched_scope": report.searched_scope + [f"Left out on request: {name}" for name in left_out],
            "unresolved": report.unresolved + unchecked,
            "stop_reason": report.stop_reason,
        }
        events.append(("stage", closing))
        now = datetime.now(UTC)
        fold_report(
            (
                LedgerEvent(seq=i, investigation_id=job.investigation.id, kind=kind, payload=payload, at=now)
                for i, (kind, payload) in enumerate(events)
            ),
            job.investigation,
        )
        return events
