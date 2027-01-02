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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from origin.contracts import Investigation, Lead, LedgerEvent, Report, Source, ports
from origin.ledger import fold_report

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

    With a manifest, only the files it lists are searched.
    """

    def __init__(self, folder: Path | str, manifest: Path | str | None = None):
        self.folder = Path(folder)
        self.listed: dict[str, dict] | None = None
        if manifest is not None:
            videos = json.loads(Path(manifest).read_text(encoding="utf-8"))["videos"]
            self.listed = {video["id"]: video for video in videos}

    def files(self) -> dict[str, Path]:
        from origin.orchestrator.__main__ import local_sources

        found = local_sources(self.folder)
        return {name: path for name, path in found.items() if self.listed is None or name in self.listed}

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


class Investigations:
    """Runs one investigation at a time; the others wait in state `queued`."""

    def __init__(
        self,
        ledger: ports.Ledger,
        data_dir: Path,
        pipeline: Pipeline | None,
        corpus: Corpus | None,
        roles: Mapping[str, object],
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
        self.turn = threading.Lock()
        self.active: set[str] = set()

    def receive(
        self, stream: BinaryIO, claim: str | None = None, without: Iterable[str] = (), keep: bool = True
    ) -> Job:
        """Store and check a submission. `without` names corpus sources to leave out of the search."""
        from origin.media import Media

        without = tuple(dict.fromkeys(without))
        indexed = self.corpus.files() if without and self.corpus else {}
        if unknown := [name for name in without if name not in indexed]:
            raise Refused(f"not in the corpus: {', '.join(unknown)}")
        investigation_id = f"inv_{uuid.uuid4().hex}"
        folder = self.data_dir / "uploads" / investigation_id
        folder.mkdir(parents=True)
        file = folder / "submission"
        try:
            with file.open("wb") as out:
                shutil.copyfileobj(stream, out)
            try:
                asset = Media().ingest(file)
            except (ValueError, OSError) as error:
                raise Refused(f"this is not a video that can be examined: {reason(error)}") from error
            investigation = Investigation(
                id=investigation_id,
                # Relative to the data directory: reports should not show where that is.
                submission=asset.model_copy(update={"path": f"uploads/{investigation_id}/submission"}),
                state="queued",
                created_at=datetime.now(UTC),
            )
            opening: dict = {"investigation": investigation.model_dump(mode="json")}
            if claim:
                opening["claim"] = claim
            self.active.add(investigation_id)
            self.ledger.append(investigation_id, "stage", opening)
        except BaseException:
            self.active.discard(investigation_id)
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return Job(investigation, file, claim, without, keep)

    def receive_url(self, url: str, claim: str | None = None) -> Job:
        """Fetch a submitted address. The connector checks every address it connects to, and its policy
        decides whether the video may be kept after the run."""
        from origin.discovery import UserURLConnector

        connector: ports.Connector = UserURLConnector()
        path = None
        try:
            for source in connector.search(Lead(id="submission", kind="url", value=url)):
                path = connector.fetch(source)
        except Exception as error:  # whatever stopped it, there is no video to examine
            _log.info("could not fetch a submitted address", exc_info=True)
            raise Refused(f"the address could not be fetched: {reason(error)}") from error
        if path is None:
            raise Refused("the address does not lead to a video file")
        try:
            with path.open("rb") as stream:
                return self.receive(stream, claim, keep=connector.policy.may_persist)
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
        events = [
            (kind, item.model_dump(mode="json"))
            for kind, items in (
                ("source", sources),
                ("evidence", report.evidence),
                ("correspondence", report.correspondences),
                ("timeline", [report.timeline] if report.timeline else []),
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
