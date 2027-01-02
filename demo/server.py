"""The API with the demo's own routes: list the corpus, draw and build a montage, investigate it.

An investigation is given the montage file and nothing about how it was made: not the recipe, and not the
ground truth that the montage builder writes beside the file.
"""

import json
import logging
import os
import random
import re
import subprocess
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from corpus.fetch import MANIFEST
from eval.montage import Clip, MontageError, build_montage
from origin.api import create_app
from origin.contracts import Investigation, ports
from origin.orchestrator import GEMINI_SETTINGS, decompile

from .recipe import draw

# Fetched for the demo. Other listed files take part if they are already there. The split that the
# benchmark scores only once is never used.
FETCHED = ("tune",)
SEARCHED = ("tune", "gate")
# Browsers no longer decode Ogg Theora. Those videos are searched, but not offered as clips.
PLAYABLE = {".mp4": "video/mp4", ".webm": "video/webm"}
MAX_CLIPS = 8
MIN_CLIP, MAX_LENGTH = 2.0, 60.0  # seconds of montage
_MONTAGE_ID = re.compile(r"[0-9a-f]{32}")
_log = logging.getLogger(__name__)


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clips: list[Clip] = Field(min_length=1, max_length=MAX_CLIPS)


class BuiltMontage(BaseModel):
    id: str
    duration: float
    clips: list[Clip]


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid")

    without: list[str] = Field(default=[], max_length=50)


class DemoSource(BaseModel):
    id: str
    title: str
    author: str | None
    licence: str
    page_url: str
    duration: float
    usable: bool  # can be picked for a montage
    available: bool  # its file is here, so it is searched


class DemoCorpus(BaseModel):
    sources: list[DemoSource]
    index: str  # "preparing", "ready", or what went wrong
    explains: bool  # Gemini is configured, so edits are explained as well as measured


def demo_manifest(splits: tuple[str, ...], target: Path, manifest: Path = MANIFEST) -> Path:
    """The part of the corpus manifest that the demo uses."""
    videos = json.loads(manifest.read_text(encoding="utf-8"))["videos"]
    target.parent.mkdir(parents=True, exist_ok=True)
    chosen = [video for video in videos if video["split"] in splits]
    target.write_text(json.dumps({"videos": chosen}, indent=2), encoding="utf-8")
    return target


class _Nobody:
    """Stands in for the models while the index is prepared, so that preparing it calls none."""

    def observe(self, asset_or_url, ref_id):
        return []

    def leads(self, observations):
        return []

    def explain(self, *args):
        raise RuntimeError("no model takes part in preparing the index")

    challenge = explain


def prepare_index(files: dict[str, Path]) -> None:
    """Fingerprint the corpus by searching it for a test pattern. The prints stay in memory, so the
    first real investigation does not have to wait for them."""
    nobody = _Nobody()
    with TemporaryDirectory(prefix="origin-demo-") as folder:
        pattern = Path(folder) / "pattern.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=15:d=2",
             "-pix_fmt", "yuv420p", str(pattern)],
            check=True, capture_output=True, timeout=60,
        )  # fmt: skip
        decompile(pattern, files, perceiver=nobody, interpreter=nobody, skeptic=nobody)


def create_demo(
    *,
    data_dir: Path | str | None = None,
    corpus_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    perceiver: ports.Perceiver | None = None,
    interpreter: ports.Interpreter | None = None,
    skeptic: ports.Skeptic | None = None,
    prepare: bool = True,
) -> FastAPI:
    data_dir = Path(data_dir or os.environ.get("ORIGIN_DATA_DIR") or "data")
    corpus_dir = Path(corpus_dir) if corpus_dir else data_dir / "corpus"
    manifest_path = manifest_path or demo_manifest(SEARCHED, data_dir / "demo" / "manifest.json")
    app = create_app(
        data_dir=data_dir,
        corpus_dir=corpus_dir,
        manifest_path=manifest_path,
        fixture_mode=False,
        perceiver=perceiver,
        interpreter=interpreter,
        skeptic=skeptic,
    )
    investigations = app.state.investigations
    corpus = investigations.corpus
    montages = data_dir / "demo" / "montages"
    building = threading.Lock()  # one encoder at a time
    status = {"index": "preparing" if prepare else "ready"}
    router = APIRouter(prefix="/demo")

    def pickable() -> dict[str, Path]:
        return {name: path for name, path in corpus.files().items() if path.suffix.lower() in PLAYABLE}

    def prepare_in_turn() -> None:
        try:
            with investigations.turn:  # an investigation that arrives meanwhile waits, as `queued`
                prepare_index(corpus.files())
            status["index"] = "ready"
        except Exception as error:  # noqa: BLE001 - shown on the page; each investigation still tries
            _log.exception("preparing the index failed")
            status["index"] = f"could not be prepared ({type(error).__name__})"

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if prepare:
            threading.Thread(target=prepare_in_turn, daemon=True).start()
        yield

    @router.get("/corpus")
    def listing() -> DemoCorpus:
        here, usable = corpus.files(), pickable()
        return DemoCorpus(
            sources=[
                DemoSource(
                    id=name,
                    title=entry["title"],
                    author=entry.get("author"),
                    licence=entry["licence"],
                    page_url=entry["page_url"],
                    duration=entry["duration_s"],
                    usable=name in usable,
                    available=name in here,
                )
                for name, entry in corpus.listed.items()
            ],
            index=status["index"],
            explains=perceiver is not None or all(os.environ.get(k, "").strip() for k in GEMINI_SETTINGS),
        )

    @router.get("/corpus/{source_id}/media")
    def preview(source_id: str) -> FileResponse:
        path = pickable().get(source_id)
        if path is None:
            raise HTTPException(404, "no such clip source")
        return FileResponse(path, media_type=PLAYABLE[path.suffix.lower()])

    @router.post("/recipe")
    def drawn() -> Recipe:
        spoken = {name for name, entry in corpus.listed.items() if entry.get("spoken")}
        try:
            return Recipe(clips=draw(pickable(), spoken, random.SystemRandom()))
        except ValueError as error:
            raise HTTPException(503, str(error)) from error

    @router.post("/montages", status_code=201)
    def build(recipe: Recipe) -> BuiltMontage:
        if any(clip.seconds < MIN_CLIP for clip in recipe.clips):
            raise HTTPException(422, f"a clip must last at least {MIN_CLIP:g} seconds")
        if sum(clip.seconds for clip in recipe.clips) > MAX_LENGTH:
            raise HTTPException(422, f"a montage may last at most {MAX_LENGTH:g} seconds")
        montage_id = uuid.uuid4().hex
        try:
            with building:
                wanted = [clip.model_dump() for clip in recipe.clips]
                built = build_montage(pickable(), montages / montage_id, recipe=wanted)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (MontageError, OSError) as error:
            _log.exception("building a montage failed")
            raise HTTPException(500, "the montage could not be built") from error
        return BuiltMontage(id=montage_id, duration=built.timeline.duration, clips=built.clips)

    @router.post("/montages/{montage_id}/investigations", status_code=202)
    def investigate(montage_id: str, search: Search, background: BackgroundTasks) -> Investigation:
        file = montages / montage_id / "montage.mp4"
        if not _MONTAGE_ID.fullmatch(montage_id) or not file.is_file():
            raise HTTPException(404, "no such montage")
        try:
            with file.open("rb") as stream:
                job = investigations.receive(stream, without=search.without)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        background.add_task(investigations.run, job)
        return job.investigation

    app.router.lifespan_context = lifespan
    app.include_router(router)
    return app
