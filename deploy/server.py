"""python -m deploy.server: the demo and its web page on one port, for strangers.

The limits on submissions and model calls are those of `origin.api` in public mode. This adds what only
the demo and Cloud Run need: limits on building montages, and the page itself.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("GEMINI_API_KEY", "ORIGIN_MODEL_PERCEPTION", "ORIGIN_MODEL_REASONING")

BUILDS_PER_VISITOR = 40  # montages a day
BUILDS_IN_TOTAL = 400
BUILDS_AT_ONCE = 3  # one is encoded at a time, the others wait
MONTAGES_KEPT = 30  # files are kept in memory on Cloud Run
CLEAN_EVERY = 600  # seconds
LARGEST_RESPONSE = 30 * 1024 * 1024  # Cloud Run allows 32 MiB unless the response is chunked


def require_settings() -> None:
    """Checked before anything else is imported, so that a missing key is what the log says."""
    for name in REQUIRED:
        os.environ[name] = os.environ.get(name, "").strip()  # a secret often ends in a line break
    if missing := [name for name in REQUIRED if not os.environ[name]]:
        sys.exit(f"Not starting: {', '.join(missing)} not set. The public demo must be able to call Gemini.")
    # Cloud Run sets K_SERVICE. Files there belong to one instance, and a deployment overlaps with the last.
    if os.environ.get("K_SERVICE") and not os.environ.get("ORIGIN_QUOTA_BUCKET", "").strip():
        sys.exit("Not starting: ORIGIN_QUOTA_BUCKET not set. Without it, instances do not share daily limits.")


class LimitBuilds:
    """Building a montage calls no model, but it costs processor time and room."""

    def __init__(self, app, quota, montages: Path):
        self.app = app
        self.quota = quota
        self.montages = montages
        self.building = 0

    async def __call__(self, scope, receive, send):
        from starlette.concurrency import run_in_threadpool
        from starlette.responses import JSONResponse

        from origin.api._public import Busy, Exhausted, address_of

        is_build = (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"].rstrip("/") == "/demo/montages"
        )
        if not is_build:
            return await self.app(scope, receive, send)
        if self.building >= BUILDS_AT_ONCE:
            refusal = JSONResponse({"detail": "too many montages are being built; try again in a moment"}, 503)
            return await refusal(scope, receive, send)
        self.building += 1
        try:
            await run_in_threadpool(self.quota.spend, address_of(scope))
            await run_in_threadpool(keep_newest, self.montages, MONTAGES_KEPT - 1)
            await self.app(scope, receive, send)
        except Exhausted as error:
            await JSONResponse({"detail": str(error)}, 429)(scope, receive, send)
        except Busy as error:  # the count could not be updated
            await JSONResponse({"detail": str(error)}, 503)(scope, receive, send)
        finally:
            self.building -= 1


class ChunkLargeResponses:
    """Without a declared length the server sends a response in chunks, which Cloud Run does not limit.
    Some corpus videos are larger than what it would otherwise let through."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from starlette.datastructures import MutableHeaders

        async def chunked(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if int(headers.get("content-length", 0)) > LARGEST_RESPONSE:
                    del headers["content-length"]
            await send(message)

        await self.app(scope, receive, chunked if scope["type"] == "http" else send)


def keep_newest(folder: Path, count: int) -> None:
    import shutil

    montages = sorted(folder.glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)
    for old in montages[count:]:
        shutil.rmtree(old, ignore_errors=True)


def create_service(*, data_dir: Path, media_dir: Path, web_dir: Path, **demo):
    """`media_dir` holds the corpus videos and the manifest.json that lists them. `demo` is passed on to
    `demo.server.create_demo`. Needs ORIGIN_PUBLIC_MODE, which is how the demo's own app learns of it."""
    from fastapi.staticfiles import StaticFiles

    from demo.server import create_demo
    from origin.api._counts import counts_in
    from origin.api._public import Quota

    if not (web_dir / "index.html").is_file():
        raise RuntimeError(f"the web page has not been built in {web_dir}")
    app = create_demo(
        data_dir=data_dir, corpus_dir=media_dir, manifest_path=media_dir / "manifest.json", **demo
    )
    if not app.state.public:
        raise RuntimeError("the app is not in public mode, so it has no limits")
    investigations = app.state.investigations
    if missing := sorted(investigations.corpus.listed.keys() - investigations.corpus.files().keys()):
        raise RuntimeError(f"corpus videos are missing: {', '.join(missing)}")
    counts = counts_in("montages-built.json", data_dir)
    builds = Quota(counts, investigations.clock, BUILDS_PER_VISITOR, BUILDS_IN_TOTAL, "montages")
    app.add_middleware(LimitBuilds, quota=builds, montages=data_dir / "demo" / "montages")
    app.add_middleware(ChunkLargeResponses)
    app.mount("/", StaticFiles(directory=web_dir, html=True))  # last: everything else goes first
    return app


def clean_regularly(investigations) -> None:
    """Expired investigations are closed at once. This deletes them even if nobody visits any more."""
    import logging
    import time

    while True:
        time.sleep(CLEAN_EVERY)
        try:
            investigations.clean()
        except Exception:  # one failure must not end the cleaning
            logging.getLogger(__name__).exception("cleaning up failed")


def main() -> None:
    require_settings()
    os.environ["ORIGIN_PUBLIC_MODE"] = "1"

    import logging
    import threading

    import uvicorn

    logging.basicConfig(level=logging.INFO)  # includes the tokens each Gemini call used
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it would log the addresses visitors submit
    app = create_service(
        data_dir=Path(os.environ.get("ORIGIN_DATA_DIR") or "data"),
        media_dir=ROOT / "media",
        web_dir=ROOT / "web" / "out",
    )
    threading.Thread(target=clean_regularly, args=(app.state.investigations,), daemon=True).start()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT") or 8080),
        proxy_headers=False,  # the app reads X-Forwarded-For itself, and trusts only its last entry
        access_log=False,
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
