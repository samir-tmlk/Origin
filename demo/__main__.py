"""python -m demo fetch    download the demo's videos
python -m demo          serve the API and the web app, which must have been built (see start.sh)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import uvicorn

from corpus import fetch

from .server import FETCHED, GEMINI_SETTINGS, create_demo, demo_manifest

WEB = Path(__file__).resolve().parents[1] / "web"


def serve(api_port: int, web_port: int) -> int:
    if unset := [name for name in GEMINI_SETTINGS if not os.environ.get(name, "").strip()]:
        print(f"Not set: {', '.join(unset)}. Edits will be measured but not explained.", file=sys.stderr)
    app = create_demo()
    next_bin = WEB / "node_modules" / "next" / "dist" / "bin" / "next"
    web = subprocess.Popen(["node", next_bin, "start", "-H", "127.0.0.1", "-p", str(web_port)], cwd=WEB)
    print(f"\n  Origin demo: http://127.0.0.1:{web_port}\n", flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=api_port, log_level="warning")
    finally:
        web.terminate()
        web.wait(timeout=10)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m demo", description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve", "fetch"), default="serve")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=3000)
    args = parser.parse_args()
    if args.command == "fetch":
        manifest = demo_manifest(FETCHED, fetch.corpus_dir().parent / "demo" / "fetch.json")
        return fetch.main(["--manifest", str(manifest)])
    return serve(args.api_port, args.web_port)


if __name__ == "__main__":
    sys.exit(main())
