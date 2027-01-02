#!/bin/sh
# Start the whole demo: dependencies, corpus, web build, API and web app. Safe to run again.
# Ports: API_PORT (default 8000) and WEB_PORT (default 3000).
set -eu
cd "$(dirname "$0")/.."

API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"

for tool in uv node npm ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "Please install $tool first." >&2; exit 1; }
done

uv sync -q
set -- uv run --no-sync
# Keys and model names come from .env. Without them the demo measures edits but does not explain them.
if [ -f .env ]; then set -- "$@" --env-file .env; fi

# About 260 MB the first time. Wikimedia may ask for a pause, which the downloader waits out.
"$@" python -m demo fetch || echo "Some videos are missing; the demo runs on those that are here." >&2

(
  cd web
  [ -d node_modules ] || npm ci
  # The address of the API is fixed when the web app is built.
  ORIGIN_API="http://127.0.0.1:$API_PORT" npm run build
)

exec "$@" python -m demo serve --api-port "$API_PORT" --web-port "$WEB_PORT"
