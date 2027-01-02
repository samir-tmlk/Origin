# The public demo for Cloud Run. Build it with deploy/deploy.sh, which puts the corpus videos in media/.

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
COPY deploy/next.config.mjs ./
COPY deploy/layout.tsx ./app/
# The previews in public/ belong to the recorded example, which this page never shows.
RUN rm -f public/*.mp4 && npm run build
# The Gemini API terms and the brief require both statements on the page that visitors get.
RUN { grep -q '18+' out/index.html && grep -qi 'openly licensed' out/index.html; } || \
    { echo 'The page must state the 18+ notice and that openly licensed videos are searched.' >&2; exit 1; }

FROM python:3.12-slim-trixie
# libgl1 and libglib: shot detection brings in the OpenCV build that needs them.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0t64 && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.13.1
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN UV_PYTHON_DOWNLOADS=never uv sync --frozen --no-dev --no-cache
COPY corpus ./corpus
COPY eval ./eval
COPY demo ./demo
COPY deploy ./deploy
COPY media ./media
COPY --from=web /web/out ./web/out
# A missing system library should fail the build, not the service.
RUN .venv/bin/python -c 'import cv2, demo.server, origin.perception' && ffmpeg -version && ffprobe -version

# deploy.sh gives this user the folder that holds the daily counts.
RUN useradd --uid 1000 --create-home origin && install -d -o origin /data
USER origin
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 ORIGIN_DATA_DIR=/data PORT=8080
# Listens on 0.0.0.0:$PORT. Exits at once without GEMINI_API_KEY, which Secret Manager supplies.
CMD ["python", "-m", "deploy.server"]
