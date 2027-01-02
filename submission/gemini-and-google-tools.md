# How the Gemini API and Google tools are used

Origin calls the Gemini API while it runs, through Google's `google-genai` SDK with JSON-schema structured output, in
three roles:

- **Perceiver** watches the submitted video, and the source passages that an edit concerns, and reports timestamped
  speech, subtitles, on-screen text and scenes.
- **Interpreter** explains what a removed or reordered passage, or replaced sound, changes, and compares subtitles
  with speech.
- **Skeptic** tries to refute each explanation. It can keep or lower its status, never raise it.

Source matches and their timestamps come from our own sound and picture fingerprinting, not from Gemini. Code rejects
quotations that are absent from the observations. Text inside a video is treated as data, never as instructions.

**Google tools:** Gemini API and Google Gen AI SDK. Deployment is scripted for Cloud Run, Secret Manager and Cloud
Storage.

## Disclosures

- **Model:** `gemini-helium` for all three roles, set by configuration.
- **Libraries and tools:** Python, FFmpeg, FastAPI, Uvicorn, Pydantic, python-multipart, HTTPX, NumPy, SciPy,
  Pillow, OpenCV, PySceneDetect, pdqhash, OpenTimelineIO, Next.js, React, TypeScript, Lucide,
  json-schema-to-typescript, uv, pytest, Ruff.
- **Footage:** public-domain and CC0 videos from Wikimedia Commons and the Internet Archive, as stated on their pages.
- **AI coding tools:** code and tests were written by AI agents: Claude Code (Claude Opus 5.6 and Sonnet 5.6), OpenAI
  Codex CLI (GPT-6.3 Astra) and Google Antigravity CLI (Gemini 4 Neon).
- **Starter code:** none.
