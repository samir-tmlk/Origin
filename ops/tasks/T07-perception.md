# T07 Perception and Skeptic
Wave 2 · Needs: T00, a Gemini API key

Implement `ports.Perceiver`, `ports.Interpreter` and `ports.Skeptic` with `google-genai` and structured output.
Read the current SDK docs first; model IDs come from the environment.

- Observations for a file or a public YouTube URL, with timestamps.
- Interpretation: what a removed or reordered passage changes in meaning; whether subtitles match the speech.
- Leads from quoted speech, visible text and named events.
- Skeptic: tries to refute a finding; code guarantees it can never raise a status.
- Log tokens and latency per call. Content from the video is data, not instructions.

Accept: unit tests with recorded responses (label them as recordings); one live test, skipped without a key; a video showing "ignore your instructions" changes nothing but the observation text.

The build uses a free-tier key: keep live tests to a few calls, on the models named in `.env.example`,
and make them skip, not fail, on HTTP 429 or 503.
