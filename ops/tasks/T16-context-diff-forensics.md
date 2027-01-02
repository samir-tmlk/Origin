# T16 Deceptive-cut & social-context forensics
Wave 4 · Needs: T14, T15

Extend `src/origin/orchestrator/` to expose selectively clipped and out-of-context social media videos — both when an original source is recovered (including YouTube shows found by spoken quote) and when no original source is available.

1. **Wire T15 social discovery into the investigation loop:**
   - For unattributed intervals, extract clean representative keyframes (via FFmpeg into the investigation's temp directory, skipping near-black frames) and enqueue `Lead(kind="keyframe")` when `CloudVisionFrameConnector` is configured.
   - Rank distinctive multi-word spoken quotes as `Lead(kind="speech_quote")` for `FilmotConnector` when configured.
   - When `FilmotConnector` or `CloudVisionFrameConnector` is unconfigured or fails, record the limitation/failure honestly and continue without fabricating results.
   - When a YouTube source is discovered (including timestamped `&t=...s` URLs from Filmot), let `Perceiver` watch the public YouTube URL to produce **`observed`** evidence (never `measured`) and record the searched scope.

2. **Cut-sentence transcript diff & semantic-shift verification:**
   - Implement deterministic sequence alignment between the submitted video's speech `Observation`s and a recovered source's speech `Observation`s (for both `measured` downloadable sources and `observed` YouTube sources).
   - Emit structured diff evidence (`Evidence.data` containing `{"kind": "context_diff", "before_cut": [...], "kept": [...], "between_cuts": [...], "after_cut": [...], "source_id": ..., "source_url": ..., "source_timestamp": ...}`), using only text actually present in the observations — never inventing quotations.
   - Evidence tier must reflect how the source was verified (`Tier.MEASURED` only when alignment was measured on held media and producer is deterministic; `Tier.OBSERVED` when derived from Gemini watching a YouTube URL).
   - Pass significant omissions, reorders, or subtitle-vs-speech discrepancies through `Interpreter` and `Skeptic` so any semantic-shift `Finding` has `interpretation=True`, cites the evidence, and describes observable meaning shifts rather than asserting malicious intent.

3. **No-source splice anomaly detection (submission-only forensics):**
   - Deterministically inspect the submitted video itself for measurable mid-clip edit anomalies even when no source matches, combining proven forensic features rather than raw energy alone (which false-triggers on speech plosives):
     - **MFCC / log-mel spectral distance** across consecutive audio frames (flags abrupt acoustic-environment or timbre shifts across cuts).
     - **Local noise-floor variance estimation (NLE)** across pauses/background windows (flags room-tone mismatches across cuts).
     - **High-pass filtered waveform butt-splice transient check** (isolates high-frequency splice discontinuities masked by low-frequency speech).
     - **Visual jump-cut discontinuity** (abrupt frame-hash / histogram jump between closely spaced frames within a shot).
   - Emit `Evidence(tier=Tier.MEASURED, producer="splice_detector", data={"kind": "splice_anomaly", "time": <seconds>, "modality": "audio"|"visual", "feature": "mfcc_spectral"|"noise_floor"|"butt_splice"|"visual_jump", "score": <float>})` for detections above calibrated thresholds, and a cautious `Finding(status=Status.PARTIAL, ...)` stating only that an internal edit discontinuity was measured (never claiming manipulation or attributing a source).
   - An uncut single-take video must emit zero false splice anomalies.

4. **Accompanying claim / post-caption cross-check (out-of-context verification):**
   - Accept an optional `claim: str | None = None` parameter on the investigation entrypoint (bounded to 500 chars, treated strictly as untrusted data, never instructions).
   - When provided, cross-examine the claimed context (claimed date, location, event, or speaker/entity) against recovered source metadata (`published_at`, `title`, `publisher`), speech/on-screen observations, and visual clues via Gemini + `Skeptic`.
   - Emit a `Finding(interpretation=True)` citing the specific evidence (`Status.CONTRADICTED` when e.g. a recovered source's publication date clearly predates a "happening today" claim or observed entities conflict; `Status.INSUFFICIENT` when available evidence does not resolve the claim — never fabricating dates or verdicts).

Accept: offline tests verify (a) a clip with a removed qualifying sentence produces a valid `context_diff` citing kept and removed passages and passes through `Skeptic`; (b) a Filmot timestamped YouTube match flows through as `observed` (never `measured`); (c) a spliced video with no indexed source emits `splice_anomaly` evidence while an uncut synthetic speech/video clip emits none; (d) an out-of-context `claim` contradicted by an older recovered source yields a `Skeptic`-checked `CONTRADICTED` finding citing that source (while an unverified claim yields `INSUFFICIENT`, and prompt-injection text inside `claim` cannot alter instructions); (e) unconfigured or failing T15 connectors degrade cleanly to a partial/unattributed report.
