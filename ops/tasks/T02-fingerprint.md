# T02 Fingerprint and index
Wave 1 · Needs: T00 (frame and audio helpers from T01 at integration)

Implement `ports.Fingerprinter` and `ports.Index`.

- Visual: PDQ hash per sampled frame (`pdqhash`), ignore near-uniform frames, mirrored variant for queries.
- Audio: spectral-peak pair landmarks on mono 16 kHz.
- Index: persists to `ORIGIN_DATA_DIR`; `candidates` votes over both modalities.

Decode with your own small FFmpeg calls until T01 lands, then switch at integration.

Accept: on generated clips, a 5 s excerpt re-encoded at half resolution ranks its source in the top 5 among 20 distractors; same for audio alone and for a mirrored excerpt. Report recall per transformation, including the ones that fail.
