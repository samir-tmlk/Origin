# T01 Media
Wave 1 · Needs: T00

Implement `ports.Media`.

- `ingest`: probe with ffprobe, hash the file, reject unsupported, oversized or over-long input.
- `shots`: PySceneDetect. Helpers to sample frames (with timestamps) and extract mono 16 kHz audio.
- All FFmpeg calls: argument lists (no shell), protocol allow-list, timeout.

Accept: tests build their own clips with FFmpeg; duration within 0.1 s; hard cuts found within 0.2 s; a corrupt file and a playlist pointing at a URL are both refused.
