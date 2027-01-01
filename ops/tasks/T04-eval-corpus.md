# T04 Corpus, montage generator, scorer
Wave 1 · Needs: T00

- `corpus/manifest.json`: openly licensed videos only, each with URL, licence and checksum; a fetch script; include look-alike distractors and plenty of
  spoken footage (speeches, hearings, briefings) so that removed statements can change the meaning. Media is not committed.
- `eval/montage.py`: from a recipe or a random seed, cut clips with FFmpeg (crop, mirror, speed, overlay, audio swap) and write the ground truth as a `Timeline`.
- `eval/score.py`: the metrics in `docs/product.md`, including false attribution with the true source withheld.
- Split corpus sources into tuning and held-out sets.

Accept: same seed, same montage; every ground truth validates; scoring the truth against itself is perfect and an empty prediction scores zero recall.

The build runner depends on these exact interfaces:

- `python corpus/fetch.py` downloads into `$ORIGIN_DATA_DIR/corpus`, is safe to re-run, and stays under 5 GB.
- `python -m eval.score --split {tune,gate,final} --json` prints one JSON object as its last line, with
  `segment_f1`, `false_attribution_rate` and `n`. It builds montages from a fixed seed per split.
- Splits use different source videos. `tune` is for development, `gate` decides whether a change is kept,
  `final` is scored once for the submission. Score only what is available and report `n`.

Sandbox: while building, try the fetch with `ORIGIN_DATA_DIR=$PWD/.conductor/data`; the runner does the real download after merge.
