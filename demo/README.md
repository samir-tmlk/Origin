# Demo

```sh
demo/start.sh
```

Then open http://127.0.0.1:3000. It needs `uv`, Node 24 with npm, and FFmpeg. The first start downloads about
260 MB of openly licensed video and builds the web app; later starts reuse the download.

Put `GEMINI_API_KEY`, `ORIGIN_MODEL_PERCEPTION` and `ORIGIN_MODEL_REASONING` in `.env` (`python3 ops/setup.py`).
Without them the demo still reconstructs the edit, and says that nothing was explained.

## The four steps

1. **The corpus.** The page lists every video that is searched, with its author, licence and a link. Several are
   look-alikes: the same hearing, speaker or series.
2. **The montage.** One button draws clips, edits and an order at random and builds the montage. Or pick the clips,
   their order, crop, mirror, speed and replaced sound yourself.
3. **The investigation.** Only the montage file is submitted, as if it had been uploaded. Each block opens its
   source at the matched second, and Gemini explains what the cuts changed.
4. **Without a source.** Choose "Search again without it" beside a source. The same file is searched in a corpus
   that lacks that source, its block turns unattributed, and the report names what was left out.

## How it works

`demo/server.py` is the normal API (`origin.api:create_app`) on the real pipeline, plus these routes:

| Route | Does |
|---|---|
| `GET /demo/corpus` | Sources with credits, whether the index is ready, whether Gemini is configured |
| `GET /demo/corpus/{id}/media` | Plays a source while picking clips |
| `POST /demo/recipe` | Draws clips at random |
| `POST /demo/montages` | Builds a montage from `{"clips": [...]}` (up to 8 clips, 60 seconds) |
| `POST /demo/montages/{id}/investigations` | Investigates that file, leaving out the sources in `{"without": [...]}` |

- The corpus is fingerprinted when the server starts. An investigation that comes earlier waits as `queued`.
- Only the `tune` videos are downloaded. `gate` videos are searched too if they are already in
  `$ORIGIN_DATA_DIR/corpus`. `final` videos never are, because the benchmark scores them once.
- Ogg Theora videos are searched but not offered as clips, because current browsers do not play them.
- Montages and submissions stay in `$ORIGIN_DATA_DIR` until you delete them.
- It listens on this computer only. It has no rate limits, so do not expose it as it is.
