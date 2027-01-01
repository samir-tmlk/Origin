# Evaluation

```
python corpus/fetch.py                               # about 0.75 GB into $ORIGIN_DATA_DIR/corpus
python -m eval.montage --split tune --seed 7 --out DIR
python -m eval.score --split tune --json
```

No benchmark number is recorded here. Results belong in `results.md` once they have been run.

## What the scorer needs from the pipeline

`origin.orchestrator.decompile(montage: Path, sources: dict[str, Path])`, searching **only** `sources`
(source id to file). It may return a `Timeline`, a `Report`, or an `eval.score.Prediction`, which also
carries ranked candidates, model tokens and API calls. Whatever is not supplied is reported as `null`.
It is called twice per montage with nearly the same sources, so keep their fingerprints between calls.
Until the function exists the command exits with an error if there is footage to score.
An exception, or a `Report` without a timeline, stops the run: a crash must not count as honest abstention.

## How a split is scored

Two montages are generated per available source, from fixed seeds. Each is scored twice:

1. All of the split's sources are indexed. Every metric except false attribution comes from this run.
2. One source used in the montage is withheld. Its segments should come back unattributed.
   `false_attribution_rate` is the share of such segments given any source, over `unknowable_segments`.

`n` is the number of montages. Montages depend on which sources are available, so only compare runs with
the same `sources_available`. `tune` is for development, `gate` decides, `final` is scored once.

## Ground truth

Output runs at 30 frames per second and every cut falls on a frame. `correspondence_ids` and `evidence_ids`
starting with `truth-` mark generated truth, not findings.

| Edit | Meaning |
|---|---|
| `cropped`, `mirrored`, `speed_change` | Applied to that block. A crop keeps the centre 80% of each side |
| `audio_replaced` | The block's sound comes from elsewhere. `source_id` and `reference` give the sound's origin |
| `reordered` | This block starts earlier in its source than the source's previous block did |
| `repeated` | This block shows material already shown. It is then not also `reordered` |
| `removed` | A span skipped between two successive uses of a source and shown nowhere in the montage. No `query` |

Overlays and black bars have no `EditKind`, so they appear only in `segments_by_treatment`.
A block whose sound is untouched names its own source as `audio_source_id`; a silent source leaves it empty.

## Scoring choices

- A segment is found if the source is right and both ends of the source interval are within 0.5 s, one to one.
- `transformation_f1` pools crop, mirror, speed, replaced audio and reorder, as `docs/product.md` lists. Other
  edits are counted under `edits`. An edit matches if its kind and source agree and it overlaps the true
  stretch by at least half of their union; `removed` is matched on its source span instead.
- `boundary_error` is the median distance from each internal cut to the nearest predicted one. It ignores
  extra cuts, which cost precision instead.
- The outer 0.5 s of a withheld segment is ignored, so a neighbour's slightly late cut is not a false claim.
- Segment metrics are averaged over montages. Edits, cuts and false attributions are pooled.

## Limits

The corpus is mostly US government speech, hearings and space footage. Montages are 640 by 360, have hard
cuts only, one crop size and one overlay design. Good scores here do not show that Origin handles
re-filmed screens, transitions, heavy graphics or other kinds of footage.
