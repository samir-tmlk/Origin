# T05 offline decompilation

Run on 2027-01-02 from the repository root with the manifest corpus in `$ORIGIN_DATA_DIR/corpus`.

```sh
.venv/bin/python -m eval.score --split gate --json
```

The scorer generated 20 montages from all 10 gate sources (seeds 20000–20019). Each was searched twice: once
with every source, once with a used source withheld. See [scoring rules](README.md) for tolerances and pooling.

The gate split is **not untouched material**. Earlier versions of this pipeline were scored on it during
development, so read these numbers as a development result. The `final` split has not been scored.

## Gate results

The false attribution rate was **2.56% (1 of 39)**: seed 20018 with `falcon9-launch-crs-12` withheld. All 40
searches completed, with no partial reports. Segment F1 was zero for seeds 20004, 20006, 20011 and 20014.

| Metric | Result |
| --- | ---: |
| Mean segment precision | 0.5135 |
| Mean segment recall | 0.3081 |
| Mean segment F1 | 0.3750 |
| Median boundary error | 0.1000 s |
| Pooled transformation F1 | 0.5000 |
| Mean full-index latency | 10.27 s |

Tests ran at the same time, so latency includes contention. Source recall@5, model tokens and API calls are
not reported by the pipeline. It runs offline and calls no model.

### Edit detection

The pooled transformation score leaves out removed spans.

| Edit | Hits | Predicted | Truth | F1 |
| --- | ---: | ---: | ---: | ---: |
| removed | 13 | 15 | 51 | 0.3939 |
| reordered | 2 | 5 | 9 | 0.2857 |
| speed_change | 12 | 14 | 33 | 0.5106 |
| mirrored | 17 | 17 | 40 | 0.5965 |
| cropped | 4 | 5 | 22 | 0.2963 |
| audio_replaced | 10 | 10 | 25 | 0.5714 |

### Segment recovery

A segment can have several treatments, and counts as found only if its source interval is within tolerance.
An edit can score on overlap even where the segment fails that stricter check.

| Treatment | Found | Total | Recall |
| --- | ---: | ---: | ---: |
| audio_swap | 10 | 25 | 0.4000 |
| crop | 2 | 22 | 0.0909 |
| letterbox | 15 | 44 | 0.3409 |
| mirror | 13 | 40 | 0.3250 |
| overlay | 1 | 26 | 0.0385 |
| plain | 9 | 20 | 0.4500 |
| speed | 9 | 33 | 0.2727 |

Most of the gate material is missed, including over half of the untreated segments, and nearly all cropped and
captioned ones. The low false attribution rate has to be read beside that low recall.

## How crops are measured

No crop size or position is given to the detector. Where sound matches a source but the picture does not, the
frames at that moment are registered by local features. The visible part of the source frame is whatever the
registration measures, and is stored as `crop_region` in the evidence. The picture is attributed only if its
pixels also fit that moment of the source better than the moments around it.

Known limits:

- It needs the clip's own sound. Crops and bars on silent clips, or with replaced or speed-changed sound, are missed.
- A still or nearly still picture is left unattributed.
- Crops that remove less than 5% of the width or height are not reported.
- The benchmark has one crop only, the centre 80% of each side. Other sizes, off-centre and mirrored crops are
  covered by synthetic tests in `tests/orchestrator/test_framing.py`, not by these numbers.

## Withdrawn numbers

An earlier version of this file reported a cropped F1 of 0.3889 and a transformation F1 of 0.4947. That detector
compared against the centre 80% of each source, which is exactly the crop the benchmark generator applies, and
labelled every match against it as a crop. It said nothing about crops in general, so the code was removed and
the numbers are withdrawn. The crop figures above are lower in part because that knowledge is gone.

## Development on the tune split

The registration step was developed with the `tune` split: 26 montages from 13 sources, seeds 10000–10025. Both
columns are the same code, with the step disabled in the first. Nothing was adjusted after seeing them. Later
edits changed error messages, decoding reuse and recorded evidence fields, not the measurement.

| Metric | Without registration | With registration |
| --- | ---: | ---: |
| Mean segment F1 | 0.5543 | 0.6601 |
| Pooled transformation F1 | 0.6147 | 0.7200 |
| False attribution rate | 2.04% (1/49) | 2.04% (1/49) |
| Cropped edits: hits / predicted / truth | 0 / 0 / 32 | 13 / 13 / 32 |
| Cropped segments found | 0 of 32 | 12 of 32 |
| Letterboxed segments found | 0 of 23 | 9 of 23 |
| Overlay segments found | 1 of 28 | 1 of 28 |

## Synthetic acceptance fixtures

The T05 acceptance tests also score 20 generated montages from synthetic sources against fixed thresholds. They
pass with this version. Those clips are made for testing and are not part of any number above.
