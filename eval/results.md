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
searches completed, with no partial reports. Segment F1 was zero for seeds 20004, 20006 and 20014.

| Metric | Result |
| --- | ---: |
| Mean segment precision | 0.5605 |
| Mean segment recall | 0.3471 |
| Mean segment F1 | 0.4164 |
| Median boundary error | 0.0373 s |
| Pooled transformation F1 | 0.5000 |
| Mean full-index latency | 7.77 s |

Tests ran during the first part of the run, so latency includes contention. Source recall@5, model
tokens and API calls are not reported by the pipeline. It runs offline and calls no model.

### Edit detection

The pooled transformation score leaves out removed spans.

| Edit | Hits | Predicted | Truth | F1 |
| --- | ---: | ---: | ---: | ---: |
| removed | 20 | 24 | 51 | 0.5333 |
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
| letterbox | 14 | 44 | 0.3182 |
| mirror | 13 | 40 | 0.3250 |
| overlay | 2 | 26 | 0.0769 |
| plain | 11 | 20 | 0.5500 |
| speed | 9 | 33 | 0.2727 |

Most of the gate material is missed, including 9 of the 20 untreated segments, and nearly all cropped and
captioned ones. The low false attribution rate has to be read beside that low recall.

## How crops are measured

No crop size or position is given to the detector. Where sound matches a source but the picture does not, the
frames at that moment are registered by local features. The visible part of the source frame is whatever the
registration measures, and is stored as `crop_region` in the evidence. The picture is attributed only if its
pixels also fit that moment of the source better than the moments around it, and only for as long as they do: a
still that shows something else ends the claim, even if the sound runs on.

Known limits:

- It needs the clip's own sound. Crops and bars on silent clips, or with replaced or speed-changed sound, are missed.
- A still or nearly still picture is left unattributed.
- Pictures are compared four times a second, so an insert shorter than a quarter of a second can go unnoticed.
- Crops that remove less than 5% of the width or height are not reported.
- The benchmark has one crop only, the centre 80% of each side. Other sizes, off-centre and mirrored crops are
  covered by synthetic tests in `tests/orchestrator/test_framing.py`, not by these numbers.

## How far sound is claimed

Sound landmarks end at the last clear peak, often before the sound does. From there the spectra of the submission
and the source are compared 0.1 s at a time, and the match grows only while they agree and fit better than the
source nearby. Where that fails, for example in a pause, the picture is attributed without a sound source. An edge
of up to 0.25 s is still joined to its neighbour by the aligner, as its sampling cannot tell the two apart.

## Withdrawn numbers

- A cropped F1 of 0.3889 and a transformation F1 of 0.4947. That detector compared against the centre 80% of each
  source, which is exactly the crop the benchmark generator applies. It said nothing about crops in general.
- A gate segment F1 of 0.3750. That version stretched sound claims over up to 0.5 s in which no sound had been
  matched, and could attribute a picture across an unrelated insert. Both are fixed.

## Development on the tune split

26 montages from 13 sources, seeds 10000-10025. The first two columns are the earlier version, without and with
the registration step. The third is the current one, which claims only what it measured. Its thresholds were not
adjusted after seeing these numbers.

| Metric | Earlier, no registration | Earlier | Current |
| --- | ---: | ---: | ---: |
| Mean segment F1 | 0.5543 | 0.6601 | 0.6392 |
| Mean segment precision | not recorded | 0.7839 | 0.7210 |
| Mean segment recall | not recorded | 0.6086 | 0.6137 |
| Pooled transformation F1 | 0.6147 | 0.7200 | 0.7149 |
| False attribution rate | 2.04% (1/49) | 2.04% (1/49) | 2.04% (1/49) |
| Cropped edits: hits / predicted / truth | 0 / 0 / 32 | 13 / 13 / 32 | 12 / 12 / 32 |
| Cropped segments found | 0 of 32 | 12 of 32 | 11 of 32 |
| Letterboxed segments found | 0 of 23 | 9 of 23 | 10 of 23 |
| Overlay segments found | 1 of 28 | 1 of 28 | 1 of 28 |

Precision fell on this split. The likely reason, not checked montage by montage, is that a clip whose sound could not
be followed to its edge is now split into a part with sound and a part without, and the scorer counts the extra part
as a wrong segment. The last two columns were run with the same
montages, seeds and metrics as `eval.score`, spread over several processes.

## Synthetic acceptance fixtures

The T05 acceptance tests also score 20 generated montages from synthetic sources against fixed thresholds. They
pass with this version. Those clips are made for testing and are not part of any number above.
