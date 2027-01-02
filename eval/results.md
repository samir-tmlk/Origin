# T05 offline decompilation

Run from the repository root with the local manifest corpus in `$ORIGIN_DATA_DIR/corpus`.

```sh
.venv/bin/python -m eval.score --split gate --json
```

The scorer generated 20 montages from all 10 gate sources using seeds 20000–20019. Each montage ran
once against the full split and once with a used source withheld. The synthetic acceptance fixtures
are excluded from these numbers. See [scoring rules](README.md) for tolerances and pooling.

## Gate results with centre-crop matching

The false attribution rate was **2.56% (1/39)**. The false attribution occurred on seed 20018
with `falcon9-launch-crs-12` withheld. All 40 calls completed, with zero partial reports.
Seeds 20004, 20006, 20010, 20011 and 20014 scored zero segment F1.

| Metric | Result |
| --- | ---: |
| Mean segment precision | 0.4767 |
| Mean segment recall | 0.2218 |
| Mean segment F1 | 0.2911 |
| Median boundary error | 0.1007 s |
| Pooled transformation F1 | 0.4947 |
| Mean full-index latency | 6.27 s |

Other tests ran concurrently, so latency includes contention. The Report interface leaves
source recall@5, model tokens and API call counts unmeasured. The pipeline runs offline.
The scorer called `decompile` from revision `0b33ce4`, including crop provenance on correspondences.
It reproduced the accuracy scores and treatment counts from `f3f7d45`. The scorer supplies source
paths directly, so the CLI tests cover corpus discovery and error handling separately.

### Edit detection

The pooled transformation score excludes removed spans.

| Edit | Hits | Predicted | Truth | F1 |
| --- | ---: | ---: | ---: | ---: |
| removed | 15 | 16 | 51 | 0.4478 |
| reordered | 3 | 6 | 9 | 0.4000 |
| speed_change | 14 | 17 | 33 | 0.5600 |
| mirrored | 11 | 12 | 40 | 0.4231 |
| cropped | 7 | 14 | 22 | 0.3889 |
| audio_replaced | 12 | 12 | 25 | 0.6486 |

### Segment recovery

A segment may have multiple treatments. Segment recovery requires matching the source interval
within tolerance. An edit can score on overlap even when the segment fails that stricter check.

| Treatment | Found | Total | Recall |
| --- | ---: | ---: | ---: |
| audio_swap | 11 | 25 | 0.4400 |
| crop | 3 | 22 | 0.1364 |
| letterbox | 0 | 44 | 0.0000 |
| mirror | 8 | 40 | 0.2000 |
| overlay | 1 | 26 | 0.0385 |
| plain | 9 | 20 | 0.4500 |
| speed | 11 | 33 | 0.3333 |

The pipeline missed every letterboxed segment and all but one overlay segment. Only three of
22 cropped segments met the interval tolerance. The low false attribution rate should be read
alongside the low recall.

## Development run

Before adding centre-crop comparisons and grouping short audio edges into continuous picture blocks,
mean segment F1 was 0.2434 and pooled transformation F1 was 0.4048. The system found 0 of 22 cropped
segments and 0 of 44 letterboxed segments. It made one false attribution in 39 withheld segments
(2.56%, seed 20018). All 40 calls completed without a partial report.

The gate split was reused during development, so the runs share the same material.
The final split was not scored.

## Synthetic acceptance fixtures

The T05 acceptance scorer generated 20 montages from 10 synthetic sources (seeds 10000–10019).
After the crop citation and CLI error-handling changes, all 40 searches completed with zero
partial reports and **0 false attributions in 21 withheld segments**. These fixtures passed
the acceptance thresholds. The gate corpus above shows substantially harder cases.
