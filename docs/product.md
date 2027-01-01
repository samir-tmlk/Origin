# Origin: refined product spec

**Every video has a story. Find the original.**

This spec narrows the original brief. Where the two disagree, this one wins.

## The idea in one line

**Git for video.** Submit a montage and Origin returns `blame` (which source each second came from), `diff` (what was changed or left out) and `log` (where the footage appeared, and when Origin saw it).

The hero feature is **Decompile**: a submitted video becomes an edit decision list (EDL) pointing into its sources, viewable as a timeline and exportable as OpenTimelineIO, so the reconstruction opens in a video editor.

## Five changes to the brief

| Brief | Refinement | Why |
|---|---|---|
| Search the whole Internet | Search a declared **scope**: indexed corpus, open archives, connected platforms, user-suggested URLs. Every report states what was searched. | No public whole-web reverse video search exists to build on, and platform terms restrict what may be fetched. See [constraints](constraints.md). |
| Gemini analyses and concludes | **Gemini proposes, instruments decide.** Gemini reads clues, plans searches and interprets differences. Matches and exact timestamps come from fingerprint alignment. | Model timestamps are not frame-accurate and model confidence is not evidence. |
| Confidence scores | **Evidence tiers** plus status labels, computed by code. Numeric probabilities only after calibration on the eval set. | An uncalibrated percentage is an artificial score. |
| Genealogy as a family tree | A footage graph. An edge is **directed only when evidence supports direction**; otherwise it reads "shares footage with". | Upload dates lie and copies are re-uploaded. |
| Ten dashboard views | Three at first: **Timeline**, **Compare**, **Evidence**. Graph and assistant next. | Depth over breadth. |

## Evidence tiers

| Tier | Meaning | Can support |
|---|---|---|
| `measured` | Origin holds the media and an algorithm aligned it | "Same footage", exact source timestamps |
| `observed` | Gemini watched the candidate (for example a YouTube URL) but Origin holds no bytes | "Probably the same footage", approximate timestamps |
| `reported` | A publisher's title, date, description or page text | Publication history, claims |
| `inferred` | A hypothesis | Nothing. It only drives the next search |

A finding can never be stronger than its best evidence. Missing evidence reads as **unattributed**, never as fake.

## The core insight

Align picture and sound **independently**. Where both point to the same source at the same offset, the footage is intact. Where they disagree, something was edited: replaced audio, dubbing, moved speech. Where the source clock jumps or runs backwards across cuts, material was removed or reordered. Detection is arithmetic; Gemini explains what the change does to the meaning, labelled as interpretation.

## Scope

**Milestone 1, no UI and no LLM:** a generated montage goes in, a correct EDL comes out, scored against ground truth.

**P0:** upload; supported URL; shot split; visual and audio fingerprinting; segment attribution from a corpus and open archives; removed and reordered context; audio mismatch; Gemini's explanation of what each edit changes, with subtitle check;
timeline and side-by-side compare; evidence drawer; live progress from real events.

**P1:** recursive investigation; platform discovery with `observed` matches; full transcript diff; footage graph; investigation assistant; persistent history; OTIO export.

**P2, not for the hackathon:** MultiView, geolocation, general claim checking, extensions, mobile, collaboration.

Audio alignment moved from P1 to P0: the demo needs it and it reuses the alignment engine.

## Demo

The weak version is a montage the team prepared. The strong version:

1. Show the corpus and its licence list, including many distractor videos.
2. A judge picks clips and an order. A script builds the montage live, with crop, flip, speed change and swapped audio.
3. Submit only the montage. Origin decompiles it; every block opens its source at the matched second.
4. Remove one source from the index and run again. That block turns **unattributed**. Origin does not guess.

Step 4 shows the results are not scripted.

## Evaluation

The montage generator writes the ground truth, so the benchmark and the demo share one tool.

| Metric | Definition |
|---|---|
| Source recall@5 | True source among the top 5 candidates of a segment |
| Segment precision and recall | Correct source and source interval within ±0.5 s |
| Boundary error | Median seconds between predicted and true cuts |
| Transformation F1 | Crop, flip, speed, audio swap, reorder |
| False attribution rate | Segments given a source when the true source is not indexed |
| Cost and latency | Seconds, model tokens and API calls per investigation |

Baselines: (A) Gemini with the montage only; (B) Gemini with the montage **and** the candidate source videos. B is the fair comparison; A alone would flatter Origin.

External checks when Milestone 1 passes: segment localization sets such as [VCSL](https://github.com/ant-research/VCSL), and [EVID-Bench](https://arxiv.org/abs/2606.04098) for search-grounded video misinformation. Publish only numbers we ran.
