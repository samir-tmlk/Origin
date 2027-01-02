# Title

Origin

# One-line pitch

Submit an edited video. Origin traces its parts to indexed sources, shows what was cut or changed, and cites the evidence.

# Focus area

Communities and daily life

# Project description

## Problem

A short video can be assembled from longer ones. A sentence can be cut out, two moments swapped, the sound replaced,
the picture mirrored or cropped. Whoever receives the result sees only the result, and has no easy way to check what
it was made from or what was left out.

## Who it helps

People who are sent a clip in a family or neighbourhood group and want to see what surrounded it, and the people they
turn to: community moderators, local reporters, teachers and volunteer fact-checkers. Today Origin shows this on a
small declared collection of public-domain and CC0 videos. It is not yet a tool for checking any clip from the
Internet.

## How it works

Origin is a reverse video search engine that decompiles an edit.

1. **Submit** a video file or a video URL.
2. **Fingerprint.** Origin compares the sound and the picture with its indexed videos, including a mirrored copy and
   faster or slower playback.
3. **Rebuild the edit.** The result is a timeline over the whole submission. Each block points to a source and the
   matched seconds, or reads **unattributed**. Removed passages, reordering, speed changes, mirroring, crops and
   replaced sound are listed as edits.
4. **Explain.** Gemini watches the passages concerned and says what a removal, a reorder or replaced sound changes.
   A second Gemini role tries to refute each explanation.
5. **Check it yourself.** The submission and its source play side by side. Each claim opens its evidence and what was
   searched. The timeline exports as OpenTimelineIO.

**Gemini proposes, instruments decide.** Source matches and timestamps come from signal processing, not from a model.
A missing match never means a video is fake, only that Origin did not find it in what it searched.

## What was measured

On 20 generated montages built from 10 videos (a development split, not untouched data; run without any model):

- With a used source withheld, Origin wrongly gave a source to 1 of 39 segments that should have had none.
- With all sources indexed, mean segment precision was 0.57 and mean segment recall 0.35.
- The median error in cut positions was 0.012 s.

Origin misses much of the material, especially cropped and captioned parts, and shows it as unattributed.
