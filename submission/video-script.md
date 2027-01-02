# Demo video: script and shot list

Length **1:50**. The rules require 1 to 2 minutes and only the first 2 minutes are watched. Every shot is a screen
recording of the **deployed app**. No slides, no title cards.

This script has not been rehearsed against a deployed app, because none exists yet.

## Before recording

- The deployed page shows the 18+ notice, no "Fixture data" banner, and no "Gemini is not configured" message.
- The corpus index is ready (the "Preparing the index" line is gone).
- One full investigation has produced an entry under **What the edits change**.
- Browser window at 1920×1080, zoom so that the timeline labels are readable. No keys, consoles or personal tabs.

## Shots

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:10 | Home page, "Find the original." | A clip reaches your group chat. What was it made from, and what was cut out? Origin traces an edited video back to its sources. |
| 0:10–0:22 | Open **The corpus: … videos that are searched** and scroll it | This demo searches thirteen openly licensed videos, each listed with its licence. Not the whole Internet. |
| 0:22–0:40 | Open **Pick the clips and their order**. Change one edit, move one clip, press **Build this montage and investigate it** | I pick clips, then crop, mirror, speed up, swap the sound and reorder. Origin is given only the finished file. |
| 0:40–0:55 | Investigation ledger fills, then the timeline appears. Shorten the wait in editing and show the caption "waiting time cut" | Sound and picture fingerprints find where each part came from, to the second. What it cannot find stays unattributed. |
| 0:55–1:12 | Press play in **Compare**; let it cross two cuts. Press **Evidence** | The source follows the montage, side by side. Every claim opens its evidence and what was searched. |
| 1:12–1:28 | **What the edits change**; open one entry | Gemini watches the passages and explains what an edit changed. A second Gemini role tries to refute it. The matches and timestamps never come from the model. |
| 1:28–1:43 | Under **Sources found**, press **Search again without it**; show the new timeline and "Left out on request" | Now I take one source away and search the same file again. Origin reports what it left out, and does not make up a replacement. |
| 1:43–1:50 | Click **Export the timeline for a video editor**; end on the timeline | The edit exports to a video editor. Origin: every video has a story. |

## Rules for the take

- Set the montage so that two clips come from one speech video with a gap between them. That gives Gemini a removed
  passage to explain. Use **Draw other clips** if the first draw does not suit you.
- **Narrate what actually happens.** Origin often misses cropped parts (see `eval/results.md`). If a block is
  unattributed, say so. Do not edit the result or splice in another run.
- After removing a source, check that its block reads "Unattributed" before saying it does. If it is given another
  source, that is a false match: show it as it is or record a new take, and do not claim it cannot happen.
- If the corpus list shows a number other than thirteen, say that number.
- Add English subtitles if the narration is not in English.
