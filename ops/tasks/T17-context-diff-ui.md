# T17 Cut-context & splice forensics UI
Wave 4 · Needs: T11, T16

Upgrade `web/` to display the deceptive-cut and social-context findings produced by T16, preserving Origin's search-engine simplicity (not a dashboard, no invented percentages or progress bars, keyboard accessible, status never by colour alone).

1. **Cut-Context Diff section:**
   - Whenever a `Report` contains `Evidence` with `data.kind === "context_diff"`, show the recovered surrounding speech inline:
     - Clearly distinguish **Kept in clip** text from **Cut before**, **Cut between**, and **Cut after** passages using explicit text badges (`Removed before`, `Removed between`, `Removed after`, `In submitted clip`) alongside visual highlighting.
     - Show the source title, evidence tier (`measured` vs `observed`), and a clickable external link to the source video at the recovered timestamp (e.g. YouTube `&t=...s`, opened safely with `rel="noopener noreferrer"` and strictly `http:`/`https:` URLs only).
     - Link directly to the Evidence drawer for the underlying diff and Skeptic-checked semantic-shift findings.

2. **Splice anomaly markers on the timeline:**
   - Whenever `Report` contains `Evidence` with `data.kind === "splice_anomaly"`, render clickable, keyboard-focusable markers at the corresponding timestamps on the Submission timeline track (including inside unattributed blocks), opening the Evidence drawer with timestamp, modality (`audio`/`visual`), and measured score.

3. **Preserve existing T09/T11 behavior:**
   - Keep live API submission, the one-click judge demo, synchronized compare players, and the visible `Fixture data` banner whenever fixture data is shown.
   - Regenerate types via `npm run generate` if contracts changed; do not hand-edit generated contract types.

Accept: `npm run typecheck` and `npm run build` pass; tests verify `context_diff` (with removed passages highlighted and safe `https:` timestamp link) and `splice_anomaly` timeline markers render accurately, ignore unsafe non-http(s) URLs, and degrade cleanly when a report has neither.

Sandbox: the home folder is not writable, so run npm with `--cache "$PWD/.conductor/npm"`. Commit `package-lock.json` if dependencies change.
