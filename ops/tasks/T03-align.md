# T03 Alignment and reconstruction
Wave 1 · Needs: T00

Implement `ports.Aligner`. This is the core of the product.

- Align visual and audio separately: vote on offset for speeds 0.5 to 2.0, extract multiple segments per source, refine boundaries.
- `reconstruct`: choose a consistent set of correspondences covering the submission; fill holes with unattributed blocks.
- Derive edits arithmetically: removed (source gap), reordered (source time runs backwards), repeated, speed, mirrored, audio replaced (the two modalities disagree).
- Every output cites `measured` evidence carrying the numbers behind it.

Test with synthetic `Fingerprint` objects; no video needed.

Accept: exact recovery of a three-source montage with one reorder, one removal and one audio swap; random hashes yield a fully unattributed timeline; a static run of identical hashes does not produce a confident match.
