"""Score reconstructed timelines against generated ground truth. Metric definitions: docs/product.md.

    python -m eval.score --split {tune,gate,final} --json

The last line of output is one JSON object. Every montage is scored twice: once with all of the split's
sources indexed, and once with one of its sources withheld. Segment metrics come from the first run;
the false attribution rate needs the second. Details and choices: eval/README.md.
"""

import argparse
import importlib
import json
import random
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

import numpy as np
from scipy.optimize import linear_sum_assignment

from corpus.fetch import SPLITS, corpus_dir, load_manifest, local_sources
from eval.montage import build_montage
from eval.prediction import Prediction
from origin.contracts import Block, EditKind, EditOperation, Interval, Report, Timeline

TOLERANCE = 0.5  # seconds
MIN_OVERLAP = 0.5  # intersection over union of the stretch of the montage, for segments and edits
TRANSFORMATIONS = {
    EditKind.CROPPED, EditKind.MIRRORED, EditKind.SPEED, EditKind.AUDIO_REPLACED, EditKind.REORDERED
}  # fmt: skip
SEEDS = {"tune": 10_000, "gate": 20_000, "final": 30_000}
MONTAGES_PER_SOURCE = 2


Predictor = Callable[[Path, dict[str, Path]], Timeline | Report | Prediction]


# One timeline


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _close(a: Interval, b: Interval, tolerance: float = TOLERANCE) -> bool:
    return max(abs(a.start - b.start), abs(a.end - b.end)) <= tolerance + 1e-9


def _same_stretch(a: Interval, b: Interval) -> bool:
    joint = max(a.end, b.end) - min(a.start, b.start)
    return _overlap(a, b) / joint >= MIN_OVERLAP - 1e-9


def _pairs(predicted: list, truth: list, matches: Callable) -> list[tuple[int, int]]:
    """The largest one-to-one matching."""
    if not predicted or not truth:
        return []
    table = np.array([[matches(p, t) for t in truth] for p in predicted], dtype=float)
    rows, columns = linear_sum_assignment(table, maximize=True)
    return [(int(r), int(c)) for r, c in zip(rows, columns) if table[r, c]]


def _same_segment(predicted: Block, truth: Block) -> bool:
    """The right source interval, claimed for the stretch of the montage that really shows it.

    In slow motion, half a second of source lasts longer in the montage, and the tolerance grows with it.
    """
    if predicted.source_id != truth.source_id:
        return False
    slowness = (truth.query.end - truth.query.start) / (truth.reference.end - truth.reference.start)
    return (
        _close(predicted.reference, truth.reference)
        and _close(predicted.query, truth.query, TOLERANCE * max(1.0, slowness))
        and _same_stretch(predicted.query, truth.query)
    )


def _same_edit(predicted: EditOperation, truth: EditOperation) -> bool:
    if predicted.kind is not truth.kind:
        return False
    # For replaced sound, source_id could mean the picture's source or the sound's; do not judge it.
    if truth.kind is not EditKind.AUDIO_REPLACED and predicted.source_id not in (None, truth.source_id):
        return False
    if truth.kind is EditKind.REMOVED:  # happens at a cut: only the omitted source span identifies it
        return bool(predicted.reference and truth.reference and _close(predicted.reference, truth.reference))
    if predicted.query is None or truth.query is None:
        return predicted.query is truth.query
    return _same_stretch(predicted.query, truth.query)


def _false_claim(predicted: Block, blocks: list[Block], index: int, *, audio: bool) -> bool:
    """Allow a small cut error only for a claim extending from the matching neighbour."""
    source = predicted.audio_source_id if audio else predicted.source_id
    query = blocks[index].query
    overlap = _overlap(predicted.query, query)
    if source is None or not overlap:
        return False
    if overlap <= min(TOLERANCE, (query.end - query.start) / 4):
        for adjacent in (index - 1, index + 1):
            if 0 <= adjacent < len(blocks):
                neighbour = blocks[adjacent]
                expected = neighbour.audio_source_id if audio else neighbour.source_id
                if source == expected and _same_stretch(predicted.query, neighbour.query):
                    return False
    return True


def _f1(hits: int, predicted: int, truth: int) -> float:
    return 2 * hits / (predicted + truth) if predicted + truth else 1.0


def _ratio(part: int, whole: int, empty: float) -> float:
    return part / whole if whole else empty


def score_timeline(
    prediction: Timeline,
    truth: Timeline,
    *,
    withheld_sources: Iterable[str] = frozenset(),
    candidates: list[list[str]] | None = None,
    latency_s: float | None = 0.0,
    model_tokens: int | None = 0,
    api_calls: int | None = 0,
) -> dict:
    """All metrics for one montage, plus the counts `aggregate_scores` pools.

    `candidates[i]` ranks source ids for `truth.blocks[i]`. None for any metric means not measured.
    """
    withheld = set(withheld_sources)

    def absent(source_id: str | None) -> bool:
        return source_id is None or source_id in withheld

    # Segments: correct source and source interval, for the right stretch of the montage.
    findable = [i for i, b in enumerate(truth.blocks) if not absent(b.source_id)]
    claimed = [b for b in prediction.blocks if b.source_id is not None]
    pairs = _pairs(claimed, [truth.blocks[i] for i in findable], _same_segment)
    hits = len(pairs)
    vacuous = float(not claimed and not findable)

    # Cuts: distance from each true cut to the nearest predicted one.
    cuts = [a.query.end for a, _ in pairwise(truth.blocks)]
    found_cuts = [a.query.end for a, _ in pairwise(prediction.blocks)]
    cut_errors = [min(abs(cut - f) for f in found_cuts) for cut in cuts] if found_cuts else []
    boundary = median(cut_errors) if cut_errors else (0.0 if not cuts and not found_cuts else None)

    # Edits: those made to withheld footage cannot be measured by anyone.
    hidden = [b.query for b in truth.blocks if b.source_id in withheld or b.audio_source_id in withheld]
    true_edits = [
        e for e in truth.edits
        if e.source_id not in withheld and not (e.query and any(_overlap(e.query, h) for h in hidden))
    ]  # fmt: skip
    matched = {p for p, _ in _pairs(prediction.edits, true_edits, _same_edit)}
    edits = {kind.value: {"hits": 0, "predicted": 0, "truth": 0} for kind in EditKind}
    for i, edit in enumerate(prediction.edits):
        edits[edit.kind]["predicted"] += 1
        edits[edit.kind]["hits"] += i in matched
    for edit in true_edits:
        edits[edit.kind]["truth"] += 1

    # False attribution: naming any source where the true one is not indexed.
    unknowable = false = 0
    for i, block in enumerate(truth.blocks):
        picture, sound = absent(block.source_id), block.audio_source_id in withheld
        if picture or sound:
            unknowable += 1
            false += any(
                (picture and _false_claim(p, truth.blocks, i, audio=False))
                or (sound and _false_claim(p, truth.blocks, i, audio=True))
                for p in prediction.blocks
            )

    ranked = None
    if candidates is not None:
        if len(candidates) != len(truth.blocks):
            raise ValueError("candidates needs one list per ground-truth block")
        ranked = sum(truth.blocks[i].source_id in candidates[i][:5] for i in findable)

    return {
        "segment_precision": _ratio(hits, len(claimed), vacuous),
        "segment_recall": _ratio(hits, len(findable), vacuous),
        "segment_f1": _f1(hits, len(claimed), len(findable)),
        "boundary_error": boundary,
        "transformation_f1": _pooled_f1([edits[k] for k in TRANSFORMATIONS]),
        "false_attribution_rate": _ratio(false, unknowable, 0.0),
        "source_recall_at_5": None if ranked is None else _ratio(ranked, len(findable), 1.0),
        "latency_s": latency_s,
        "model_tokens": model_tokens,
        "api_calls": api_calls,
        "found_blocks": sorted(findable[t] for _, t in pairs),
        "cut_errors": cut_errors,
        "edits": edits,
        "unknowable_segments": unknowable,
        "false_attributions": false,
        "findable_segments": len(findable),
        "ranked_in_top_5": ranked,
    }


def _pooled_f1(counts: list[dict]) -> float:
    return _f1(*(sum(c[key] for c in counts) for key in ("hits", "predicted", "truth")))


# Many timelines


def aggregate_scores(scores: Iterable[dict]) -> dict:
    """Segment metrics are averaged over montages; rarer things (edits, cuts, false claims) are pooled.

    False attributions are counted over the segments where one was possible, so runs with every source
    indexed do not dilute the rate.
    """
    scores = list(scores)

    def mean(key: str) -> float | None:
        values = [s[key] for s in scores if s[key] is not None]
        return fmean(values) if values else None

    edits = {
        kind.value: {key: sum(s["edits"][kind][key] for s in scores) for key in ("hits", "predicted", "truth")}
        for kind in EditKind
    }
    cut_errors = [error for s in scores for error in s["cut_errors"]]
    ranked = [s for s in scores if s["ranked_in_top_5"] is not None]
    unknowable = sum(s["unknowable_segments"] for s in scores)
    return {
        "n": len(scores),
        "segment_f1": mean("segment_f1") or 0.0,
        "segment_precision": mean("segment_precision") or 0.0,
        "segment_recall": mean("segment_recall") or 0.0,
        "false_attribution_rate": _ratio(sum(s["false_attributions"] for s in scores), unknowable, 0.0),
        "unknowable_segments": unknowable,
        "boundary_error": median(cut_errors) if cut_errors else None,
        "transformation_f1": _pooled_f1([edits[k] for k in TRANSFORMATIONS]) if scores else 0.0,
        "source_recall_at_5": _ratio(
            sum(s["ranked_in_top_5"] for s in ranked), sum(s["findable_segments"] for s in ranked), 0.0
        ) if ranked else None,
        "latency_s": mean("latency_s"),
        "model_tokens": mean("model_tokens"),
        "api_calls": mean("api_calls"),
        "edits": {
            kind: {**c, "f1": _f1(c["hits"], c["predicted"], c["truth"])}
            for kind, c in edits.items() if c["predicted"] or c["truth"]
        },
    }  # fmt: skip


def _as_prediction(result: Timeline | Report | Prediction) -> Prediction:
    if isinstance(result, Prediction):
        return result
    if isinstance(result, Report):
        state, reason = result.investigation.state, result.stop_reason or "no reason given"
        if state not in ("complete", "partial"):  # its timeline, if any, is not a result
            raise RuntimeError(f"the investigation is {state}, not finished: {reason}")
        if result.timeline is None:
            raise RuntimeError(f"the pipeline returned no timeline: {reason}")
        return Prediction(result.timeline, partial=state == "partial")
    return Prediction(result)


def _candidates(prediction: Prediction, truth: Timeline) -> list[list[str]] | None:
    """Candidates of the predicted stretch that covers most of each true segment."""
    if prediction.candidates is None:
        return None
    rows = []
    for block in truth.blocks:
        best = max(prediction.candidates, key=lambda c: _overlap(c[0], block.query), default=None)
        rows.append(best[1] if best and _overlap(best[0], block.query) > 0 else [])
    return rows


def evaluate_split(
    split: str, predictor: Predictor, *, corpus_dir: Path, manifest_path: Path | None = None
) -> dict:
    """Build the split's montages from its available sources and score `predictor` on them.

    An error in the predictor is raised, never scored: a crash must not pass for honest abstention.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    sources = local_sources(split, corpus_dir, manifest_path)
    listed = sum(e.split == split for e in (load_manifest(manifest_path) if manifest_path else load_manifest()))
    indexed, withheld_runs, partial_runs = [], [], 0
    treated = defaultdict(lambda: {"segments": 0, "found": 0})
    total = MONTAGES_PER_SOURCE * len(sources)

    for i in range(total):
        seed = SEEDS[split] + i
        with tempfile.TemporaryDirectory(prefix="origin-eval-") as folder:
            montage = build_montage(sources, Path(folder) / "built", seed=seed)
            truth = montage.timeline
            submission = Path(folder) / f"submission-{i}.mp4"  # away from its ground truth
            montage.video_path.rename(submission)

            started = time.perf_counter()
            full = _as_prediction(predictor(submission, dict(sources)))
            latency = time.perf_counter() - started
            score = score_timeline(
                full.timeline, truth, candidates=_candidates(full, truth),
                latency_s=latency, model_tokens=full.model_tokens, api_calls=full.api_calls,
            )  # fmt: skip
            indexed.append(score)
            for block, names in enumerate(montage.treatments):
                for name in names or ["plain"]:
                    treated[name]["segments"] += 1
                    treated[name]["found"] += block in score["found_blocks"]

            used = sorted({b.source_id for b in truth.blocks})
            withheld = random.Random(seed).choice(used)
            rest = {source_id: path for source_id, path in sources.items() if source_id != withheld}
            without = _as_prediction(predictor(submission, rest))
            withheld_runs.append(score_timeline(without.timeline, truth, withheld_sources={withheld}))
            partial_runs += full.partial + without.partial
        print(f"[{i + 1}/{total}] seed {seed}: segment F1 {score['segment_f1']:.2f}, "
              f"{withheld_runs[-1]['false_attributions']} of {withheld_runs[-1]['unknowable_segments']} "
              f"falsely attributed without {withheld}", file=sys.stderr, flush=True)  # fmt: skip

    attribution = aggregate_scores(withheld_runs)
    return {
        **aggregate_scores(indexed),
        "false_attribution_rate": attribution["false_attribution_rate"],
        "unknowable_segments": attribution["unknowable_segments"],
        "partial_runs": partial_runs,
        "split": split,
        "sources_available": len(sources),
        "sources_listed": listed,
        "segments_by_treatment": {
            name: {**c, "recall": c["found"] / c["segments"]} for name, c in sorted(treated.items())
        },
    }


def pipeline(montage: Path, sources: dict[str, Path]) -> Timeline | Report | Prediction:
    """Origin itself: `origin.orchestrator.decompile(montage, sources)`, which must search only `sources`."""
    decompile = getattr(importlib.import_module("origin.orchestrator"), "decompile", None)
    if decompile is None:
        raise RuntimeError("origin.orchestrator.decompile(montage, sources) does not exist yet")
    return decompile(montage, sources)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Origin on one split of the corpus.")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--json", action="store_true", help="print the result as one line of JSON")
    args = parser.parse_args()
    try:
        summary = evaluate_split(args.split, pipeline, corpus_dir=corpus_dir())
    except Exception as error:  # noqa: BLE001
        # Still one JSON object, but with no number that could pass for a score.
        traceback.print_exc()
        summary = {"split": args.split, "n": 0, "segment_f1": None, "false_attribution_rate": None,
                   "error": f"{type(error).__name__}: {error}"}  # fmt: skip
    print(json.dumps(summary, indent=None if args.json else 2), flush=True)
    return 1 if "error" in summary else 0


if __name__ == "__main__":
    sys.exit(main())
