"""Measure which part of the source frame a stretch of the submission shows.

Whole-frame hashes miss a picture that was cropped or given bars. Where a match already says which moment of
which source to look at, local features register the two frames and the pixels then confirm or refute it.
No crop size or position is assumed: the visible region is whatever the registration measures.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from origin.contracts import Correspondence

FPS = 4.0  # stills compared per second
SIDE = 320  # longer side of a still, in pixels
REGISTERED = 10  # stills registered per stretch; the pixel check then uses all of them
MIN_INLIERS = 12
MAX_SHEAR = 0.03  # an edit crops and scales along the axes; anything else is a chance fit
SAME_VIEW = 0.04  # of the source frame; registrations closer than this agree
MIN_AGREEING = 3
MIN_CORRELATION = 0.8
MIN_HELD = 0.7  # share of the stretch in which the picture has to agree
NEARBY = (0.75, 1.0, 1.5, 2.0, 3.0)  # seconds either side at which the picture should fit worse
MIN_GAIN = 0.01  # correlation
MIN_INFORMATIVE = 4
REACH = 1.0  # seconds a picture may run on past the sound that located it
MIN_CUT = 0.05  # of the width or height; a smaller crop is not told apart from registration error

View = tuple[float, float, float, float]  # left, top, right, bottom in source frame fractions, may exceed 0..1


@dataclass(frozen=True)
class Stills:
    """Grey frames of one file by time. `load` returns the frame at an index."""

    times: np.ndarray
    load: Callable[[int], np.ndarray]

    def at(self, t: float) -> np.ndarray | None:
        """The still nearest to `t`, if one was sampled there."""
        if not len(self.times):
            return None
        i = int(np.abs(self.times - t).argmin())
        return self.load(i) if abs(self.times[i] - t) <= 0.5 / FPS + 1e-6 else None


@dataclass(frozen=True)
class Framing:
    """What was measured for one stretch of the submission."""

    start: float
    end: float
    mirrored: bool
    view: View
    spread: float  # largest deviation between the agreeing registrations
    registered: int
    compared: int
    matched: int
    informative: int
    correlation: float
    correlation_nearby: float

    @property
    def region(self) -> View:
        """The part of the source frame that is left. Bars around a whole picture leave all of it."""
        left, top, right, bottom = self.view
        return max(left, 0.0), max(top, 0.0), min(right, 1.0), min(bottom, 1.0)

    @property
    def cropped(self) -> bool:
        left, top, right, bottom = self.region
        return min(right - left, bottom - top) + self.spread <= 1 - MIN_CUT

    @property
    def located(self) -> bool:
        """The picture fits this moment of the source clearly better than the moments around it.

        Without this, two recordings in the same room, or a still shot, would pass for the same footage.
        """
        here, nearby = 1 - self.correlation, 1 - self.correlation_nearby
        return self.informative >= MIN_INFORMATIVE and nearby - here >= max(MIN_GAIN, 0.4 * here)


def _features(image: np.ndarray):
    points, descriptors = cv2.SIFT_create(nfeatures=800).detectAndCompute(image, None)
    return np.array([p.pt for p in points], np.float32).reshape(-1, 2), descriptors


def _register(query: np.ndarray, reference: np.ndarray) -> View | None:
    """Where the corners of the query frame fall in the reference frame."""
    q_points, q_desc = _features(query)
    r_points, r_desc = _features(reference)
    if min(len(q_points), len(r_points)) < MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher().knnMatch(q_desc, r_desc, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < MIN_INLIERS:
        return None
    q = q_points[[m.queryIdx for m in good]]
    r = r_points[[m.trainIdx for m in good]]
    matrix, inliers = cv2.estimateAffine2D(q, r, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if matrix is None or max(abs(matrix[0, 1]), abs(matrix[1, 0])) > MAX_SHEAR:
        return None
    kept = inliers.ravel().astype(bool)
    q, r = q[kept], r[kept]
    height, width = query.shape
    # Points bunched in one corner say little about where the opposite edge lies.
    if len(q) < MIN_INLIERS or (q.std(axis=0) < (0.08 * width, 0.08 * height)).any():
        return None
    (scale_x, left), (scale_y, top) = (np.polyfit(q[:, k], r[:, k], 1) for k in (0, 1))
    if min(scale_x, scale_y) <= 0.1:
        return None
    full_height, full_width = reference.shape
    return (
        float(left / full_width),
        float(top / full_height),
        float((left + scale_x * width) / full_width),
        float((top + scale_y * height) / full_height),
    )


def _agreed(views: list[View]) -> tuple[View, float, int] | None:
    """The view most registrations agree on, how far those spread, and how many they are."""
    if len(views) < MIN_AGREEING:
        return None
    table = np.array(views)
    close = np.abs(table[:, None] - table[None]).max(axis=2) <= SAME_VIEW
    group = table[close[close.sum(axis=1).argmax()]]
    if len(group) < max(MIN_AGREEING, len(views) / 2):
        return None
    view = np.median(group, axis=0)
    return tuple(view.tolist()), float(np.abs(group - view).max()), len(group)


def _correlation(query: np.ndarray, reference: np.ndarray, view: View) -> float:
    """Of the two pictures, where the source frame is visible. Bars are left out."""
    height, width = query.shape
    full_height, full_width = reference.shape
    left, top, right, bottom = view
    matrix = np.array(
        [
            [(right - left) * full_width / width, 0, left * full_width],
            [0, (bottom - top) * full_height / height, top * full_height],
        ]
    )
    seen = cv2.warpAffine(reference, matrix, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def inside(low: float, high: float, size: int) -> slice:
        margin = 2
        first = max(0.0, -low / (high - low)) * size + margin
        last = min(1.0, (1 - low) / (high - low)) * size - margin
        return slice(int(np.ceil(first)), max(int(last), 0))

    area = inside(top, bottom, height), inside(left, right, width)
    a, b = query[area].astype(np.float32), seen[area].astype(np.float32)
    if min(a.shape) < 16 or min(a.std(), b.std()) < 3.0:  # near-uniform pictures prove nothing
        return 0.0
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))


def _edges(first: float, last: float, cuts: list[float], duration: float) -> tuple[float, float]:
    """Sampling finds an end only to one still; a detected cut in that gap says exactly where it is."""
    step = 1 / FPS
    start = next((c for c in cuts if first - step - 0.05 <= c <= first + 0.05), first)
    end = next((c for c in cuts if last - 0.05 < c <= last + step + 0.05), last + step)
    return max(start, 0.0), min(end, duration)


def measure(
    lead: Correspondence, submission: Stills, source: Stills, cuts: list[float], duration: float
) -> Framing | None:
    """Check the picture at the source clock of `lead`. None unless the two are the same picture.

    A lead from sound says nothing about the picture, so both orientations are tried and the
    picture may run on a little past the sound. A lead from the picture fixes both.
    """
    heard = lead.modality == "audio"
    rate = (lead.reference.end - lead.reference.start) / (lead.query.end - lead.query.start)

    def clock(t: float) -> float:
        return lead.reference.start + (t - lead.query.start) * rate

    reach = REACH if heard else 0.0
    inside = (submission.times >= lead.query.start - reach) & (submission.times < lead.query.end + reach)
    rows = [i for i in np.flatnonzero(inside) if source.at(clock(submission.times[i])) is not None]
    core = [i for i in rows if lead.query.start <= submission.times[i] < lead.query.end]
    if len(core) < MIN_INFORMATIVE:
        return None

    def still(i: int, mirrored: bool) -> np.ndarray:
        frame = submission.load(i)
        return cv2.flip(frame, 1) if mirrored else frame

    chosen = [core[k] for k in np.unique(np.linspace(0, len(core) - 1, REGISTERED).astype(int))]
    best = None
    for mirrored in (False, True) if heard else (lead.mirrored,):
        views = [_register(still(i, mirrored), source.at(clock(submission.times[i]))) for i in chosen]
        agreed = _agreed([v for v in views if v])
        if agreed and (best is None or agreed[2] > best[0][2]):
            best = agreed, mirrored
    if best is None:
        return None
    (view, spread, registered), mirrored = best

    here, nearby = {}, {}
    for i in rows:
        frame, t = still(i, mirrored), clock(submission.times[i])
        here[i] = _correlation(frame, source.at(t), view)
        others = [source.at(t + sign * shift) for shift in NEARBY for sign in (-1, 1)]
        others = [_correlation(frame, other, view) for other in others if other is not None]
        nearby[i] = float(np.median(others)) if others else here[i]
    agrees = {i for i in rows if here[i] >= MIN_CORRELATION and here[i] >= nearby[i]}
    within = [i for i in core if i in agrees]
    if not within:
        return None
    first, last = within[0], within[-1]
    if first == core[0]:
        while first - 1 in agrees:
            first -= 1
    if last == core[-1]:
        while last + 1 in agrees:
            last += 1
    span = [i for i in rows if first <= i <= last]
    matched = [i for i in span if i in agrees]
    if len(matched) < MIN_HELD * len(span):
        return None
    if heard:
        start, end = _edges(submission.times[first], submission.times[last], cuts, duration)
    else:
        start, end = lead.query.start, lead.query.end
        if len(matched) < MIN_HELD * len(core):
            return None
    return Framing(
        start=float(start),
        end=float(end),
        mirrored=mirrored,
        view=view,
        spread=spread,
        registered=registered,
        compared=len(span),
        matched=len(matched),
        informative=sum(
            nearby[i] <= here[i] - max(MIN_GAIN, 0.4 * (1 - here[i])) for i in matched
        ),
        correlation=float(np.mean([here[i] for i in matched])),
        correlation_nearby=float(np.mean([nearby[i] for i in matched])),
    )
