"""Measure which part of the source frame a stretch of the submission shows.

Whole-frame hashes miss a picture that was cropped or given bars. Where a match already says which moment of
which source to look at, local features register the two frames and the pixels then confirm or refute it.
No crop size or position is assumed: the visible region is whatever the registration measures.
Where the picture stops being the source's, the result stops too, however well the sound runs on.

Hash matches bridge short stretches without a matching frame, so `parts` checks what is shown there.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from origin.contracts import Correspondence, Modality

from .decode import FPS, Stills

REGISTERED = 10  # stills registered per stretch; the pixel check then uses all of them
MIN_INLIERS = 12
MAX_SHEAR = 0.03  # an edit crops and scales along the axes; anything else is a chance fit
SAME_VIEW = 0.04  # of the source frame; registrations closer than this agree
MIN_AGREEING = 3
MIN_CORRELATION = 0.8
MIN_HELD = 0.7  # share of an uninterrupted stretch that has to fit best at its own moment
NEARBY = (0.75, 1.0, 1.5, 2.0, 3.0)  # seconds either side at which the picture should fit worse
MIN_GAIN = 0.01  # correlation
BESIDE = 0.5  # seconds either side; a picture frozen for a second or more is still the same on one of them
MIN_MOTION = 0.002  # correlation lost over that time; re-encoding a frozen picture changes less than a tenth of it
MIN_INFORMATIVE = 4
REACH = 1.0  # seconds a picture may run on past the sound that located it
MIN_CUT = 0.05  # of the width or height; a smaller crop is not told apart from registration error

View = tuple[float, float, float, float]  # left, top, right, bottom in source frame fractions, may exceed 0..1


@dataclass(frozen=True)
class Framing:
    """What was measured for one uninterrupted stretch of the submission."""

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
    correlation_beside: float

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
        Frozen stills are never informative, however different the footage before and after them is.
        """
        here, nearby = 1 - self.correlation, 1 - self.correlation_nearby
        return self.informative >= MIN_INFORMATIVE and nearby - here >= max(MIN_GAIN, 0.4 * here)


@dataclass(frozen=True)
class Part:
    """A stretch of a picture match in which every still shows the source."""

    start: float
    end: float
    stills: int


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


def clock(lead: Correspondence) -> Callable[[float], float]:
    """Submission time to source time, by this match."""
    rate = (lead.reference.end - lead.reference.start) / (lead.query.end - lead.query.start)
    return lambda t: lead.reference.start + (t - lead.query.start) * rate


def _still(submission: Stills, i: int, mirrored: bool) -> np.ndarray:
    frame = submission.load(i)
    return cv2.flip(frame, 1) if mirrored else frame


def _registered(
    lead: Correspondence, submission: Stills, source: Stills, rows: list[int], mirrored: bool
) -> tuple[View, float, int] | None:
    """The view that stills spread over `rows` agree on."""
    at = clock(lead)
    views = []
    for k in np.unique(np.linspace(0, len(rows) - 1, REGISTERED).astype(int)):
        reference = source.at(at(submission.times[rows[k]]))
        if reference is not None and (view := _register(_still(submission, rows[k], mirrored), reference)):
            views.append(view)
    return _agreed(views)


def _edges(first: float, last: float, cuts: list[float], duration: float) -> tuple[float, float]:
    """Sampling finds an end only to one still; a detected cut in that gap says exactly where it is.

    The still before `first` does not belong, and a cut is reported up to `late` after it happened. So a cut
    just after that still may be where the other picture began, and must not hide it.
    """
    step, late = 1 / FPS, 0.05
    start = max((c for c in cuts if first - step + late < c <= first + late), default=first)
    end = min((c for c in cuts if last + 1e-6 < c <= last + step + late), default=last + step)
    return max(start, 0.0), min(end, duration)


def _stretches(rows: list[int], fits: set[int], same_picture: set[int]) -> list[list[int]]:
    """Runs of stills that fit, first and last included.

    One still may fail to fit best at its own moment, as long as it does show the source's picture. A still
    that fails verification ends the run, and so do two in a row that are not placed.
    """
    runs: list[list[int]] = []
    for i in rows:
        if i not in fits:
            continue
        previous = runs[-1][-1] if runs else None
        if previous is not None and (i - previous == 1 or (i - previous == 2 and i - 1 in same_picture)):
            runs[-1] += range(previous + 1, i + 1)
        else:
            runs.append([i])
    return runs


def _without_frozen_ends(run: list[int], moving: set[int]) -> list[int]:
    """Cut off a second or more of frozen picture at either end: its pixels do not say when it is from.

    Between moving stretches it stays, because the picture is placed on both sides of it.
    """
    placed = [k for k, i in enumerate(run) if i in moving]
    if not placed:
        return []
    first, last = placed[0], placed[-1]
    return run[first if first >= FPS else 0 : last + 1 if len(run) - 1 - last >= FPS else len(run)]


def parts(
    lead: Correspondence,
    submission: Stills,
    source: Stills,
    cuts: list[float],
    duration: float,
    recognised: Callable[[float], bool],
) -> tuple[list[Part], list[float]]:
    """A picture match without the stills that could not be verified, and the times of those.

    `recognised` tells whether the frame hashes agree at a submission time. Where they do not, the pixels decide.
    """
    at, times = clock(lead), submission.times
    rows = [int(i) for i in np.flatnonzero((times >= lead.query.start) & (times < lead.query.end))]
    unverified = [i for i in rows if not recognised(float(times[i]))]
    if unverified:
        agreed = _registered(lead, submission, source, rows, lead.mirrored)
        view = agreed[0] if agreed else (0.0, 0.0, 1.0, 1.0)

        def shown(i: int) -> bool:
            frame = _still(submission, i, lead.mirrored)
            # At a cut inside the source, the nearest still can lie on the other side of it.
            others = (source.at(at(times[i]) + shift) for shift in (0.0, -1 / FPS, 1 / FPS))
            return any(o is not None and _correlation(frame, o, view) >= MIN_CORRELATION for o in others)

        unverified = [i for i in unverified if not shown(i)]
    if not unverified:
        return [Part(lead.query.start, lead.query.end, len(rows))], []

    found = []
    for run in _stretches(rows, set(rows) - set(unverified), set()):
        if len(run) < 2:  # a lone still between others is too little to claim
            continue
        start, end = _edges(times[run[0]], times[run[-1]], cuts, duration)
        start = lead.query.start if run[0] == rows[0] else max(start, lead.query.start)
        end = lead.query.end if run[-1] == rows[-1] else min(end, lead.query.end)
        found.append(Part(float(start), float(end), len(run)))
    return found, [float(times[i]) for i in unverified]


def measure(
    lead: Correspondence,
    submission: Stills,
    source: Stills,
    cuts: list[float],
    duration: float,
    source_duration: float,
) -> list[Framing]:
    """The stretches in which the picture is the source's, at the source clock of `lead`. Often none.

    A lead from sound says nothing about the picture, so both orientations are tried, every stretch has to
    be placed by its own pixels, and the picture may run on a little past the sound. A lead from the
    picture fixes orientation and time; only its framing is measured.
    """
    heard = lead.modality is Modality.AUDIO
    at = clock(lead)
    reach = REACH if heard else 0.0
    # Map both file boundaries back onto the query clock. Neither a nearby
    # still nor a cut after the last sample can extend the source.
    rate = (lead.reference.end - lead.reference.start) / (lead.query.end - lead.query.start)
    earliest = max(0.0, lead.query.start - lead.reference.start / rate)
    latest = min(duration, lead.query.end + (source_duration - lead.reference.end) / rate)
    inside = (submission.times >= max(earliest, lead.query.start - reach)) & (
        submission.times < min(latest, lead.query.end + reach)
    )
    rows = [int(i) for i in np.flatnonzero(inside) if source.at(at(submission.times[i])) is not None]
    core = {i for i in rows if lead.query.start <= submission.times[i] < lead.query.end}
    if len(core) < MIN_INFORMATIVE:
        return []

    ordered = sorted(core)
    best = None
    for mirrored in (False, True) if heard else (lead.mirrored,):
        agreed = _registered(lead, submission, source, ordered, mirrored)
        if agreed and (best is None or agreed[2] > best[0][2]):
            best = agreed, mirrored
    if best is None:
        return []
    (view, spread, registered), mirrored = best

    def correlations(i: int, shifts: list[float]) -> list[float]:
        frame, t = _still(submission, i, mirrored), at(submission.times[i])
        others = (source.at(t + shift) for shift in shifts)
        return [_correlation(frame, other, view) for other in others if other is not None]

    here, nearby, beside = {}, {}, {}
    fits, same_picture, moving = set(), set(), set()
    for i in rows:
        (here[i],) = correlations(i, [0.0])
        around = correlations(i, [sign * shift for shift in NEARBY for sign in (-1, 1)])
        nearby[i] = float(np.median(around)) if around else here[i]
        beside[i] = max(correlations(i, [-BESIDE, BESIDE]), default=here[i])
        if here[i] - beside[i] >= MIN_MOTION:
            moving.add(i)
        if here[i] >= MIN_CORRELATION:
            same_picture.add(i)
            if here[i] >= nearby[i] or not heard:
                fits.add(i)
        # At a cut inside the source, the nearest still can lie on the other side of it.
        elif max(correlations(i, [-1 / FPS, 1 / FPS]), default=0.0) >= MIN_CORRELATION:
            same_picture.add(i)

    found = []
    for run in _stretches(rows, fits, same_picture):
        if heard:
            run = _without_frozen_ends(run, moving)
        matched = [i for i in run if i in fits]
        if not core.intersection(run) or len(matched) < max(MIN_INFORMATIVE, MIN_HELD * len(run)):
            continue
        start, end = _edges(submission.times[run[0]], submission.times[run[-1]], cuts, duration)
        if not heard:
            start = lead.query.start if run[0] == ordered[0] else max(start, lead.query.start)
            end = lead.query.end if run[-1] == ordered[-1] else min(end, lead.query.end)
        start, end = max(start, earliest), min(end, latest)
        if end <= start:
            continue
        found.append(
            Framing(
                start=float(start),
                end=float(end),
                mirrored=mirrored,
                view=view,
                spread=spread,
                registered=registered,
                compared=len(run),
                matched=len(matched),
                informative=sum(
                    i in moving and nearby[i] <= here[i] - max(MIN_GAIN, 0.4 * (1 - here[i])) for i in matched
                ),
                correlation=float(np.mean([here[i] for i in matched])),
                correlation_nearby=float(np.mean([nearby[i] for i in matched])),
                correlation_beside=float(np.mean([beside[i] for i in matched])),
            )
        )
    return found
