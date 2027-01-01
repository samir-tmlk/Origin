"""What a real report may claim: its matches, its sound, and the edits its matches show."""

import pytest

from origin.api import _fixture
from origin.contracts import (
    Block,
    Correspondence,
    EditKind,
    EditOperation,
    Interval,
    Investigation,
    LedgerEvent,
    Modality,
    Report,
    Tier,
    Timeline,
)
from origin.ledger import fold_report

V, A = Modality.VISUAL, Modality.AUDIO
RECORDED = _fixture.load()
REAL = RECORDED.investigation.model_copy(
    update={"submission": RECORDED.investigation.submission.model_copy(update={"sha256": "a" * 64})}
)


def span(pair) -> Interval | None:
    return Interval(start=pair[0], end=pair[1]) if pair else None


def match(ident, source, modality, query, reference, **fields) -> Correspondence:
    """A match `c…` whose own evidence is `e-c…`."""
    return Correspondence(
        id=ident,
        source_id=source,
        modality=modality,
        query=span(query),
        reference=span(reference),
        score=0.9,
        evidence_ids=[f"e-{ident}"],
        **fields,
    )


def evidence(ident, tier=Tier.MEASURED):
    return RECORDED.evidence[0].model_copy(update={"id": ident, "tier": tier})


def fold(matches, blocks=None, edit=None, extra=(), investigation: Investigation = REAL) -> Report:
    items = [("evidence", evidence(f"e-{m.id}")) for m in matches if f"e-{m.id}" not in {e.id for e in extra}]
    items += [("evidence", e) for e in extra]
    items += [("correspondence", m) for m in matches]
    if edit or blocks:
        timeline = Timeline(
            submission_asset_id=investigation.submission.id,
            duration=20,
            blocks=blocks or [Block(query=span((0, 20)))],
            edits=[edit] if edit else [],
        )
        items.append(("timeline", timeline))
    events = [
        LedgerEvent(
            seq=seq,
            investigation_id=investigation.id,
            kind=kind,
            payload=item.model_dump(mode="json"),
            at=investigation.created_at,
        )
        for seq, (kind, item) in enumerate(items)
    ]
    return fold_report(events, investigation=investigation)


@pytest.mark.parametrize(
    ("tier", "kept"),
    [(Tier.MEASURED, True), (Tier.OBSERVED, True), (Tier.REPORTED, False), (Tier.INFERRED, False)],
)
def test_a_match_outside_any_timeline_still_has_to_be_seen(tier, kept):
    matches = [match("c1", "a", V, (0, 7), (40, 47))]
    if kept:
        assert fold(matches, extra=[evidence("e-c1", tier)]).correspondences == matches
    else:
        with pytest.raises(ValueError, match="match 'c1'"):
            fold(matches, extra=[evidence("e-c1", tier)])


def test_only_a_recording_may_give_a_block_sound_that_nothing_matched():
    picture, sound = match("c1", "a", V, (0, 20), (40, 60)), match("c2", "a", A, (0, 20), (40, 60))

    def block(*cited):
        at = {"source_id": "a", "reference": span((40, 60))}
        heard = {"audio_source_id": "a", "audio_reference": span((40, 60))}
        return [Block(query=span((0, 20)), **at, **heard, correspondence_ids=cited)]

    with pytest.raises(ValueError, match="sound source"):
        fold([picture], block("c1"))
    assert fold([picture], block("c1"), investigation=RECORDED.investigation).timeline
    assert fold([picture, sound], block("c1", "c2")).timeline


FIRST, SECOND = match("c1", "a", V, (0, 7), (40, 47)), match("c2", "a", V, (7, 14), (12, 19))
BACKWARDS = [FIRST, SECOND]
ONWARDS = [match("c1", "a", V, (0, 7), (0, 7)), match("c2", "a", V, (7, 14), (20, 27))]
AGAIN = [match("c1", "a", V, (0, 7), (0, 7)), match("c2", "a", V, (7, 14), (2, 9))]
AROUND = [match("c1", "a", V, (0, 7), (0, 7)), match("c2", "a", V, (12, 20), (7, 15))]
THROUGH = [match("c1", "a", V, (0, 7), (0, 7)), match("c2", "a", V, (12, 20), (12, 20))]
FASTER = [match("c1", "a", V, (0, 7), (0, 14), speed=2)]
PICTURE = match("c1", "a", V, (0, 14), (0, 14))


@pytest.mark.parametrize(
    ("kind", "matches", "source", "query", "reference", "kept"),
    [
        (EditKind.REORDERED, BACKWARDS, "a", (7, 14), (12, 19), True),
        (EditKind.REORDERED, ONWARDS, "a", (7, 14), (20, 27), False),
        (EditKind.REORDERED, BACKWARDS, "a", (7, 14), (30, 37), False),
        (EditKind.REORDERED, [SECOND], "a", (7, 14), (12, 19), False),
        (EditKind.REORDERED, [match("c1", "b", V, (0, 7), (40, 47)), SECOND], "a", (7, 14), (12, 19), False),
        (EditKind.REMOVED, BACKWARDS, "a", None, (19, 40), True),
        (EditKind.REMOVED, ONWARDS, "a", (6.95, 7.05), (7, 20), True),
        (EditKind.REMOVED, ONWARDS, "a", (12, 13), (7, 20), False),  # not where the source jumps
        (EditKind.REMOVED, ONWARDS, "a", None, (7, 30), False),  # nothing shows the source after it
        (EditKind.REMOVED, ONWARDS, "a", None, None, False),
        (EditKind.REPEATED, AGAIN, "a", (7, 12), (2, 7), True),
        (EditKind.REPEATED, AGAIN, "a", (7, 14), (2, 9), False),  # 7-9 was not used before
        (EditKind.REPEATED, AGAIN, "a", (2, 7), (2, 7), False),  # this is the first use
        (EditKind.REPEATED, BACKWARDS, "a", (7, 14), (12, 19), False),
        (EditKind.INSERTED, AROUND, None, (7, 12), None, True),
        (EditKind.INSERTED, THROUGH, None, (7, 12), None, False),  # the source ran on meanwhile
        (EditKind.SPEED, FASTER, "a", (0, 7), (0, 14), True),
        (EditKind.SPEED, BACKWARDS, "a", (7, 14), (12, 19), False),
        (EditKind.MIRRORED, [match("c1", "a", V, (0, 7), (0, 7), mirrored=True)], "a", (0, 7), (0, 7), True),
        (EditKind.MIRRORED, [match("c1", "a", A, (0, 7), (0, 7))], "a", (0, 7), (0, 7), False),
        (EditKind.CROPPED, [FIRST], "a", (0, 7), (40, 47), False),
        (EditKind.AUDIO_REPLACED, BACKWARDS, "a", (7, 14), (12, 19), False),
        (EditKind.AUDIO_REPLACED, [PICTURE, match("c2", "b", A, (3, 9), (50, 56))], "b", (3, 9), (50, 56), True),
        (EditKind.AUDIO_REPLACED, [PICTURE, match("c2", "a", A, (3, 9), (50, 56))], "a", (3, 9), (50, 56), True),
        (EditKind.AUDIO_REPLACED, [PICTURE, match("c2", "a", A, (3, 9), (3, 9))], "a", (3, 9), (3, 9), False),
        (EditKind.AUDIO_REPLACED, [match("c2", "b", A, (3, 9), (50, 56))], "b", (3, 9), (50, 56), False),
        (EditKind.AUDIO_REPLACED, [PICTURE, match("c2", "b", A, (3, 9), (50, 56))], "b", (3, 12), None, False),
        (EditKind.SUBTITLE_MISMATCH, [FIRST], "a", (0, 2), (40, 42), True),
        (EditKind.SUBTITLE_MISMATCH, [FIRST], "a", (0, 2), (10, 12), False),
    ],
)
def test_an_edit_is_kept_only_if_its_matches_show_it(kind, matches, source, query, reference, kept):
    edit = EditOperation(
        kind=kind,
        source_id=source,
        query=span(query),
        reference=span(reference),
        evidence_ids=[f"e-{m.id}" for m in matches],
    )
    if kept:
        assert fold(matches, edit=edit).timeline.edits == [edit]
    else:
        with pytest.raises(ValueError, match=f"{kind.value} edit is not shown"):
            fold(matches, edit=edit)


def test_matches_an_edit_does_not_cite_do_not_count():
    sound = match("c2", "b", A, (3, 9), (50, 56))
    edit = EditOperation(
        kind=EditKind.AUDIO_REPLACED, source_id="b", query=span((3, 9)), evidence_ids=["e-c1"]
    )
    with pytest.raises(ValueError, match="audio_replaced edit is not shown"):
        fold([PICTURE, sound], edit=edit)


def test_footage_the_timeline_uses_was_not_removed():
    blocks = [
        Block(query=m.query, source_id="a", reference=m.reference, correspondence_ids=[m.id]) for m in BACKWARDS
    ]
    blocks.append(Block(query=span((14, 20))))
    for reference, kept in (((19, 40), True), ((13, 41), False)):
        edit = EditOperation(
            kind=EditKind.REMOVED, source_id="a", reference=span(reference), evidence_ids=["e-c1", "e-c2"]
        )
        if kept:
            assert fold(BACKWARDS, blocks, edit).timeline.edits == [edit]
        else:
            with pytest.raises(ValueError, match="removed edit is not shown"):
                fold(BACKWARDS, blocks, edit)


@pytest.mark.parametrize(
    "matches",
    [
        [FIRST],
        [FIRST, match("c2", "a", V, (0, 7), (40, 47))],  # a second copy of it
        [FIRST, match("c2", "a", V, (7, 14), (50, 57))],  # a later passage
    ],
)
def test_footage_a_cited_match_runs_through_was_not_removed(matches):
    edit = EditOperation(
        kind=EditKind.REMOVED,
        source_id="a",
        reference=span((41, 43)),
        evidence_ids=[f"e-{m.id}" for m in matches],
    )
    with pytest.raises(ValueError, match="removed edit is not shown"):
        fold(matches, edit=edit)


def test_a_match_may_overrun_the_cut_only_where_the_timeline_shows_another_source():
    """c1 would run on to second 10 of `a`, but the timeline has `b` from second 7."""
    matches = [
        match("c1", "a", V, (0, 10), (0, 10)),
        match("c2", "b", V, (7, 12), (70, 75)),
        match("c3", "a", V, (12, 20), (30, 38)),
    ]
    edit = EditOperation(
        kind=EditKind.REMOVED, source_id="a", reference=span((7, 30)), evidence_ids=["e-c1", "e-c3"]
    )

    def block(query, source, reference, cited):
        return Block(
            query=span(query), source_id=source, reference=span(reference), correspondence_ids=[cited]
        )

    first, last = block((0, 7), "a", (0, 7), "c1"), block((12, 20), "a", (30, 38), "c3")
    shown = [first, block((7, 12), "b", (70, 75), "c2"), last]
    assert fold(matches, shown, edit).timeline.edits == [edit]
    with pytest.raises(ValueError, match="removed edit is not shown"):
        fold(matches, [first, Block(query=span((7, 12))), last], edit)


def test_an_unmirrored_match_does_not_show_a_flip():
    edit = EditOperation(kind=EditKind.MIRRORED, source_id="a", query=span((0, 7)), evidence_ids=["e-c1"])
    with pytest.raises(ValueError, match="mirrored edit is not shown"):
        fold([FIRST], edit=edit)


CROP = {"from_correspondences": ["c1"], "query_seconds": [0, 7], "crop_region": [0.1, 0.1, 0.9, 0.9]}


@pytest.mark.parametrize(
    ("tier", "changes", "kept"),
    [
        (Tier.MEASURED, {}, True),
        (Tier.OBSERVED, {}, False),
        (Tier.MEASURED, {"crop_region": None}, False),  # a measurement, but not of the framing
        (Tier.MEASURED, {"crop_region": [0, 0, 1, 1]}, False),  # the whole frame
        (Tier.MEASURED, {"crop_region": [0.9, 0.1, 0.1, 0.9]}, False),
        (Tier.MEASURED, {"crop_region": ["0", "0", "1", "0.5"]}, False),
        (Tier.MEASURED, {"from_correspondences": ["c2"]}, False),
        (Tier.MEASURED, {"from_correspondences": "c1"}, False),
        (Tier.MEASURED, {"query_seconds": [0, 3]}, False),
    ],
)
def test_a_crop_needs_a_measurement_of_the_framing_of_its_match(tier, changes, kept):
    edit = EditOperation(
        kind=EditKind.CROPPED, source_id="a", query=span((0, 7)), evidence_ids=["e-c1", "framing"]
    )
    framing = evidence("framing", tier).model_copy(update={"data": CROP | changes})
    if kept:
        assert fold([FIRST], edit=edit, extra=[framing]).timeline.edits == [edit]
    else:
        with pytest.raises(ValueError, match="cropped edit is not shown"):
            fold([FIRST], edit=edit, extra=[framing])


def test_another_copy_of_the_alignment_does_not_show_a_crop():
    edit = EditOperation(
        kind=EditKind.CROPPED, source_id="a", query=span((0, 7)), evidence_ids=["e-c1", "copy"]
    )
    with pytest.raises(ValueError, match="cropped edit is not shown"):
        fold([FIRST], edit=edit, extra=[evidence("copy")])
