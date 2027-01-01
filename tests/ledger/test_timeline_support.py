"""A folded timeline is of its own submission, and cited matches bear out its attributions."""

import pytest

from origin.api import _fixture
from origin.contracts import Correspondence, Interval, LedgerEvent, Modality, Report, Tier
from origin.ledger import fold_report


def fold(recorded: Report):
    items = [
        *(("evidence", e) for e in recorded.evidence),
        *(("correspondence", c) for c in recorded.correspondences),
        ("timeline", recorded.timeline),
    ]
    events = [
        LedgerEvent(
            seq=seq,
            investigation_id=recorded.investigation.id,
            kind=kind,
            payload=item.model_dump(mode="json"),
            at=recorded.investigation.created_at,
        )
        for seq, (kind, item) in enumerate(items)
    ]
    return fold_report(events, investigation=recorded.investigation)


def sound_from_elsewhere(recorded: Report, reference: Interval) -> None:
    """The second block's sound comes from another source, matched over part of the block."""
    recorded.correspondences.append(
        Correspondence(
            id="a1",
            source_id="src_b",
            modality=Modality.AUDIO,
            query=Interval(start=9, end=14),
            reference=Interval(start=100, end=105),
            score=0.9,
            evidence_ids=["e2"],
        )
    )
    block = recorded.timeline.blocks[1]
    block.audio_source_id, block.audio_reference = "src_b", reference
    block.correspondence_ids.append("a1")


@pytest.mark.parametrize(("field", "value"), [("submission_asset_id", "other"), ("duration", 5.0)])
def test_a_timeline_of_something_else_is_refused(field, value):
    recorded = _fixture.load()
    setattr(recorded.timeline, field, value)
    with pytest.raises(ValueError, match="submission"):
        fold(recorded)


def test_cited_matches_must_exist_even_when_none_are_recorded():
    recorded = _fixture.load()
    recorded.correspondences, recorded.evidence = [], []
    recorded.timeline.edits = []
    with pytest.raises(ValueError, match="unknown correspondence"):
        fold(recorded)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_id", "src_other"),
        ("modality", Modality.AUDIO),
        ("query", Interval(start=0, end=3)),
        ("reference", Interval(start=60, end=67)),
    ],
)
def test_a_match_that_says_something_else_does_not_support_a_block(field, value):
    recorded = _fixture.load()
    setattr(recorded.correspondences[0], field, value)
    with pytest.raises(ValueError, match="picture source"):
        fold(recorded)


@pytest.mark.parametrize("tier", [Tier.REPORTED, Tier.INFERRED])
def test_a_claim_or_a_hypothesis_does_not_make_a_match(tier):
    recorded = _fixture.load()
    recorded.evidence[0].tier = tier
    with pytest.raises(ValueError, match="picture source"):
        fold(recorded)


def test_sound_from_another_source_may_fill_part_of_a_block():
    recorded = _fixture.load()
    sound_from_elsewhere(recorded, Interval(start=100, end=105))
    assert fold(recorded).timeline == recorded.timeline


def test_sound_outside_its_match_is_refused():
    recorded = _fixture.load()
    sound_from_elsewhere(recorded, Interval(start=98, end=105))
    with pytest.raises(ValueError, match="sound source"):
        fold(recorded)


def test_a_picture_match_does_not_attribute_sound_from_another_place():
    recorded = _fixture.load()
    recorded.timeline.blocks[1].audio_source_id = "src_a"
    recorded.timeline.blocks[1].audio_reference = Interval(start=30, end=37)
    with pytest.raises(ValueError, match="sound source"):
        fold(recorded)
