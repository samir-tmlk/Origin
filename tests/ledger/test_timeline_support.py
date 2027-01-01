"""A folded timeline is of its own submission, and cited matches bear out its attributions."""

import pytest

from origin.api import _fixture
from origin.contracts import (
    Correspondence,
    EditKind,
    EditOperation,
    Interval,
    LedgerEvent,
    Modality,
    ProvenanceEdge,
    Report,
    Status,
    Tier,
)
from origin.ledger import fold_report


def fold(recorded: Report):
    items = [
        *(("evidence", e) for e in recorded.evidence),
        *(("correspondence", c) for c in recorded.correspondences),
        ("timeline", recorded.timeline),
        *(("finding", f) for f in recorded.findings),
        *(("edge", e) for e in recorded.edges),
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
    recorded.timeline.edits, recorded.findings = [], []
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


@pytest.mark.parametrize("tier", [Tier.OBSERVED, Tier.REPORTED, Tier.INFERRED])
def test_only_a_measurement_gives_a_block_its_exact_source_interval(tier):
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


@pytest.mark.parametrize("cited", [True, False])
def test_sound_is_not_taken_from_the_picture_where_other_sound_was_matched(cited):
    recorded = _fixture.load()
    sound_from_elsewhere(recorded, Interval(start=100, end=105))
    block = recorded.timeline.blocks[1]
    block.audio_source_id, block.audio_reference = block.source_id, block.reference
    if not cited:
        block.correspondence_ids.remove("a1")
    with pytest.raises(ValueError, match="sound source"):
        fold(recorded)


def test_an_observed_sound_match_does_not_give_an_exact_sound_interval():
    recorded = _fixture.load()
    sound_from_elsewhere(recorded, Interval(start=100, end=105))
    recorded.evidence.append(recorded.evidence[0].model_copy(update={"id": "e3", "tier": Tier.OBSERVED}))
    recorded.correspondences[-1].evidence_ids = ["e3"]
    with pytest.raises(ValueError, match="sound source"):
        fold(recorded)


def citing(tier: Tier) -> Report:
    """The fixture, with one more piece of evidence, `weak`, of the given tier."""
    recorded = _fixture.load()
    recorded.evidence.append(recorded.evidence[0].model_copy(update={"id": "weak", "tier": tier}))
    return recorded


@pytest.mark.parametrize("status", [s for s in Status if s is not Status.INSUFFICIENT])
def test_inferred_evidence_alone_establishes_no_finding(status):
    recorded = citing(Tier.INFERRED)
    recorded.findings[0].evidence_ids, recorded.findings[0].status = ["weak"], status
    with pytest.raises(ValueError, match="inferred"):
        fold(recorded)
    recorded.findings[0].status = Status.INSUFFICIENT
    assert fold(recorded).findings == recorded.findings


def test_a_replaced_finding_no_longer_has_to_be_supported():
    recorded = citing(Tier.INFERRED)
    bad = recorded.findings[0].model_copy(update={"id": "f0", "evidence_ids": ["weak"]})
    recorded.findings[0].supersedes = "f0"
    recorded.findings.insert(0, bad)
    assert fold(recorded).findings == recorded.findings[1:]


@pytest.mark.parametrize("tier", [Tier.OBSERVED, Tier.REPORTED, Tier.INFERRED])
def test_a_detected_edit_needs_a_measurement(tier):
    recorded = citing(tier)
    recorded.timeline.edits[0].evidence_ids = ["weak"]
    with pytest.raises(ValueError, match="reordered edit"):
        fold(recorded)


@pytest.mark.parametrize(
    ("tier", "reference", "kept"),
    [
        (Tier.OBSERVED, None, True),
        (Tier.OBSERVED, Interval(start=40, end=42), False),
        (Tier.INFERRED, None, False),
    ],
)
def test_a_subtitle_mismatch_may_be_observed_but_not_placed_in_a_source(tier, reference, kept):
    recorded = citing(tier)
    edit = EditOperation(
        kind=EditKind.SUBTITLE_MISMATCH,
        query=Interval(start=0, end=2),
        reference=reference,
        evidence_ids=["weak"],
    )
    recorded.timeline.edits.append(edit)
    if kept:
        assert edit in fold(recorded).timeline.edits
    else:
        with pytest.raises(ValueError, match="subtitle_mismatch edit"):
            fold(recorded)


@pytest.mark.parametrize(
    ("relation", "evidence", "direction", "tier", "kept"),
    [
        ("shares_footage", "weak", None, Tier.OBSERVED, True),
        ("shares_footage", "weak", None, Tier.REPORTED, False),
        ("same_event", "weak", None, Tier.REPORTED, True),
        ("same_event", "weak", None, Tier.INFERRED, False),
        ("derived_from", "e1", "weak", Tier.REPORTED, True),
        ("derived_from", "e1", "weak", Tier.INFERRED, False),
    ],
)
def test_an_edge_is_no_stronger_than_its_evidence(relation, evidence, direction, tier, kept):
    recorded = citing(tier)
    edge = ProvenanceEdge(
        from_source_id="src_a",
        to_source_id="src_b",
        directed=direction is not None,
        relation=relation,
        evidence_ids=[evidence],
        direction_evidence_ids=[direction] if direction else [],
    )
    recorded.edges.append(edge)
    if kept:
        assert fold(recorded).edges == [edge]
    else:
        with pytest.raises(ValueError, match="edge"):
            fold(recorded)
