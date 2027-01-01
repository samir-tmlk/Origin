import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from origin.contracts import Evidence, ProvenanceEdge, Report

FIXTURE = Path(__file__).parents[1] / "fixtures" / "report.json"


def load():
    return json.loads(FIXTURE.read_text())


def test_fixture_is_valid():
    assert Report.model_validate(load()).timeline.blocks[-1].source_id is None


def test_finding_cannot_cite_missing_evidence():
    data = load()
    data["findings"][0]["evidence_ids"] = ["nope"]
    with pytest.raises(ValidationError, match="unknown evidence"):
        Report.model_validate(data)


def test_timeline_cannot_hide_a_gap():
    data = load()
    del data["timeline"]["blocks"][1]
    with pytest.raises(ValidationError, match="gap or overlap"):
        Report.model_validate(data)


def test_model_cannot_claim_a_measurement():
    with pytest.raises(ValidationError, match="cannot produce measured"):
        Evidence(id="e", tier="measured", producer="gemini:x", summary="s", created_at="2027-01-01T00:00:00Z")


def test_direction_needs_evidence():
    with pytest.raises(ValidationError, match="direction needs"):
        ProvenanceEdge(from_source_id="a", to_source_id="b", directed=True,
                       relation="shares_footage", evidence_ids=["e1"])
