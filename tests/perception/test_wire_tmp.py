"""Temporary: rerun the two failing acceptance tests with only the wire encoding normalised."""

import base64
import json

import pytest

from tests.acceptance.t07 import test_perception as acceptance
from tests.acceptance.t07.test_perception import replay  # noqa: F401

original = acceptance.Replay.send


def normalised(self, request, **kwargs):
    response = original(self, request, **kwargs)
    path, body = self.calls[-1]
    for content in body["contents"]:
        for part in content["parts"]:
            if "inlineData" in part:
                raw = base64.urlsafe_b64decode(part["inlineData"]["data"])
                part["inlineData"]["data"] = base64.b64encode(raw).decode()
            if "fileData" in part:
                part["fileData"]["fileUri"] = part["fileData"].pop("file_uri")
    return response


@pytest.fixture(autouse=True)
def patch(monkeypatch):
    monkeypatch.setattr(acceptance.Replay, "send", normalised)


def test_instructions(replay, tmp_path, caplog):  # noqa: F811
    acceptance.test_video_instructions_only_change_observed_text(replay, tmp_path, caplog)


def test_youtube(replay):  # noqa: F811
    acceptance.test_youtube_observations_and_search_leads(replay)


assert json
