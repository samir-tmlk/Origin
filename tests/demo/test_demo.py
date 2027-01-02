import json
import random
import time
from itertools import pairwise

import pytest
from fastapi.testclient import TestClient

from demo.recipe import draw
from demo.server import SEARCHED, create_demo, demo_manifest
from eval.montage import Clip
from origin.contracts import EditKind, Interval, Report


def demo(corpus, tmp_path, **options):
    folder, manifest = corpus
    options.setdefault("prepare", False)
    return create_demo(data_dir=tmp_path / "data", corpus_dir=folder, manifest_path=manifest, **options)


def investigate(client, montage_id, *without) -> Report:
    started = client.post(f"/demo/montages/{montage_id}/investigations", json={"without": list(without)})
    assert started.status_code == 202, started.text
    assert "x-origin-fixture" not in started.headers
    return Report.model_validate(client.get(f"/investigations/{started.json()['id']}").json())


def source_at(report, second):
    return next(b for b in report.timeline.blocks if b.query.start <= second < b.query.end)


def test_a_judges_montage_is_decompiled_and_loses_the_block_of_a_source_that_is_left_out(corpus, tmp_path):
    clips = [
        {"source_id": "green", "start": 5, "end": 9, "mirror": True},
        {"source_id": "red", "start": 0.5, "end": 3.5},
        {"source_id": "red", "start": 6, "end": 9},
    ]
    with TestClient(demo(corpus, tmp_path)) as client:
        listed = client.get("/demo/corpus").json()
        assert [s["id"] for s in listed["sources"] if s["available"]] == ["red", "green", "blue", "grey", "gold"]
        assert listed["explains"] is False
        built = client.post("/demo/montages", json={"clips": clips})
        assert built.status_code == 201, built.text
        full = investigate(client, built.json()["id"])
        less = investigate(client, built.json()["id"], "green")

    assert full.investigation.state == less.investigation.state == "complete"
    assert [source_at(full, t).source_id for t in (2, 5, 8)] == ["green", "red", "red"]
    assert source_at(full, 2).reference.start == pytest.approx(5, abs=0.5)
    removed = next(e for e in full.timeline.edits if e.kind is EditKind.REMOVED)
    assert removed.source_id == "red"
    credit = next(s for s in full.sources if s.id == "green")
    assert (credit.title, credit.publisher, credit.licence, credit.url) == (
        "The green film", "green studio", "CC0 1.0", "https://example.org/green",
    )  # fmt: skip

    assert [source_at(less, t).source_id for t in (2, 5, 8)] == [None, "red", "red"]
    assert "green" not in {s.id for s in less.sources}
    assert "Left out on request: green" in less.searched_scope
    # The judge never sees the folders of the server.
    assert str(tmp_path) not in full.model_dump_json()


@pytest.mark.parametrize("seed", range(40))
def test_every_drawn_recipe_has_the_demos_edits_and_stays_inside_its_sources(corpus, seed):
    files = {path.stem: path for path in corpus[0].glob("*.mp4")}
    clips = [Clip(**clip) for clip in draw(files, {"red", "green"}, random.Random(seed))]
    assert all(0 <= c.start < c.end <= 10 and c.seconds >= 2 for c in clips)
    assert any(c.crop for c in clips) and any(c.mirror for c in clips) and any(c.speed != 1 for c in clips)
    assert any(c.audio_source_id for c in clips)
    spans = {}
    for c in clips:
        spans.setdefault(c.source_id, []).append(Interval(start=c.start, end=c.end))
    assert len(spans) == 4
    for used in spans.values():
        used.sort(key=lambda s: s.start)
        assert all(a.end <= b.start + 0.02 for a, b in pairwise(used))
    # Somewhere a passage with speech is cut out between two neighbouring clips.
    assert any(
        a.source_id == b.source_id and a.source_id in ("red", "green") and b.start - a.end > 1
        for a, b in pairwise(clips)
    )


def test_a_drawn_recipe_can_be_built(corpus, tmp_path):
    with TestClient(demo(corpus, tmp_path)) as client:
        recipe = client.post("/demo/recipe")
        assert recipe.status_code == 200, recipe.text
        built = client.post("/demo/montages", json=recipe.json())
    assert built.status_code == 201, built.text


def test_too_few_sources_is_an_error_not_a_canned_montage(corpus):
    files = {path.stem: path for path in sorted(corpus[0].glob("*.mp4"))[:3]}
    with pytest.raises(ValueError, match="needs 4"):
        draw(files, set(), random.Random(0))


CLIP = {"source_id": "red", "start": 1, "end": 4}


@pytest.mark.parametrize(
    "body",
    [
        {"clips": []},
        {"clips": [CLIP] * 9},
        {"clips": [CLIP | {"source_id": "../secret"}]},
        {"clips": [CLIP | {"end": 1.5}]},  # shorter than the demo allows
        {"clips": [CLIP | {"end": 400}]},  # longer than the source
        {"clips": [CLIP | {"filter": "movie=/etc/passwd"}]},
        {"clips": [CLIP], "truth": {}},
    ],
)
def test_a_recipe_that_cannot_be_built_is_refused(corpus, tmp_path, body):
    with TestClient(demo(corpus, tmp_path)) as client:
        assert client.post("/demo/montages", json=body).status_code == 422


def test_only_built_montages_and_listed_sources_can_be_named(corpus, tmp_path):
    with TestClient(demo(corpus, tmp_path)) as client:
        built = client.post("/demo/montages", json={"clips": [CLIP]}).json()["id"]
        for name in ("0" * 32, "..%2F..", "nonsense"):
            assert client.post(f"/demo/montages/{name}/investigations", json={}).status_code == 404
        refused = client.post(f"/demo/montages/{built}/investigations", json={"without": ["nobody"]})
        assert refused.status_code == 422
        assert client.get("/demo/corpus/manifest/media").status_code == 404
        assert client.get("/demo/corpus/red/media", headers={"Range": "bytes=0-9"}).status_code == 206


def test_preparing_the_index_asks_no_model(corpus, tmp_path):
    class Model:
        def observe(self, *_):
            raise AssertionError("a model was asked")

        leads = explain = challenge = observe

    model = Model()
    with TestClient(
        demo(corpus, tmp_path, prepare=True, perceiver=model, interpreter=model, skeptic=model)
    ) as client:
        deadline = time.monotonic() + 60
        while (state := client.get("/demo/corpus").json()["index"]) == "preparing":
            assert time.monotonic() < deadline
            time.sleep(0.1)
    assert state == "ready"


def test_the_demo_never_searches_the_split_that_is_scored_once(tmp_path):
    manifest = demo_manifest(SEARCHED, tmp_path / "m.json")
    assert {video["split"] for video in json.loads(manifest.read_text())["videos"]} == {"tune", "gate"}
