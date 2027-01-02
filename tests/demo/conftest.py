"""A small corpus of generated clips for the demo's tests. No network and no keys."""

import hashlib
import json

import pytest

from tests.orchestrator.conftest import source

NAMES = ("red", "green", "blue", "grey", "gold")


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    for name in ("GEMINI_API_KEY", "ORIGIN_MODEL_PERCEPTION", "ORIGIN_MODEL_REASONING"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    """Folder and manifest, in the format of corpus/manifest.json."""
    folder = tmp_path_factory.mktemp("demo-corpus")
    videos = []
    for seed, name in enumerate(NAMES, start=40):
        path = source(folder, name, seed)
        path.with_suffix(".wav").unlink()
        videos.append(
            {
                "id": name,
                "split": "tune",
                "title": f"The {name} film",
                "author": f"{name} studio",
                "licence": "CC0 1.0",
                "url": f"https://example.org/{name}.mp4",
                "page_url": f"https://example.org/{name}",
                "duration_s": 10.0,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "spoken": name in ("red", "green"),
            }
        )
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"videos": videos}))
    return folder, manifest
