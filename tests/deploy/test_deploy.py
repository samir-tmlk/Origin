"""The public service on generated clips, its startup command, and the deploy script with a stand-in gcloud."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deploy import media, server
from origin.orchestrator import GEMINI_SETTINGS
from tests.orchestrator.conftest import source

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy" / "deploy.sh"
CLIPS = {"clips": [{"source_id": "red", "start": 1, "end": 4}]}
PAGE = "<p>The page</p>"


class Model:
    """Every model role at once. Counts what it is asked."""

    def __init__(self):
        self.calls = 0

    def observe(self, asset_or_url, ref_id):
        self.calls += 1
        return []

    def leads(self, observations):
        return []


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("media")
    path = source(folder, "red", 40)
    path.with_suffix(".wav").unlink()
    content = path.read_bytes()
    entry = {
        "id": "red",
        "split": "tune",
        "title": "The red film",
        "licence": "CC0 1.0",
        "url": "https://example.org/red.mp4",
        "page_url": "https://example.org/red",
        "duration_s": 10.0,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }
    (folder / "manifest.json").write_text(json.dumps({"videos": [entry]}))
    return folder


@pytest.fixture
def service(videos, tmp_path, monkeypatch):
    for name in GEMINI_SETTINGS:
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("ORIGIN_PUBLIC_MODE", "1")
    monkeypatch.delenv("ORIGIN_QUOTA_DIR", raising=False)
    monkeypatch.delenv("ORIGIN_QUOTA_BUCKET", raising=False)
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text(PAGE)

    def create(**options):
        model = options.pop("model", None) or Model()
        roles = dict.fromkeys(("perceiver", "interpreter", "skeptic"), model)
        given = {"data_dir": tmp_path / "data", "media_dir": videos, "web_dir": web, "prepare": False}
        return server.create_service(**{**given, **roles, **options})

    return create


def investigate(client):
    built = client.post("/demo/montages", json=CLIPS)
    assert built.status_code == 201, built.text
    return client.post(f"/demo/montages/{built.json()['id']}/investigations", json={})


def test_the_demo_has_the_limits_and_the_privacy_of_the_api(service, monkeypatch):
    """Its investigations start on a route of their own, which must not be a way around them."""
    monkeypatch.setenv("ORIGIN_VISITOR_DAILY_MODEL_CALLS", "1")
    model = Model()
    app = service(model=model)
    with TestClient(app) as client, TestClient(app) as stranger:
        assert client.get("/").text == PAGE
        started = investigate(client)
        assert started.status_code == 202, started.text
        url = f"/investigations/{started.json()['id']}"
        report = client.get(url).json()
        assert report["investigation"]["state"] == "complete"
        assert {block["source_id"] for block in report["timeline"]["blocks"]} == {"red"}
        assert client.get(f"{url}/media/{report['sources'][0]['asset_id']}").status_code == 200
        assert stranger.get(url).status_code == 404
        assert model.calls == 1
        assert investigate(client).status_code == 429
        assert model.calls == 1


def test_montages_are_limited_per_day_and_old_ones_make_room(service, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "BUILDS_PER_VISITOR", 2)
    monkeypatch.setattr(server, "MONTAGES_KEPT", 1)
    with TestClient(service()) as client:
        ids = [client.post("/demo/montages", json=CLIPS).json()["id"] for _ in range(2)]
        refused = client.post("/demo/montages", json=CLIPS)
        other = client.post("/demo/montages", json=CLIPS, headers={"X-Forwarded-For": "203.0.113.1"})
    assert refused.status_code == 429 and "montages" in refused.json()["detail"]
    assert other.status_code == 201
    kept = [path.name for path in (tmp_path / "data" / "demo" / "montages").iterdir()]
    assert kept == [other.json()["id"]] and not set(kept) & set(ids)


def test_montages_are_limited_for_all_visitors_together(service, monkeypatch):
    monkeypatch.setattr(server, "BUILDS_IN_TOTAL", 1)
    with TestClient(service()) as client:
        assert client.post("/demo/montages", json=CLIPS).status_code == 201
        other = client.post("/demo/montages", json=CLIPS, headers={"X-Forwarded-For": "203.0.113.1"})
    assert other.status_code == 429 and "all visitors together" in other.json()["detail"]


def test_too_many_montages_at_once_are_refused(service, monkeypatch):
    monkeypatch.setattr(server, "BUILDS_AT_ONCE", 0)
    with TestClient(service()) as client:
        assert client.post("/demo/montages", json=CLIPS).status_code == 503


def test_large_responses_have_no_declared_length(service, videos, monkeypatch):
    url, size = "/demo/corpus/red/media", (videos / "red.mp4").stat().st_size
    with TestClient(service()) as client:
        assert client.get(url).headers["content-length"] == str(size)
        monkeypatch.setattr(server, "LARGEST_RESPONSE", size - 1)
        large = client.get(url)
        part = client.get(url, headers={"Range": "bytes=0-9"})
    assert "content-length" not in large.headers and len(large.content) == size
    assert part.status_code == 206 and part.headers["content-length"] == "10"


def test_the_service_does_not_start_unlimited_or_incomplete(service, videos, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="web page"):
        service(web_dir=tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_bytes((videos / "manifest.json").read_bytes())
    with pytest.raises(RuntimeError, match="missing: red"):
        service(media_dir=empty)
    monkeypatch.delenv("ORIGIN_PUBLIC_MODE")
    with pytest.raises(RuntimeError, match="public mode"):
        service()


@pytest.mark.parametrize("missing", GEMINI_SETTINGS)
@pytest.mark.parametrize("value", [None, "", " \n"])
def test_the_startup_command_fails_without_a_setting(tmp_path, missing, value):
    """Runs what the Dockerfile runs, with a bare Python, so that it shows that nothing else is needed."""
    command = json.loads(re.search(r"^CMD (.*)$", (ROOT / "Dockerfile").read_text(), re.MULTILINE).group(1))
    assert command[0] == "python"
    env = {name: "test" for name in GEMINI_SETTINGS} | {"ORIGIN_DATA_DIR": str(tmp_path), "PORT": "1"}
    env["PATH"] = os.environ["PATH"]
    env.pop(missing)
    if value is not None:
        env[missing] = value
    python = Path(sys.executable).resolve()
    done = subprocess.run(
        [python, *command[1:]], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode != 0
    assert missing in done.stderr and "Traceback" not in done.stderr


def test_on_cloud_run_the_daily_counts_must_be_shared():
    """Instances overlap during a deployment, and do not see each other's files."""
    env = {name: "test" for name in GEMINI_SETTINGS} | {"PATH": os.environ["PATH"], "K_SERVICE": "origin"}
    done = subprocess.run(
        [Path(sys.executable).resolve(), "-m", "deploy.server"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    assert done.returncode != 0
    assert "ORIGIN_QUOTA_BUCKET" in done.stderr and "Traceback" not in done.stderr


def test_the_image_gets_what_the_dockerfile_copies():
    """All but media/, which the deploy script adds, and what the first stage builds."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    copied = [line.split()[1:-1] for line in dockerfile.splitlines() if re.match(r"COPY (?!--from)", line)]
    names = {name for names in copied for name in names} - {"media"}
    assert names and all((ROOT / name).exists() for name in names)


def test_the_image_replaces_the_page_layout_with_one_that_states_the_notices():
    """Checks the source only. The image build checks the page that comes out."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    replaced = dockerfile.index("COPY deploy/layout.tsx ./app/\n")
    assert dockerfile.index("COPY web/ ./\n") < replaced < dockerfile.index("npm run build")
    assert (ROOT / "web" / "app" / "layout.tsx").is_file()
    layout = (ROOT / "deploy" / "layout.tsx").read_text()
    shown = " ".join(re.sub(r"<[^>]*>", "", layout[layout.index("<aside") :]).split())
    assert "18+" in shown and "openly licensed videos, not the whole Internet" in shown


def test_exactly_the_demos_videos_are_collected(videos, tmp_path, monkeypatch):
    data, target = tmp_path / "data", tmp_path / "target"
    (data / "corpus").mkdir(parents=True)
    (data / "corpus" / "red.mp4").write_bytes((videos / "red.mp4").read_bytes())
    (data / "corpus" / "other.mp4").write_bytes(b"not listed")
    monkeypatch.setenv("ORIGIN_DATA_DIR", str(data))
    listed = json.loads((videos / "manifest.json").read_text())

    def manifest(splits, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(listed))
        return path

    monkeypatch.setattr(media, "demo_manifest", manifest)
    assert media.main(target) == 0
    assert sorted(path.name for path in target.iterdir()) == ["manifest.json", "red.mp4"]
    listed["videos"][0]["licence"] = "All rights reserved"
    assert media.main(tmp_path / "closed") == 1
    assert not (tmp_path / "closed" / "red.mp4").exists()


@pytest.fixture
def script(tmp_path):
    """Runs deploy.sh with programs that only write down how they were called."""
    tools, log = tmp_path / "bin", tmp_path / "log"
    tools.mkdir()
    log.touch()
    (tools / "gcloud").write_text(
        f'#!/bin/sh\necho "gcloud $*" >> "{log}"\n'
        'case "$*" in "secrets versions describe"*) exit "${NO_SECRET:-0}";; *) echo value;; esac\n'
    )
    (tools / "uv").write_text(f'#!/bin/sh\necho "uv $*" >> "{log}"\n')
    for tool in tools.iterdir():
        tool.chmod(0o755)

    def run(**settings):
        env = {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(tmp_path), "TMPDIR": str(tmp_path)}
        models = {"ORIGIN_MODEL_PERCEPTION": "see", "ORIGIN_MODEL_REASONING": "think"}
        done = subprocess.run(
            ["bash", str(SCRIPT)],
            env=env | models | settings,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return done, log.read_text()

    return run


def test_the_script_deploys_one_limited_instance(script):
    done, log = script(PROJECT="p", GEMINI_KEY_IS_PAID="yes", VISITOR_CALLS="7")
    assert done.returncode == 0, done.stderr
    (deployed,) = [line for line in log.splitlines() if line.startswith("gcloud run deploy")]
    for option in (
        "--max-instances=1",
        "--set-secrets=GEMINI_API_KEY=origin-gemini-key:latest",
        "--service-account=origin-run@p.iam.gserviceaccount.com",
        "ORIGIN_MODEL_PERCEPTION=see,ORIGIN_MODEL_REASONING=think,ORIGIN_QUOTA_BUCKET=p-origin-quota,",
        ",ORIGIN_VISITOR_DAILY_MODEL_CALLS=7,ORIGIN_GLOBAL_DAILY_MODEL_CALLS=400",
    ):
        assert option in deployed
    assert "gcloud storage buckets add-iam-policy-binding gs://p-origin-quota" in log
    assert log.index("deploy.media") < log.index("gcloud run deploy")


@pytest.mark.parametrize(
    ("settings", "told"),
    [
        ({"GEMINI_KEY_IS_PAID": "yes"}, "PROJECT"),
        ({"PROJECT": "p"}, "paid key"),
        ({"PROJECT": "p", "GEMINI_KEY_IS_PAID": "yes", "NO_SECRET": "1"}, "Secret Manager"),
    ],
)
def test_the_script_stops_before_deploying_if_something_is_missing(script, settings, told):
    done, log = script(**settings)
    assert done.returncode != 0 and told in done.stderr
    assert "run deploy" not in log
