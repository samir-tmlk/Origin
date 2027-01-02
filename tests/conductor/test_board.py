import json
import subprocess
from pathlib import Path

from ops.conductor import board

REAL = Path(__file__).parents[2]


def project(tmp_path):
    root = tmp_path / "proj"
    for part in ("ops/conductor", "ops/tasks", "ops/run"):
        (root / part).mkdir(parents=True)
    (root / "ops/conductor/plan.toml").write_text((REAL / "ops/conductor/plan.toml").read_text())
    for brief in (REAL / "ops/tasks").glob("*.md"):
        (root / "ops/tasks" / brief.name).write_text(brief.read_text())
    return root


def test_snapshot_publishes_states_but_never_logs_paths_or_errors(tmp_path):
    root = project(tmp_path)
    (root / "ops/run/state.json").write_text(json.dumps({"T01": {"phase": "build", "feedback": "SECRET-A"}}))
    (root / "ops/run/log.jsonl").write_text(json.dumps({
        "at": "2027-01-01T10:00:00", "task": "T01", "event": "checks_failed",
        "why": "SECRET-B /Users/someone", "files": ["SECRET-C"]}) + "\n{half")
    (root / "ops/run/INBOX.md").write_text("## T01\nSECRET-D")
    data = board.snapshot(root)
    assert "SECRET" not in json.dumps(data) and "/Users" not in json.dumps(data)
    first = data["tasks"][0]
    assert (first["id"], first["name"], first["phase"], first["rejected"]) == ("T01", "Media", "build", 1)
    assert data["running"] is False and len(data["tasks"]) == 14


def test_publishing_replaces_a_branch_and_leaves_the_checkout_alone(tmp_path):
    root, bare = project(tmp_path), tmp_path / "remote.git"

    def sh(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout

    sh(tmp_path, "init", "-q", "--bare", str(bare))
    sh(root, "init", "-q", "-b", "main")
    sh(root, "config", "user.email", "t@example.invalid")
    sh(root, "config", "user.name", "t")
    sh(root, "remote", "add", "origin", str(bare))
    board.publish(root, {"n": 1})
    board.publish(root, {"n": 2})
    assert json.loads(sh(bare, "show", "status:status.json")) == {"n": 2}
    assert sh(bare, "rev-list", "--count", "status").strip() == "1"
    assert not (root / "status.json").exists()


def test_the_launchd_job_sets_its_own_folder_and_path():
    argv = board.start_command(Path("/tmp/a b"), "/tmp/a b/python", "/opt/x/bin:/usr/bin")
    assert argv[:4] == ["launchctl", "submit", "-l", board.JOB]
    assert "cd '/tmp/a b' && PATH=/opt/x/bin:/usr/bin exec '/tmp/a b/python'" in argv[-1]


def test_needs_you_clears_resumed_tasks_and_keeps_parked_and_unresolved_inbox(tmp_path):
    root = project(tmp_path)
    (root / "ops/run/state.json").write_text(json.dumps({
        "T04": {"phase": "merged"},
        "T07": {"phase": "build"},
        "T08": {"phase": "parked"},
    }))
    (root / "ops/run/log.jsonl").write_text(
        json.dumps({"at": "2027-01-02T00:18:00", "task": "T07", "event": "needs_human"}) + "\n"
    )
    (root / "ops/run/INBOX.md").write_text(
        "\n## T07 (02 Jan 00:18)\nold\n\n## T04 (02 Jan 01:12)\nfetch failed\n\n## SECRET_HOST\nignore\n"
    )
    assert board.snapshot(root)["needs_you"] == ["T04", "T08"]
    (root / "ops/run/INBOX.md").write_text("")
    assert board.snapshot(root)["needs_you"] == ["T08"]
