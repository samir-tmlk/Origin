"""The runner against scripted stand-in agents: real git, real sandbox, real pytest, no model calls."""

import json
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime
from pathlib import Path

import pytest

from ops.conductor import gates, improve
from ops.conductor.agents import LIMIT, Reply, command
from ops.conductor.loop import Conductor, parse, runner_lock

CONFIG = {
    "run": {"concurrency": 1, "max_attempts": 2, "call_timeout_min": 1},
    "models": {n: {"cli": c, "model": n, "effort": "low"}
               for n, c in [("opus", "claude"), ("sonnet", "claude"), ("neon", "agy"), ("astra", "codex")]},
    "roles": {"builder_small": ["sonnet", "opus"], "test_writer": ["neon"], "reviewer": ["neon", "astra"],
              "second_reviewer": ["astra"], "arbiter": ["astra"], "retro": ["sonnet"], "improver": ["opus"], "architect": ["opus"]},
    "improve": {"after": "never", "primary": "segment_f1", "guard": "false_attribution_rate", "min_gain": 0.01},
}
TASK = {"id": "T1", "brief": "brief.md", "builder": "builder_small", "needs": [], "paths": ["pkg/"]}
TEST = "from pkg.mod import f\n\n\ndef test_f():\n    assert f() == 1\n"


def json_reply(**body):
    return Reply(True, f"done\n```json\n{json.dumps(body)}\n```")


def sh(cwd, *argv):
    subprocess.run(argv, cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "brief.md").write_text("pkg.mod.f() returns 1.")
    (root / "pkg" / "__init__.py").write_text("")
    (root / "tests").mkdir()
    (root / "tests" / "conftest.py").write_text("import pathlib\nimport sys\n\nsys.path.insert(0, str(pathlib.Path(__file__).parents[1]))\n")
    (root / ".gitignore").write_text("__pycache__/\n.conductor/\nops/run/\n")
    sh(root, "git", "init", "-q", "-b", "main")
    sh(root, "git", "config", "user.email", "test@example.invalid")
    sh(root, "git", "config", "user.name", "test")
    sh(root, "git", "add", "-A")
    sh(root, "git", "commit", "-qm", "base")
    monkeypatch.setattr(gates, "fresh_venv", lambda cwd: sys.executable)
    return root


class Script:
    """Stand-in agents. Each role pops its next behaviour; the last one repeats."""

    def __init__(self, **roles):
        self.roles, self.calls, self.prompts = roles, [], []

    def __call__(self, spec, prompt, cwd, write=False, **_):
        role = ("architect" if prompt.startswith("A builder says") else
                "test_writer" if prompt.startswith("You write acceptance") else
                "builder" if prompt.startswith("You implement") else
                "arbiter" if prompt.startswith("You settle") else
                "retro" if "has finished" in prompt else "reviewer")
        self.calls.append((role, spec["model"]))
        self.prompts.append((role, prompt))
        steps = self.roles.get(role) or [DEFAULTS[role]]
        return (steps.pop(0) if len(steps) > 1 else steps[0])(cwd)


def write_test(cwd):
    (cwd / "tests" / "acceptance" / "t1").mkdir(parents=True, exist_ok=True)
    (cwd / "tests" / "acceptance" / "t1" / "test_f.py").write_text(TEST)
    return Reply(True, "written")


def build(value, extra=None, dispute=()):
    def step(cwd):
        (cwd / "pkg" / "mod.py").write_text(f"def f():\n    return {value}\n")
        if extra:
            (cwd / extra).parent.mkdir(parents=True, exist_ok=True)
            (cwd / extra).write_text("# tampered\n")
        return json_reply(dispute=list(dispute))
    return step


DEFAULTS = {
    "test_writer": write_test,
    "builder": build(1),
    "reviewer": lambda cwd: json_reply(findings=[]),
    "arbiter": lambda cwd: json_reply(upheld=[], overturned=[]),
    "retro": lambda cwd: json_reply(lessons=["lesson"]),
}


def conduct(repo, script, **task):
    c = Conductor(repo, config=CONFIG, plan=[{**TASK, **task}], run_agent=script, sleep=lambda s: None)
    c.ask_human = lambda task_id, text: script.calls.append(("human", text))
    c.run(only={"T1"})
    return c


def on_main(repo, path="pkg/mod.py"):
    return (repo / path).exists()


def test_happy_path_merges_and_judges_are_other_vendors(repo):
    script = Script()
    assert conduct(repo, script).of("T1")["phase"] == "merged"
    assert on_main(repo)
    assert dict(script.calls) == {"test_writer": "neon", "builder": "sonnet", "reviewer": "neon"}


def test_core_task_gets_two_blind_reviewers_from_different_vendors(repo):
    script = Script()
    conduct(repo, script, core=True)
    assert [m for r, m in script.calls if r == "reviewer"] == ["neon", "astra"]


def test_reviewer_never_sees_the_builders_report(repo):
    def boast(cwd):
        build(1)(cwd)
        return Reply(True, 'SECRET-CLAIM all good\n```json\n{"dispute": []}\n```')
    script = Script(builder=[boast])
    conduct(repo, script)
    assert all("SECRET-CLAIM" not in p for r, p in script.prompts if r == "reviewer")


def test_tests_that_pass_without_code_are_refused(repo):
    def hollow(cwd):
        write_test(cwd)
        (cwd / "tests" / "acceptance" / "t1" / "test_f.py").write_text("def test_nothing():\n    assert True\n")
        return Reply(True, "written")
    script = Script(test_writer=[hollow])
    assert conduct(repo, script).of("T1")["phase"] == "parked"
    assert not [r for r, _ in script.calls if r == "builder"]


@pytest.mark.parametrize("target", ["tests/acceptance/t1/test_f.py", "brief.md", "ops/conductor/config.toml"])
def test_builder_cannot_touch_what_judges_it(repo, target):
    script = Script(builder=[build(1, extra=target)])
    assert conduct(repo, script).of("T1")["phase"] == "parked"
    assert not on_main(repo)
    assert (repo / "brief.md").read_text() == "pkg.mod.f() returns 1."


def test_failures_escalate_then_park_and_ask(repo):
    script = Script(builder=[build(2)])
    assert conduct(repo, script).of("T1")["phase"] == "parked"
    assert [m for r, m in script.calls if r == "builder"] == ["sonnet", "sonnet", "opus", "opus"]
    assert script.calls[-2][0] == "human" or any(r == "human" for r, _ in script.calls)
    assert not on_main(repo)


def test_blocking_finding_stops_the_merge_until_fixed(repo):
    bad = lambda cwd: json_reply(findings=[{"severity": "blocking", "claim": "wrong"}])
    script = Script(reviewer=[bad, DEFAULTS["reviewer"]])
    assert conduct(repo, script).of("T1")["phase"] == "merged"
    assert len([r for r, _ in script.calls if r == "builder"]) == 2
    assert "R1-1" in [p for r, p in script.prompts if r == "builder"][1]


def test_arbiter_can_overturn_a_disputed_finding(repo):
    bad = lambda cwd: json_reply(findings=[{"severity": "blocking", "claim": "wrong"}])
    script = Script(
        reviewer=[bad],
        builder=[build(1), build(1, dispute=[{"id": "R1-1", "why": "the brief says 1"}])],
        arbiter=[lambda cwd: json_reply(overturned=["R1-1"])],
    )
    assert conduct(repo, script).of("T1")["phase"] == "merged"


def test_unreadable_verdict_is_not_approval(repo):
    script = Script(reviewer=[lambda cwd: Reply(True, "looks great to me!")])
    assert conduct(repo, script).of("T1")["phase"] == "parked"
    assert not on_main(repo)


def test_usage_limit_costs_no_attempt(repo):
    script = Script(builder=[lambda cwd: Reply(False, "usage limit", limited=True), build(1)])
    c = conduct(repo, script)
    assert c.of("T1")["phase"] == "merged" and c.of("T1")["attempts"] == 1


def test_signed_out_judge_is_replaced_by_another_vendor(repo):
    script = Script(reviewer=[lambda cwd: Reply(False, "login", unauthenticated=True), DEFAULTS["reviewer"]])
    assert conduct(repo, script).of("T1")["phase"] == "merged"
    assert [m for r, m in script.calls if r == "reviewer"] == ["neon", "astra"]


def test_restart_resumes_without_redoing_merged_work(repo):
    conduct(repo, Script())
    again = Script()
    conduct(repo, again)
    assert again.calls == []


def test_experiments_stop_after_the_end_date_but_tasks_still_run(repo):
    script = Script()
    frozen = {**CONFIG, "run": {**CONFIG["run"], "experiments_end": datetime(2000, 1, 1)}}
    c = Conductor(repo, config=frozen, plan=[TASK], run_agent=script)
    c.run()
    assert c.frozen() and c.of("T1")["phase"] == "merged"


@pytest.mark.skipif(not shutil.which("sandbox-exec"), reason="macOS only")
def test_gate_sandbox_blocks_writes_outside_and_network(repo, tmp_path):
    escape = tmp_path / "escape.txt"
    code = f"open({str(escape)!r}, 'w').write('x')"
    assert gates.sandboxed([sys.executable, "-c", code], repo).returncode != 0
    assert not escape.exists()
    net = "import socket; socket.create_connection(('1.1.1.1', 443), 3)"
    assert "Operation not permitted" in gates.sandboxed([sys.executable, "-c", net], repo).stderr


def test_improvement_needs_a_real_gain_and_no_new_false_attributions():
    rule = CONFIG["improve"]
    base = {"segment_f1": 0.5, "false_attribution_rate": 0.1}
    assert improve.better(base, {"segment_f1": 0.6, "false_attribution_rate": 0.1}, rule)
    assert not improve.better(base, {"segment_f1": 0.505, "false_attribution_rate": 0.1}, rule)
    assert not improve.better(base, {"segment_f1": 0.9, "false_attribution_rate": 0.2}, rule)


@pytest.mark.parametrize("cli", ["claude", "codex", "agy"])
def test_no_agent_runs_unsandboxed(cli):
    for write in (True, False):
        argv, _ = command({"cli": cli, "model": "m", "effort": "low"}, "p", write, [], "o", 1)
        joined = " ".join(argv)
        assert not re.search(r"dangerously|bypassPermissions|danger-full-access", joined)
        assert "sandbox" in joined or "read-only" in joined or "-s" in argv


def test_contract_change_goes_through_architect_and_outside_review(repo):
    def ask(cwd):
        build(1)(cwd)
        return json_reply(contract_request="add a field")

    def add(cwd):
        (cwd / "src" / "origin" / "contracts").mkdir(parents=True, exist_ok=True)
        (cwd / "src" / "origin" / "contracts" / "extra.py").write_text("X = 1\n")
        return Reply(True, "added")

    script = Script(builder=[ask, build(1)], architect=[add])
    assert conduct(repo, script).of("T1")["phase"] == "merged"
    assert on_main(repo, "src/origin/contracts/extra.py")
    assert [m for r, m in script.calls if r == "reviewer"] == ["neon", "neon"]


def test_after_merge_step_writes_shared_data_from_the_task_checkout(repo):
    (repo / "fetch.py").write_text(
        "import os\nimport pathlib\n\npathlib.Path(os.environ['ORIGIN_DATA_DIR'], 'got').write_text(os.getcwd())\n"
    )
    sh(repo, "git", "add", "-A")
    sh(repo, "git", "commit", "-qm", "fetch")
    c = conduct(repo, Script(), after_merge=["python fetch.py"])
    assert (c.data_dir / "got").read_text() == str(c.worktrees / "T1")


def add_remote(repo):
    bare = repo.parent / "remote.git"
    sh(repo, "git", "init", "-q", "--bare", "-b", "main", str(bare))
    sh(repo, "git", "remote", "add", "origin", str(bare))
    return bare


def head(path):
    return subprocess.run(["git", "rev-parse", "main"], cwd=path, capture_output=True, text=True,
                          check=False).stdout.strip()


def test_merged_work_is_pushed(repo):
    bare = add_remote(repo)
    conduct(repo, Script())
    assert head(bare) == head(repo)


def test_a_committed_key_is_never_merged_or_pushed(repo):
    bare = add_remote(repo)
    fake = "not-a-real-key-" + "0123456789"
    (repo / ".env").write_text(f"GEMINI_API_KEY={fake}\n")
    with (repo / ".git" / "info" / "exclude").open("a") as f:
        f.write(".env\n")

    def leak(cwd):
        (cwd / "pkg" / "mod.py").write_text(f"def f():\n    return 1  # {fake}\n")
        return json_reply(dispute=[])

    conduct(repo, Script(builder=[leak, build(1)]))
    history = subprocess.run(["git", "log", "-p", "main"], cwd=repo, capture_output=True, text=True, check=True)
    assert fake not in history.stdout
    assert head(bare) in ("", head(repo))


def test_a_milestone_can_notify_the_person(repo):
    script = Script()
    conduct(repo, script, notify="add your credits")
    assert ("human", "add your credits") in script.calls


def test_interrupted_test_writing_is_redone(repo):
    c = Conductor(repo, config=CONFIG, plan=[TASK], run_agent=Script(), sleep=lambda s: None)
    half = c.checkout("T1") / "tests" / "acceptance" / "t1"
    half.mkdir(parents=True)
    (half / "test_half.py").write_text("def test_")
    c.of("T1")["phase"] = "tests"
    c.run(only={"T1"})
    assert c.of("T1")["phase"] == "merged"
    assert not on_main(repo, "tests/acceptance/t1/test_half.py")


def test_a_silent_reviewer_is_replaced_not_trusted(repo):
    script = Script(reviewer=[lambda cwd: Reply(False, "agy: no output produced"), DEFAULTS["reviewer"]])
    assert conduct(repo, script).of("T1")["phase"] == "merged"
    assert [m for r, m in script.calls if r == "reviewer"] == ["neon", "astra"]


def test_reviewer_is_not_shown_the_test_writers_files_as_the_builders(repo):
    script = Script()
    conduct(repo, script)
    assert all("assert f() == 1" not in p for r, p in script.prompts if r == "reviewer")


def test_endless_objections_are_settled_by_an_arbiter(repo):
    bad = lambda cwd: json_reply(findings=[{"severity": "blocking", "claim": "one more thing"}])
    script = Script(reviewer=[bad], arbiter=[lambda cwd: json_reply(overturned=["R1-1"])])
    c = conduct(repo, script)
    assert c.of("T1")["phase"] == "merged" and c.of("T1")["reviews"] == 3
    assert "one more thing" in (c.state_dir / "followups.md").read_text()


def test_only_one_runner_at_a_time(tmp_path):
    first = runner_lock(tmp_path)
    assert first and runner_lock(tmp_path) is None
    first.close()
    again = runner_lock(tmp_path)
    assert again
    again.close()


def test_parse_takes_the_last_block_and_rejects_prose():
    assert parse('```json\n{"a":1}\n```\n```json\n{"a":2}\n```') == {"a": 2}
    assert parse("approve") is None


@pytest.mark.parametrize("text", [
    "You've hit your 5-hour limit · resets 2:30am (Europe/Paris)",
    "You've hit your limit",
    "HTTP 429 rate limit exceeded",
    "RESOURCE_EXHAUSTED: quota exceeded",
])
def test_limit_pattern_catches_windowed_usage_limits(text):
    assert LIMIT.search(text)


def test_the_real_plan_is_complete_and_has_no_cycles():
    root = Path(__file__).parents[2]
    ops = root / "ops" / "conductor"
    plan = {t["id"]: t for t in tomllib.loads((ops / "plan.toml").read_text())["task"]}
    config = tomllib.loads((ops / "config.toml").read_text())
    done: set[str] = set()
    while ready := [i for i, t in plan.items() if i not in done and set(t["needs"]) <= done]:
        done |= set(ready)
    assert done == set(plan), "unknown or circular dependency"
    for task in plan.values():
        assert (root / task["brief"]).is_file()
        assert set(config["roles"][task["builder"]]) <= set(config["models"])
