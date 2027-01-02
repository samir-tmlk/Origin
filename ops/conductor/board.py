"""Publish a sanitized picture of the build for the progress page. Runs beside the runner, never inside it.

python -m ops.conductor.board          start publishing in the background (launchd restarts it if it dies)
python -m ops.conductor.board stop     stop publishing
python -m ops.conductor.board once     publish one snapshot now
python -m ops.conductor.board page     (re)publish the web page itself

The page is public: only task states, model names, counts and times leave this machine.
"""

import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOB = "dev.origin.board"
EVENT_FIELDS = ("task", "event", "role", "model", "count")
CHECK_SECONDS, MIN_PUSH_SECONDS, HEARTBEAT_SECONDS = 20, 60, 300


def read(path: Path, default=""):
    return path.read_text() if path.exists() else default


def json_lines(text):
    for line in text.splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue  # a line still being written


def alive(run_dir: Path) -> bool:
    try:
        os.killpg(int(read(run_dir / "runner.lock")), 0)
    except (OSError, ValueError):
        return False
    return True


def snapshot(root: Path) -> dict:
    run_dir = root / "ops" / "run"
    plan = tomllib.loads((root / "ops" / "conductor" / "plan.toml").read_text())["task"]
    state = json.loads(read(run_dir / "state.json", "{}"))
    log = list(json_lines(read(run_dir / "log.jsonl")))
    tasks = []
    for task in plan:
        mine = [e for e in log if e.get("task") == task["id"]]
        calls = [e for e in mine if e.get("event") == "call" and e.get("role") != "retro"]
        brief = read(root / task["brief"]).split("\n", 1)[0]
        tasks.append({
            "id": task["id"],
            "name": brief.removeprefix("# ").removeprefix(task["id"]).strip(),
            "needs": task["needs"],
            "phase": state.get(task["id"], {}).get("phase", "pending"),
            "role": calls[-1].get("role") if calls else None,
            "model": calls[-1].get("model") if calls else None,
            "rejected": sum(e.get("event") in ("review_rejected", "checks_failed") for e in mine),
        })
    events = [
        {"at": datetime.fromisoformat(e["at"]).astimezone(UTC).isoformat(timespec="seconds"),
         **{k: e[k] for k in EVENT_FIELDS if k in e}}
        for e in log[-30:]
    ]
    scores = [
        {"kept": bool(x.get("kept")), **{k: v for k, v in (x.get("after") or {}).items() if isinstance(v, int | float)}}
        for x in json_lines(read(run_dir / "experiments.jsonl"))
    ]
    known = {t["id"] for t in tasks} | {"publish"}
    active = {t["id"] for t in tasks if t["phase"] in ("tests", "build", "review")}
    parked = [t["id"] for t in tasks if t["phase"] == "parked"]
    inbox = [
        task_id
        for task_id in re.findall(r"^##\s+([A-Za-z0-9_-]+)\b", read(run_dir / "INBOX.md"), re.MULTILINE)
        if task_id in known and task_id not in active
    ]
    return {
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "running": alive(run_dir),
        "tasks": tasks,
        "needs_you": sorted(set(parked + inbox)),
        "events": events,
        "experiments": scores[-20:],
    }


def git(root, *args, stdin=None):
    return subprocess.run(["git", *args], cwd=root, input=stdin, capture_output=True, text=True,
                          check=True, timeout=120).stdout.strip()


def push_files(root: Path, branch: str, files: dict[str, str]):
    """Replace a branch with one commit holding these files, without touching the checkout."""
    entries = "".join(
        f"100644 blob {git(root, 'hash-object', '-w', '--stdin', stdin=text)}\t{name}\n"
        for name, text in files.items()
    )
    commit = git(root, "commit-tree", git(root, "mktree", stdin=entries), "-m", f"Update {branch}")
    git(root, "push", "-q", "-f", "origin", f"{commit}:refs/heads/{branch}")


def publish(root: Path, data: dict):
    push_files(root, "status", {"status.json": json.dumps(data)})


def loop():
    run_dir = ROOT / "ops" / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = (run_dir / "board.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return  # already publishing
    last, pushed_at = None, 0.0
    while True:
        try:
            data = snapshot(ROOT)
            body = {k: v for k, v in data.items() if k != "updated"}
            age = time.time() - pushed_at
            if (body != last and age >= MIN_PUSH_SECONDS) or age >= HEARTBEAT_SECONDS:
                publish(ROOT, data)
                last, pushed_at = body, time.time()
        except Exception as error:  # noqa: BLE001 - a network blip must not end the reporting
            print(f"{datetime.now():%H:%M:%S} {type(error).__name__}: {str(error)[:200]}", flush=True)
        time.sleep(CHECK_SECONDS)


def start_command(root: Path, python: str, path: str) -> list[str]:
    """A launchd job that lasts until logout. launchd gives it no shell, folder or PATH of its own."""
    log = str(root / "ops" / "run" / "board.log")
    script = f"cd {shlex.quote(str(root))} && PATH={shlex.quote(path)} exec {shlex.quote(python)} -m ops.conductor.board loop"
    return ["launchctl", "submit", "-l", JOB, "-o", log, "-e", log, "--", "/bin/sh", "-c", script]


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "start"
    if action == "start":
        (ROOT / "ops" / "run").mkdir(parents=True, exist_ok=True)
        if subprocess.run(["launchctl", "list", JOB], capture_output=True, check=False).returncode:
            subprocess.run(start_command(ROOT, sys.executable, os.environ["PATH"]), check=True)
    elif action == "stop":
        subprocess.run(["launchctl", "remove", JOB], check=False)
    elif action == "loop":
        loop()
    elif action == "once":
        publish(ROOT, snapshot(ROOT))
    elif action == "page":
        push_files(ROOT, "gh-pages", {"index.html": read(ROOT / "ops" / "board" / "index.html"), ".nojekyll": ""})
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
