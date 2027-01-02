"""Task pipeline: tests first, build, gates, blind review, arbitration, merge. Resumable at every phase."""

import fcntl
import json
import os
import re
import subprocess
import threading
import time
import tomllib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

from . import agents, gates, prompts

VENDOR = {"claude": "anthropic", "codex": "openai", "agy": "google"}
DIFF_CAP = 150_000


class Parked(Exception):
    """This task cannot progress without a person. Others carry on."""


def parse(text):
    """Last fenced JSON object in a reply, or None. None never counts as approval."""
    blocks = re.findall(r"```json\s*(.*?)```", text, re.DOTALL)
    try:
        value = json.loads(blocks[-1] if blocks else text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def runner_lock(state_dir: Path):
    """The open lock file if no runner holds it, else None. The lock ends with the process."""
    state_dir.mkdir(parents=True, exist_ok=True)
    handle = (state_dir / "runner.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


class Conductor:
    def __init__(self, root: Path, config=None, plan=None, run_agent=agents.run, sleep=time.sleep):
        self.root = root.resolve()
        here = self.root / "ops" / "conductor"
        self.config = config or tomllib.loads((here / "config.toml").read_text())
        self.tasks = {t["id"]: t for t in (plan or tomllib.loads((here / "plan.toml").read_text())["task"])}
        self.run_agent, self.sleep = run_agent, sleep
        self.state_dir = self.root / "ops" / "run"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.root.parent / f"{self.root.name}-data"  # shared by every checkout
        self.data_dir.mkdir(exist_ok=True)
        os.environ["ORIGIN_DATA_DIR"] = str(self.data_dir)
        self.contract_lock = threading.Lock()
        self.worktrees = self.root.parent / f"{self.root.name}-worktrees"
        self.lock, self.merge_lock = threading.RLock(), threading.Lock()
        self.cooling: dict[str, tuple[float, int]] = {}  # model -> (until, times limited)
        self.disabled: set[str] = set()
        self.write_blocked: set[str] = set()  # failed the sandbox probe
        state_file = self.state_dir / "state.json"
        self.state = json.loads(state_file.read_text()) if state_file.exists() else {}

    # records -------------------------------------------------------------
    def log(self, task, event, **data):
        with self.lock:
            line = {"at": datetime.now().isoformat(timespec="seconds"), "task": task, "event": event, **data}
            with (self.state_dir / "log.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            print(f"{line['at']} {task} {event}", flush=True)

    def save(self):
        with self.lock:
            tmp = self.state_dir / "state.tmp"
            tmp.write_text(json.dumps(self.state, indent=1))
            tmp.replace(self.state_dir / "state.json")
            rows = "\n".join(
                f"| {i} | {self.of(i)['phase']} | {self.of(i)['tier']} | {self.of(i)['attempts']} |" for i in self.tasks
            )
            (self.state_dir / "STATUS.md").write_text(
                f"# Origin build status\n\nUpdated {datetime.now():%a %d %b %H:%M}. "
                f"Questions for you are in INBOX.md.\n\n| Task | Phase | Builder tier | Attempts |\n|---|---|---|---|\n{rows}\n"
            )

    def of(self, task_id):
        return self.state.setdefault(task_id, {"phase": "pending", "tier": 0, "attempts": 0, "feedback": ""})

    def ask_human(self, task, text):
        with self.lock, (self.state_dir / "INBOX.md").open("a") as f:
            f.write(f"\n## {task} ({datetime.now():%d %b %H:%M})\n{text}\n")
        self.log(task, "needs_human")
        subprocess.run(["osascript", "-e", f'display notification "{task} needs you" with title "Origin"'],
                       check=False, capture_output=True)

    # models --------------------------------------------------------------
    def vendor(self, name):
        return VENDOR[self.config["models"][name]["cli"]]

    def candidates(self, role, not_vendors=(), write=False):
        blocked = self.disabled | (self.write_blocked if write else set())
        return [m for m in self.config["roles"][role] if m not in blocked and self.vendor(m) not in not_vendors]

    def ask(self, task, role, prompt, cwd, model=None, not_vendors=(), write=False, network=()):
        """Call a model, falling back and waiting out usage limits. Limits never cost an attempt."""
        while True:
            names = self.candidates(role, not_vendors, write)
            if model in names:  # preferred, but others stand in if it is limited or signed out
                names = [model, *(m for m in names if m != model)]
            if not names:
                raise Parked(f"No signed-in model can play {role} without breaking the cross-vendor rule.")
            ready = [m for m in names if self.cooling.get(m, (0, 0))[0] <= time.time()]
            if not ready:
                self.log(task, "waiting_for_quota", role=role)
                self.sleep(max(60, min(self.cooling[m][0] for m in names) - time.time()))
                for m in names:
                    self.cooling[m] = (0, self.cooling.get(m, (0, 0))[1])
                continue
            name = ready[0]
            self.log(task, "call", role=role, model=name)
            reply = self.run_agent(self.config["models"][name], prompt, cwd, write=write, network=network,
                                   timeout_min=self.config["run"]["call_timeout_min"])
            if reply.limited:
                hits = self.cooling.get(name, (0, 0))[1] + 1
                self.cooling[name] = (time.time() + min(1800 * 2 ** (hits - 1), 18000), hits)
                self.log(task, "limited", model=name)
            elif reply.unauthenticated:
                self.disabled.add(name)
                self.ask_human(task, f"`{name}` is not signed in, so it is skipped: {reply.text[-300:]}")
            else:
                self.cooling.pop(name, None)
                self.messages(task, role, name, reply.text)
                return name, reply

    def messages(self, task, role, model, text):
        """The mailbox: every message kept, and only the runner decides who reads it."""
        box = self.state_dir / "mail" / task
        box.mkdir(parents=True, exist_ok=True)
        (box / f"{len(list(box.iterdir())):03d}-{role}-{model}.md").write_text(text)

    # pipeline ------------------------------------------------------------
    def test_dir(self, task_id):
        return f"tests/acceptance/{task_id.lower()}/"

    def checkout(self, task_id):
        path = self.worktrees / task_id
        with self.lock:
            if not path.exists():
                gates.git(self.root, "worktree", "prune")
                exists = gates.git(self.root, "branch", "--list", f"lane/{task_id}").strip()
                args = [str(path), f"lane/{task_id}"] if exists else [str(path), "-b", f"lane/{task_id}", "main"]
                gates.git(self.root, "worktree", "add", *args)
        return path

    def commit(self, cwd, message):
        gates.git(cwd, "add", "-A")
        if gates.git(cwd, "status", "--porcelain").strip():
            gates.git(cwd, "commit", "-qm", message)

    def discard(self, cwd):
        gates.git(cwd, "reset", "-q", "--hard")
        gates.git(cwd, "clean", "-qfd")

    def write_tests(self, task, cwd, brief, builder_vendor):
        test_dir, feedback = self.test_dir(task["id"]), ""
        gates.fresh_venv(cwd)
        for _ in range(self.config["run"]["max_attempts"]):
            base = gates.git(cwd, "rev-parse", "HEAD").strip()
            name, _reply = self.ask(
                task["id"], "test_writer", prompts.test_writer(task["id"], brief, test_dir, feedback), cwd,
                not_vendors=(builder_vendor,), write=True,
            )
            stray = gates.outside(gates.changed(cwd, base), [test_dir])
            problem = f"You changed files outside {test_dir}: {stray}" if stray else ""
            if not problem:
                python = gates.fresh_venv(cwd)
                problem = gates.red_first(cwd, python, test_dir)
                lint = gates.sandboxed([python, "-m", "ruff", "check", test_dir], cwd)
                problem = problem or (lint.stdout if lint.returncode else "")
            if not problem:
                self.commit(cwd, f"{task['id']}: acceptance tests ({name})")
                return
            self.discard(cwd)
            feedback = f"\nYour previous attempt was rejected:\n{problem}"
            self.log(task["id"], "tests_rejected", why=problem[:300])
        raise Parked("The test writer could not produce valid failing tests.")

    def review(self, task, cwd, brief, builder_model):
        """Blind reviewers from other vendors. Returns blocking findings with ids."""
        diff = gates.git(cwd, "diff", "main...HEAD", "--", ".", ":(exclude)uv.lock", ":(exclude)*package-lock.json",
                         ":(exclude)tests/acceptance")  # the test writer's files, not the builder's work
        if len(diff) > DIFF_CAP:
            diff = diff[:DIFF_CAP] + "\n[diff truncated: read the remaining files in the checkout]"
        seats = ["reviewer", "second_reviewer"] if task.get("core") else ["reviewer"]
        used, blocking = {self.vendor(builder_model)}, []
        for number, seat in enumerate(seats, 1):
            # a second seat prefers a third vendor, and settles for any vendor except the builder's
            third = self.candidates(seat, used)
            exclude = used if third else {self.vendor(builder_model)}
            unreadable: set[str] = set()
            while True:
                names = [m for m in self.candidates(seat, exclude) if m not in unreadable]
                if not names:
                    raise Parked(f"{seat}: no model returned a readable verdict.")
                name, reply = self.ask(task["id"], seat, prompts.reviewer(task["id"], brief, diff, task["paths"]),
                                       cwd, model=names[0], not_vendors=exclude)
                self.discard(cwd)  # a reviewer changes nothing
                verdict = parse(reply.text)
                if verdict is not None and isinstance(verdict.get("findings"), list):
                    break
                unreadable.add(name)
            used.add(self.vendor(name))
            found = [f for f in verdict["findings"] if isinstance(f, dict) and f.get("severity") == "blocking"]
            blocking += [{"id": f"R{number}-{i}", **f} for i, f in enumerate(found, 1)]
        return blocking

    def arbitrate(self, task, cwd, brief, builder_model, disputes, findings):
        """Returns the ids that were overturned. Anything not explicitly overturned stands."""
        case = json.dumps([
            {"id": d.get("id"), "objection": d.get("why"),
             "original": next((f for f in findings if f["id"] == d.get("id")), "an acceptance test")}
            for d in disputes
        ], indent=1)
        _name, reply = self.ask(task["id"], "arbiter", prompts.arbiter(task["id"], brief, case), cwd,
                                not_vendors=(self.vendor(builder_model),))
        self.discard(cwd)  # the work under dispute is committed; an arbiter changes nothing
        ruling = parse(reply.text) or {}
        return {str(i) for i in ruling.get("overturned", [])}

    def settle(self, task, cwd, brief, builder_model, findings):
        """Fresh reviewers can object forever. From round three, an arbiter keeps only what must block."""
        why = "Late review round. Uphold only if merging as it is would fail the brief or mislead a user."
        overturned = self.arbitrate(task, cwd, brief, builder_model,
                                    [{"id": f["id"], "why": why} for f in findings], findings)
        with self.lock, (self.state_dir / "followups.md").open("a") as f:
            for finding in findings:
                if finding["id"] in overturned:
                    f.write(f"- {task['id']}: {str(finding.get('claim'))[:400]}\n")
        return [x for x in findings if x["id"] not in overturned]

    def merge(self, task, cwd):
        """Test the merged result first, then fast-forward main to exactly what was tested."""
        with self.merge_lock:
            for _ in range(3):  # main can move while the checks run
                done = subprocess.run(["git", "merge", "--no-edit", "main"], cwd=cwd, capture_output=True,
                                      check=False)
                if done.returncode:
                    gates.git(cwd, "merge", "--abort", check=False)
                    return "Merging main into your branch conflicts. Main changed under you."
                failure = self.verify(task, cwd)
                if failure:
                    return f"Checks fail once merged with main:\n{failure}"
                if gates.leaked_secret(self.root, cwd, "main..HEAD"):
                    gates.git(cwd, "reset", "-q", "--hard", "main")  # drop the history that holds it
                    return "An API key was committed, so your branch was reset. Read keys from the environment."
                forward = subprocess.run(["git", "merge", "-q", "--ff-only", f"lane/{task['id']}"],
                                         cwd=self.root, capture_output=True, check=False)
                if not forward.returncode:
                    self.publish()
                    return ""
        return "Could not merge: main kept moving or has uncommitted changes."

    def publish(self):
        """Keep GitHub current. A failed push never undoes a merge."""
        if "origin" not in gates.git(self.root, "remote").split():
            return
        if gates.leaked_secret(self.root, self.root, "main"):
            self.ask_human("publish", "Not pushed: something like an API key is in the history of main.")
            return
        done = subprocess.run(["git", "push", "-q", "origin", "main"], cwd=self.root, capture_output=True,
                              text=True, check=False, timeout=600)
        if done.returncode:
            self.log("-", "push_failed", why=done.stderr[-300:])

    def secrets(self, names):
        env_file = self.root / ".env"
        lines = env_file.read_text().splitlines() if env_file.exists() else []
        pairs = dict(x.split("=", 1) for x in lines if "=" in x and not x.startswith("#"))
        return {n: pairs[n] for n in names if pairs.get(n)}

    def verify(self, task, cwd):
        return gates.check(cwd, gates.fresh_venv(cwd), task.get("gate"), task.get("gate_network", False),
                           self.secrets(task.get("env", [])))

    def after_merge(self, task):
        """Steps such as downloading the corpus, which must outlive the checkout."""
        if task.get("notify"):
            self.ask_human(task["id"], task["notify"])
        cwd = self.worktrees / task["id"]  # never self.root: its environment is running this code
        for command in task.get("after_merge", []):
            python = gates.fresh_venv(cwd)
            argv = [python if a == "python" else a for a in command.split()]
            done = gates.sandboxed(argv, cwd, network=True, writable=[self.data_dir])
            if done.returncode:
                self.ask_human(task["id"], f"`{command}` failed:\n{(done.stdout + done.stderr)[-1500:]}")

    def change_contract(self, task_id, request):
        """The one way shared types change: a separate architect, the invariant tests, an outside review."""
        paths = ["src/origin/contracts/"]
        with self.contract_lock:
            cwd = self.checkout("contract")
            self.discard(cwd)
            gates.git(cwd, "reset", "-q", "--hard", "main")
            gates.fresh_venv(cwd)
            name, _reply = self.ask(task_id, "architect", prompts.architect(request), cwd, write=True)
            files = gates.changed(cwd, "main")
            contract = {"id": "contract", "paths": paths}
            if not files or gates.outside(files, paths) or self.verify(contract, cwd):
                self.log(task_id, "contract_refused", why=request[:300])
                return False
            self.commit(cwd, f"contracts: change for {task_id} ({name})")
            if self.review(contract, cwd, request, name) or self.merge(contract, cwd):
                self.log(task_id, "contract_refused", why=request[:300])
                return False
        self.log(task_id, "contract_changed")
        return True

    def run_task(self, task_id):
        task, state = self.tasks[task_id], self.of(task_id)
        cwd = self.checkout(task_id)
        if state["phase"] == "tests":  # interrupted while writing them: half a test suite is not one
            self.discard(cwd)
        elif state["phase"] == "build" and state["attempts"]:
            state["attempts"] -= 1  # an interrupted attempt does not count
        brief = (cwd / task["brief"]).read_text()
        ladder = self.config["roles"][task["builder"]]
        test_dir = self.test_dir(task_id)

        while True:
            usable = [m for m in ladder[state["tier"]:] if m not in self.disabled | self.write_blocked]
            if not usable:
                raise Parked(f"Every builder model failed. Last problem:\n{state['feedback'][-1500:]}")
            builder = usable[0]

            if task.get("test_first", True) and not (cwd / test_dir).is_dir():
                state["phase"] = "tests"
                self.save()
                self.write_tests(task, cwd, brief, self.vendor(builder))

            state["phase"] = "build"
            state["attempts"] += 1
            if state["attempts"] > self.config["run"]["max_attempts"]:
                state.update(tier=ladder.index(builder) + 1, attempts=0)
                self.log(task_id, "escalate", from_model=builder)
                self.save()
                continue
            self.save()

            lessons_file = self.state_dir / "lessons.md"
            lessons = lessons_file.read_text()[-3000:] if lessons_file.exists() else ""
            gates.fresh_venv(cwd)
            base = gates.git(cwd, "rev-parse", "HEAD").strip()
            name, reply = self.ask(
                task_id, task["builder"],
                prompts.builder(task_id, brief, task["paths"], test_dir, state["feedback"], lessons),
                cwd, model=builder, write=True,
                network=tuple(task.get("network", ())),
            )
            stray = gates.outside(gates.changed(cwd, base), task["paths"])
            if stray:
                self.discard(cwd)
                state["feedback"] = f"Rejected and reverted: you changed files you do not own: {stray}"
                self.log(task_id, "out_of_lane", files=stray[:10])
                continue

            request = (parse(reply.text) or {}).get("contract_request")
            if request and self.change_contract(task_id, str(request)[:3000]):
                self.commit(cwd, f"{task_id}: work in progress ({name})")
                gates.git(cwd, "merge", "-q", "--no-edit", "main")
                state["feedback"] = "The shared contract you asked for is now in your checkout. Finish the task."
                state["attempts"] -= 1
                continue

            failure = self.verify(task, cwd)
            disputes = [d for d in (parse(reply.text) or {}).get("dispute", []) if isinstance(d, dict)]
            if failure:
                self.commit(cwd, f"{task_id}: work in progress ({name})")
                tests = [d for d in disputes if str(d.get("id", "")).startswith("test:")]
                if tests and self.arbitrate(task, cwd, brief, name, tests, []):
                    if gates.git(cwd, "ls-files", test_dir).strip():
                        gates.git(cwd, "rm", "-rqf", test_dir)
                        self.commit(cwd, f"{task_id}: drop acceptance tests overturned by arbiter")
                    self.log(task_id, "tests_overturned")
                state["feedback"] = f"Checks failed:\n{failure}"
                self.log(task_id, "checks_failed", why=failure[-300:])
                continue

            self.commit(cwd, f"{task_id}: implementation ({name})")
            state["phase"] = "review"
            self.save()
            findings = self.review(task, cwd, brief, name)
            if findings and disputes:
                overturned = self.arbitrate(task, cwd, brief, name, disputes, findings)
                findings = [f for f in findings if f["id"] not in overturned]
            state["reviews"] = state.get("reviews", 0) + 1
            if findings and state["reviews"] >= 3:
                findings = self.settle(task, cwd, brief, name, findings)
            if findings:
                state["feedback"] = "Blocking review findings:\n" + json.dumps(findings, indent=1)
                self.log(task_id, "review_rejected", count=len(findings))
                continue

            problem = self.merge(task, cwd)
            if problem:
                state["feedback"] = problem
                self.log(task_id, "merge_rejected", why=problem[:300])
                continue
            state.update(phase="merged", feedback="")
            self.save()
            self.log(task_id, "merged", model=name)
            return

    def retro(self, task_id):
        log = (self.state_dir / "log.jsonl").read_text().splitlines()
        events = [x for x in log if f'"task": "{task_id}"' in x and ('"why"' in x or '"escalate"' in x)]
        if not events or not self.candidates("retro"):
            return
        _name, reply = self.ask(task_id, "retro", prompts.retro(task_id, "\n".join(events[-30:])), self.root)
        with self.lock, (self.state_dir / "lessons.md").open("a") as f:
            for lesson in (parse(reply.text) or {}).get("lessons", [])[:3]:
                f.write(f"- {str(lesson)[:300]}\n")

    # scheduler -----------------------------------------------------------
    def attempt(self, task_id):
        try:
            self.run_task(task_id)
            self.after_merge(self.tasks[task_id])
            self.retro(task_id)
        except Parked as reason:
            self.of(task_id)["phase"] = "parked"
            self.ask_human(task_id, str(reason))
        except Exception as error:  # noqa: BLE001 - one broken task must not stop the night's work
            self.of(task_id)["phase"] = "parked"
            self.ask_human(task_id, f"Runner error: {type(error).__name__}: {str(error)[:1500]}")
        self.save()

    def frozen(self):
        """Experiments stop; planned tasks, including demo and submission, still run."""
        end = self.config["run"].get("experiments_end")
        return bool(end) and datetime.now() >= end

    def ready(self, running):
        done = {i for i in self.tasks if self.of(i)["phase"] == "merged"}
        return [
            i for i, t in self.tasks.items()
            if i not in running and self.of(i)["phase"] not in ("merged", "parked") and set(t["needs"]) <= done
        ]

    def run(self, only=None):
        from .improve import improve_once  # imported late: improve uses this class

        size = self.config["run"]["concurrency"]
        running = {}
        with ThreadPoolExecutor(size) as pool:
            while True:
                for task_id in self.ready(running.values()):
                    if len(running) < size and (only is None or task_id in only):
                        running[pool.submit(self.attempt, task_id)] = task_id
                if running:
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in finished:
                        del running[future]
                    continue
                if only is None and not self.frozen() and improve_once(self):
                    continue
                break
        self.save()
        self.log("-", "idle", reason="nothing left that can run")
