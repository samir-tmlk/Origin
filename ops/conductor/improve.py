"""The outer loop: one experiment at a time, kept only if the measured score says so."""

import json

from . import gates, prompts
from .loop import Parked, parse


def score(cwd, python, split):
    done = gates.sandboxed([python, "-m", "eval.score", "--split", split, "--json"], cwd)
    if done.returncode:
        raise RuntimeError(f"scorer failed: {done.stderr[-1500:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def better(before, after, rule):
    """Gain on the primary metric, and the guard metric no worse."""
    return (after[rule["primary"]] >= before[rule["primary"]] + rule["min_gain"]
            and after[rule["guard"]] <= before[rule["guard"]])


def no_worse(before, after, rule):
    return after[rule["primary"]] >= before[rule["primary"]] and after[rule["guard"]] <= before[rule["guard"]]


def reached(scores, goal, rule):
    return scores[rule["primary"]] >= goal[rule["primary"]] and scores[rule["guard"]] <= goal[rule["guard"]]


def improve_once(c) -> bool:
    """Run one experiment. Returns False when there is nothing more worth trying."""
    rule, state = c.config["improve"], c.of("improve")
    if c.of(rule["after"])["phase"] != "merged" or state["phase"] in ("merged", "parked"):
        return False
    history_file = c.state_dir / "experiments.jsonl"
    history = history_file.read_text() if history_file.exists() else ""
    cwd = c.checkout("improve")
    try:
        c.discard(cwd)
        gates.git(cwd, "reset", "-q", "--hard", "main")
        python = gates.fresh_venv(cwd)
        before = {split: score(cwd, python, split) for split in ("tune", "gate")}
        if reached(before["gate"], c.config["goal"], rule):
            state["phase"] = "merged"
            c.log("improve", "goal_reached", scores=before["gate"])
            return False
        state["phase"] = "build"
        state["attempts"] += 1
        c.save()
        name, reply = c.ask(
            "improve", "improver",
            prompts.improver(c.config["goal"], before["tune"], history[-4000:], rule["paths"]), cwd, write=True,
        )
        hypothesis = str((parse(reply.text) or {}).get("hypothesis", "not stated"))[:500]
        stray = gates.outside(gates.changed(cwd, "main"), rule["paths"])
        kept, why = False, f"changed protected files: {stray}" if stray else ""
        after = None
        if not why:
            python = gates.fresh_venv(cwd)
            why = gates.check(cwd, python)[-500:]
        if not why:
            after = {split: score(cwd, python, split) for split in ("tune", "gate")}
            if not (better(before["tune"], after["tune"], rule) and no_worse(before["gate"], after["gate"], rule)):
                why = "no real gain"
        if not why:
            c.commit(cwd, f"improve: {hypothesis[:60]} ({name})")
            task = {"id": "improve", "paths": rule["paths"], "core": True}
            findings = c.review(task, cwd, hypothesis, name)
            why = json.dumps(findings)[:500] if findings else c.merge(task, cwd)[:500]
            kept = not why
        with history_file.open("a") as f:
            f.write(json.dumps({"hypothesis": hypothesis, "kept": kept, "why": why,
                                "before": before["tune"], "after": after and after["tune"]}) + "\n")
        state["tier"] = 0 if kept else state["tier"] + 1  # tier counts consecutive failures here
        c.log("improve", "kept" if kept else "discarded", hypothesis=hypothesis)
        if not kept:
            gates.git(cwd, "reset", "-q", "--hard", "main")
        if state["tier"] >= rule["stop_after_failures"]:
            state["phase"] = "parked"
            c.ask_human("improve", f"{rule['stop_after_failures']} experiments in a row failed. Scores: {before['gate']}")
        c.save()
        return True
    except (Parked, RuntimeError) as error:
        state["phase"] = "parked"
        c.ask_human("improve", str(error)[:1500])
        c.save()
        return False
