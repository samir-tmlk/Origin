"""One function per CLI: run a model headlessly, sandboxed, and return its final text."""

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

LIMIT = re.compile(
    r"usage limit|rate.?limit|quota|\b429\b|resource.?exhausted|overloaded|hit your[\w\s-]{0,20}limit",
    re.IGNORECASE,
)
AUTH = re.compile(r"authentication (required|failed)|not logged in|please (sign|log) ?in|\b401\b", re.IGNORECASE)


@dataclass
class Reply:
    ok: bool
    text: str
    limited: bool = False
    unauthenticated: bool = False


def command(spec, prompt, write, network, out_file, timeout_min):
    """Return (argv, stdin). Sandboxes are always on; nothing here disables approvals wholesale."""
    cli, model, effort = spec["cli"], spec["model"], spec["effort"]
    if cli == "claude":
        sandbox = {"enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False,
                   "network": {"allowedDomains": network}}
        argv = ["claude", "-p", "--model", model, "--effort", effort, "--output-format", "json",
                "--setting-sources", "project,local", "--strict-mcp-config",
                "--settings", json.dumps({"sandbox": sandbox})]
        if write:
            argv += ["--permission-mode", "acceptEdits", "--allowedTools", "WebSearch,WebFetch"]
        else:
            argv += ["--permission-mode", "dontAsk", "--disallowedTools", "Bash,Edit,Write,NotebookEdit"]
        return argv, prompt
    if cli == "codex":
        argv = ["codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
                "-c", 'approval_policy="never"', "--ignore-user-config", "--skip-git-repo-check",
                "--ephemeral", "-s", "workspace-write" if write else "read-only", "-o", out_file]
        if write and network:
            argv += ["-c", "sandbox_workspace_write.network_access=true"]
        return [*argv, "-"], prompt
    if cli == "agy":
        # headless agy cannot ask for approval: approve commands only when they stay inside its sandbox
        return ["agy", "-p", prompt, "--model", model, "--effort", effort, "--sandbox",
                "--settings", json.dumps({"toolPermission": "proceed-in-sandbox"}),
                "--mode", "accept-edits" if write else "plan", "--print-timeout", f"{timeout_min}m"], ""
    raise ValueError(f"unknown cli: {cli}")


def run(spec, prompt, cwd: Path, write=False, network=(), timeout_min=45) -> Reply:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("CLAUDE_CODE", "ANTIGRAVITY_", "AGY_", "T3_", "T3CODE_"))
        and k not in ("CLAUDECODE", "GEMINI_HOME")
    }
    with tempfile.TemporaryDirectory() as tmp:
        out_file = str(Path(tmp) / "last.txt")
        argv, stdin = command(spec, prompt, write, list(network), out_file, timeout_min)
        try:
            done = subprocess.run(argv, input=stdin, cwd=cwd, env=env, capture_output=True, text=True,
                                  timeout=timeout_min * 60 + 60, check=False)
        except FileNotFoundError:
            return Reply(False, f"{argv[0]} is not installed", unauthenticated=True)
        except subprocess.TimeoutExpired:
            return Reply(False, "timed out")
        ok, text = done.returncode == 0, done.stdout
        if spec["cli"] == "codex":
            text = Path(out_file).read_text() if Path(out_file).exists() else done.stdout
        elif spec["cli"] == "claude":
            try:
                body = json.loads(done.stdout)
                ok, text = ok and not body.get("is_error"), str(body.get("result", ""))
            except json.JSONDecodeError:
                ok = False
        if ok and text.strip():
            return Reply(True, text)
        error = f"{text}\n{done.stderr}"[-3000:]
        return Reply(False, error, limited=bool(LIMIT.search(error)), unauthenticated=bool(AUTH.search(error)))
