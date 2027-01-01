"""Deterministic checks. Nothing a model says can change their result."""

import os
import re
import shutil
import subprocess
from pathlib import Path

KEY_SHAPES = re.compile(r"AIza[0-9A-Za-z_\-]{35}|gh[opsu]_[A-Za-z0-9]{36}|sk-[A-Za-z0-9_\-]{40,}")


def sh(argv, cwd, check=True, env=None, timeout=1800):
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, env=env, timeout=timeout, check=False)
    if check and done.returncode:
        raise RuntimeError(f"{' '.join(map(str, argv))}\n{done.stdout}{done.stderr}")
    return done


def git(cwd, *args, check=True):
    return sh(["git", *args], cwd, check=check).stdout


def changed(cwd: Path, base: str) -> list[str]:
    names = git(cwd, "diff", "--name-only", "--no-renames", "-z", base)
    names += git(cwd, "ls-files", "--others", "--exclude-standard", "-z")
    return sorted(set(filter(None, names.split("\0"))))


def outside(paths: list[str], owned: list[str]) -> list[str]:
    return [p for p in paths if not any(p == o or (o.endswith("/") and p.startswith(o)) for o in owned)]


def leaked_secret(root: Path, cwd: Path, revisions: str) -> bool:
    """Does any commit in the range contain a key from root/.env, or something shaped like one?"""
    env_file = root / ".env"
    pairs = [x.split("=", 1) for x in env_file.read_text().splitlines() if "=" in x] if env_file.exists() else []
    values = [v.strip() for k, v in pairs if re.search("KEY|TOKEN|SECRET", k) and len(v.strip()) >= 12]
    history = git(cwd, "log", "-p", "--no-color", revisions)
    return bool(KEY_SHAPES.search(history)) or any(v in history for v in values)


def sandboxed(argv: list[str], cwd: Path, network=False, env=None, writable=()):
    """Run agent-written code (tests, builds) with writes confined to the checkout."""
    root = cwd.resolve()
    tmp = root / ".conductor" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    profile = ('(version 1)(allow default)(deny file-write*)'
               f'(allow file-write* (subpath "{root}") (literal "/dev/null"))')
    profile += "".join(f'(allow file-write* (subpath "{Path(w).resolve()}"))' for w in writable)
    if not network:
        profile += ('(deny network*)(allow network-bind network-inbound (local ip "localhost:*"))'
                    '(allow network-outbound (remote ip "localhost:*"))')
    clean = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp), "TMPDIR": str(tmp),
             "LANG": "en_US.UTF-8", "ORIGIN_DATA_DIR": os.environ.get("ORIGIN_DATA_DIR", ""), **(env or {})}
    try:
        return sh(["sandbox-exec", "-p", profile, *argv], root, check=False, env=clean)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", "gate timed out")


def fresh_venv(cwd: Path) -> str:
    """Rebuild the environment so an agent cannot have tampered with the tools that judge it."""
    shutil.rmtree(cwd / ".venv", ignore_errors=True)
    sh(["uv", "sync", "--frozen", "-q"], cwd)
    return str(cwd / ".venv" / "bin" / "python")


def check(cwd: Path, python: str, gate: list[str] | None = None, network=False, env=None) -> str:
    """Return '' if everything passes, otherwise the failing output."""
    commands = [[python, "-m", "ruff", "check", "."]]
    if (cwd / "tests").is_dir():
        commands.append([python, "-m", "pytest", "-q", "--ignore=tests/conductor", "-p", "no:cacheprovider"])
    commands += [c.split() for c in gate or []]
    for argv in commands:
        done = sandboxed(argv, cwd, network=network, env=env)
        if done.returncode not in (0, 5):  # 5: pytest found no tests
            return f"$ {' '.join(argv)}\n{done.stdout}{done.stderr}"[-6000:]
    return ""


def red_first(cwd: Path, python: str, test_dir: str) -> str:
    """New acceptance tests must exist and must fail before the feature is built."""
    done = sandboxed([python, "-m", "pytest", "-q", test_dir, "-p", "no:cacheprovider"], cwd)
    if done.returncode == 0:
        return "The acceptance tests already pass with nothing implemented, so they prove nothing."
    if done.returncode == 5 or not (cwd / test_dir).is_dir():
        return f"No tests were found in {test_dir}."
    return ""
