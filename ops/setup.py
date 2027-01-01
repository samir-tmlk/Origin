#!/usr/bin/env python3
"""Connect GitHub and store API keys. Safe to run again.

python3 ops/setup.py            set or change API keys, then connect GitHub
python3 ops/setup.py connect    connect GitHub only
python3 ops/setup.py public     make the repository public (the hackathon requires it)
"""

import getpass
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops.conductor.gates import leaked_secret

KEYS = ("GEMINI_API_KEY", "YOUTUBE_API_KEY", "BRAVE_API_KEY")


def run(*argv, check=True, capture=True):
    return subprocess.run(argv, cwd=ROOT, check=check, capture_output=capture, text=True)


def set_keys():
    env = ROOT / ".env"
    lines = (env if env.exists() else ROOT / ".env.example").read_text().splitlines()
    for name in KEYS:
        value = getpass.getpass(f"{name} (hidden; Enter to keep what is there): ").strip()
        if value:
            lines = [x for x in lines if not x.startswith(f"{name}=")] + [f"{name}={value}"]
    env.touch(mode=0o600, exist_ok=True)
    os.chmod(env, 0o600)
    env.write_text("\n".join(lines) + "\n")
    print("Keys saved to .env, which git ignores.")


def connect():
    if run("gh", "auth", "status", check=False).returncode:
        run("gh", "auth", "login", "--web", "--git-protocol", "https", capture=False)
    login, number = run("gh", "api", "user", "--jq", r'"\(.login) \(.id)"').stdout.split()
    if run("git", "config", "user.name", check=False).returncode:
        run("git", "config", "user.name", login)
    if run("git", "config", "user.email", check=False).returncode:
        run("git", "config", "user.email", f"{number}+{login}@users.noreply.github.com")
    if run("git", "rev-parse", "-q", "--verify", "HEAD", check=False).returncode:
        run("git", "add", "-A")
        run("git", "commit", "-qm", "Origin: design, contracts and build runner",
            "-m", "Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>")
    if leaked_secret(ROOT, ROOT, "main"):
        sys.exit("Stopped: something like an API key is in the git history.")
    if "origin" in run("git", "remote").stdout.split():
        run("git", "push", "-q", "-u", "origin", "main")
    else:
        run("gh", "repo", "create", "Origin", "--private", "--source", ".", "--remote", "origin", "--push")
    url = run("gh", "repo", "view", "--json", "url,visibility", "--jq", r'"\(.url) (\(.visibility))"').stdout
    print("GitHub connected:", url.strip())


def publish():
    if leaked_secret(ROOT, ROOT, "main"):
        sys.exit("Stopped: something like an API key is in the git history. Do not make this public.")
    if input("Everyone will be able to read the code and history. Type 'public' to confirm: ") != "public":
        sys.exit("Left private.")
    run("gh", "repo", "edit", "--visibility", "public", "--accept-visibility-change-consequences", capture=False)


action = sys.argv[1] if len(sys.argv) > 1 else "all"
if action == "all":
    set_keys()
    connect()
elif action == "connect":
    connect()
elif action == "public":
    publish()
else:
    sys.exit(__doc__)
