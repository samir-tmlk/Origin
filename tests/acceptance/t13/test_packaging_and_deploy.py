"""Offline acceptance tests for T13 Cloud Run packaging, deploy script, docs, and Gemini key startup gate.

Verifies the brief and `docs/constraints.md` requirements:
- `Dockerfile` exists with FFmpeg, binds `0.0.0.0` on Cloud Run `$PORT`, declares a startup command,
  never bakes API keys or `.env`, and never enables fixture mode.
- One deployment script in `deploy/` runnable after `gcloud auth login`, valid syntax, Secret Manager
  wiring for `GEMINI_API_KEY` (never plaintext env var), bounded `--max-instances`, public access.
- `deploy/README.md` documents every manual step, expected cost controls, the Europe/EEA/UK/Switzerland
  paid Gemini key requirement (`docs/constraints.md`), and never claims the service was already deployed.
- The deployed service refuses to start without a Gemini key (tested both via `origin.api:create_app`
  and by executing the `Dockerfile`'s declared startup command in a subprocess with `GEMINI_API_KEY`
  unset, empty, and whitespace-only).
"""

from __future__ import annotations

import os
import py_compile
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from origin.api import create_app

from .conftest import (
    DEPLOY_DIR,
    DEPLOY_README_PATH,
    DOCKERFILE_PATH,
    REPO_ROOT,
    SENSITIVE_ENV_VARS,
    parse_final_dockerfile_stage,
)


def _strip_shell_comments(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def _find_deploy_scripts() -> list[Path]:
    assert DEPLOY_DIR.is_dir(), f"Missing deploy/ directory at {DEPLOY_DIR}"
    return sorted(
        p
        for p in DEPLOY_DIR.rglob("*")
        if p.is_file() and (p.suffix in {".sh", ".py"} or os.access(p, os.X_OK)) and p.name != "README.md"
    )


def _pick_unused_port() -> int:
    # Reserve an ephemeral port number without connecting anywhere.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _remap_container_arg(arg: str, workdir: str | None) -> str:
    if workdir and arg.startswith(workdir.rstrip("/") + "/"):
        rel = arg[len(workdir.rstrip("/")) + 1 :]
        candidate = REPO_ROOT / rel
        if candidate.exists():
            return str(candidate)
    if arg.startswith("/app/"):
        rel = arg[len("/app/") :]
        candidate = REPO_ROOT / rel
        if candidate.exists():
            return str(candidate)
    return arg


def _build_dockerfile_startup_argv(workdir: str | None, entrypoint, cmd) -> list[str]:
    if isinstance(entrypoint, str):
        return ["/bin/sh", "-c", entrypoint]
    if isinstance(entrypoint, list):
        if isinstance(cmd, list):
            parts = entrypoint + cmd
        elif isinstance(cmd, str):
            parts = entrypoint + [cmd]
        else:
            parts = entrypoint
        return [_remap_container_arg(p, workdir) for p in parts]
    if isinstance(cmd, list):
        return [_remap_container_arg(p, workdir) for p in cmd]
    if isinstance(cmd, str):
        remapped = cmd
        if workdir:
            remapped = remapped.replace(workdir.rstrip("/") + "/", str(REPO_ROOT) + "/")
        remapped = remapped.replace("/app/", str(REPO_ROOT) + "/")
        return ["/bin/sh", "-c", remapped]
    pytest.fail("Dockerfile final stage must declare ENTRYPOINT or CMD to start the Cloud Run service")


# ---------------------------------------------------------------------------
# Dockerfile packaging
# ---------------------------------------------------------------------------


def test_dockerfile_packages_app_for_cloud_run_with_ffmpeg_and_no_secrets():
    assert DOCKERFILE_PATH.is_file(), f"Missing Dockerfile at {DOCKERFILE_PATH}"
    raw = DOCKERFILE_PATH.read_text(encoding="utf-8")
    code = _strip_shell_comments(raw)
    stage = parse_final_dockerfile_stage(DOCKERFILE_PATH)

    # FFmpeg must be installed in the image for media ingestion / probing / fingerprinting.
    assert re.search(r"\bffmpeg\b", code, re.IGNORECASE), (
        "Dockerfile must install FFmpeg for media processing on Cloud Run"
    )

    # Must declare a startup command in the final stage.
    assert stage.entrypoint is not None or stage.cmd is not None, (
        "Dockerfile final stage must declare CMD or ENTRYPOINT"
    )

    # Cloud Run routes traffic via $PORT on 0.0.0.0 (not hardcoded 127.0.0.1-only).
    assert re.search(r"\bPORT\b", code), (
        "Dockerfile must honour Cloud Run's PORT environment variable"
    )
    assert "0.0.0.0" in code or re.search(r"entrypoint|start|serve", code, re.IGNORECASE), (
        "Dockerfile (or its startup entrypoint) must listen on 0.0.0.0 for Cloud Run"
    )

    # Security / product rules: never bake secrets, .env, or fixture mode into the image.
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", raw), (
        "Dockerfile must never contain a hardcoded Google/Gemini API key"
    )
    assert not re.search(r"^\s*ENV\s+GEMINI_API_KEY\s*=\s*\S+", code, re.MULTILINE), (
        "Dockerfile must not bake a non-empty GEMINI_API_KEY into the image"
    )
    assert not re.search(r"^\s*(COPY|ADD)\s+[^\n]*\.env(\s|$)", code, re.MULTILINE), (
        "Dockerfile must not COPY or ADD a local .env file into the image"
    )
    assert "tests/fixtures/report.json" not in code, (
        "Dockerfile must not wire fixture report data as the deployed demo"
    )
    assert not re.search(r"fixture_mode\s*=\s*True|ORIGIN_FIXTURE\s*=\s*(1|true)", code, re.IGNORECASE), (
        "Dockerfile must not enable fixture mode for the public Cloud Run deployment"
    )


# ---------------------------------------------------------------------------
# deploy/ script (one script runnable after `gcloud auth login`)
# ---------------------------------------------------------------------------


def test_deploy_directory_has_one_valid_gcloud_cloud_run_script():
    scripts = _find_deploy_scripts()
    assert scripts, "deploy/ must contain a deployment script runnable after `gcloud auth login`"

    for script in scripts:
        if script.suffix == ".py":
            py_compile.compile(str(script), doraise=True)
        elif script.suffix == ".sh":
            first = script.read_text(encoding="utf-8").splitlines()[:1]
            shell = "bash" if first and "bash" in first[0] else "sh"
            check = subprocess.run([shell, "-n", str(script)], capture_output=True, text=True, check=False)
            assert check.returncode == 0, f"Shell syntax error in {script}: {check.stderr}"

    gcloud_scripts = [
        p
        for p in scripts
        if re.search(r"\bgcloud\s+run\s+deploy\b", _strip_shell_comments(p.read_text(encoding="utf-8")))
    ]
    assert len(gcloud_scripts) == 1, (
        "Brief requires one script in deploy/ that a person runs after `gcloud auth login` "
        f"to deploy to Cloud Run; found {len(gcloud_scripts)} gcloud deploy scripts: "
        f"{[p.name for p in gcloud_scripts]}"
    )

    deploy_script = gcloud_scripts[0]
    raw = deploy_script.read_text(encoding="utf-8")
    code = re.sub(r"\\\n\s*", " ", _strip_shell_comments(raw))

    if deploy_script.suffix == ".sh":
        assert re.search(r"set\s+-[a-zA-Z]*e", code), (
            f"{deploy_script} should enable fail-fast mode (`set -e` / `set -eu`)"
        )

    # Secret Manager wiring for GEMINI_API_KEY (never plaintext --set-env-vars).
    assert re.search(r"--(?:set|update)-secrets[^\n]*GEMINI_API_KEY=", code), (
        f"{deploy_script} must inject GEMINI_API_KEY from Google Secret Manager via --set-secrets"
    )
    assert not re.search(r"--(?:set|update)-env-vars[^\n]*GEMINI_API_KEY=", code), (
        f"{deploy_script} must NOT pass GEMINI_API_KEY as a plaintext --set-env-vars value"
    )

    # Maximum instance count bound must be configured explicitly.
    max_inst = re.search(r"--max-instances(?:=|\s+)([^\s\\\"']+)", code)
    assert max_inst is not None, (
        f"{deploy_script} must set --max-instances on Cloud Run to bound scaling costs"
    )
    raw_val = max_inst.group(1)
    if raw_val.isdigit():
        assert 1 <= int(raw_val) <= 10, (
            f"--max-instances should be a small bounded positive integer (1..10); got {raw_val}"
        )
    else:
        # Allow shell default variable like ${MAX_INSTANCES:-2}, verify default is bounded integer.
        default_match = re.search(r":-(\d+)\}?$", raw_val)
        assert default_match is not None and 1 <= int(default_match.group(1)) <= 10, (
            f"--max-instances variable {raw_val!r} must default to a bounded integer (1..10)"
        )

    # Public URL judges can test immediately without login/paywall.
    assert "--allow-unauthenticated" in code, (
        f"{deploy_script} must pass --allow-unauthenticated so judges can open the public URL immediately"
    )

    # Security: never hardcode API keys or run `gcloud auth login` automatically inside the script.
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", raw), (
        f"{deploy_script} must never contain a hardcoded API key"
    )
    assert not re.search(r"^\s*gcloud\s+auth\s+login\b", code, re.MULTILINE), (
        f"{deploy_script} is run by a person AFTER `gcloud auth login` and should not invoke it directly"
    )


# ---------------------------------------------------------------------------
# deploy/README.md manual steps, cost controls, Europe paid-key rule, honesty
# ---------------------------------------------------------------------------


def test_deploy_readme_documents_manual_steps_cost_controls_and_europe_paid_key():
    assert DEPLOY_README_PATH.is_file(), f"Missing {DEPLOY_README_PATH}"
    text = DEPLOY_README_PATH.read_text(encoding="utf-8")
    lower = text.lower()

    # Every manual step: gcloud auth login, Secret Manager setup, running the deploy script, teardown.
    assert "gcloud auth login" in text, "deploy/README.md must list `gcloud auth login`"
    assert "secret manager" in lower and "gemini_api_key" in lower, (
        "deploy/README.md must explain creating/storing GEMINI_API_KEY in Secret Manager"
    )

    gcloud_scripts = [
        p.name
        for p in _find_deploy_scripts()
        if re.search(r"\bgcloud\s+run\s+deploy\b", _strip_shell_comments(p.read_text(encoding="utf-8")))
    ]
    assert gcloud_scripts and any(name in text for name in gcloud_scripts), (
        f"deploy/README.md must reference the deploy script ({gcloud_scripts})"
    )

    assert re.search(r"teardown|delete|tear down|shut down|jan(?:uary)?\s*16", lower), (
        "deploy/README.md must include teardown / post-judging (Jan 16) cleanup steps"
    )

    # docs/constraints.md requirement: serving users in Europe requires a paid Gemini key.
    assert re.search(r"\b(europe|eea|uk|switzerland)\b", lower) and re.search(
        r"\bpaid\b", lower
    ), (
        "deploy/README.md must document the docs/constraints.md requirement that serving users in "
        "Europe / EEA / Switzerland / UK requires a paid Gemini API key"
    )

    # Expected cost controls documented clearly.
    cost_control_checks = {
        "max-instances / instance cap": r"max[- ]instances|maximum instance",
        "upload size limit": r"upload size|max(?:imum)?\s+(?:upload|file)\s+size|\bmb\b|\bmib\b",
        "upload duration limit": r"duration limit|max(?:imum)?\s+(?:video\s+)?duration",
        "per-visitor daily model limit": r"per[- ]visitor|visitor\s+daily",
        "global daily model limit": r"global\s+daily|daily\s+(?:global\s+)?limit",
        "investigation expiration / TTL": r"expir|ttl",
    }
    missing = [name for name, pat in cost_control_checks.items() if not re.search(pat, lower)]
    assert not missing, (
        f"deploy/README.md is missing documented cost controls: {', '.join(missing)}"
    )

    # Honesty rule: must NOT claim the app was already deployed from the sandbox.
    assert not re.search(
        r"\b(is\s+live\s+at|already\s+deployed\s+at|deployed\s+successfully\s+to)\s+https?://[a-z0-9.-]+\.run\.app",
        lower,
    ), "deploy/README.md must not claim the service was deployed from the sandbox"


# ---------------------------------------------------------------------------
# Startup gate: deployed service cannot start without a Gemini key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_key", [None, "", "   ", "\t\n"])
def test_public_mode_create_app_refuses_to_start_without_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_key: str | None
):
    """Accept: the deployed service cannot start without a Gemini key."""
    if bad_key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", bad_key)

    with pytest.raises((RuntimeError, ValueError)) as exc_info:
        create_app(data_dir=tmp_path, public_mode=True, fixture_mode=False)

    assert re.search(r"gemini", str(exc_info.value), re.IGNORECASE), (
        f"Missing-key startup error must clearly mention GEMINI_API_KEY; got: {exc_info.value!r}"
    )


def test_public_mode_starts_with_gemini_key_and_local_mode_remains_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Positive + backward compatibility: public mode boots with a key; local mode still runs offline."""
    # Backward compatibility: non-public fixture mode does not require GEMINI_API_KEY.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    local_app = create_app(data_dir=tmp_path / "local", fixture_mode=True)
    assert local_app is not None

    # Public mode starts cleanly once GEMINI_API_KEY is present (still zero network calls).
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-placeholder-not-called")
    public_app = create_app(data_dir=tmp_path / "public", public_mode=True, fixture_mode=False)
    assert public_app is not None


@pytest.mark.parametrize("bad_key", [None, "", "   "])
def test_dockerfile_deployed_entrypoint_exits_nonzero_without_gemini_key(
    tmp_path: Path, bad_key: str | None
):
    """Accept: executing the Dockerfile's declared startup command without GEMINI_API_KEY fails fast."""
    assert DOCKERFILE_PATH.is_file(), f"Missing Dockerfile at {DOCKERFILE_PATH}"
    stage = parse_final_dockerfile_stage(DOCKERFILE_PATH)
    argv = _build_dockerfile_startup_argv(stage.workdir, stage.entrypoint, stage.cmd)

    venv_bin = Path(sys.executable).resolve().parent
    env = os.environ.copy()
    for key in SENSITIVE_ENV_VARS:
        env.pop(key, None)

    # Apply Dockerfile final-stage ENV defaults (without clobbering local PATH).
    for k, v in stage.env.items():
        if k == "PATH":
            continue
        if k == "GEMINI_API_KEY":
            continue
        remapped = v.replace("/app/", str(REPO_ROOT) + "/")
        if stage.workdir:
            remapped = remapped.replace(stage.workdir.rstrip("/") + "/", str(REPO_ROOT) + "/")
        env[k] = remapped

    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    env["ORIGIN_DATA_DIR"] = str(tmp_path / "data")
    env["PORT"] = str(_pick_unused_port())
    env["UV_OFFLINE"] = "1"
    env["UV_NO_SYNC"] = "1"
    if bad_key is not None:
        env["GEMINI_API_KEY"] = bad_key

    proc = subprocess.run(
        argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode != 0, (
        f"Deployed service command {argv!r} MUST refuse to start when GEMINI_API_KEY={bad_key!r}, "
        f"but exited with code 0.\nOutput:\n{combined}"
    )
    assert re.search(r"gemini", combined, re.IGNORECASE), (
        f"Deployed service failed for an unrelated reason instead of reporting missing GEMINI_API_KEY "
        f"(exit={proc.returncode}, argv={argv!r}):\n{combined}"
    )
