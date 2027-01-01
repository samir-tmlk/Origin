#!/bin/sh
# Start or resume the autonomous build. Safe to stop with Ctrl-C and run again.
set -eu
cd "$(dirname "$0")"
git config user.email >/dev/null && git config user.name >/dev/null || {
  echo "Set your git identity first: git config user.name '...' && git config user.email '...'" >&2; exit 1; }
git rev-parse -q --verify HEAD >/dev/null || { git add -A && git commit -qm "Origin: design, contracts and build runner" -m "Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>"; }
uv sync -q
uv run --no-sync python -m ops.conductor.board   # progress page; see ops/ORCHESTRATION.md
exec caffeinate -is uv run python -m ops.conductor run "$@"
