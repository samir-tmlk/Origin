# Autonomous build

`./start.sh` starts or resumes it. Read `ops/run/STATUS.md` for progress and `ops/run/INBOX.md` for questions.

Progress page, for phone or computer: https://samir-tmlk.github.io/Origin/
It is fed by `ops/conductor/board.py`, which `start.sh` launches. It runs as a launchd job until logout. Stop it with `uv run python -m ops.conductor.board stop`.

## One task

```mermaid
flowchart LR
  T[test writer] -->|tests fail as expected| B[builder]
  B --> G{gates}
  G -->|fail| B
  G -->|pass| R[blind reviewers]
  R -->|blocking| B
  B -.disputes.-> A[arbiter]
  R --> M{merged with main, gates again}
  M -->|pass| D[main]
```

From the third review round, an arbiter decides which findings must block; the rest go to `ops/run/followups.md`.
Three failures move the task to a stronger model. When every model has failed, it is parked, you are notified,
and other tasks carry on.

## Who sees what

Agents never chat with each other. The runner passes messages, and what each role is denied is what limits bias.
All messages are kept in `ops/run/mail/`.

| Role | Sees | Does not see | Vendor |
|---|---|---|---|
| Test writer | Brief, contracts | Any implementation | Not the builder's |
| Builder | Brief, its tests, findings, lessons | Reviewer identity | — |
| Reviewer (two on core tasks) | Brief, diff | Builder's explanation, other review | Never the builder's |
| Arbiter | Brief, disputed claim, objection | Who said which | Not the builder's |
| Architect | One contract request | The rest | — |

Preferred models are in `ops/conductor/config.toml`. A signed-out or quota-limited model is replaced by the next
one, but a builder's work is never judged by its own vendor: the runner waits or parks instead.

## What agents cannot change

Acceptance tests, contract tests, the runner, task briefs and the plan. A change outside the task's paths
is reverted. Gates run in a fresh environment, sandboxed: no writes outside the checkout, no network unless
the plan grants it.

## Self-improvement

After milestone 1, one experiment at a time: score, change one thing, score again. A change is kept only if
the tuning score gains at least 0.01, the gate split does not get worse, false attributions do not rise,
tests pass and a reviewer approves. Otherwise it is discarded and recorded so it is not retried.
It stops at the goal, after four failures in a row, or at `experiments_end`.
Lessons from failed attempts are added to later builder prompts.

## Limits of this design

- Reviewers are models. They reduce bias; they do not remove it.
- Agents can read the whole disk, including every scoring split. Sandboxes restrict writing and network.
- Tests can be wrong. The arbiter can drop them, and then they are written again.
