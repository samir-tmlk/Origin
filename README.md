# Origin

**Every video has a story. Find the original.**

Submit an edited video; get back which source each part came from, what was changed or left out, and the evidence.

| Read | For |
|---|---|
| [docs/product.md](docs/product.md) | The refined idea, scope, demo, evaluation |
| [docs/architecture.md](docs/architecture.md) | Components, investigation loop, trust rules |
| [docs/constraints.md](docs/constraints.md) | Platform and API limits, with sources |
| [ops/ORCHESTRATION.md](ops/ORCHESTRATION.md) | The autonomous multi-agent build |

## State

Implemented: data contracts, task briefs, the build runner and their tests.
Not implemented: the product itself. No video is processed yet.

```
python3 ops/setup.py                    # connect GitHub, set API keys
./start.sh                              # start or resume the autonomous build
uv run python -m ops.conductor status
uv run python -m ops.conductor doctor   # which models work and stay sandboxed
uv run pytest -q
```
