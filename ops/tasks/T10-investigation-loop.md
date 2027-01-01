# T10 Recursive investigation loop
Wave 3 · Needs: T05, T06, T07, T08

The loop in `docs/architecture.md`: hypothesis queue, lead ranking, budgets, stop reasons, Skeptic pass.
Takes over the orchestrator directory from T05.

Accept: starting from a corpus missing one source, it finds that source through a connector, or says it could not and why; a failing connector yields a partial report; every budget is enforced by a test.
