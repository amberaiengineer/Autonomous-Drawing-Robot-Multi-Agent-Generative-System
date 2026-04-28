
LangGraph (control plane)
Ray (execution layer)
Brushstroke Engine (environment)



## Merged Structure (recommended)

This merges the detailed module layout with the simplified operations layout.
Keep `apps/cli.py` as the single entrypoint and retain full internal modules.

brushstroke-cocreator/
├── .gitignore
├── .env.example
├── README.md
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
│
├── apps/
│   └── cli.py
│
├── configs/
│   ├── system.yaml
│   ├── reflection.yaml
│   └── rendering.yaml
│
├── core/
│   ├── state/
│   │   ├── identity.py
│   │   ├── sketch.py
│   │   ├── memory.py
│   │   └── global_state.py
│   ├── reflection/
│   │   ├── error_decomposition.py
│   │   ├── reflection_engine.py
│   │   └── edit_planner.py
│   ├── identity/
│   │   └── update.py
│   └── evaluation/
│       └── metrics.py
│
├── agents/
│   ├── perception/agent.py
│   ├── sketch/agent.py
│   ├── critic/agent.py
│   ├── reflection/agent.py
│   └── curator/agent.py
│
├── graph/
│   ├── state_adapter.py
│   └── workflows/sketch_loop.py
│
├── actors/
│   ├── base.py
│   ├── sketch_actor.py
│   └── embedding_actor.py
│
├── tools/
│   └── brushstroke/client.py
│
├── memory/
│   ├── vector_db.py
│   └── photo_album.py
│
├── scripts/
│   ├── run_demo.sh
│   └── download_models.sh
│
└── tests/
    └── test_loop.py

### Merge Rules
- Entry point: always start from `apps/cli.py`.
- Control plane: LangGraph flow lives in `graph/`.
- Execution layer: Ray-backed logic lives in `actors/`.
- Tool boundary: external integrations stay in `tools/`.
- Domain/state logic stays in `core/`.

## Use UV to control first

Use `uv` as the default tool for environment, dependency, and command execution.

### UV-first workflow
- Install/sync deps with `uv sync`.
- Run app with `uv run python apps/cli.py run`.
- Run tests with `uv run pytest -q`.
- Run lint/syntax checks with `uv run python -m compileall .`.

### Policy
- All developer docs and scripts should show `uv` commands first.
- Avoid mixing `pip` and `uv` in daily workflows.
- Keep `pyproject.toml` as the source of truth for dependencies.

## Check the connection between agents and tools first:
Goal: verify `agents -> actors -> tools/brushstroke/client.py` call chain before tuning prompts.

### Required checks
- Tool adapter loads target engine repo/module:
  - Repo: `https://github.com/nv-tlabs/brushstroke_engine.git`
  - Env: `BRUSHSTROKE_ENGINE_REPO`, `BRUSHSTROKE_ENGINE_MODULE`
- Agent path can call tool without graph errors.
- Fallback mode works when engine module is unavailable.

### Verification commands (UV-first)
- `uv run python apps/cli.py check-tools`
- `uv run python apps/cli.py run --max-rounds 1`

### Success criteria
- `check-tools` reports `tool_connection_ok=True`.
- `run` completes at least one round and writes candidate output.
- Tool mode is explicit (`engine` or `mock`) in logs.


