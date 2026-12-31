# Fullshift capture pipeline

Read the [Fullshift pillars](AGENTS.md) and [shared guidance](PLATFORM_CONTEXT.md). Fullshift manages a business’s own AI robot. This repository maintains the evidence and withdrawal paths for authorized videos. Existing clip and simulation code supports earlier workflows. See the [provider design](docs/architecture/proxima-only-pipeline.md) before maintaining it.

## What runs

- `live_pipeline_intake_service`: HTTP service for health, withdrawal, simulation
  requests, company clips, company `simulation.zip` and preparation status.
- `pubsub_handoff_listener`: accepts a website capture, stages the raw video,
  keeps the job ledger, and waits for a simulation request.
- `website_tick`: the timer pass that publishes the silent company clip (and,
  next, the simulation pass).
- Withdrawal, owner-approved deletion, consent and rights, and the money
  modules, which are never weakened.
- Housekeeping units and the operator door in `deploy/`.

[`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md) lists each piece and its unit.

## Layout

- `src/blueprint_pipeline/`: the code.
- `tests/`: deterministic tests; `tests/fixtures/` holds development-only inputs.
- `deploy/`: systemd units, the operator door, Terraform (unchanged since the
  simplification; it still describes the old Cloud Run services).
- `scripts/`: deploy, verification and installer scripts.
- `docs/`: see [`docs/README.md`](docs/README.md).
- `doctrine/`: shared doctrine synced to Capture and WebApp.

## Setup and checks

```bash
uv sync --extra dev
python -m blueprint_pipeline.impacted_test_selection
ruff check --select E4,E7,E9,F <changed files>
```

See [`docs/DEV_SETUP.md`](docs/DEV_SETUP.md).
