# Fullshift capture pipeline

A site posts a job from its description, and a video is optional. Fullshift
turns the job into a job packet from which approved deployment companies can
tell whether a site visit is worth making. This repo is the packet factory for a
job's video: the video comes in and the job's silent clip goes out. When a
deployment company asks for it, the repo also builds a simulation of the site
with the job's object in it and the success rule, with SpAItial Proxima-1 as
the only reconstruction and simulation provider. The simulation is a means, not
the product. Fullshift no longer runs robot software in the simulation, and the
packet has no trial section. The only hard stops are privacy, rights and money.
See [`AGENTS.md`](AGENTS.md) and
[`docs/architecture/proxima-only-pipeline.md`](docs/architecture/proxima-only-pipeline.md).

The focus is AI robots (robots run by a learned policy and the companies that
put them to work), not traditional automation.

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
