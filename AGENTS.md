# BlueprintCapturePipeline Agent Guide

This guide applies to everyone working here, human or agent. `CLAUDE.md` is a
pointer to it.

## Mission

A site posts one recurring job from its description through the WebApp
(owner, 2026-11-29); a video is optional, and a site that adds one uploads it
through the WebApp. Blueprint turns the job into a **job packet** from which any
robot deployment company can tell whether a site visit is worth making (the
visit confirms; owner, 2026-11-30), sends it to deployment companies Blueprint
has approved, and tells the site who will take the job and on what evidence.
WebApp owns the site side: the job page, the first look on paper, the site's
permissions and the responses of deployment companies.

This repo is the packet factory for a job's video. It reads the video,
publishes the job's sound-free clip, and, when an approved deployment company
asks for it on a job that has a video (owner, 2026-11-28 and 2026-11-29;
`website_simulation_request`), builds the simulation of the site with the job's
object in it and carries the job's success rule. A job with no video never
reaches this repo. Until a company asks, a job keeps its clip and buys nothing.

Owner direction, 2026-12-16: SpAItial Proxima-1 is the only reconstruction and
simulation provider. The Pipeline was cut to the core that remains; the plan is
[`docs/architecture/proxima-only-pipeline.md`](docs/architecture/proxima-only-pipeline.md).
Companies get the simulation as one zip and a 3D view on the site; the SpAItial
world stays private. The simulation is a means, not the product (owner,
2026-11-12): the site's answer is the responses of deployment companies, and a
scripted run only checks the simulation, never a robot's result.

Blueprint no longer runs robot software in the simulation (owner, 2026-11-14);
the packet has no trial section.

Owner direction, 2026-11-17: "why cant we just accept every job then determine
what is needed from there?" and "only keep stuff that is needed/no extra
'rules' that we have for no reason - and utilize ai/agents where possible when
logic or decisions are needed". Privacy, rights and money stay plain code that
no model decision can move: the site's consent and its withdrawal, the
provider terms and retention, and the spend limits and admissions below. A
stuck job retries by itself.

Owner direction, 2026-12-06, who we mean by a deployment company: companies
that put AI robots to work at a site, meaning robots run by a learned policy:
fixed arms, wheeled arms, humanoids, wheeled humanoids. The checked list is
`docs/reference/ai-robot-deployment-companies.md` in the `Blueprint-WebApp`
checkout; use it for research, examples and criteria. Traditional automation
is contrast. This is a focus for our own work, not a rule about who may post a
job or apply.

Shared doctrine is generated from `doctrine/` (see `doctrine/README.md`).

## The Only Hard Stops

Fail closed only for:

- **Privacy:** the site's consent is respected, including its withdrawal.
  A job goes to SpAItial only under a Privacy Policy version that names
  SpAItial (owner, 2026-12-16); older jobs never go to SpAItial, so their
  frames are not blurred or sent. People in captures are not otherwise
  screened or blurred.
- **Rights:** capture permissions, revocation, and dataset or model licenses.
- **Money:** one cap per job (USD 75 for everything a job spends, owner
  decision 2026-12-16), the account-wide monthly limit (USD 300, owner decisions
  2026-11-07 and 2026-11-12; USD 400 for November 2026 only), the Google Cloud
  monthly ceiling (USD 100), and paid-resource admission
  (`paid_resource_admission`). Never start a paid provider call outside it. All
  ceilings: "Spend limits" below.

Everything else keeps going. If an input is missing, ambiguous or unverified,
flag it, make the best supported guess, and continue the same job. Fixing a
failure means fixing its cause; do not add a gate, approval step, review stage
or readiness check unless it protects privacy, rights or money. Delete checks
that protect none of the three.

After a failed step a job retries by itself: `job_retry_policy` decides when,
and the job's window is its deadline. A new stage controller uses that module
instead of its own retry rule; never make a deploy or an operator command the
only way to retry
([`docs/architecture/job-retry-and-deadlines.md`](docs/architecture/job-retry-and-deadlines.md)).

Contacting a company that Blueprint has not approved is outreach and needs the owner's word first. Ask the owner first before sending email by
hand or deleting retained data. A site's withdrawal is the exception: it deletes
every retained file of the capture on its own, including records of the lanes
this repo no longer runs (`website_capture_withdrawal_retired_lanes`).

## Spend limits

The money ceilings in code and config after the 2026-12-16 simplification.
Changing any value below is a money decision for the owner. "Unverified" means
the value lives on the host or in the WebApp, not in this repo.

| Limit | Value | Set in | Status |
|---|---|---|---|
| Account, all providers, per UTC month | $300; $400 for the month 2026-11 only (owner decision 2026-11-20). Alerts at 50% (warn), 80% and 100% (page). At the limit, new paid admissions are refused with `account_monthly_spend_limit_reached`. A call that names its maximum cost is admitted only when the count plus that cost fits. | `monthly_limit_usd` in `config/account_monthly_spend_limit.v1.json`; read by `src/blueprint_pipeline/account_monthly_spend.py` at `paid_resource_admission`. Design: [`docs/architecture/metered-spend.md`](docs/architecture/metered-spend.md) | committed config (owner decisions 2026-11-07, 2026-11-12, 2026-11-20) |
| Website job, everything it spends (every retry) | $75. Before each paid call, what the job spent plus what its calls in flight hold plus this call's quote must fit. At the cap no further paid call starts. Nothing raises it. | `per_job_cap_usd` in `config/website_job_spend_cap.v1.json`, mirrored byte for byte in WebApp `contracts/pipeline/website-job-spend-cap.v1.json` | committed config (owner decision 2026-12-16) |
| SpAItial Proxima-1, per scan | at most $65: 5,000 fixed credits plus 1 credit per frame, at most 1,500 frames, $0.01 a credit. A job goes to SpAItial only under a Privacy Policy version that names SpAItial. | `config/spaitial_provider.v1.json` (its commercial-use, training opt-out and privacy-version gates are still false or empty). `website_simulation` spends it, through `spaitial_client`, after the job reservation. | committed config; owner decision 2026-12-16 |
| Google Cloud project `blueprint-8c1ca` | $100 per calendar month | `limit_usd` in the root policy file named by `BLUEPRINT_GCP_BUDGET_GUARD_CONFIG`; `src/blueprint_pipeline/gcp_monthly_budget_guard.py` | owner direction 2026-10-23; host policy file unverified |
| GPU guard (Vast and RunPod) | `scripts/gpu_spend_guard.py` still reads the Vast and RunPod inventory and reaps an orphan, with limits `BLUEPRINT_GPU_FLEET_MAX_*` in `deploy/systemd/blueprint-gpu-spend-guard.service`. Nothing here starts a Vast or RunPod resource any more. It stays until the owner closes those accounts, then it goes. | `scripts/gpu_spend_guard.py`; `src/blueprint_pipeline/spend_admission_lock.py` | unit default; host override unverified. Owner step: close the Vast and RunPod accounts and delete their key files |
| Google Cloud spend page | pages at 80% of the month's effective limit ($80 of $100); the OpenAI and World Labs pages went with their lanes | `GCP_PAGE_FRACTION` in `src/blueprint_pipeline/provider_spend_alerts.py` | alert line, not a ceiling |
| WebApp open intake | 5 new jobs a day (20 per IP) | WebApp `server/utils/betaAbuseCaps.ts` | Render value unverified |

Runbooks for capacity, billing and break-glass: [`docs/runbooks/beta-operations.md`](docs/runbooks/beta-operations.md).

## Two Truths

- Don't make things up: no invented results, captures, approvals or readiness.
  Unknown stays unknown.
- Simulation results are bounded estimates; they never certify physical
  performance or safety.

## Sibling Checkouts

`BlueprintCapture`, `Blueprint-WebApp` and this repo are sibling checkouts;
where they live depends on the environment. If a sibling you need is missing,
say so. The `BlueprintCapture` phone apps are not in use: when a site adds a
video, a person who works at the site films the job on their own phone and
uploads it through the WebApp.
That repository is kept for its `extractFrames` upload hand-off; see "How
Capture Works" in `PLATFORM_CONTEXT.md`.

The owner's ideas for later, if AI robots become quick to deploy, are in
`docs/strategy/later-if-robots-get-easy-to-deploy.md` in the `Blueprint-WebApp`
checkout. They are not for now and change nothing here.

## Cloud Sessions

Cloud sessions reach the control-plane host through the operator door
(`python3 scripts/operator_door.py`, see `docs/OPERATOR_DOOR.md`), never SSH.
Setup lives in the WebApp checkout's `docs/runbooks/cloud-scene-runs.md`.

## Beta Deploy Policy

Decision D-08 (2026-11-02, delegated by the owner): a deploy restarts the
website units, so deploys are batched. Deploy `main` once a day, in the window
that opens at 15:00 UTC, through the operator door (`docs/OPERATOR_DOOR.md`).
Outside the window, deploy only a fix for money, privacy or rights, and name
which in the request. Before you deploy, read `door status`
(`deploys.recent_receipts`) and `door requests` for another operator's deploy.

## Commands

Install and test:

```bash
uv sync --extra dev
python -m blueprint_pipeline.impacted_test_selection  # changed tests, capped at 120s
ruff check --select E4,E7,E9,F <changed Python files> # the repo's lint standard
scripts/pytest_fast.sh                                # broader, slower
scripts/dev/nonroot_pytest.sh <test paths>          # as CI's non-root user, on a root machine
```

Entrypoints:

```bash
python -m blueprint_pipeline.live_pipeline_intake_service   # HTTP service
python -m blueprint_pipeline.pubsub_handoff_listener        # intake listener
python -m blueprint_pipeline.website_tick --storage-root <root>  # company clip pass, then simulation
```
