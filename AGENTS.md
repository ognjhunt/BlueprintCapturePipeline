# Fullshift pillars · 2026-12-31

**Main value prop:** Fullshift makes AI-powered physical labor accessible to any business, without needing an in-house robotics team. You own the robot. We make it productive.

**Elevator pitch:** “We help businesses put robots to work. You tell us what you need done, and we handle everything from picking the right robot to keeping it working.”

**Your 6–18 month thesis:** AI is about to do for robotics what it did for coding. Off-the-shelf robot arms will become capable of nearly any repetitive task that doesn't require fine finger movements. Accuracy comes first, then speed, then affordability. Hardware could become scarce.

**Fullshift's bet is that businesses will be able to buy a robot once and benefit from every subsequent breakthrough in AI through us.**

Apply these pillars when planning and reviewing changes. Start with a business buying its first robot. Make the job easier to explain, the setup easier to run or the results easier to verify. Test improvements on the customer's equipment before making performance claims. The thesis is a forecast. It grants no permission to move a robot or promise savings.

## Fullshift capture pipeline

The website checks a job privately. V2 and Station deliver the managed service. This repo maintains the optional video handoff and evidence for authorized requests, including earlier agreements. Keep historical workflows compatible without expanding them. Do not infer consent, payment authority or approval for a real robot from an upload.

Read [shared guidance](doctrine/README.md) before changing cross-repository direction. For the existing clip and simulation path see [the provider design](docs/architecture/proxima-only-pipeline.md). SpAItial Proxima-1 remains the only provider in that path. A scripted run checks a simulation only. Never treat it as a physical result. Keep provider terms, privacy and budget checks in code. Existing retry policy governs a stuck job.

## Pipeline protections

Keep provider credentials and host configuration out of code changes. Existing deployment rules and operating limits below still apply.

- **Privacy:** the site's consent is respected, including its withdrawal.
  A job goes to SpAItial only under a Privacy Policy version that names
  SpAItial (owner, 2026-12-16); older jobs never go to SpAItial, so their
  frames are not blurred or sent. People in captures are not otherwise
  screened or blurred.
- **Rights:** capture permissions, revocation, and dataset or model licenses.
- **Money:** one cap per job (USD 75 for everything a job spends, owner
  decision 2026-12-16), the account-wide monthly limit (USD 300), the Google Cloud
  monthly ceiling (USD 100), and paid-resource admission
  (`paid_resource_admission`). Never start a paid provider call outside it. All
  ceilings: "Spend limits" below.

For other intake gaps, report what is missing and continue what can safely proceed. Keep unknowns explicit. Never guess evidence or remove safety checks. Avoid unnecessary approval steps.

After a failed step a job retries by itself: `job_retry_policy` decides when,
and the job's window is its deadline. A new stage controller uses that module
instead of its own retry rule; never make a deploy or an operator command the
only way to retry
([`docs/architecture/job-retry-and-deadlines.md`](docs/architecture/job-retry-and-deadlines.md)).

Contacting a company that Fullshift has not approved is outreach and needs the owner's word first. Ask the owner first before sending email by
hand or deleting retained data. A site's withdrawal is the exception: it deletes
every retained file of the capture on its own, including records of the lanes
this repo no longer runs (`website_capture_withdrawal_retired_lanes`).

## Spend limits

The money ceilings in code and config after the 2026-12-16 simplification.
Changing any value below is a money decision for the owner. "Unverified" means
the value lives on the host or in the WebApp, not in this repo.

| Limit | Value | Set in | Status |
|---|---|---|---|
| Account, all providers, per UTC month | $300. Alerts at 50% (warn), 80% and 100% (page). At the limit, new paid admissions are refused with `account_monthly_spend_limit_reached`. A call that names its maximum cost is admitted only when the count plus that cost fits. | `monthly_limit_usd` in `config/account_monthly_spend_limit.v1.json`; read by `src/blueprint_pipeline/account_monthly_spend.py` at `paid_resource_admission`. Design: [`docs/architecture/metered-spend.md`](docs/architecture/metered-spend.md) | committed config (owner decisions 2026-11-07, 2026-11-12, 2026-11-20) |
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
- Simulation results are bounded estimates. They never certify physical performance or safety.
- Offer options without treating a single example as a permanent rule. For research on AI deployment companies use the website repository’s reference list.

## Sibling Checkouts

`BlueprintCapture`, `Blueprint-WebApp` and this repo are sibling checkouts;
where they live depends on the environment. If a sibling you need is missing,
say so. The `BlueprintCapture` phone apps are not in use: when a site adds a
video, a person who works at the site films the job on their own phone and
uploads it through the WebApp.
That repository is kept for its `extractFrames` upload hand-off; see "How
Capture Works" in `PLATFORM_CONTEXT.md`.

## Cloud Sessions

Cloud sessions reach the control-plane host through the operator door
(`python3 scripts/operator_door.py`, see `docs/OPERATOR_DOOR.md`), never SSH.
Setup lives in the WebApp checkout's `docs/runbooks/cloud-scene-runs.md`.

## Pipeline deploy policy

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
