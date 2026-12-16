# Agent Guide For `src/blueprint_pipeline/`

This package is the packet factory's core, cut down on 2026-12-16 (owner) to
what remains with SpAItial Proxima-1 as the only reconstruction and simulation
provider. See [`docs/SYSTEM_MAP.md`](../../docs/SYSTEM_MAP.md) for each piece and
[`docs/architecture/proxima-only-pipeline.md`](../../docs/architecture/proxima-only-pipeline.md)
for the plan.

What lives here:

- Intake: `pubsub_handoff_listener`, `live_pipeline_intake_service`
  (HTTP), `website_capture_store`, the job ledger and lease, task context.
- The clip and the simulation request: `website_company_clip`,
  `website_simulation_request`, `website_preparation_status` (v9), `website_tick`.
- Withdrawal (privacy, never weaken): `website_capture_withdrawal*`, including
  `website_capture_withdrawal_retired_lanes`, which deletes the records of
  lanes that no longer exist. Owner-approved deletion, consent and rights.
- Money (never weaken): `paid_resource_admission`, `account_monthly_spend`,
  `spend_admission_lock`, the billing reconciler and the budget guards.
- Retry: `job_retry_policy`. A stage controller uses it instead of its own rule.
- Plumbing: capacity, preflight, release lifecycle, state backup, storage GC,
  unit-failure notices.

Keep raw capture truth separate from anything derived from it. Do not hardwire
a second provider: add a provider only on the owner's word. A new paid call goes
through `paid_resource_admission`, inside the job's cap. Files and records of the
retired lanes can still be on the host; withdrawal deletes them.

Some module names still say `task_evaluation_` (the scene-retirement birth and
lifetime records, delivery membership): they were kept under their old names
because retained data and units refer to them.
