# Beta operations runbooks

Short runbooks for the invited beta (tracker items D-07 and B-05 in
[`../launch-readiness/2026-11-beta-launch-tracker.md`](../launch-readiness/2026-11-beta-launch-tracker.md)).
Each section names the alarm, what it means and what to do. Every fact cites a
file. "Unknown" means that the repo does not record it.

In this file, `door` means `python3 scripts/operator_door.py`
([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md)). Host paths are on the
control-plane host.

Before you act:

- Run `door status`. Read `active_release`, `deploys`, `door_requests`,
  `deploy_activation_hold`, `holds`, `failed_units` and `capacity`.
- Ask the owner before you spend money or delete retained data. Contacting a company that Blueprint has not approved is outreach and needs the owner's word first.
  ([`../../AGENTS.md`](../../AGENTS.md)).
- Owners and escalation:
  [`beta-ops-incident-response.md`](beta-ops-incident-response.md#owners-and-escalation).

| Section | Use it when |
|---|---|
| [1. A job stops moving](#1-a-job-stops-moving) | A stall page arrives, or a job shows the same state for hours. |
| [1a. A unit failed](#1a-a-unit-failed) | A `unit_failed:<unit>:…` post arrives, or `failed_units` names a unit. |
| [1b. The batch memory slice](#1b-the-batch-memory-slice) | A batch unit was killed for memory, or runs slowly near 5G. |
| [2. Vast credit runs out](#2-vast-credit-runs-out) | `provider_credit_insufficient` pages, or a launch is refused for credit. |
| [2a. Provider funding](#2a-provider-funding) | An OpenAI, World Labs or Google Cloud spend page arrives (`*_spend_*_high`). |
| [2b. Account monthly limit](#2b-account-monthly-limit) | An `account_spend_*` alert arrives, or a paid admission is refused with `account_monthly_spend_*`. |
| [3. The work volume is full](#3-the-work-volume-is-full) | A launch is refused for disk, or a capacity page arrives. |
| [4. The operator door or the host is down](#4-the-operator-door-or-the-host-is-down) | The uptime probe pages, or `door` calls fail. |
| [5. Roll back a bad deploy](#5-roll-back-a-bad-deploy) | A deploy broke production. |
| [6. Deploy policy (D-08)](#6-deploy-policy-d-08) | You are about to deploy the Pipeline. |
| [7. Triggers that are off on purpose (D-06)](#7-triggers-that-are-off-on-purpose-d-06) | `door units` shows an enabled timer or path watcher as `inactive`. |
| [8. Consent withdrawal](#8-consent-withdrawal) | A site owner withdraws consent, or you run the withdrawal drill (G-02). |
| [9. After a deploy: what happened to preparations in flight](#9-after-a-deploy-what-happened-to-preparations-in-flight) | A deploy landed while a scene intent was preparing or launching. |

## 1. A job stops moving

The capacity controller runs every 10 minutes
(`deploy/systemd/blueprint-control-plane-capacity.timer`). Each tick also runs
the read-only stall checks
(`src/blueprint_pipeline/control_plane_stall_alarm.py`). A stall pages on the
capacity alert route, `BLUEPRINT_OPERATOR_ALERT_WEBHOOK_URL`. A new stall posts
at once. A stall that continues posts again each hour.

| Code | Meaning | Default limit | Do this |
|---|---|---|---|
| `scene_progression_stalled` | The `status`, `phase` and `blockers` of a scene intent did not change. | 90 min while the row names blockers. 8 h while it is handed off (`awaiting_execution` or `running`, no blockers). | Read the progression and the journal (commands below). |
| `launch_lease_stuck` | A request in `task-evaluation-launches/processing/` has no live dispatcher. | 30 min after the launch reconciler's own limit: 15 min before the allocator starts, otherwise the run's `hard_ttl_seconds`. | Make sure that `blueprint-task-evaluation-launch-reconciler.timer` is active. Read its journal and the run's newest `task-evaluation-launch-runs/<launch>/reconciliations/<digest>.json`: the reconciler moves the lease to `blocked/` only once the spend guard's report proves no provider resource is left; until then the record reads `recovery_pending` with its blockers. `gpu_spend_guard_report_unavailable` is the guard (`door status`, `failed_units`); a provider resource still listed is money: section 2 and the provider's inventory. |
| `trigger_inactive_unheld` | A `.timer` or `.path` that the deploy tool always arms is inactive, with no door hold. | 60 min | Start it: `door unit start <unit>`. If it is off on purpose, put an owned hold on it with `door hold`. |
| `launch_activation_stuck` | A row in `task-evaluation-launch-activations/processing/` has no live worker. | The activation role's 6 h TTL. | Every activation run first retires a claim abandoned for 4.5 h (`retire_abandoned_activation_claims`, `task_evaluation_launch_activation_claim_recovery.py`), and the timer starts a run hourly, so a page at 6 h means a run kept the row or none ran. Read `recovered_claims` (each kept row names its `reason`) in `door journal blueprint-task-evaluation-launch-activation.service`, and check in `door status` that the activation `.path` and `.timer` are active and not held: `door unit start` the one that is off, `door release-hold` a forgotten hold. A row kept for `result_status_unknown`, `policy_canary_dispatch_unverified` or an unsafe file (`linked`, `not_regular`, `oversized`) has no door command: it needs the host owner. |
| `atlas_preview_stalled` | An Atlas preview job made no progress and is not in a scheduled wait that is still ahead: no step returned and none is scheduled (`status: silent`), a scheduled retry is overdue (`status: retry_overdue`), a step started and never returned (`status: step_unreturned`), or a `needs_input` recheck is overdue (`status: recheck_overdue`). | 90 min | Read `blueprint-website-atlas-preview.service`'s journal and `door status` for a kill or a stopped timer, and `last_error` in the job. A stopped or failed `blueprint-website-atlas-preview.timer`: `door unit start blueprint-website-atlas-preview.timer`. Once the worker steps again the job retries by itself on its schedule. |
| `team_scene_packet_stalled` | A team scene packet request waited in `pending/` or `processing/`, or stayed `blocked` (`status: retry_overdue` when its timed retry fell due and it is still blocked). | 8 h | Read the request's `team-scene-packets/status/<key>.json` and `blueprint-team-scene-packet.service`'s journal. |
| `rigid_probe_stalled` | A rigid robot-free probe entry stayed in `pending/` and its latest attempt recorded nothing new, or a retired staging refusal's timed retry is overdue (`status: retry_overdue`). | 8 h | Read the latest `rigid-robot-free-probes/jobs/<key>-*/attempts/<NN>/rigid_robot_free_probe_ingest.json` (`status` in the page is its `state`) and the runner's journal. |
| `stall_check_incomplete` (warn) | A check could not read what it needs. | none | Read the `stall` section: `door cat /var/lib/blueprint/pipeline-control-plane/capacity/summary.json`. |
| `control_plane_backup_stale` | No complete control-plane state backup for too long (`status: never_completed`, or the last one's age). | 3 h since the newest complete backup | `door status` for a hold on `blueprint-control-plane-state-backup.timer` (`door release-hold` it if forgotten), `door journal blueprint-control-plane-state-backup.service -n 200` for the failure, then `door unit start blueprint-control-plane-state-backup.timer`. Backup and rebuild: the last section of this file. |
| `control_plane_backup_not_configured` (warn, not a page) | No state backup has ever run on this host: its ledger does not exist. | Every capacity tick until one runs | The backup unit is skipped on a release without the owner's public key (`config/control_plane_state_backup_recipient.v1.json`) or a host without the artifact store's bucket file (`door journal blueprint-control-plane-state-backup.service` says `unmet condition check`). Deploy `main`; nothing is installed by hand. |
| `website_preparation_blueprint_fault` (pages once) | A website preparation stopped on a fault in Blueprint's own code, not the site's input (`preparation_fault_alert.py`). | once per fault | Fix the cause in a release. The retry lane runs the job once more in its window's last two hours ([`../architecture/job-retry-and-deadlines.md`](../architecture/job-retry-and-deadlines.md) §8), so the fix must be live before then. |
| `website_atlas_look_draft_final` (pages once) | A job's refined splat kept failing until its window ended, so its look is the draft for good (`preparation_fault_alert.py`). | once per job | Nothing more can be bought for that job ([`../architecture/job-retry-and-deadlines.md`](../architecture/job-retry-and-deadlines.md) §9). Read why the refined splat failed (the job's `last_error` and its splat attempts under `pipeline/atlas/`) and fix that cause for later jobs. |

For scene intents, completed rows, `needs_input` rows, revoked or expired
execution windows, and intended holds never page. Intended holds are pauses, privacy,
consent, rights and money approvals, for example
`scene_intake_spend_cap_exhausted` and `scene_intake_attempt_cap_exhausted`.
The job-store checks also skip these cases:

- an Atlas job that is `ready`, `failed` or `withdrawn`, or `needs_input`
  with no scheduled recheck or waiting on privacy, rights or money. Parked
  jobs stay visible under `dispositions` in the Atlas stall summary. Since
  2026-11-24 a job parked for input on no wall runs once more by itself on
  the six timed refusal retries (a new release brings the next one forward
  and counts), and one that ended `failed` on each new release, six automatic
  reopens in all, while its grant is live and it can still finish in its
  window (`website_atlas_preview._reopen_parked`); then its stop is its end
  and its preparation stops waiting on it; a provider's 401,
  402 or 403 waits as an outage and pages once per service
  (`website_provider_account_refused`); since 2026-11-23 so does a provider's
  answer that Blueprint's account has no credit left, and the page counts the
  jobs waiting. To speed one up, read
  it with `door selected-handoff --selector-file <selector> --atlas-status --wait`
  (the selector from `--discover-selector`) and reopen it with `--atlas-retry
  --atlas-status-digest <digest> --wait` ([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md)).
  A release switch (`*_release_not_admitted`) has retried by itself since #3664,
  so a job parked on one before then needs only the reopen;
- a wait the system scheduled itself (an outage's backoff, the six timed
  refusal retries, a `needs_input` recheck, a team scene request's or a rigid
  probe's next timed retry) while its next attempt is still ahead. It pages
  only once that attempt is overdue by the threshold;
- a team scene request blocked on the site owner's confirmation
  (`team_scene_owner_contract_invalid:*`) or on a withdrawn capture;
- a rigid probe whose grant the WebApp refused (`website_grant_refused`, a
  money stop that the owner lifts);
- a team scene request or rigid probe whose capture has no scene intent with
  an open execution window because it expired or was revoked;
- a store whose own trigger has a door hold. If you switch a lane off on
  purpose, hold its timer with `door hold`.

The limits are minutes in the environment file:
`BLUEPRINT_STALL_PROGRESSION_MINUTES`, `BLUEPRINT_STALL_HANDOFF_MINUTES`,
`BLUEPRINT_STALL_LAUNCH_GRACE_MINUTES`, `BLUEPRINT_STALL_TRIGGER_MINUTES`,
`BLUEPRINT_STALL_ATLAS_MINUTES`, `BLUEPRINT_STALL_TEAM_SCENE_MINUTES` and
`BLUEPRINT_STALL_RIGID_PROBE_MINUTES`.
`BLUEPRINT_STALL_ALARM=0` turns the alarm off. More detail is in
[`control-plane-capacity.md`](control-plane-capacity.md#stalled-jobs).

Read the job:

```bash
I=/var/lib/blueprint/pipeline-control-plane/task-evaluation-scene-intents/<intent>
door status
door cat "$I/progression.json"
door ls "$I/progression-events" --sort mtime
door journal blueprint-task-evaluation-scene-progression.service -n 200 --since -1h
door journal blueprint-task-evaluation-launch-reconciler.service -n 200 --since -2h
```

What frequent states mean:

| `progression.json` shows | Meaning | Do this |
|---|---|---|
| `running` / `previous_release`, blocker `previous_release_attempt_not_terminal` | A deploy moved the release. The old attempt must end first. Then scene progression starts a successor on the new release (`_release_successor` in `src/blueprint_pipeline/task_evaluation_scene_progression.py`). | Wait. See section 5. |
| `blocked` / `configuration_capacity` | A $0 refusal before allocation waits for credit or disk. | Section 2 or 3. |
| `blocked` / `configuration_capacity`, blocker `scene_configuration_recovery_backoff:due_in_hours:<n>` | The launch's own records prove it rented nothing and made no paid API call: no GPU offer, an object-storage staging error, a Vast inventory query error, a watchdog that would not arm, or a paid admission refused for a stale account spend report. The scene waits, then makes a $0 successor by itself. `state.configuration_recovery_wait.next_check_epoch` says when. | Wait. Section 2 has the classes, the proof and the bound. |
| `blocked` / `scene_configuration_failed`, blocker `scene_configuration_launch_result_missing_spend_unproven` | The launch ended without an allocator result and its receipt cannot prove that nothing was spent. It is not retried. | Read the launch receipt and the allocator logs in the launch run directory. Settle by hand only with a provider bill. |
| `blocked` / `scene_configuration_failed`, blocker `scene_configuration_launch_dispatcher_lost` | The dispatcher wrote no receipt, and its own allocator timeout ended 15 min ago or more. It died. | Read the dispatcher's journal and the provider inventory (`door status`). |
| `blocked` / `preparation`, blocker `preallocation_capacity_recovery_cap_exhausted` | Six $0 recoveries were spent. The job has ended (`capacity_recovery_cap_exhausted`). | Find out why the market, storage or guard kept refusing. |
| `blocked` / `preparation`, blocker `retry_cap_exhausted` | A rented machine was lost and the intent had no retry left: one retry for an intent issued since 2026-11-10, none before. The job has ended. | Read the dead machine's launch receipt. |
| blocker `scene_intake_spend_cap_exhausted` or `scene_intake_attempt_cap_exhausted` | The scene's budget (never above the job's $40 cap) or its paid attempts are used up. Nothing extends them (owner, 2026-11-19): the job has ended with what it has, outcome `spending_cap_reached` (or `setup_repair` for the attempt count). It does not page. | Nothing to approve. If it happens often, find what the attempts spent (`python -m blueprint_pipeline.paid_spend_meter_sources --job <request id>`); changing the cap is an owner money decision in `config/website_job_spend_cap.v1.json` and its WebApp mirror. |
| blocker `scene_intake_authority_expired` | The execution window expired. | Nothing to approve: no person extends a window. The job ends its paid work with what it has and the room ships flagged. |

### A website preparation failed

The handoff listener owns the retry of a website preparation; it no longer
depends on Pub/Sub's five deliveries
(`src/blueprint_pipeline/website_preparation_retry.py`). Each listener tick,
after it has pulled and run its new messages (so a new job's first step never
waits behind these re-runs), and even when the pull fails:

- An attempt whose process died holding its lease (an out-of-memory kill) is
  recorded as `failed_retryable` once its 15-minute lease has expired and its
  process is gone from this host. Its history keeps a `lease_expired` row with
  `outcome: unknown`. It runs again at most 10 minutes later. A live lease, or
  a lease taken on another host, is never touched.
- A preparation that failed for a retryable reason runs again from the exact
  message bytes kept beside its ledger (`.pipeline_preparation_retry_payload.json`).
  The ledger's `preparation_retry` field holds `kind`, `retry_count` and
  `next_attempt_at`, on the one retry policy (`job_retry_policy.py`). An
  outage (429, 5xx, timeout, disk) or a money refusal is retried every 2
  minutes, growing to every hour, until the job's grant ends it. Any other
  failure gets six retries (15 min, 1 h, 3 h, 6 h, 12 h, 24 h) and then, since
  2026-11-22, keeps retrying hourly on the outage schedule until the grant ends
  it (a job with no grant runs once more on each new release).
  Each paid call keeps its own intent and receipt, so a re-run buys nothing that
  was already bought.
- A delivery refused before its claim (the WebApp's rights check, a disk or
  staging refusal) has no ledger yet. Its bytes wait in
  `/var/lib/blueprint/pubsub-handoffs/.website_preparation_unclaimed/` and run
  again on the same schedule until a run claims the capture.

Never retried by the host: a privacy or rights refusal (`hard_stop_kind`), an
authority ending (terminal), and
an attempt that another drain replays (the Atlas wait, the assessment wait, a
target-choice correction, a robot fit recheck, a held replay).

A recovery that keeps failing logs `pubsub_handoff.preparation_recovery_failed`
at warning, with the capture id. Its count is in
`/var/lib/blueprint/pubsub-handoffs/.website_preparation_recovery_failures.json`
(`consecutive_failures` per capture). Read it with
`door cat /var/lib/blueprint/pubsub-handoffs/.website_preparation_recovery_failures.json`.
The stall alarm does not read this file yet.

`python3 scripts/operator_door.py selected-handoff --resume-preparation` is now
a manual override, not the normal path. Use it to run a job at once instead of
waiting for its next retry, or for a job that failed before this release and
kept no message bytes (the tick counts it as `website_preparation_retry_payload_unavailable`).

## 1a. A unit failed

Sixteen units start `blueprint-unit-failure@<unit>.service` when they fail
(`OnFailure=`): the spend guard, the intake, the capacity controller, the
units that move a website job (the handoff listener, Atlas preview and provider
poll, scene progression, launch preparation, activation and dispatcher, team
scene packet, the rigid probe runner, scene stage maintenance), the withdrawal
deletion pass (section 8), the control-plane state backup and the off-host
reaper heartbeat. The list is
`UNIT_FAILURE_NOTIFIED_UNITS` in `tests/test_deploy_systemd_contract.py`.

The notifier (`src/blueprint_pipeline/unit_failure_notifier.py`) does two things:

- It rewrites one record,
  `/var/lib/blueprint/pipeline-control-plane/unit-failures/<unit>.json`:
  `result`, `exit_status`, `failure_count`, first and last failure, last post.
  `door status` and the capacity summary do not show this record yet; read it
  with `door cat`. `door status` still lists the unit under `failed_units`.
- It posts on the capacity alert route, `BLUEPRINT_OPERATOR_ALERT_WEBHOOK_URL`,
  with the capacity controller's own posting code. The text reads
  `systemd unit_failed:<unit>:<result>`. A unit that fails on every run posts
  once, again at once when its cause (result and exit status) changes, and
  otherwise once a day as a reminder.

| `result` | Meaning | Do this |
|---|---|---|
| `timeout` | The run passed its `TimeoutStartSec` and systemd stopped it. A timer starts the next run. | Read the journal for the step it hung in. |
| `oom-kill` | The kernel killed it for memory, in its own cgroup or in the batch slice (1b). | `door status`, `memory.oom_reports`. |
| `exit-code` | The worker exited non-zero. For the spend guard, status 2 means that paid admission is closed or a reap failed. | Read the journal. For the guard read `gpu_spend_guard/latest.json`. |
| `signal`, `core-dump` | The worker was killed or crashed. | Read the journal. |
| `null` | systemd did not pass the result (older than 251). | Read the journal. |

```bash
door cat /var/lib/blueprint/pipeline-control-plane/unit-failures/<unit>.json
door journal <unit> -n 200 --since -1h
```

Two units on the job's path have no notifier on purpose, because a non-zero
exit is an ordinary result there: the launch reconciler (exit 2 while a
teardown is still being proven) and the billing reconciler (exit 2 when a
provider read is blocked; the spend guard then reports it).

## 1b. The batch memory slice

The 23 units that decode video, fuse or load scenes, compile episodes or stage
GPU bundles run in `system-blueprintbatch.slice`
(`deploy/systemd/system-blueprintbatch.slice`; the list is `BATCH_SLICE_UNITS`
in `tests/test_deploy_systemd_contract.py`). The slice bounds them together:
`MemoryHigh=5G`, `MemoryMax=5.5G` (binary units; 5.5G is 5.91 GB). The host has
8.33 GB and 6.19 GB of it free with nothing heavy running (2026-11-10).

- Above 5G the kernel reclaims the slice's page cache and slows its
  allocations. Above 5.5G it kills inside the slice, by each unit's
  `OOMScoreAdjust`. The killed unit fails with `oom-kill` and its timer or path
  unit starts it again.
- The intake, the operator door, the spend guard, the billing reconciler, the
  capacity controller and the other money-safety and housekeeping units are
  outside the slice.
- `door status`, `memory.system_units`, lists the slice as one row with the
  batch units' total and peak. It no longer lists the batch units one by one;
  each unit's journal still records its peak when a run ends.
- A unit joins the slice the next time it starts with an empty cgroup. A run in
  flight at the deploy, and a unit whose GPU watchdog is still alive, keep the
  cgroup they have until they end.

A stage that needs more than 5.5G by itself now fails here every time. That is
a capacity decision for the owner (a larger host), not a setting to raise:
5.5G plus the always-on units is what this host has.

## 2. Vast credit runs out

What breaks: Vast stops every instance when the account balance runs out
(`PAGE_ALERT_CODES` in `src/blueprint_pipeline/control_plane_capacity_controller.py`).
The credit guard is on by default in code; only `BLUEPRINT_VAST_CREDIT_GUARD_ENABLED=false`
(or `0`) turns it off. Every unit that can allocate Vast also sets `=true` explicitly
(`PAID_ALLOCATION_UNITS` in
`src/blueprint_pipeline/task_evaluation_production_chain_preflight.py`; the chain
preflight refuses one without it). That includes the rigid robot-free probe runner
and the handoff listener. A Vast launch then needs a fresh balance that covers
its cap plus a reserve before it allocates (`record_vast_credit_admission` in
`src/blueprint_pipeline/vast_provider_adapter.py`). If not, the launch stops
before allocation, at $0, with `provider_credit_insufficient`. Each launch is
checked alone: up to 3 launches can hold slots at once, and their caps are not
added up against the balance.

The alarm (PR #3257, `src/blueprint_pipeline/provider_credit_admission.py`):

- `provider_credit_insufficient` pages when the balance is below
  `PAGE_CREDIT_USD` ($10, two launches' compute allowance) plus the $1 reserve.
  That is, below $11. It repeats each hour while it lasts.
- The alert row in `door status` (`capacity.alerts`) carries `credit_usd` and
  `required_usd`.
- `BLUEPRINT_VAST_CREDIT_WARNING_USD` changes the $10 line.
  `BLUEPRINT_VAST_CREDIT_RESERVE_USD` changes the $1 reserve.
- `provider_credit_credentials_missing`, `provider_credit_unverifiable` and
  `provider_credit_transport_failed` are warnings only. They raise the
  capacity level to `warning` at most. Only `provider_credit_insufficient`
  makes it `critical`. A release without PR #3279 shows any of them as
  `critical`.
- Disk pages such as `reclaim_ineffective` follow the disks' own level, not
  a level that a credit or spend alert raised.
- PR #3257 merged as `882d3bd59` on 2026-11-02. A release without it warns
  once at $5 + $1 and does not repeat. Check that the active release contains
  `882d3bd59`.

Recover:

1. Ask the owner to add credit in the Vast account. This is a money action.
   The owner controls automatic recharge in the Vast account (tracker D-09).
   The code only reads the balance. It never adds credit.
2. A website scene that was refused at $0 recovers by itself. Scene progression
   reads the refusal as `preallocation_credit` (`CREDIT_KIND` in
   `src/blueprint_pipeline/task_evaluation_scene_capacity_recovery.py`).
3. Each tick reads the balance again (`capacity_admission`). While the balance
   is short, the scene shows `blocked` / `configuration_capacity` with
   `provider_credit_insufficient`.
4. When the balance covers the attempt's compute cap plus the reserve, scene
   progression makes a $0 preparation successor. The scene shows `preparing` /
   `capacity_recovery_reserved`. This works with `max_retries: 0`, because
   nothing ran.
5. The limit is 6 capacity recoveries for each intent
   (`MAX_PREALLOCATION_CAPACITY_RECOVERIES` in
   `src/blueprint_pipeline/task_evaluation_scene_recovery.py`). After that, the
   blocker is `preallocation_capacity_recovery_cap_exhausted`.

The same recovery, with the same bound of 6, also takes every launch whose own
records prove that it spent nothing (`src/blueprint_pipeline/task_evaluation_scene_launch_recovery.py`).
It never needs a deploy:

| Class | Blocker (up to `:`) | Proof the launch's records must give |
|---|---|---|
| No GPU offer after the in-run search | `no_vast_offer_*`, `vast_native_offer_search_coverage_incomplete` | The allocator result shows no instance, no provider mutation, no API pretraining, no CPU prestage, no output and nothing still spending, and its only other blockers are the consequences of producing nothing. The teardown manifest in the launch receipt shows `completed` with no instance and no action, and the adapter result shows no create call. |
| Object-storage staging error | `object_store_staging_blocked`, `object_store_upload_or_presign_failed`, `fresh_output_key_absence_unverified`, `signed_output_sentinel_*`, `durable_provider_bundle_binding_readback_failed`, `scene_configuration_provider_bundle_durable_publication_failed` | The same allocator-result proof, the teardown `not_required_provider_adapter_never_invoked`, and no `object_store_provider_zero_not_proven` blocker. |
| Watchdog not armed | `independent_watchdog_not_armed` | As for staging. |
| Vast inventory query error | `vast_prelaunch_inventory_query_failed` | As for staging, with the teardown `not_required_prelaunch_inventory_guard_blocked`. |
| No allocator result | any | The sealed launch receipt shows the allocator was never invoked, or it stopped before its paid admission (`absent_before_paid_admission`), or its admission was refused only for `account_monthly_spend_report_stale`, `account_monthly_spend_report_missing_or_invalid` or `account_monthly_spend_limit_unavailable` before the Vast lane ran. A receipt blocker that the outcome registry maps to privacy, rights, money, site action or capability is never retried. |

Only a $0 preparation attempt (a Website scene) is recovered this way. A paid
source attempt keeps its blocker. Before each successor the scene waits:
15 min, 1 h, 3 h, 6 h, 12 h, then 24 h after the failure, the shared schedule
for a refusal nobody has classified (`src/blueprint_pipeline/job_retry_policy.py`;
6 recoveries span about 46 h). The credit, disk and authentication classes keep
their own measured gates. While it waits, the blocker names the whole hours
left (`scene_configuration_recovery_backoff:due_in_hours:<n>`), so it changes
at least hourly and the stall alarm does not page a scheduled wait; a wait
still showing `due_in_hours:0` after 90 min does page. It also needs the same global provider-zero and
ownership reconciliation as every other recovery. A retired launch that proved
no allocation keeps only the spend its records cannot rule out: at most the
API allowance before the GPU, and $0 for a launch that never reached a provider
(`budget_retained_hold` in
`src/blueprint_pipeline/task_evaluation_terminal_scene_attempt_settlement.py`).
The same failure without that proof stays at `scene_configuration_failed`.

A run that started and then lost its machine is executed, paid work. It
spends the intent's signed `max_retries`, never the $0 allowance. A Website
grant issued since 2026-11-10 names one retry
(`scene_configuration_max_retries: 1` in WebApp
`server/utils/websiteSceneSponsorship.ts`), so its intent carries
`max_retries: 1` and gets exactly one successor. The successor is reserved
inside the same dollar cap and `max_paid_attempts`. An intent issued before
then carries `max_retries: 0`, and a lost machine ends it at
`retry_cap_exhausted`.

`max_paid_attempts` counts a Website scene's scene-configuration rows reserved
since 2026-11-10 (`counts_as_paid_attempt` on the row). A row whose settlement
proves it spent nothing is not counted. Rows reserved before then are not
counted, so a job in flight is never refused for them. A reservation past the
limit is refused with `scene_intake_attempt_cap_exhausted`, a money hold.

## 2a. Provider funding

Only Vast gives this host a balance to read (section 2). For OpenAI, World
Labs and Google Cloud, each capacity tick (every 10 min) reads what Blueprint
spent and pages when the spend crosses a line (beta tracker B-08,
`src/blueprint_pipeline/provider_spend_alerts.py`). The alarm only reads. It
never adds credit, and no launch waits on it. A page goes to the capacity alert
route, `BLUEPRINT_OPERATOR_ALERT_WEBHOOK_URL`, and repeats each hour while it
lasts. As for Vast, a page makes the capacity level `critical`, and a warning
raises it to `warning` at most. Neither raises a disk page.

| Provider | How it is funded | What pages | Default line | Override in `/etc/blueprint/pipeline-control-plane.env` |
|---|---|---|---|---|
| Vast | Prepaid credit. Automatic recharge: owner to confirm (tracker D-09). | `provider_credit_insufficient`: the balance (section 2). | Below $11 | `BLUEPRINT_VAST_CREDIT_WARNING_USD`, `BLUEPRINT_VAST_CREDIT_RESERVE_USD` |
| OpenAI | Owner to confirm: prepaid credit (with or without automatic recharge) or a monthly invoice. | `openai_spend_24h_high`: organization spend in one UTC day, today so far or yesterday. The month needs no page of its own: the account monthly limit pages and refuses first. | $75 a day. | `BLUEPRINT_OPENAI_SPEND_24H_PAGE_USD` |
| World Labs (Atlas) | Prepaid credit: tasks draw from the account balance, 1,000 credits per US dollar in the beta. Automatic recharge and the account's monthly spend limit: owner to confirm. | `world_labs_spend_24h_high`: Blueprint's recorded Atlas purchases in the last 24 h. The month needs no page of its own: the account monthly limit pages and refuses first. | $60 a day. | `BLUEPRINT_WORLD_LABS_SPEND_24H_PAGE_USD` |
| Google Cloud project `blueprint-8c1ca` (Gemini) | A Cloud Billing account that Google charges after use. Payment setup: owner to confirm. | `gcp_spend_month_high`: the budget guard's cost for the month. | 80% of the month's limit: $80 of $100. | `BLUEPRINT_GCP_SPEND_PAGE_FRACTION`, more than 0 and at most 1 |

**RunPod is retired** (owner decision, 2026-11-05). Nothing can start RunPod
spend: the canonical allocator, the shared paid admission
(`RUNPOD_PROVIDER_RETIRED` in `src/blueprint_pipeline/paid_resource_admission.py`)
and the RunPod render launcher refuse with `runpod_provider_retired` before any
RunPod resource is created. The billing reconciler no longer requests RunPod billing (it had
failed on every call: 85 of 85 on 2026-11-05). While a RunPod key exists, the
GPU spend guard still reads the RunPod inventory as a required provider: an
orphan pod is reaped, and it keeps provider-zero and paid admission closed until
it is gone. The paid-spend admission lock lists RunPod as retired, not as
uncovered billing. Owner step: close the RunPod account, then delete the RunPod
key file (`runpod_api_key` in `/etc/blueprint/provider-secrets`, and the file
`RUNPOD_API_KEY_FILE` names where an env file sets it). With no key the guard
records RunPod as retired and not required, and Vast, DigitalOcean and GCP stay
required exactly as before.

The lines come from the B-03 cost model
([`../launch-readiness/2026-11-cost-model.md`](../launch-readiness/2026-11-cost-model.md)):

- One website job at its caps costs $30.91 of OpenAI: ARTISAN's $25
  cumulative cap, $0.91 of Atlas planner and review calls (measured on
  capture-447), and the $5 upstream ledger. It costs $25 of World Labs: the
  default Atlas allowance. capture-447 measured $17.93 of OpenAI. Its World
  Labs cost was about $8.60 at rate-card prices, part of it estimated.
- The plan is 2 jobs a day and 15 a month. B-03 found 15 website jobs in the
  30 days to 2026-11-02. The WebApp admits at most 5 new jobs a day.
- Each line is jobs × cost per job × 1.2, rounded up to $5. The 20% is for
  spend outside website jobs. Raise the lines when the job rate goes up.

These are alert lines, not ceilings. A bad override (not a positive number,
or a fraction above 1) keeps the default and warns
`provider_spend_config_invalid`. `BLUEPRINT_PROVIDER_SPEND_ALERTS=0` turns the
alarm off.

**OpenAI.** OpenAI has no balance API. The alarm reads the organization Costs
API (`src/blueprint_pipeline/openai_organization_costs.py`) with the Admin key
in `OPENAI_ADMIN_API_KEY_FILE`. The capacity unit sets it to
`/etc/blueprint/provider-secrets/openai_admin_api_key`, the file that the
launch dispatcher uses. Every project in the organization counts.

- Cost data lags. OpenAI reports costs by UTC day, and a day's figure keeps
  growing for hours after the spend. The alarm sees a cost only when OpenAI
  reports it, so a page can come hours after the spend. The alarm also checks
  yesterday, because late costs land in yesterday's figure after midnight. A
  page therefore lasts until the day that crossed the line is older than
  yesterday: about 48 h at most.
- The balance and the recharge settings are on the OpenAI platform's billing
  page (owner login).
- With no balance to read, an empty account shows only when a call is refused
  (`insufficient_quota`, "You have no credits remaining"). Since 2026-11-23 the
  room builds wait on it as on an outage, and the stall alarm pages
  `website_provider_account_refused` once, naming the provider and how many jobs
  wait (`preparation_fault_alert`). Adding credit is the fix; the jobs resume by
  themselves. A refused planner call, image edit, image repair plan or object
  research is settled at $0, so its hold stops counting on the job's $40. An
  object research refused after one of its turns was answered is not: that turn
  was billed, so the research keeps its hold until it is reconciled.
- Whether the WebApp's OpenAI key is in the same organization: owner to
  confirm. If it is not, the WebApp's OpenAI spend is not counted.

**World Labs.** The Atlas API has no balance, usage or billing endpoint (its
API reference, read 2026-11-02). The alarm counts Blueprint's own record of
each Atlas attempt under
`/var/lib/blueprint/pubsub-handoffs/*/scenes/*/captures/*/pipeline/atlas`
(`BLUEPRINT_WEBSITE_ATLAS_PREVIEW_STORAGE_ROOT`):

- A completed operation counts at its reviewed price. An operation that may
  still be charged counts in full. A failed operation or a refused send counts
  $0, the same rule as `src/blueprint_pipeline/atlas_spend_settlement.py`.
- A purchase is dated by its last send.
- World Labs use outside website jobs is not counted.
- Check the balance itself on the World Labs dashboard: Settings → Billing
  (`https://atlas-beta.worldlabs.ai/settings/billing?tab=developer`). Daily
  spend is at `https://atlas-beta.worldlabs.ai/usage?tab=developer`. With no
  credit left, Atlas refuses tasks with HTTP 402 `CREDITS_UNAVAILABLE`. At the
  account's monthly limit it refuses them with `SPEND_LIMIT_EXCEEDED` (World
  Labs billing documentation, read 2026-11-02).

**Google Cloud (Gemini).** The WebApp and the Pipeline call the Gemini API
with `GEMINI_API_KEY` or `GOOGLE_GENAI_API_KEY`. The Google Cloud project that
owns the key pays. That this project is `blueprint-8c1ca`: owner to confirm.
The Gemini lanes already handle the error "prepayment credits are depleted"
(`src/blueprint_pipeline/wam_generated_video_success_label_gemini.py`).
Whether the key uses Gemini API prepayment: owner to confirm. This alarm
cannot see a prepaid Gemini balance.

- The alarm reads the monthly budget guard's report. That is the
  `report_path` in the policy that `BLUEPRINT_GCP_BUDGET_GUARD_CONFIG` names,
  `/var/lib/blueprint/pipeline-control-plane/gcp-monthly-budget/latest.json`
  on the host. `blueprint-gpu-spend-guard.timer` writes it every few minutes
  ([`development-cloud-cost-controls.md`](development-cloud-cost-controls.md#monthly-admission-and-automatic-stop)).
- The line is a share of the month's effective limit, so a dated owner
  exception moves it too. The alarm never changes the limit. At 100%, the
  guard itself refuses paid work.
- Google's cost reports are hours late, so the 80% line leaves room.

These codes warn and never page:

| Code | Meaning |
|---|---|
| `openai_spend_credentials_missing` | The Admin key file is not set, is missing, or is not owner-only (`reason`). |
| `openai_spend_transport_failed` | The request failed. `http_status` 401 or 403 means OpenAI refused the key. |
| `openai_spend_unverifiable` | OpenAI's answer was malformed (`reason`). |
| `world_labs_spend_unverifiable` | The job root is missing, an attempt record is unreadable, or the walk stopped early. A walk that stopped early is a lower bound, and it still pages on what it counted. |
| `gcp_spend_unverifiable` | No guard policy, a report that is unreadable, stale or for another month, or no cost reported yet this month (`reason`). |
| `provider_spend_config_invalid` | An override is bad (`reason` names it). The default line applies. |
| `provider_spend_check_failed` | The check stopped with an error. The tick went on. |

When a spend page arrives:

1. Read the alert in `door status` (`capacity.alerts`: `spend_usd`,
   `threshold_usd`, `window`). For the current figures of all three
   providers, read `provider_spend` in
   `door cat /var/lib/blueprint/pipeline-control-plane/capacity/summary.json`.
2. Ask the owner to check the provider's balance on its own dashboard, and to
   add credit if it is low. This is a money action. Recharge settings are the
   owner's account settings.
3. If the spend is not expected, find what spent it: OpenAI usage by project,
   World Labs usage by API key or project, or the Google Cloud billing report.
   For World Labs, also look at the Atlas folders of recent jobs.
4. A page for an expected busy day stops by itself when that day leaves the
   window. To move a line, the owner edits the environment file over SSH
   (section 4) and records a break-glass note ([`break-glass.md`](break-glass.md)).

## 2b. Account monthly limit

The account-wide limit across providers is **USD 300 per UTC month**. The
owner set **USD 400 for November 2026 only**. The USD 300 limit resumes in
December. The design and the stage-2 plan are in
[`../architecture/metered-spend.md`](../architecture/metered-spend.md).

- **Where the amount lives.** `monthly_limit_usd` and
  `monthly_limit_overrides` in `config/account_monthly_spend_limit.v1.json`.
  The deploy installs this file.
- **What counts.** Reconciled provider month-to-date plus held reservations.
  The spend guard rewrites the report about once a minute, to
  `/var/lib/blueprint/pipeline-control-plane/account-monthly-spend/report.json`.
- **Where it is enforced.** At `paid_resource_admission`. Admitted work,
  teardown and reconciliation are never stopped by it.

| Alert or refusal | Means | Do |
|---|---|---|
| `account_spend_month_50pct` (warn) | $150 counted, or $200 in November 2026. | Read the jobs below if it is early in the month. |
| `account_spend_month_80pct` (page) | $240 counted, or $320 in November 2026. | Tell the owner. Find the largest jobs and any unexpected spend. |
| `account_spend_month_limit_reached` (page); refusal `account_monthly_spend_limit_reached` | $300 counted, or $400 in November 2026. New paid admissions are refused. | Tell the owner and leave paid work stopped until admission reopens. |
| `account_spend_report_stale` (page); refusals `account_monthly_spend_report_stale` / `_missing_or_invalid` | The spend guard has not rewritten the report for 15 min, so every paid admission is refused. | Check `blueprint-gpu-spend-guard.service` (`door status`, `failed_units`). For up to a minute after a deploy or after 00:00 UTC on the 1st, this is expected. |
| `account_spend_limit_config_invalid` (page) | The installed config does not validate, so every paid admission is refused. | Fix the file in a reviewed commit and deploy. |
| `account_spend_unverifiable` (warn) | A provider reading is missing or stale (`reason`). The month counts what it can see. | See section 2a for that provider. |
| `account_spend_limit_missing` (page); refusal `account_monthly_spend_limit_not_configured` | The limit file is not where the control plane reads it (`config_path` in `python -m blueprint_pipeline.account_monthly_spend`), so every new paid admission is refused. Stops still work. | Find out why the file is gone from the promoted release, then deploy `main`, which installs it. Do not write the file by hand. |
| `account_spend_limit_not_set` (warn) | No config is installed on a machine that is not the control plane: the month is reported, nothing is refused. | Expected only off the host. |

To read the month:

1. `door status`: `spend_guard.account_monthly_spend` (limit, counted, held,
   providers, the ten largest jobs) and
   `capacity.provider_spend.providers.account`.
2. On the host: `python -m blueprint_pipeline.account_monthly_spend` (the
   admission decision) and `python -m blueprint_pipeline.paid_spend_meter_sources`
   (every job's metered spend).

Holds count in full on top of billing. A busy day can therefore read high
until attempts settle. Provider bills lag by hours.

`old_unsettled_holds` lists holds that no longer count: their attempt ended in
an earlier month and its settlement was never proven. They still count against
their site's screening allowance until someone settles them.

A provider with `status: carried_forward` means its last billing call failed.
The lock and the month use its last good total, with the time it was read, for
24 hours; after that, launches on that provider are refused until billing
answers (`spend_admission_lock_required_provider_billing_missing`).

## 3. The work volume is full

What breaks: a scene-configuration launch stops before allocation, at $0, with
`scene_configuration_provider_output_disk_budget_exceeded`. The disk
reservation ledger could not hold the output's upload ceiling plus 512 MiB
(`MEASURED_BLOCKER` in
`src/blueprint_pipeline/task_evaluation_scene_capacity_recovery.py`). Ceiling
mode uses `scene_configuration_provider_output_disk_capacity_insufficient`.

The rigid robot-free probe stages new attempts on the work volume:
`/mnt/blueprint-work/rigid-robot-free-probe-work` (the unit's `*_WORK_ROOT`
setting). Its `policy_canary_output` disk hold therefore draws on this volume,
not on `/`. Its queue stays on `/`. An attempt staged before that setting
keeps its queue paths. The early trial's retained screening attempts stay in
`/mnt/blueprint-work/beta-policy-screening-work` and its ledger on `/`; only
withdrawal deletion and the spend meter read them (`AGENTS.md`).

The capacity controller pages for disk with these codes: `floor_within_three_days`,
`floor_within_hours`, `admission_refused`, `critical_admission_refused`,
`reclaim_ineffective`, `reclaim_state_unknown` and `volume_growth_blocked`.
`reclaim_state_unknown` pages a critical mount once when the GC summary is
missing, more than two hours old, not `applied`, or reports phase errors or
skipped roots; it names the reason and the summary's age and clears when a
fresh clean summary arrives. It never fires with `reclaim_ineffective` for the
same mount. `reclaim_ineffective` is the one page for a critical mount the GC
cannot relieve: it names the mount, its
free, floor and available bytes and the top retained reasons, and its webhook
`cites` the usage warnings behind it. `storage_class_over_budget`,
`orphan_scratch_large` and `usage_unclassified_root` warn (WP-19, 2026-11-10).
See [`control-plane-capacity.md`](control-plane-capacity.md).

Automatic recovery (PR #3251):

- The launch result must prove that nothing started (`nothing_started`): no
  instance, no allocation, no API pretraining, and
  `provider_mutations_performed` 0.
- Then scene progression treats the refusal like a credit refusal. The scene
  shows `blocked` / `configuration_capacity` with
  `preallocation_capacity_not_recovered`.
- Each tick measures free space for the CPU chain, the output and the next
  bundle (`capacity_admission`). When the space is there, it makes a $0
  preparation successor.
- The same limit of 6 recoveries for each intent applies.
- A refusal after paid API pretraining does not retry. Its blockers gain
  `preallocation_capacity_recovery_withheld:<reason>`.

Make space:

1. Run `door status`, then `door usage`. Find the full mount and what holds it.
2. Run storage GC: `door unit start blueprint-control-plane-storage-gc.service`.
   Read its plan and receipt.
3. If GC frees too little, the volume must grow. Growth costs money, so it is
   an owner decision (tracker D-10: +200 GiB is about +$20 a month).

Automatic growth is opt-in for each host
(`deploy/systemd/blueprint-control-plane-capacity.service`). When the volume's
mount is `critical`, the controller grows the volume one step, up to the
maximum. It calls the DigitalOcean API, then runs `resize2fs`
(`plan_volume_resize` and `resize_volume` in
`src/blueprint_pipeline/control_plane_capacity_controller.py`). These lines go
in `/etc/blueprint/pipeline-control-plane.env`:

```bash
BLUEPRINT_CAPACITY_VOLUME_ID=<DigitalOcean volume id>
BLUEPRINT_CAPACITY_VOLUME_MOUNT=<mount of the work volume>
BLUEPRINT_CAPACITY_VOLUME_DEVICE=<block device under /dev>
BLUEPRINT_CAPACITY_VOLUME_MAX_GIB=<owner-approved maximum>
BLUEPRINT_CAPACITY_AUTORESIZE_ACK=grow-control-plane-volume
# Optional. The default step is 50 GiB.
BLUEPRINT_CAPACITY_VOLUME_STEP_GIB=50
```

- The controller also reads the DigitalOcean token from
  `DIGITALOCEAN_API_TOKEN_FILE`, which the unit sets.
- Whether the host has these lines today is unknown. `door status` shows
  `capacity.volume_resize` only when they are set.
- `volume_at_maximum` needs a provider limit increase first.
- Only SSH from the owner's Mac can edit the file (section 4). Record a
  break-glass note for the edit ([`break-glass.md`](break-glass.md)).

## 4. The operator door or the host is down

The alarm is the WebApp's external uptime probe (WebApp PR #1176,
`scripts/ops/uptime-probe.mjs` in the WebApp checkout):

- It checks
  `https://paperclip.tryblueprint.io/api/live-pipeline/operator/v1/healthz`.
  The check needs no token.
- It runs every 10 min as the Render cron job `blueprint-uptime-probe`. The
  WebApp's `.github/workflows/uptime.yml` is the backstop.
- A failure posts to the ops Slack webhook as
  `control-plane=HTTP_<status> (Pipeline control-plane host or operator door down)`.
- At 2026-11-02 14:45Z, two steps were still open (tracker D-02): the WebApp
  deploy, and a manual deploy of the cron job, which has `autoDeploy: false`.

First check, from any machine:

```bash
curl -fsS https://paperclip.tryblueprint.io/api/live-pipeline/operator/v1/healthz   # expect {"ok": true}
```

If the check fails, a cloud session cannot help: the door is its only path to
the host. The door runs apart from the pipeline release, from
`/opt/blueprint/operator-door` ([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md)).

Only the owner, with SSH from the owner's Mac, can do these (WebApp
`docs/runbooks/cloud-scene-runs.md`, "What still needs the Mac"):

- Look at the door units and Caddy:
  `systemctl status blueprint-operator-door.service blueprint-operator-door-runner.path caddy`.
- Probe the door on the host:
  `curl -fsS http://127.0.0.1:8767/api/live-pipeline/operator/v1/healthz`.
- Repair the door: run `install.sh --upgrade` as root, from a commit on `main`
  ([`../OPERATOR_DOOR.md#install-tokens-upgrade-removal`](../OPERATOR_DOOR.md#install-tokens-upgrade-removal)).
  If the health check fails, the installer restores the previous door.
- Edit `/etc/blueprint` config or env files, and rotate provider keys
  ([Rotate a GPU provider key](#rotate-a-gpu-provider-key)).
- Debug a process (py-spy, gdb), or SSH into a GPU machine.
- Record a break-glass note for each change ([`break-glass.md`](break-glass.md)).

If SSH also fails, the host itself is down. Host recovery is the owner's
action. To rebuild the host from the repository, the state backup and the owner's secrets, see
[Control-plane state backup and host rebuild](#control-plane-state-backup-and-host-rebuild).
That rebuild has never been run on a fresh host (unproven).

### Rotate a GPU provider key

The rotation helper records metadata and evidence for rotating Blueprint GPU
provider API keys. It does not rotate secrets by itself and must not record raw
secret values in artifacts.

| Provider | Default local key file | File env override | Inline env accepted by adapters |
| --- | --- | --- | --- |
| Vast.ai | `~/.blueprint-secrets/vast_api_key` | `VAST_API_KEY_FILE` | `VAST_API_KEY` |
| Lambda Cloud | `~/.blueprint-secrets/lambda_api_key` | `LAMBDA_API_KEY_FILE` | `LAMBDA_API_KEY` |
| DigitalOcean | `~/.blueprint-secrets/digitalocean_api_token` | `DIGITALOCEAN_TOKEN_FILE`, `DIGITALOCEAN_API_TOKEN_FILE` | `DIGITALOCEAN_ACCESS_TOKEN`, `DIGITALOCEAN_API_TOKEN` |

Do not rotate the RunPod key: RunPod is retired, and the owner step is to close
the account and then delete the key file (see "RunPod is retired" above). A
RunPod row in the manifest then reports a missing key; that is expected.

The manifest helper checks local configuration and the rotation ledger only. A
passing manifest proves that local key material is present and has fresh
rotation metadata; it does not prove a live provider call, paid launch,
teardown, simulator execution, or task success.

1. Create a metadata-only baseline manifest:

   ```bash
   python -m blueprint_pipeline.gpu_provider_key_rotation \
     --owner platform-security \
     --output output/provider-security/gpu_provider_key_rotation_manifest.json
   ```

2. Rotate each key in the provider console or approved secret manager. Capture
   the provider-side evidence as a durable record URI, such as a secret-manager
   version, ticket, or access-controlled audit log URL.

3. Update the local file-based secret. Use an editor, password manager CLI, or
   secret manager sync path that does not put the new key in shell history.
   Ensure the resulting local file is owner-readable only:

   ```bash
   chmod 600 "$HOME/.blueprint-secrets/vast_api_key"
   chmod 600 "$HOME/.blueprint-secrets/lambda_api_key"
   chmod 600 "$HOME/.blueprint-secrets/digitalocean_api_token"
   ```

   Where an env file sets a file override (`VAST_API_KEY_FILE`,
   `LAMBDA_API_KEY_FILE`, `DIGITALOCEAN_TOKEN_FILE`,
   `DIGITALOCEAN_API_TOKEN_FILE`), update the file it names. Where an env file
   sets an inline key (`VAST_API_KEY`, `LAMBDA_API_KEY`,
   `DIGITALOCEAN_ACCESS_TOKEN`, `DIGITALOCEAN_API_TOKEN`), the adapters accept
   it, so replace that value too.

   After a Vast rotation, also add a new version of the off-host GPU reaper's
   Vast secret in Secret Manager (the secret named by
   `off_host_gpu_reaper_vast_api_key_secret_name`; the reaper job mounts its
   `latest` version as `VAST_API_KEY_FILE`, `deploy/terraform/main.tf`).

4. Mark each provider rotated in the local ledger. Repeat once per provider:

   ```bash
   python -m blueprint_pipeline.gpu_provider_key_rotation \
     --mark-rotated vast \
     --rotation-record-uri "secret-manager://blueprint/vast_api_key/versions/<version-or-ticket>" \
     --owner platform-security \
     --output output/provider-security/gpu_provider_key_rotation_manifest.json
   ```

   Valid `--mark-rotated` values are `runpod`, `vast`, `lambda`, and
   `digitalocean`.

5. Generate the launch evidence manifest and fail closed on stale or missing
   rotation proof:

   ```bash
   python -m blueprint_pipeline.gpu_provider_key_rotation \
     --owner platform-security \
     --output output/provider-security/gpu_provider_key_rotation_manifest.json \
     --fail-on-blocked
   ```

   The default freshness window is 90 days. Override only with an explicit
   launch or security decision:

   ```bash
   python -m blueprint_pipeline.gpu_provider_key_rotation \
     --owner platform-security \
     --max-age-days 30 \
     --output output/provider-security/gpu_provider_key_rotation_manifest.json \
     --fail-on-blocked
   ```

Artifact contract. The manifest schema is
`gpu_provider_key_rotation_manifest.v1`; the ledger schema is
`gpu_provider_key_rotation_ledger.v1`. Required before a beta/provider launch:

- `status` is `passed`.
- Every required provider has `configured_secret_present: true`.
- Every required provider has `last_rotated_at`, `rotation_owner`, and
  `rotation_record_uri`.
- `days_since_rotation` is less than or equal to `max_age_days`.
- `secret_values_recorded` is `false`.
- Local credential file paths are redacted from publishable artifacts. The
  manifest may record presence, mode, path source, and rotation metadata, but not
  `~/.blueprint-secrets/...` or operator-specific absolute credential paths. See
  [`../SECRET_ARTIFACT_DISCLOSURE_POLICY.md`](../SECRET_ARTIFACT_DISCLOSURE_POLICY.md).

Keep this artifact separate from spend-guard, startup, teardown, review-media,
and semantic-success proof. It is credential-rotation evidence only.

## 5. Roll back a bad deploy

Deploy an earlier commit through the door:

```bash
python3 scripts/operator_door.py deploy <previous sha on main> --wait
```

Before you deploy:

1. Find the last good commit. Use `door status` (`deploys.recent_receipts`, the
   five most recent), or
   `door ls /var/lib/blueprint/pipeline-control-plane/deploy-receipts --sort mtime`.
   The commit must be on `origin/main`.
2. List what the rollback removes: `git log --oneline <previous>..<active>`.
   Every commit in that range leaves production. Fixes from other sessions in
   that range also leave.
3. Do not redeploy an older commit before you read that list. If it removes
   work of another session, ask the owner first.
4. A revert merged on `main` is a newer commit. It removes only what it names.
5. Read `door status` (`deploy_activation_hold`). While a website job has work
   in flight on the running release, the door holds the deploy (it parks; the
   job is never touched). `deploy_activation_hold.stages` and each `live` row's
   `stage` say which. Paid: `scene_configuration_activation`,
   `scene_configuration_launch` or `paid_launch_lock`. Not paid yet:
   `scene_attempt_preparation` or `scene_configuration_preparation` (section
   6). The hold ends when the work ends, or at its bound: 285 min for paid
   work, counted from when a paid stage was first live; 60 min in all for work
   that is not paid yet (`CAP_SECONDS` and `UNPAID_CAP_SECONDS` in
   `deploy/operator-door/operator_door/activation_hold.py`; `bound` says which
   applies).
6. `--activation-hold-override <reason>` deploys at once. Use it only for
   money, privacy, rights or a fix to the stuck paid stage itself.
7. Request the rollback when no other deploy runs. A rollback that waits behind
   another deploy ends `parked_rollback_refused`
   ([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md#what-a-door-deploy-does)).

After the deploy:

- Every deploy, a rollback too, retires each in-flight website attempt and
  rebuilds it on the new release. That is about 15 min of preparation, then
  about an hour of activation (`activation_hold.py`). Later stages refuse work
  that is bound to an older release.
- Until the old attempt ends, the scene shows `running` / `previous_release`
  with `previous_release_attempt_not_terminal`.
- Read the receipt `deploy-receipts/iteration_<sha12>_door.json` and
  `door status` (`active_release`).

## 6. Deploy policy (D-08)

Why: every deploy retires each in-flight website attempt and rebuilds it on the
new release (section 5), and it pauses paid launches for about 7 minutes. So
deploys are batched once a day and held while an external job is in a paid
stage. The rule is in `AGENTS.md` ("Beta Deploy Policy").

The window opens at 15:00 UTC (09:00 CST). Deploy what `main` holds then.

Before you deploy:

1. Request the deploy (step 4); you do not need to check for paid stages first.
   The door holds it itself (it parks, or a production deploy is refused with a
   `retry_after` and `deploys_by`) while any of these is live on the running
   release
   ([`activation_hold.py`](../../deploy/operator-door/operator_door/activation_hold.py)):
   - a scene-configuration activation (pending, claimed by a live worker, or
     finished and awaiting its launch submission);
   - a scene-configuration launch submitted for this release that is pending in
     the launch queue or claimed by a live dispatcher;
   - a paid-launch slot lock (`paid_launch_locks`, not the `.gate.lock`) held by
     a process running from this release;
   - work that is not paid yet and that the new release would refuse and
     rebuild: a scene attempt in its factory, publication or submission; a
     scene-configuration preparation pending, claimed by a live worker, or
     finished and not yet named by an activation.

   It goes out when they end, at its bound (285 min for paid work from when it
   was first live, 60 min in all for work not paid yet), or at once with
   `--activation-hold-override <reason>`. Anything it cannot read counts as not
   live. While it waits, `door status` `deploy_activation_hold` (its `stages` and
   `live` rows) says why; that read replaces the old hand check of
   `paid_launch_locks`.
   Until the owner upgrades the installed door (`install.sh --upgrade` as root,
   or `upgrade-door`, [`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md#install-tokens-upgrade-removal)),
   the door holds only for an activation: a normal deploy does not update the
   door. Until then, keep the hand check: do not deploy while a
   `paid_launch_locks` entry has `held: true`. An older door's `door status`
   still has a `beta_screening` section: it is the early trial's last worker
   status (2026-11-15), not a live lane, and its counts no longer matter.
2. Read `door requests` and `deploys.recent_receipts`. If another operator has a
   deploy pending, processing, or finished in the last hour, do not stack a
   second one: use theirs, or wait for it.
3. List what ships: `git log --oneline <active release>..origin/main`. A fix for
   a stopped production job needs its replay first (`AGENTS.md`, "Commands").
4. Request it:

   ```bash
   python3 scripts/operator_door.py deploy <sha on origin/main> --wait
   ```

   Without `--release-provenance` this is an iteration deploy. Its gate is main
   CI's supply-chain attestation for the commit, not a Full Test Lane run: a
   commit main CI has not attested does not deploy, and nothing pauses before
   the attestation is listed
   ([`../CI_REQUIRED_CHECKS.md`](../CI_REQUIRED_CHECKS.md), "Deploy gates").

   If the commit differs from the active release only in files no running code
   reads (today `docs/launch-readiness/`), the client sends nothing, says so in
   one sentence and exits 0: such a deploy would only retire in-flight attempts.
   Add `--even-if-no-runtime-change` to deploy it anyway. This needs your
   checkout to have both commits (`git fetch origin`); when it cannot compare, it
   deploys as before
   ([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md#what-a-door-deploy-does)).

5. Record the deploy in
   [`../launch-readiness/2026-11-beta-launch-tracker.md`](../launch-readiness/2026-11-beta-launch-tracker.md):
   the commit, the time, and what it carried.

Outside the window:

- Deploy only a fix for money, privacy, rights, or a paid stage that is stuck.
  Say which in the request.
- `--activation-hold-override <reason>` is for the same cases only.
- A rollback follows section 5.

WebApp merges are separate. A WebApp merge to `main` deploys to Render through
its CI-gated workflow, so treat every WebApp merge as a deploy, but it does not
retire Pipeline attempts.

## 7. Triggers that are off on purpose (D-06)

`door units` shows these timers and path watchers as enabled but `inactive`.
They are off on purpose. A deploy restores each unit's earlier state unless the
unit is in `DEFAULT_ALWAYS_ARM_TIMER_UNITS`
(`scripts/deploy_control_plane_commit.py`), so they stay off. Checked
2026-11-03 at 01:58Z.

| Unit | What it does | Why it is off | To turn it on |
|---|---|---|---|
| `blueprint-provider-billing-reconciler.timer` | Refreshes provider billing evidence every 10 minutes. | Not needed. `blueprint-gpu-spend-guard.service` `Wants=` the reconciler, so the reconciler runs with every guard start. Since #3278 (E-02), it refreshes at most every 10 minutes, and only while a live provider needs it. | Nothing to do. |
| `blueprint-task-evaluation-terminal-resource-release.path` | Watches the terminal resource release queue. It releases one terminal Vast record through the canonical allocator. | The queue has been empty since 2026-08-12 (one completed record). When `BLUEPRINT_ALLOW_TASK_EVALUATION_TERMINAL_RESOURCE_RELEASE_TRIGGER` is set, the intake starts the release unit directly (`live_pipeline_intake_runtime_controls.py`). Teardown runs in the paid lane. The launch reconciler files the provider-zero receipt. | Add it to `DEFAULT_ALWAYS_ARM_TIMER_UNITS` if anything writes to its `pending/` folder again. |
| `blueprint-capture-reconstruction-dispatcher.timer` and `.path` | Advanced the legacy capture reconstruction queue. | Retired: the website beta reconstructs through Atlas. The unit files, the dispatcher module and the listener's enqueue are gone from the repo (P-RT-01); the queue (`capture-reconstruction-queue/{pending,processing,completed}`) was empty. | The host still has the installed unit files until the host cleanup (H-03) disables and removes them. |

### Lanes paused by the 2026-11-12 frame

No lane is paused now. Every release stops and disables the triggers in
`DEFAULT_PAUSED_LANE_DISARM_UNITS` (`scripts/deploy_control_plane_commit.py`); the list
is empty since episode compilation, host and remote, was retired (V-01): only a
robot-team policy or controls run staged it, the owner deleted those lanes, and the
remote collector found zero rows on every run. A lane is armed or disarmed whole. A
unit already stopped or absent is fine; one that will not stop does not fail the
release and is named in the receipt's `paused_lane_disarm.failed`, which `door status`
shows under `deploys.recent_receipts`. To pause a lane, move all its names from the arm
lists into `DEFAULT_PAUSED_LANE_DISARM_UNITS` and deploy.

Before it switches the release, every release also stops and disables, if installed,
the triggers this repo no longer ships (`DEFAULT_RETIRED_TRIGGER_UNITS`, the same names
as the door's `RETIRED_HOLD_UNITS`): the old control-plane timer, legacy capture
reconstruction, the robot-team lanes (policy-canary dispatch and its continuation, the
launch supervisor, scene object discovery, embodiment preparation, SAM 3.1 preparation
execution, the team-evaluation runner, configured-controls progression), the early
trial's `blueprint-beta-policy-screening.timer`, the agent-run dispatcher, the agent
stage replay and episode compilation (host and remote `.timer` and `.path`). Their services and files are left alone, absent is fine, and the
receipt's `unshipped_trigger_retirement` lists each as `retired`, `already_off`,
`absent` or `failed` (a failure does not fail the release; a rollback leaves them off).
The 2026-11-20 release (`iteration_03dcd29c6eb4_door.json`) found all 18 `already_off`.
A release that fails restores the earlier state, so paused lanes that were on before stay on until a release succeeds. Releasing a door hold on `blueprint-agent-run-dispatcher.timer` starts that timer until the next release.

Not done: `reset-failed` on the transient failed units (O-24). It needs a door
unit action, and another operator uses the host, so do it in a deploy window.

## 8. Consent withdrawal

A site owner withdraws in the WebApp. The WebApp's Privacy page promises an
acknowledgement within 10 business days and completion within 30 days
(Blueprint-WebApp `client/src/pages/Privacy.tsx`).

### What happens by itself

1. The WebApp's withdrawal worker runs every 60 seconds. It sends the Pipeline a
   signed, non-destructive withdrawal command
   (Blueprint-WebApp `server/utils/websiteCaptureWithdrawal.ts`), and sends the
   same command again every hour while the withdrawal is pending.
2. The intake writes a tombstone at `<site>/website_withdrawal/tombstone.json`
   and answers with an acknowledgement (`website_capture_withdrawal.py`,
   `acknowledge_withdrawal`). From then on the site's capture reads as revoked
   (`consent_takedown.read_consent_state`).
   - The Atlas preview queue and the scene preview publisher also refuse a
     withdrawn capture.
3. The WebApp's deletion worker deletes the WebApp's own copies for the site
   (Blueprint-WebApp `server/utils/websiteCaptureDeletion.ts`). These are the
   raw and upload prefixes of the site's captures, the job item photos and the
   published scene preview reference. It waits for the Pipeline's
   acknowledgement, deletes every object generation, writes a receipt, and stops
   if the Pipeline reports a legal hold.
4. Every hour `blueprint-website-withdrawal-deletion.timer` starts one pass of
   `python -m blueprint_pipeline.website_capture_withdrawal_automatic` in its
   own unit (its own 1G memory cap, low CPU and IO priority, a 45-minute start
   timeout, the failure notifier on `OnFailure=`). The intake starts nothing.
   No operator is involved. Each pass:
   - finds every tombstone under `/var/lib/blueprint/pubsub-handoffs` that has
     no sealed deletion receipt with `covered_copies_deleted: true`;
   - does nothing while a paid stage is live: a held lock in `provider-locks/`
     (read from `/proc/locks`, without locking it), or screening candidates
     `launching` or `running` in the early trial's last worker status
     (`beta-policy-screening/worker_status.json`, last written 2026-11-15 with
     none). If it cannot tell, it counts the host as busy;
   - plans at most one site, the one whose last attempt is oldest, and records
     the outcome beside the tombstone (below);
   - keeps what each run's records name, under the report root's
     `run-scan-cache/` (`website_withdrawal_run_scan_cache`), and reads a run's
     records again only when they changed. A plan keeps at least one new run
     and stops starting new ones 25 minutes into the pass; the site is then
     `scanning`, and the next pass goes on from what was kept. The plan is the
     same as one that read everything. Before this, the first plan on the host
     read at least 9 GiB of run records (mostly the early trial's policy
     canaries) and was killed at the 45-minute start timeout on each try
     (2026-11-25);
   - deletes only under the owner's standing approval (below), through the
     deletion tool's own `--apply` path with the plan's exact digest.

Without a valid approval the pass only plans. The owner's approval ships with
the release since 2026-11-26 (below), so a deployed host has one.

### The standing approval

AGENTS.md: deleting retained data needs the owner's approval. The owner gave it
on 2026-11-26, with a cool-off of 72 hours. It is recorded in a reviewed,
committed file, `config/website_withdrawal_deletion_standing_approval.v1.json`,
which every release carries, as the month's spend limit is. A deploy installs
it and a rebuilt host has it; nobody installs anything by hand.

Before that date the approval existed only as a file the owner had to install
as root. None was ever installed, so the first withdrawal (acknowledged
2026-11-25) deleted nothing on the host.

The owner can still put a file of their own on the host, as root, mode 0644:
`/etc/blueprint/website-withdrawal-deletion-approval.json` (example:
`deploy/website-withdrawal-deletion/standing-approval.example.json`). Whenever
that file exists it is read instead of the release's, valid or not. Use it to
change the cool-off without a deploy, or to stop deletion at once (below).
`door status` shows which one is in force:
`website_withdrawal_deletion.approval_source` is `release` or `host_file`.

To change the recorded approval, change the committed file in a pull request
and deploy. It is the owner's decision: do not change it without the owner's
word, and record the date and the decision in its `note`.

| Field | Rule |
|---|---|
| `schema_version` | `website_withdrawal_deletion_standing_approval.v1` |
| `approved_by` | Who approved, 1 to 200 printable characters |
| `approved_at` | ISO time with a zone, not in the future |
| `expires_at` | Optional. ISO time with a zone, after `approved_at`, or `null` |
| `policy_class` | Exactly `website_withdrawal_deletion.acknowledged_unheld_resolved_settled_cooled.v1` |
| `cool_off_hours` | A whole number from 0 to 720 |
| `note` | Optional, at most 1,000 characters |

Any other field or a link makes an approval invalid. So does a host file not
owned by root, or one that group or others can write. The release's file is
not held to owner and mode: it sits in the tree the code runs from.

The approval covers a plan only in its policy class:

- the withdrawal is acknowledged (a valid tombstone);
- there is no legal hold;
- nothing in the plan is `unresolved`;
- the site's money is settled: no screening attempt deferred or unsettled, and
  no rigid probe job waiting on its money;
- `cool_off_hours` have passed since the acknowledgement (the tombstone's write
  time).

The apply re-plans and keeps every refusal of the tool. Money records, ledgers,
the audit journal and other sites' data are never deleted. The sealed receipt
records `authorization`: `kind: standing_owner_approval`, the approval's
`approval_digest` (sha256 of the file's bytes), where it was read
(`approval_source`, `approval_path`), who approved, the policy class and the
checks.

To withdraw the approval:

- At once, on the host: install a host file whose `expires_at` is in the past.
  Passes then only plan, and `website_withdrawal_approval_invalid` posts.
  Deleting the host file later puts the release's approval back in force.
- For good: remove the committed file in a pull request and deploy.

### What a pass records

Each site has `<site>/website_withdrawal/automatic_deletion_state.json`. The
latest plan is next to it, in `automatic_deletion_plan.json`.

| `status` | Meaning | Do this |
|---|---|---|
| `planning`, `applying` | A pass is in this step. If the next pass finds this, the run was killed and it is recorded as `failed`, `interrupted_while_<step>`. | Nothing |
| `scanning` | The plan stopped at its reading time. `run_scan` counts the runs it read and reused. It is planned again on the next pass, which goes on from what was kept. Not a failure. | Nothing |
| `planned` | Nothing unresolved. `waiting_on` says what for: `standing_approval_absent`, `_invalid` or `_expired`, `cool_off`, `money_unsettled`, `host_busy`. | Owner: install or fix the approval. For money, wait. |
| `unresolved` | The plan has `unresolved` copies. `unresolved_reasons` counts them by reason. | Read the plan; see "Make and read a plan". |
| `legal_hold` | `legal_hold.json` holds the site. Nothing is deleted. | Nothing, until the hold is lifted |
| `failed` | `last_error`, `failure_count`, `next_attempt_at_epoch`. It retries after 1 h, 4 h, then every 24 h. It never stops trying. | Read `last_error` and the journal |
| `applied` | `receipt_digest`; the receipt is in `deletion_receipts/`. | Nothing |
| `incomplete` | Applied, but something is left; `waiting_on` names each holder. Planned and applied again after 1 h (a provider delete failed) or 6 h. When only `capture_source_bucket` is left, it is not applied again until a source bucket is named, and `owner_action` says so. | See "Complete or incomplete" |

A waiting plan is planned again every 6 hours. A clean plan that waits only for
the approval or the cool-off is applied on the first pass after both allow it.
`uncovered_pipeline_roots` lists the Pipeline roots that the deletion does not
scan. Each receipt names them under `remaining`, with what they hold.

The pass also writes
`/var/lib/blueprint/pipeline-control-plane/website-withdrawal-deletion/summary.json`.
The capacity controller copies its counts into the capacity summary as
`website_withdrawal_deletion`, which `door status` shows: `approval_status`,
`host_quiet`, and `withdrawals` with `waiting`, `awaiting_owner_approval`,
`cool_off`, `unresolved`, `money_unsettled`, `legal_hold`, `failing` and
`overdue`.

### Offloaded runs older than the site

The pass never reads offloaded archives. A run whose directory went to B2 is
judged by its sealed pointer alone. One that names no site used to be
`unresolved` (`website_withdrawal_deletion_offloaded_run_binding_undetermined`)
whatever its age, so no plan on the host could apply: on 2026-11-27 the host
had 144 readable pointers of that kind, all offloaded by 2026-11-23 01:22:43Z,
about 14 hours before the withdrawn site's first record there.

Since 2026-11-27 such a run is cleared when its sealed evidence-offload pointer
(`<run>.offloaded.v1.json`, status `offloaded`) says it left the host more
than 6 hours before the site's earliest record on the host. The site's
earliest record is the earlier of:

- the handoff listener's `started_at` in each capture's
  `pipeline_job_ledger.json`, and the start of every attempt in its history.
  The listener writes it at its first lease claim and carries it forward;
- the modification time of the site directory and of everything under it.

The pointer's `offloaded_at_epoch` is not the moment its run was archived. It
is the start of the clean-up tick that archived it: the storage clean-up reads
the clock once and passes that one time to every step of the tick
(`control_plane_storage_gc.py`, `clock = lambda: observed_at`). A file written
into a sealed run later in the same tick can be in the archive. A tick runs at
most 3 hours: `TimeoutStartSec=3h` in
`deploy/systemd/blueprint-control-plane-storage-gc.service` stops it there. So
an archive holds nothing written more than 3 hours after its pointer's time.
The 6-hour margin holds because it is longer than that limit. It leaves 3
hours for anything of the site the host wrote before the site's earliest
recorded time; that gap was not measured. Equal times stay undetermined.

The first plan that finds the record seals it in
`<site>/website_withdrawal/site_earliest_record.json`; the apply keeps the
journal, so a plan after the apply still has it. So a plan writes that one
file; it is not read-only.

A run stays undetermined when: its pointer is not sealed, not an evidence
offload pointer, not `offloaded`, or has no usable time; it has a leftover
beside it; it left less than 6 hours before the site; a capture has no readable
ledger; or the scene workspace was retired. A retirement is seen by its receipt
`<site>.retired.v1.json`, by a receipt moved aside or a receipt temporary
(`.<site>.retired.v1.json.*`), by a `.retiring-<site>-*` leftover, or by a job
ledger row with `source: scene_retirement_receipt`. The moved-aside receipt,
the temporary and the ledger row count since the review of 2026-11-27. The
listener writes that row into a ledger it starts after a retirement that ended
for lost authority. The retention code moves the receipt
aside when a later delivery made a new workspace for the site, and a restore
does the same. The new ledger then starts late, so the site's first life
would have been missed. A pointer the service cannot read
stays `website_withdrawal_deletion_record_unreadable`. Its file time is never
used. The door could not open 74 pointers on 2026-11-27 (`open_failed`; the
door reads as `blueprint`, like the unit). If the unit cannot read them either,
the plan stays `unresolved` until the owner gives them the owner and group of
their run root, as the offload now does for each new pointer
(`control_plane_evidence_offload._adopt_root_owner`). Whose they are now is
not known: the door shows no owner or mode.

The rule adds nothing to what is deleted. A cleared run, its pointer and its B2
archive stay. The plan and the receipt list each one under
`offloaded_runs_older_than_site`, with `reason`
(`website_withdrawal_deletion_offloaded_run_predates_site`),
`offloaded_at_epoch` and `site_earliest_record_epoch`. The receipt's
`remaining` counts them (`offloaded_runs_older_than_site`). An object that a
cleared run and one of the site's runs both name is still `unresolved`.

What the rule does not do:

- It clears only runs offloaded more than 6 hours before the site came. It
  never clears a run offloaded after. The clean-up offloads a sealed run once
  nothing in it has changed for 48 hours (the hot window,
  `BLUEPRINT_CONTROL_PLANE_EVIDENCE_HOT_WINDOW_SECONDS=172800` in the clean-up
  unit), and a run with no terminal receipt after 3 days. It runs every hour.
- So any run the clean-up offloads after the site's first record, whoever's it
  is, makes that site's plan `unresolved` again if its pointer names no site.
  Only reading that run's archive by hand settles it.
- It does not read the capture's birth records.

Two older gaps, closed by stop-gaps on 2026-11-27:

- A retirement receipt moved aside (after a restore, or when a workspace was
  born again) names an archive of the site's workspace. The plan does not
  delete that archive. Since 2026-11-27 each such file, and each receipt
  temporary, is an `unresolved` row
  (`website_withdrawal_deletion_moved_aside_retirement_receipt`). The row
  names the file and, when it can be read, the archive (`archive_uri`). So
  nothing is applied, and after 72 hours the unresolved page names the reason.
  Deleting that archive is still owed. It needs its own review. Until then the
  owner settles such a site by hand.
- Scene workspace retention could retire a withdrawn site's workspace once
  nothing in it changed for 48 hours. It archived the tombstone with it, and
  the pass then found no withdrawal at all. Since 2026-11-27 retention never
  retires a workspace with anything at `website_withdrawal/tombstone.json`.
  The plan says `withdrawal_tombstone_present`. This covers the hourly
  storage clean-up and the door's `retire-scene-workspace`; both use the same
  plan and apply. A workspace without a tombstone is retired as before.

What the owner does around the first apply:

1. On 2026-11-27, 75 pointer files were `root:root 0440`, so `blueprint`
   (the deletion unit's user) could not read them, and the plan stayed
   `unresolved`. 71 were written before 2026-09-06 (#1739). 4 are in the two
   evidence roots that root owns (`episode-interpretation-backfills`,
   `policy-canary-preprovider-audits`), where the run root's owner and group
   are root's. A pointer now takes the root's owner and the `blueprint` group
   (`control_plane_evidence_offload._pointer_owner`). On every applied run,
   the clean-up unit gives each pointer that does not match that owner the
   same owner (`repair_pointer_access`, report key `pointer_access`; a dry
   run only names them). The unit runs as root.
2. The capture source bucket must be named before the first apply. Named
   afterwards, the new plan also sees every run offloaded since the first
   apply, and is very likely `unresolved`. Since 2026-11-27 the unit file names
   it (`BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_BUCKET=blueprint-8c1ca.appspot.com`)
   with a key of the unit's own
   (`BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_CREDENTIALS_FILE`, below). The owner
   made that key on 2026-11-27. The environment file's
   `GOOGLE_APPLICATION_CREDENTIALS` is the handoff listener's key, which may
   only list and read that bucket.
3. The first apply runs by itself on the first pass after the cool-off ends.
   Read `<site>/website_withdrawal/automatic_deletion_plan.json` after the
   first plan on the new release, before the cool-off ends. To stop the apply,
   install a host approval file whose `expires_at` is in the past (above). If
   the cool-off has already ended when the release lands, the first clean plan
   applies in the same pass; install that file before the deploy to read first.

### Alerts

The pass posts on the capacity alert route,
`BLUEPRINT_OPERATOR_ALERT_WEBHOOK_URL`, with the capacity controller's own
posting code. A new alert posts at once. The same alerts post again after
24 hours.

| Code | When | Do this |
|---|---|---|
| `website_withdrawal_approval_invalid` | The approval file exists but does not validate, or has expired (`reason`). | Owner: fix or replace the file |
| `website_withdrawal_deletion_unresolved` | A site was `unresolved` or waited on money for 72 h. | Read the plan's `unresolved` rows |
| `website_withdrawal_deletion_failing` | A site failed 3 times in a row. A clean plan whose apply fails counts as a failure (since 2026-11-27; before, the clean plan set the count back to 0, so an apply failing every pass never paged as failing). A failed pass keeps the time the site has been blocked. | Read `last_error` and the journal |
| `website_withdrawal_deletion_overdue` | A withdrawal is 21 days old without a receipt and has no legal hold, whatever it waits on (the approval too). The promise is 30 days. | Find what it waits on in `door status` |
| `website_withdrawal_scan_incomplete` | A site root could not be listed. | Read the journal |

An absent approval is not an alert by itself. With the release's file it is
absent only on a release from before 2026-11-26.

### By hand

The owner can still run the deletion tool over SSH, for example for a site the
pass cannot finish. Operators reach the host only through the door
([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md)), and no door request kind runs
the deletion. The plan reads every run's records, so run it on a quiet host.

Known gaps:

- The WebApp's acknowledgement schema is `.strict()` (`websiteWithdrawalReceipt`).
  So the acknowledgement cannot carry anything about a Pipeline deletion until
  the WebApp accepts a new optional field. The field it would need is
  `pipeline_deletion_receipt_digest` (a `sha256:` digest of the sealed receipt,
  or `null`).
- The preparation retry's copies hold identifiers, not footage. A capture's
  `.pipeline_preparation_retry_payload.json` lies inside the site and goes with
  its scene files. An entry in `<handoff root>/.website_preparation_unclaimed/`
  is deleted when its JSON names only this site's scene or capture. An entry
  that also names another site is `unresolved`. An entry that cannot be read,
  or names no scene or capture, is left in place and listed in the receipt's
  `remaining` (`unclaimed_preparation_handoffs_unreadable`).
- The nine roots with no per-site binding are read through an ownership index
  (below). Entries whose owner cannot be determined are never deleted.
- Some provider copies have no delete endpoint (below).
- Without `BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_BUCKET` (the unit file names it
  since 2026-11-27), the pass does not delete the capture source bucket prefix
  `scenes/site-<id>/`.
  The receipt names it under `remaining` and `incomplete_reasons`, and the site
  stays `incomplete` with `owner_action` in its state and in `summary.json`.
  It is not applied again until the variable is set (before 2026-11-27 it was
  applied again every 6 hours, and from the third time failed on the
  write-once receipt every hour). It pages as
  `website_withdrawal_deletion_unresolved` after 72 hours.
- The bucket step uses the key in
  `BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_CREDENTIALS_FILE`:
  `/etc/blueprint/credentials/website-withdrawal-deletion.json`, owner and
  group `root:blueprint`, mode `0640`. It belongs to
  `website-withdrawal-deletion@blueprint-8c1ca.iam.gserviceaccount.com`. That
  account's only grant is the custom role `websiteWithdrawalSourceDeleter`
  (`storage.objects.list`, `get` and `delete`) on
  `gs://blueprint-8c1ca.appspot.com`. No other unit holds the delete right.
  Without the variable the client uses the environment's default credentials.
  If the key file is missing, the pass fails before it plans. Before its first
  delete, the apply checks that the key may list, read and delete in the
  bucket. Without that right it deletes nothing and fails as
  `capture_source_bucket_permission_missing:<names>`.
- The bucket keeps deleted objects for 7 days (soft delete), and nothing can
  remove them sooner. The apply deletes every live version, then lists each
  soft-deleted version with its `hard_delete_time`: in
  `provider_retention_remains` (kind `soft_deleted_object`) and under
  `remaining` as `capture_source_bucket_soft_deleted`. It records no cloud
  absence while any is left. Before 2026-11-27 the apply raised
  `website_cleanup_cloud_retained_versions_pending` after the local deletes,
  and every pass failed for those 7 days. A soft-deleted version with no
  purge time still fails the apply (`website_cleanup_cloud_soft_delete_unbounded`).

### Complete or incomplete

Each receipt says `deletion_status`, one of three values:

- `complete`: nothing known remains, here or at any provider.
- `complete_provider_retention_remains`: everything this system can delete is
  deleted. The copies in `provider_retention_remains` stay at their providers
  under the providers' own retention, each with its reason. This is not
  "nothing remains"; report it by its name.
- `incomplete`: something this system could still delete or has not read yet,
  listed in `incomplete_reasons` (one row per holder and reason).

The hourly passes end on the first two. `door status` counts each value
separately (`website_withdrawal_deletion.withdrawals`). An `incomplete` site is planned
again (after 1 h when a provider delete failed, else 6 h), except when only the
capture source bucket is left and none is named (above). The
existing alerts cover it: blocked 72 h, failing 3 times, overdue at 21 days.
A receipt from before this field existed reads as incomplete.

The nine roots with no per-site binding (`UNCOVERED_ROOTS` in
`website_capture_withdrawal_deletion.py`) are read by a $0, read-only index
(`website_withdrawal_site_index.py`), in the hourly pass, at most 500 entries,
512 MiB and 10 minutes a pass, resumed from a cursor, swept again daily. It
keeps, for each top-level entry, the site ids its JSON records name (`site-`,
`walkthrough-`, scene intent ids). A record is a `.json` or `.jsonl` file, or
a file with no suffix that starts as JSON does: scene preparation staging
keeps its records under their content digests. It is under
`/var/lib/blueprint/pipeline-control-plane/website-withdrawal-deletion/site-index/`.
For a withdrawn site:

| Holder in `incomplete_reasons` | Meaning |
|---|---|
| `pipeline_root_not_indexed` | The root's sweep never finished, or it holds an entry not read yet. Unknown, never "nothing found". |
| `pipeline_root_owner_unknown` | Entries whose records name no site, such as the shared content-addressed stores. Never deleted; the owner decides. |
| `pipeline_root_shared_entries` | Entries naming this site and another. Never deleted. |
| `provider_copies_not_deleted` | A provider delete failed or is pending; retried next pass. |
| `provider_copy_id_not_recorded` | The provider offers a delete, but no id was recorded for an upload, so it cannot be deleted. |

Entries naming only this site are deleted, checked unchanged first. The site's
configured scene, `<scene id>-configured`, is the site's own id there.

Two kinds of entry are kept and do not keep the receipt open. The plan lists
each under its root in `indexed_roots`, and the receipt's `remaining` counts
them:

- `pipeline_root_entries_older_than_site`: an entry whose records name no
  site and that was complete more than 6 hours before the site's earliest
  record on the host (`older_than_site`, with `latest_change_epoch` and
  `name_stamp_epoch`). Three things must all say so: every directory in it by
  its modification and its change time, every file by its modification time (and its change time while it has one name),
  and the stamp in the entry's name. The directories carry the weight: staging
  makes them with `mkdir`, a hard-linked file can bring an older time into a
  new entry but a directory cannot, and a change time cannot be set back. The
  stamp is the time of the release that staged the entry, so it only ever
  keeps an entry blocking. The margin is that of
  `offloaded_runs_older_than_site`. An entry with no stamp in its name, one
  holding a link or special file, or one the index could not read, is never
  judged this way; a newer entry needs records that name its owner. A
  recursive change of owner or mode under a root makes every entry there
  newer, and they block again.
- `pipeline_root_links`: a top-level symbolic link whose target does not
  exist (`links`, with its target). It holds a path and no bytes. A link that
  leads somewhere keeps its root `pipeline_root_not_indexed`.

An entry that names the site only in another form (`<scene id>-configured`
alone, a file named after its capture) is `pipeline_root_owner_unknown` with
reason `names_this_site_only_in_another_form`: kept, and it blocks.

An offloaded run is another site's when its pointer or a receipt the pointer
retains names that site as `scenes/site-<id>`, `"scene_id": "site-<id>"`,
`walkthrough-<id>` or a launch receipt's `"scene_identity": {"id": "site-<id>"}`.

### Shared content stores

`prepared-references`, `completed-scene-preparation-inputs` and
`compiled-episodes` keep digest-named blobs under `content-addressed/`. A blob
names no site; the owner-scoped directories beside the store refer to it by a
hard link. The ownership index records each entry's links and each blob's
inode and link count (`website_withdrawal_content_blobs.py`), in the same
bounded, resumable pass.

- A blob whose every link is in the withdrawing site's entries is deleted,
  after a fresh check that its link count is still exactly that. It is written
  to `<site>/website_withdrawal/content_blobs.json` first, and deleted before
  the site's entries, so an interrupted pass finishes it next time.
- A blob another site, an entry of unknown owner, or a link outside the root
  also refers to is kept and named under `remaining` as
  `content_blobs_shared`. Once the site's entries are gone it is not the
  site's, so it does not keep the deletion from finishing.
- A blob nobody refers to is never deleted by a withdrawal. Every receipt
  (`content_stores`) and every pass summary (`content_gc`) counts them, with
  bytes. If any predates the withdrawal, the receipt is `incomplete`
  (`unreferenced_content_blobs`) until it is gone.

Garbage collection of blobs nobody refers to only plans, unless the approval
file also has `"garbage_collection_policy_class":
"website_withdrawal_unreferenced_content_blob_gc.v1"`. It then deletes a blob
older than 72 hours, once every store is fully read, after a fresh check
(one link, the same inode, bytes match its name), at most 1 GiB a pass.
The storage reaper already removes one-link blobs in two of these stores after
its own grace period (`BLUEPRINT_CONTROL_PLANE_GC_CONTENT_STORE_ROOTS`).

### Provider copies

The pass reads the ids each job recorded when it created a copy and keeps them
in `<site>/website_withdrawal/provider_copies.json`, so a failed delete is
retried after the site's own files are gone. Under the standing approval, it
deletes through each provider's existing client and records the answer:
`deleted_at_provider`, `absent_at_provider` (404), or `delete_failed`.

| Provider | Copy | Delete |
|---|---|---|
| Gemini Files API | review images (`review-media-*.json`) | `files.delete` |
| Meta (hosted SAM) | walkthrough video (`uploaded-video.json`) | `DELETE /v1/files/<id>` |
| World Labs | Atlas assets (the preview job's records) | `DELETE /assets/<id>` |
| World Labs | operation records | none; kept 30 days |
| OpenAI | requests (`store=False`), image edits | none |
| Gemini | `generate_content` requests | none |
| Vast | instances, ended at teardown | none |

Copies with no delete are listed in `provider_retention_remains` (and under
`remaining` as `not_deleted_at_provider`). With nothing else left, the status is
`complete_provider_retention_remains`, never plain `complete`. The keys come
from the environment file and provider secrets; a missing key is a failed
delete, retried and alerted.

### Make and read a plan

The automatic pass writes the same plan to
`<site>/website_withdrawal/automatic_deletion_plan.json`; read it with
`door cat`. By hand, on the host, the owner runs:

```bash
python -m blueprint_pipeline.website_capture_withdrawal_deletion \
    --capture-root <site>/captures/walkthrough-<request id> --object-store --bucket <source bucket>
```

The plan only reads and deletes nothing. The `<site>` directory is
`scenes/site-<request id>/` under the intake's capture root. The printed
`plan` has these fields:

- `unresolved`: each copy the plan could not resolve, with a reason. This
  includes a run root it cannot list (`website_withdrawal_deletion_root_unreadable`).
  `--apply` refuses while any row remains.
- `runs`, `objects`, `scene_files`, `screening`, `native_g1`, `team_scene`:
  what an apply would delete.
- `uncovered_pipeline_roots`: Pipeline roots the deletion does not scan. In the
  receipt, each one is listed under `remaining`, with what the root holds.
- `legal_hold`: if this is `true`, `--apply` refuses.
- `digest`: an apply needs exactly this digest.

The owner applies with the same command plus `--expected-plan-digest <digest>
--apply --authorize-complete-deletion`. The sealed receipt is at
`<site>/website_withdrawal/deletion_receipts/<digest>.json`. Read it with
`door cat`. It contains:

- `deleted`: what the apply removed.
- `remaining`: what stays and why. This covers provider copies, WebApp and
  delivered copies, the capture source bucket when no bucket was named, the
  roots the deletion does not cover and the retained audit journal.
- `policy_copy_classes`: one row for each data class in
  [`../beta_data_retention_policy_2026-07-09.json`](../beta_data_retention_policy_2026-07-09.json),
  with what was removed and what stays, and why.

### Drill

The drill runs offline, costs $0 and runs in CI
(`tests/test_website_capture_withdrawal_drill.py`):

```bash
python -m blueprint_pipeline.website_capture_withdrawal_drill
```

It works in a new temporary directory, with one synthetic site, one other site,
an in-memory B2 store and an in-memory source bucket. It:

1. acknowledges the shared WebApp vector
   (`tests/fixtures/website-withdrawal-vector.json`);
2. checks that a dry-run plan deletes nothing;
3. checks that a paid launch for the site is refused;
4. plans with the object store and the bucket, then applies with the plan's
   digest and the authorization;
5. prints one row for each copy class: the count before, the count after, and
   why anything remains.

It fails if a covered copy remains, if a policy data class has no row, if
anything of the other site changed, or if it wrote, removed or renamed anything
outside its temporary directory. Its world also has an unrelated run offloaded
30 days before the site came, whose sealed pointer names no site, as most
offloaded runs on the host do. The drill fails unless the plan clears it, the
receipt lists it, and its pointer and archive are untouched.

`--automatic` runs the hourly pass on the same synthetic site instead. With no
approval, the pass plans and deletes nothing. With a synthetic approval written
inside the temporary directory, the next pass applies and seals a receipt that
names the approval. A third pass does nothing.

A drill on a fresh synthetic job on the host:

1. Ask the owner first. A new job can start paid preparation, and an apply
   deletes retained data.
2. Submit a synthetic job from an operator test account, with a synthetic
   walkthrough video. Note its request id.
3. Withdraw that job in the WebApp. Within a few minutes the WebApp record shows
   `pipelineAcknowledged: true`.
4. Find the site with `door ls <capture root>/scenes --match site-<request id>`
   and read `door cat <site>/website_withdrawal/tombstone.json`.
5. Within an hour of a quiet host the pass plans it. Read
   `door cat <site>/website_withdrawal/automatic_deletion_state.json` and
   `automatic_deletion_plan.json` beside it. Record its `unresolved`, `runs`,
   `objects` and `uncovered_pipeline_roots` in tracker row G-02.
6. A pass applies it once the standing approval's cool-off has passed.
   Then read the receipt with `door cat`, and record its `authorization`,
   `remaining` and `policy_copy_classes` in G-02.

## 9. After a deploy: what happened to preparations in flight

Read-only. Run it after a deploy for each scene intent that was in flight
(`<intent>` is its `scene-...` directory). Paths are under
`/var/lib/blueprint/pipeline-control-plane/`.

1. `door status`. `active_release` names the new commit.
2. `door cat .../task-evaluation-scene-intents/<intent>/progression.json`.
   - Launch submitted before the deploy: `status` `running`, `phase`
     `previous_release`, and `state.attempt_commit` is still the old commit.
     Nothing is rebuilt; the job closes from that launch.
   - Launch not yet submitted: on the first tick, `state.release_predecessors`
     gains one entry. Its `new_source_commit` is the new commit and its
     `basis` says why it could be retired. `state.attempt_commit` is the new
     commit.
3. `door ls .../task-evaluation-scene-intents/<intent>/preparation-attempts --sort mtime`.
   One new `source-*.json` per deploy means the preparation was rebuilt. None
   means it was held or adopted.
4. `door journal blueprint-task-evaluation-scene-progression.service -n 200 --since -1h`.
   The row for `<intent>` shows the same status and phase.
5. With adoption on (below): `progression.json` shows `state.release_adoption`
   with `prepared_commit` (old) and `adopting_commit` (new), and no `refused`.
   `door ls .../task-evaluation-owned-scene-preparations/release-adoptions`
   (the owned queue, `preparation_queue_root` in the scene progression config)
   holds one record for the intent's request and the new commit. The worker result in
   `results/` keeps the old `source_commit` and adds `release_adoption`.

Adoption across a deploy is off by default (`docs/architecture/release-binding.md`,
"Adoption across a deploy"). Run steps 1 to 4 once on the host after a
deploy before you turn it on.

- Turn it on: add `BLUEPRINT_RELEASE_PREPARATION_ADOPTION=enabled` to
  `/etc/blueprint/pipeline-control-plane.env`. Only SSH from the owner's Mac
  can edit this file (section 3, "Automatic growth"); record a break-glass note. Each service run
  reads it when it starts, so the next deploy is the first to adopt.
- Turn it off: delete that line, or set any other value. A job adopted earlier
  then follows today's rule on its next tick: it is held if its launch was
  submitted, otherwise it is rebuilt on the live release. The new release's
  workers refuse its old request by commit again, before any provider call.

## Control-plane state backup and host rebuild

What is backed up, every hour (`blueprint-control-plane-state-backup.timer`,
`control_plane_state_backup.ALLOWLIST`): ledgers, money records, receipts, consents,
standing approvals, job queues (their JSON records), `/etc/blueprint` without
`provider-secrets/`, `credentials/` and `control-plane-backup/`, and each site's
withdrawal journal. Site data is never backed up: capture video, scene workspaces,
reconstructions, run evidence and the site-derived stores. Caches, scratch and
releases are skipped too. Each run's report (`control-plane-backup/latest.json`)
names every skipped root and why, and counts what a size bound left out.

One part of an allowlisted root is left out on purpose: under
`gpu_spend_guard/`, the billing reconciler's `billing-audit/` (every provider
billing response it ever fetched, one folder about every ten minutes) and
`metered-call-events/` (its log of those calls). On 2026-11-27 `billing-audit/`
held 72,235 folders of about 1.4 MB each. The first two runs on the host
stopped at the time bound inside it, at 3.3 GB and at 5.2 GB. The next
reconciler run refetches what it needs, and a restore waits for that run
before paid admission reopens. The spend ledger, the admission lock, the
billing export and the daily snapshot beside those folders are backed up. A
host that is lost loses that history of raw provider responses; the providers
keep their own invoices.

The same holds under `sam31-preparation-executions/`: the queue's own records
are backed up, and `watchdog-cgroup-cleanup/` beside them is not. It held
148,683 one-line sweep receipts on 2026-11-27, the last written 2026-11-12,
against 486 queue records, and no job resumes from them.

A run is bounded at 20 minutes and 2 GiB. Measured on 2026-11-27 with both
folders above left out: about 40,000 files and 0.5 GB before packing.

- Encryption: AES-GCM under a key made for that generation alone. That key is
  sealed to the owner's public key and travels in the generation's seal. The
  public key is a committed file every release carries,
  `config/control_plane_state_backup_recipient.v1.json` (owner decision
  2026-11-26). The host holds no backup secret: it can write a backup and cannot
  read one. Only the holder of the private key can read a backup. The bucket
  sees only part digests, times and the sealed key.
- Where: the B2 bucket the host already writes job artifacts to, under the
  backup's own prefix, `control-plane-state/generations/`. The unit reads that
  store's files under `/etc/blueprint/provider-secrets/`. Nothing is installed
  by hand for a backup.
- Kept: seven days. The newest complete generation is always kept.
- The unit is skipped only on a release without the public key or a host
  without the bucket's files. Once a backup has completed, the stall alarm pages
  `control_plane_backup_stale` when none completes for three hours, even if the
  unit never runs (a forgotten door hold, a dead timer).
- To change the key, replace `public_key_pem` and `fingerprint` together in a
  reviewed commit and deploy. Later generations are sealed to the new key.
  Earlier ones still need the old private key until they age out in seven days.
- A run is bounded in bytes and time. A run that cannot finish is `incomplete`,
  uploads no seal and fails the unit, so the failure notifier reports it.
- Env files under `/etc/blueprint` are in the backup, encrypted. If one holds a
  secret inline, the backup holds that secret too.

**Withdrawal.** After a site's deletion receipt is sealed, the next backup run:

1. takes a fresh generation;
2. lists every object version in the bucket;
3. deletes every version of every older generation;
4. lists again to prove they are gone;
5. writes `website_withdrawal/backup_purge_receipts/<digest>.json`.

Until that receipt says `purged`, the withdrawal pass reports the site
`incomplete` and waiting on `backup_copies_not_purged`. A bucket that cannot be
listed leaves it `unknown`, never purged.

**Money after a restore.** A restore onto `/` writes
`gpu_spend_guard/restore_hold.v1.json`. The spend guard keeps paid admission closed
(`restored_from_backup_reconciliation_pending`) until two things have both happened
after the restore: one of its own `--reap` runs with complete inventory and every
orphan terminated, and a reconciled billing feed. The guard run that sees both
retires the hold. No operator step clears it.

**Rebuild.** Run `scripts/rebuild_control_plane_host.sh --secrets-from DIR
--work-volume-device DEV`. Run it with `--dry-run` first; it needs no root.

- It refuses and names every owner secret missing from
  `deploy/host/rebuild-owner-secrets.txt`, unless the owner waives one by name.
- Before it binds the work volume, it creates each missing bulk root empty
  (`mount_work_volume.sh --list-roots`; owner from `control_plane_storage_roots`, mode
  0750, group `blueprint`). `mount_work_volume.sh` skips a root that does not exist,
  so without this the volume would be mounted and nothing bound to it.
- It then checks that every bulk root is a mount point on the work volume, and
  refuses to restore or install anything until each one is
  (`--verify-volume` runs that check alone).
- It restores the standing approvals exactly as they were backed up.
- It publishes the active release (`/opt/blueprint/task-evaluation-control-plane`)
  by running the normal deploy tool, `scripts/deploy_control_plane_commit.py`, for
  this checkout's commit, with the operator door's arguments (`--iteration
  --preserve-configured-controls-state`). That tool also installs and arms the
  deployed units.
- Only after the release exists does it enable the units recorded in the backup.
- None of this has been run on a fresh host (unproven): not the empty-root bind,
  not the deploy tool on a host with no earlier release, and not
  `mount_work_volume.sh` itself on a fresh, empty host. The volume step needs
  `rsync` on the host; without it, the step refuses.

**Owner steps:**

1. Keep the private key. It was made on 2026-11-26 and handed to the owner as
   `blueprint-control-plane-backup-private-key.pem`. Its public half's
   fingerprint is in the committed file. It is in no repository and on no host.
   Without it no backup can be read. If it is lost, make a new pair and replace
   the committed public key; backups from before that cannot be read.
2. Keep the secrets that `deploy/host/rebuild-owner-secrets.txt` lists, outside
   the host. At a rebuild the private key goes beside them, as
   `control-plane-backup/private_key.pem` (mode 0600) under `--secrets-from`.
   The rebuild reads it there and never copies it onto the host.
3. Run the first restore drill, into a temporary root. It needs the private
   key, so only the owner can run it. On the host, as root, with the key copied
   there for the drill and removed after:

   ```bash
   cd /opt/blueprint/task-evaluation-control-plane
   env PYTHONPATH=src \
     BLUEPRINT_CONTROL_PLANE_BACKUP_PRIVATE_KEY_FILE=/root/private_key.pem \
     BLUEPRINT_CONTROL_PLANE_BACKUP_ACCESS_KEY_ID_FILE=/etc/blueprint/provider-secrets/backblaze_b2_key_id \
     BLUEPRINT_CONTROL_PLANE_BACKUP_SECRET_ACCESS_KEY_FILE=/etc/blueprint/provider-secrets/backblaze_b2_application_key \
     BLUEPRINT_CONTROL_PLANE_BACKUP_BUCKET_FILE=/etc/blueprint/provider-secrets/backblaze_b2_bucket \
     BLUEPRINT_CONTROL_PLANE_BACKUP_ENDPOINT_URL_FILE=/etc/blueprint/provider-secrets/backblaze_b2_s3_endpoint_url \
     BLUEPRINT_CONTROL_PLANE_BACKUP_REGION_FILE=/etc/blueprint/provider-secrets/backblaze_b2_region \
     /opt/blueprint/BlueprintCapturePipeline/.venv/bin/python \
     -m blueprint_pipeline.control_plane_state_backup restore --fs-root /tmp/drill
   ```

   Then compare files, and delete the temporary root and `/root/private_key.pem`.

Not proven until the first runs are read (`door cat` of
`/var/lib/blueprint/pipeline-control-plane/control-plane-backup/latest.json`):
that the artifact store's key may write, list and delete object versions under
the backup's prefix. A run that cannot is `incomplete` and fails the unit, so
the failure notifier reports it. The bucket's own lifecycle rules are not
recorded in this repository.
