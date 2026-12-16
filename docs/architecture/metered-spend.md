# Metered spend: one account-wide monthly limit

> **Update, 2026-12-16.** The Pipeline was cut to its core with SpAItial
> Proxima-1 as the only reconstruction and simulation provider.
> - The per-job cap is now **$75**, not $40 (`config/website_job_spend_cap.v1.json`).
>   A SpAItial scan costs at most $65: 5,000 fixed credits plus 1 credit per
>   frame, at most 1,500 frames, $0.01 a credit (`config/spaitial_provider.v1.json`).
> - The account-wide monthly limit and its alerts, `paid_resource_admission`,
>   the billing reconciler and the GCP guard are unchanged.
> - Removed with their lanes: the OpenAI, World Labs and Atlas readings, the
>   screening-ledger and Atlas-attempt meter rows, the Vast credit paging, the
>   project-spend observation in the capacity controller, `paid_lane_guard`, and
>   the P-row call sites for deleted modules. The next change's SpAItial adapter
>   calls `paid_resource_admission`.
> - A retired lane's unsettled probe or screening money is no longer waited on;
>   its records are kept, and withdrawal deletes them (money records among
>   them are kept by name).
> Sections below that describe those lanes are history.

Owner decision, 2026-11-07: **"Meter + monthly cap"**, set the same day to
**USD 200 a month**, and raised to **USD 300 a month** on 2026-11-12.

Future jobs get no budget or confirmation of their own. Every paid call is
metered against its job and shown. Alerts go at 50 %, 80 % and 100 % of one
account-wide monthly limit ($150, $240, $300). Spend stops only at that limit.
The provider runaway guards stay.

| Stage | Scope | Status |
|---|---|---|
| 1 | Add the meter, the account limit, its report and its alerts. Remove nothing. | Built. |
| 2 | Remove the per-job reservations, grants and confirmations listed under [Stage 2](#stage-2-inventory-and-plan). | Replaced by [One cap at $40](#one-cap-at-40-2026-11-19) (owner decision 2026-11-19): one per-job cap, no grants, no extensions. The meter-only items (journal `held_usd`, `record_settlement`) stay planned. |

A paid admission must pass the job's one cap, the provider guards and the
account limit.

## The model

```
 paid admission ──► paid_resource_admission (the one chokepoint)
                      │  refuses: GCP $100 guard, account limit, RunPod retired, ...
                      │  journals every grant ──► paid_spend_meter (per job)
                      ▼
                 provider call

 every minute: GPU spend guard ──► account_monthly_spend_report.refresh_report
     reads: billing export + receipts (Vast, DigitalOcean, GCP)
            GCP monthly budget report
            capacity tick's OpenAI and World Labs readings
            meter: journal + screening ledger + Atlas attempts
     writes: account-monthly-spend/report.json  ◄── read by the chokepoint

 every 10 min: capacity tick ──► provider_spend_alerts
     writes its OpenAI / World Labs readings for the guard
     reads the account report ──► 50 / 80 / 100 % alerts
```

## What is metered, and where

`src/blueprint_pipeline/paid_spend_meter.py` (the light half, imported on
every paid admission) and `paid_spend_meter_sources.py` (the readers).

One meter row is one paid admission and, once known, its settlement. Each row
is keyed by a job. For a website job the key is the WebApp request id: the
Pipeline names the job's scene and screening site `site-<request id>`.

| Source | What it records | Held | Settled | Job key |
|---|---|---|---|---|
| `paid_resource_admission` journal (new) | Every grant `require_paid_resource_admission` issues, in `<meter root>/events/<YYYY-MM>/uid-<uid>.jsonl`. | `admission["meter"]["held_usd"]` when the admission names one. No lane names one yet, so in stage 1 these rows count calls (`unpriced_admissions`), not dollars. | `record_settlement(...)`, the stage-2 API. No caller yet. | `admission["meter"]["job_id"]`, else the admission's `job_id` / `website_request_id` / `request_id`, else `BLUEPRINT_PAID_SPEND_JOB_ID`, else `unattributed` |
| Beta screening ledger (existing, read in place) | Each attempt in `screening_ledger.v1.json`. | Its cap while `reserved`, or while `committed` without a verified settlement. | `settled_cost` (`beta_policy_screening_settlement`), dated `settled_at`. | campaign `site_id` |
| Atlas attempts (existing, read in place) | Each attempt `provider_spend_alerts.observe_world_labs_spend` counts this month. | Its reviewed price while the outcome is unknown. | Its reviewed price once completed. A failed or refused attempt counts $0 (`atlas_spend_settlement`). | the `scenes/<scene>` path component |
| OpenAI preparation settlements (read in place, and journaled) | Each planner, review, image-edit, research and repair call a job settled with the WebApp: the job's settlement receipts (`observe_openai_job_settlements`), and since 2026-11-20 a journal settlement written when the WebApp settles it (`website_task_context.meter_preparation_settlement`). A call both record counts once, from the receipts; the journal keeps it attributed once the job's workspace is retired. | Never held. | Its settled cost. | the receipt's `scenes/<scene>` path component; the journal's request id |
| Gemini calls (journal, 2026-11-20) | Each Gemini call of website preparation (`website_gemini_receipts.retained_gemini_call`), under provider `gcp`, where Gemini bills. | Never held in the meter: the job's WebApp ledger holds its quote before the call. | Its reported usage at the quote's rates once answered (`note_gemini_usage`, `gemini_usage_cost`); its quote when usage is not fully reported or the dispatch got no answer. | the request id |
| WebApp overhead (2026-11-20) | The WebApp's own paid agent runs (first look, brief reading and the rest) for the month, per run kind and provider, read by the capacity tick (`observe_webapp_overhead`, WebApp `POST /api/internal/pipeline/account-spend-overhead`). | Never held. | The cost the WebApp recorded for its runs. | `overhead:<name>`, never a job |

Nothing is copied. The screening ledger and the Atlas records already hold
admission and settlement per job, so the meter reads them.

How the view counts:

- A settled row counts in the UTC month it settled.
- A held row counts in every month its attempt could still be billed in
  (`hold_counts_in_month`). The attempt's own record decides. A screening
  attempt that is committed and keeps its whole cap for good
  (`settlement_held`) ended no later than its `held_at`; a journal admission
  may record `billable_until_epoch`. A hold whose attempt ended before the
  month began is not counted: the provider billed it, if at all, in an earlier
  month. An attempt live across 00:00 UTC on the 1st counts in both months.
- A hold with no recorded end is open and counts every month: a reservation,
  a committed attempt not decided yet, or a record whose times do not agree.
- A hold that no longer counts is listed under `old_unsettled_holds`, with the
  sum in `old_unsettled_held_usd`, so someone settles it. `door status` shows
  both under `spend_guard.account_monthly_spend`.
- The totals are the sums of the job rows (tested).

The meter root is `BLUEPRINT_PAID_SPEND_METER_ROOT`. On the host the default is
`/var/lib/blueprint/pipeline-control-plane/paid-spend-meter`, used only where
`/var/lib/blueprint/pipeline-control-plane` exists. Writing the journal is best
effort: a unit whose sandbox cannot write there records nothing, and its
admission proceeds. The limit reads reconciled billing, not the journal.

To see the meter:

- `python -m blueprint_pipeline.paid_spend_meter_sources [--job <request id>]`
  prints every job, Atlas included: it reads the capacity tick's retained World
  Labs reading, as the account report does;
- `door status` shows the ten largest jobs under
  `spend_guard.account_monthly_spend.jobs`.

## The account's month

`src/blueprint_pipeline/account_monthly_spend_report.py`, called by
`scripts/gpu_spend_guard.py` (`_refresh_account_monthly_spend`) on every run,
about once a minute.

```
counted = Σ_provider max(reconciled month-to-date, meter settled this month)
        + meter holds outside the provider readings
```

| Provider | Reconciled month-to-date |
|---|---|
| Vast, DigitalOcean | The provider billing export (`provider_billing_reconciler`) is cumulative since the cohort start (2026-01-01). The month's spend is that total less the same provider's total in the last retained reconciliation receipt (`billing-audit/<time>/provider_billing_source_receipt.json`) written before the month began. With no such receipt, the first receipt of the month stands in, flagged `billing_month_baseline_after_month_start`. |
| Google Cloud | The larger of two readings: the monthly budget guard's report, counted only when its billing month (Los Angeles) equals the UTC month, and the export's month delta. |
| OpenAI | The capacity tick's organization Costs API reading, persisted to `account-monthly-spend/provider_observation.json`. |
| World Labs | The capacity tick's recorded Atlas purchases. These already include held attempts, so Atlas holds are not added a second time. |

**Holds.** The meter's open holds from every source except Atlas: screening
caps, and journal holds once lanes price them. Holds are counted on top of
billing. An in-flight attempt is therefore counted twice: once in its partial
bill, once in its whole hold. That only makes the limit trip earlier. A hold
whose attempt ended in an earlier month is not counted (see "How the view
counts"); before 2026-11-10 it reduced every later month for good.

**Missing readings.** A monitoring failure never lowers the count within a
month. Each run reads the previous report:

- A provider never counts less than it did there. If its reading failed, or
  came back lower, the earlier figure is kept, marked `stale` (failed) or
  `partial` (lower), with `held_from_previous_report` and the `observed_at`
  of the reading it keeps.
- A source of holds that cannot be read (the screening ledger, the journal)
  keeps the holds it last had.

**A failed billing call.** The billing reconciler keeps the last good Vast or
DigitalOcean total for 24 hours after a call fails
([`PAID_SPEND_ADMISSION_LOCK.md`](../PAID_SPEND_ADMISSION_LOCK.md)). The report
counts that total from the time it was really read and marks the provider
`carried_forward`, with the failure, never `observed`.

A held or carried figure, or a reading with nothing earlier to keep, sets
`complete: false`, names the provider under `gaps`, and raises the
`account_spend_unverifiable` warning. It does not stop work by itself:
everything except money keeps going, and the provider guards still bound each
provider. A new month starts from its own readings. One consequence: a World
Labs attempt held at full price that later fails keeps counting until the
month ends.

**Claim boundary.** Provider readings lag their bills by hours. The limit
stops new paid admissions, not charges already running. It is a monthly stop,
not an invoice-exact ceiling.

## The limit

**Configuration.** `config/account_monthly_spend_limit.v1.json`, committed and
reviewed:

```json
{
  "schema_version": "blueprint.account_monthly_spend_limit.v1",
  "monthly_limit_usd": "200",
  "monthly_limit_overrides": {},
  "report_path": "/var/lib/blueprint/pipeline-control-plane/account-monthly-spend/report.json",
  "decision": {"by": "owner", "on": "2026-11-07", "note": "..."}
}
```

- **Where it is read.** The deploy promotes the source tree to
  `/opt/blueprint/task-evaluation-control-plane`. The code reads
  `/opt/blueprint/task-evaluation-control-plane/config/account_monthly_spend_limit.v1.json`
  (`INSTALLED_CONFIG_PATH`). `BLUEPRINT_ACCOUNT_MONTHLY_SPEND_LIMIT_CONFIG`
  can name another file.
- **How it is read.** As `gcp_monthly_budget_admission.load_policy` reads the
  GCP policy: a regular file, never a symlink, at most 64 KiB, strictly
  validated. `monthly_limit_usd` must be a string of dollars, with at most two
  decimals and greater than 0. Unknown keys are refused, and `report_path` must
  be absolute. Its sha256 is bound into every report.
- **No file on the control plane refuses.** The limit must exist in
  production (`limit_required`). Production is either of two signs:
  `BLUEPRINT_LAUNCH_PROOF_MODE=production` in the process environment, or the
  host's installed environment file `/etc/blueprint/pipeline-control-plane.env`
  (only the host install writes it). The state directory is not a sign,
  because any process that runs with the default roots creates it. There,
  with no file at the path, every new paid admission is refused with
  `account_monthly_spend_limit_not_configured`, the report says
  `cap_status: missing`, and the capacity tick pages. Stops are still admitted.
- **No file anywhere else means report only.** On a machine with neither sign
  (tests, development, a replay off the host), nothing is refused. The report
  and the alerts still run, and say `cap_status: not_set`.
- **A file that does not validate refuses** every new paid admission with
  `account_monthly_spend_limit_config_invalid` and pages. Money fails closed.

**To change the amount**, edit `monthly_limit_usd` in a reviewed commit and
deploy. A dated exception for one month goes in `monthly_limit_overrides`
(`{"2026-12": "300"}`); it never changes the recurring amount. Host files are
not edited by hand. Changing the amount is a money decision for the owner.

**Enforcement.** `paid_resource_admission._account_monthly_limit_blockers`
runs in `require_paid_resource_budget` (the pre-reservation check) and in
`require_paid_resource_admission` (where every grant is issued).

It judges the month at the report's `counted_usd` plus every paid admission
the chokepoint journaled since the report's `generated_at`
(`account_monthly_spend.admitted_since_report`, read from the meter journal).
Each of those counts once per meter key, at the most it was admitted or held
for. A grant is in no figure of a report written before it, and the guard
rewrites the report only about once a minute while the reader accepts one up
to 15 min old. Without this, every call in that window was judged at one
stale count (stress finding 2026-11-24: ten $5 calls at $395 of $400 were all
admitted).

A call that names its maximum cost is admitted only when that count plus the
cost fits under the limit, as the job's $40 cap admits a call. The cost is
`maximum_cost_usd` on the chokepoint or the precheck, or the admission's own
`maximum_cost_usd` (a website preparation receipt carries one), whichever is
larger. The grant is journaled with it. A caller that knows no amount is
refused only once the count reaches the limit; no amount is made up for it.
`require_paid_resource_admission` takes the account check and the grant's
journal line under one lock (`paid_spend_meter.admission_lock`, a file in the
meter root), so two processes are never judged at one count.

Round 2 of the stress run (2026-11-24) closed what this left open:

- A grant that names its cost and no held price is a hold at that cost in
  every report after it (`paid_spend_meter.UNPRICED_HOLD_BASIS`), until its
  settlement is journaled or a reading of its provider's bill taken a day
  after it (`BILL_COVERS_AFTER_SECONDS`, the age to which billing evidence is
  accepted) can show it; past its month it is the call it was. Before, it
  stopped counting at the next report, so at $380 of $400 a $12 call a minute
  was judged at $380 each time.
- The report names how far it read each journal file
  (`meter.journal.read_bytes`); the admissions after it count the lines it did
  not read, so a report stamped ahead of the journal's clock hides nothing and
  a grant counts once. A report that names none counts the grants from its
  `generated_at` less the accepted 60 s skew. A reservation judged again is not
  counted beside its own hold (`meter.journal.holds_usd`).
- The journal is no longer best effort where it exists: a grant whose line
  cannot be written while the meter root exists is refused
  (`paid_spend_meter_journal_unwritable`); a clear stop never is.
  `blueprint-team-scene-packet-remote` now lists the meter root among its
  writable paths. A process with no meter root journals nothing, as before.
- Each account writes its month in files of at most 8 MiB
  (`ROLL_JOURNAL_FILE_BYTES`, `uid-<uid>.<n>.jsonl` after the first), so no file
  reaches the readers' 16 MiB cap; a file past 12 MiB is flagged
  (`account_spend_journal_near_cap`, warn) and one that cannot be read whole
  pages (`account_spend_journal_unreadable`).
- Last month's report on the 1st refuses as stale, whatever its month's limit.

The provider lag below still applies.

| Refusal | When |
|---|---|
| `account_monthly_spend_limit_reached` | The count (the report's `counted_usd` plus the admissions since it) is at or over the month's limit, or the count plus this call's maximum cost is over it. |
| `account_monthly_spend_call_cost_invalid` | The call named a maximum cost that is not an amount (negative, not finite, not a number). |
| `account_monthly_spend_report_stale` | The report is older than 15 min (`REPORT_MAX_AGE_SECONDS`), more than 60 s ahead, or is for another month (on the 1st, whatever that month's limit was). |
| `account_monthly_spend_report_missing_or_invalid` | The report is unreadable, not bound to this config's sha256 and limit, or not `cap_status: set`. |
| `account_monthly_spend_limit_config_invalid` | The config exists but does not validate. |
| `account_monthly_spend_limit_not_configured` | No config file, on the production control plane. |
| `account_monthly_spend_limit_unavailable` | The check itself raised. |
| `account_monthly_spend_journal_unreadable` | A journal file of the month cannot be read whole: its grants cannot be counted. |
| `paid_spend_meter_journal_unwritable` | The grant's journal line could not be written while the meter root exists: it would go uncounted. |

**Stops are never blocked.** `require_paid_resource_admission` takes
`spend_effect`, which defaults to `new_spend`, so an unmarked caller is
checked. A stop must be declared twice: the caller passes `spend_effect="stop"`
and the admission it built and wrote carries `"spend_effect": "stop"`. Only
then is the account limit skipped. A stop declared once is refused
(`paid_resource_admission_spend_effect_mismatch`), and so is an unknown value
(`paid_resource_admission_spend_effect_invalid`). A stop still passes every
other admission check.

The stops that use the chokepoint today:

| Stop | Caller |
|---|---|
| Stop a qualification-session component | `qualification_control_admission.py` (`action="stop"`); `run`, `restart`, `refresh` and `install-checkpoint` stay `new_spend`. |
| Close out a warm scene-configuration session (destroys the retained instance) | `task_evaluation_scene_configuration_allocator.py` (`warm_action="closeout"`); `iterate` stays `new_spend`. |

Terminal resource release and reaping do not pass through the chokepoint.

The limit is never checked when an issued grant is re-validated
(`require_paid_resource_admission_grant`). Work already admitted, teardown and
reconciliation are never stopped by it.

The GCP monthly check (`_monthly_budget_blockers`) is unchanged. It runs on
every `require_paid_resource_admission`, stops included, wherever it is active:
`BLUEPRINT_GCP_MONTHLY_BUDGET_REPORT` set (no committed unit sets it), or
`provider_reconstruction_api` with `BLUEPRINT_GCP_BUDGET_GUARD_CONFIG`.

**Files on the host.** Directory
`/var/lib/blueprint/pipeline-control-plane/account-monthly-spend/`, owned by
`blueprint` with mode 0755:

- `report.json`: written by the spend guard, mode 0644;
- `provider_observation.json`: written by the capacity tick, mode 0644.

The capacity unit creates the directory (`ExecStartPre=-+`) and may write to it
(`ReadWritePaths=-`). The guard also creates it on its first run.

To read the decision on the host:

```bash
python -m blueprint_pipeline.account_monthly_spend          # summary + admission decision
python -m blueprint_pipeline.account_monthly_spend --full   # the whole report
```

`door status` shows the same summary under `spend_guard.account_monthly_spend`,
and under `capacity.provider_spend.providers.account`.

## Alerts

`provider_spend_alerts` (each capacity tick) reads the account report:

| Code | Severity | When |
|---|---|---|
| `account_spend_month_50pct` | warn (delivered once) | counted ≥ $150 |
| `account_spend_month_80pct` | page (hourly) | counted ≥ $240 |
| `account_spend_month_limit_reached` | page (hourly) | counted ≥ $300: new paid admissions are refused |
| `account_spend_limit_not_set` | warn | No config file, off the control plane. The row carries the month's spend. |
| `account_spend_limit_missing` | page (hourly) | No config file on the production control plane: new paid admissions are refused. |
| `account_spend_limit_config_invalid` | page | The config exists but does not validate. |
| `account_spend_report_stale` | page | A limit is set and the report is stale or unreadable: admission is refused. |
| `account_spend_unverifiable` | warn | A reading is missing, or (with no limit) the report is unreadable (`reason`). |

The existing OpenAI, World Labs and GCP pages are unchanged.

## Known edges in stage 1

- **First deploy.** Until the guard writes its first report (the guard timer
  starts 15 s after a deploy and runs about once a minute), every paid
  admission is refused with `account_monthly_spend_report_missing_or_invalid`.
  A beta-screening candidate refused in that window is blocked by name and
  releases its reservation. Nothing is spent. Deploy outside a paid stage, as
  D-08 already requires. Later deploys keep the last report, which stays valid
  for 15 min.
- **Month rollover.** For up to a minute after 00:00 UTC on the 1st, the
  report names the previous month and admission refuses with
  `account_monthly_spend_report_stale`. The GCP guard behaves the same way
  (its month is Los Angeles).
- **Unattributed calls.** Admissions that carry no job id are journaled as
  `unattributed`. Since 2026-11-20 every website preparation admission names its
  job (`website_task_context.metered_admission`: the request id and the bill it
  lands on, no price); its cost arrives when it settles.
- **Lanes refuse in their own way.** A lane meets the new refusal codes as it
  meets any other admission refusal. Only the Atlas automation treats a
  refusal as a wait, and only for the GCP report. Stage 2 makes
  `account_monthly_spend_limit_reached` a wait everywhere (hold the job, do not
  block a candidate).
- **Posting time.** A Vast charge posted after midnight on the 1st for usage
  on the 31st counts in the new month.

## Stage 2: inventory and plan

Every existing per-job (or per-site, per-intent, per-capture) budget, grant,
reservation and confirmation found on 2026-11-07, with what stage 2 does to it.

- *Remove*: the account limit replaces it.
- *Keep (runaway)*: it bounds a single provider run, call or attempt count,
  not a job's total.
- *Replace*: its record becomes meter admissions and settlements.

Pipeline paths are under `src/blueprint_pipeline/` unless shown. WebApp paths
are in `Blueprint-WebApp`.

### Pipeline: the website job's ledgers

| # | Item | File:line | Stage 2 | Risk |
|---|---|---|---|---|
| P1 | Screening site allowance, $30 per site | `beta_policy_screening_coordinator.py:62` (`SITE_LIMIT`); `beta_policy_screening_plan.py:58` (`SITE_BUDGET_USD`); WebApp mirror W8 | Remove | One site can use more of the month. The account limit and the per-candidate cap (P3) bound it. The WebApp publication contract mirrors the figure, so change both repos together. |
| P2 | Screening reservations and commitments | `beta_policy_screening_coordinator.py:177` (`_budget`), `:701` (`_new_attempt` reserves the cap) | Replace: journal admission at allocation (`held_usd` = cap), settlement at the settled cost | Screening publications carry `site_budget` and `spent_upper_bound_usd`, and the WebApp (`screeningPublicationTransition`, `betaPolicyScreeningContract.ts:375`) refuses decreases. Version the publication. |
| P3 | Per-candidate cap, $4 default | `beta_policy_screening_capabilities.py:24` (`DEFAULT_CANDIDATE_CAP_USD`) | Keep (runaway) | Low. |
| P4 | Screening settlement evidence | `beta_policy_screening_settlement.py:157` (`attempt_settlement`), `:264` (`settled_cost`) | Keep the evidence; call `record_settlement` with its figure | Low. This proof is what makes a settlement trustworthy. |
| P5 | Screening plans sized to the job ceiling | `beta_policy_screening_job_ceiling.py:93` (`plan_within_job_ceiling`), `:54` (`local_screening_holds`), `:164` (`site_screening_remaining`) | Remove with W1 | Low. It also removes a hold (`website_job_ceiling_unavailable`) that stops planning when the WebApp is unreachable. |
| P6 | Website preparation reservation (upstream ledger and Atlas allowance) | `website_task_context.py:138` (`reserve_website_preparation_spend`; `require_paid_resource_budget` at `:168`; WebApp `preparation-spend`) | Replace: issue the paid-lane admission locally with a `meter` block (job, held = `maximum_cost_usd`); settle into the journal | **High.** The same WebApp transaction checks the sponsorship's consent, owner and provider terms, which are rights hard stops. Split rights from money first; keep the rights checks. |
| P7 | Atlas settlement to the WebApp ledger | `atlas_spend_settlement.py:72` (`settle_closed_atlas_attempt`), `:137` | Replace the target with `record_settlement`; keep the outcome rules (`:45`) | Low. |
| P8 | Scene spend cap per intent, and owner budget grants | `task_evaluation_scene_intake.py:337` (`spend_cap_exhausted`); `task_evaluation_scene_execution_budget.py:32` (`extend_scene_execution_budget`); `task_evaluation_scene_execution_budget_evidence.py:100` (`effective_execution_budget`); `task_evaluation_scene_execution_budget_door.py:24` (`door extend-scene-execution-budget`) | Remove the dollar cap and the grant path (a per-job confirmation) | Medium. The WebApp's job ceiling (`nativeIntakeMicros`) and the scene outcome (`spend_cap_reached`, `task_evaluation_scene_outcome.py:96`) read it. The stall alarm maps it to `money_approval` (`control_plane_stall_alarm.py:117`). |
| P9 | Scene paid-attempt cap per intent (1–32, grants to 100) | `task_evaluation_scene_intake.py:333` (`attempt_cap_exhausted`); `task_evaluation_scene_execution_budget_evidence.py:22` (`MAX_EXTENDED_PAID_ATTEMPTS`) | Keep (runaway retry limit); drop only the owner-grant path | Low. Retry limits stay. |
| P10 | Scene reservation exposure: holds at full cap until proven | `task_evaluation_scene_reservation_spend_evidence.py:19`; `task_evaluation_scene_spend.py:49`; `task_evaluation_terminal_scene_attempt_settlement.py:266` (`budget_retained_hold`); `task_evaluation_retained_controls_evidence.py:491`; `task_evaluation_unstarted_controls_reservations.py:20`; `task_evaluation_unentered_authoring_budget.py:180` | Replace with meter rows. The terminal-settlement evidence becomes `record_settlement`. Retire the project-exposure publication once the meter covers it. | Medium. Activation gates on the publication's freshness (`project_spend_stale`). The account report must cover that before the gate goes. |
| P11 | Per-attempt runtime caps: $6 compute, $0.80/h, $12 attempt, $6 external, Astra $5–$25 | `task_evaluation_scene_configuration_runtime_budget.py:47`, `:48`, `:52`, `:53`, `:62`, `:67`; `task_evaluation_scene_configuration_submission_records.py:195` (`spend_block`) | Keep (runaway). Stop shrinking them to "scene budget left". | Low. |
| P12 | ARTISAN authoring cap, $12 per object; its meter | `task_object_authoring_backend.py:47` (`ARTISAN_AUTHORING_CAP_USD`); `task_object_artisan_metering.py:24` | Keep (runaway); emit journal settlements per job | Low. |
| P13 | Rigid robot-free probe: $1 cap, $0.80/h, 1 h TTL, reserved on the upstream ledger | `rigid_robot_free_probe_lane.py:77` (`HARD_CAP_USD`), `:542`; `rigid_robot_free_probe_settlement.py:79` | Keep the cap (runaway); replace the upstream-ledger reservation with the meter | Low. |
| P14 | Pre-reservation budget check | `paid_resource_admission.py:150` (`require_paid_resource_budget`) | Keep. It then checks only the account limit, GCP and the class. | Low. |

### Pipeline: account-wide guards (all kept, stage 1 and 2)

| Guard | File:line | Why it stays |
|---|---|---|
| GCP project, $100 a month | `gcp_monthly_budget_admission.py:75`; `paid_resource_admission.py:118` | Provider runaway guard; owner said keep. |
| Cohort hard stop, $5,000, and its two-person override | `spend_admission_lock.py:25` (`HARD_STOP_USD`), `:243` (`validate_spend_override`) | An account-level backstop above the monthly limit. The override is an account confirmation, not a per-job one. |
| GPU fleet: 10 live, $10/h, $100/day, $5,000 total | `scripts/gpu_spend_guard.py:509`; `deploy/systemd/blueprint-gpu-spend-guard.service` | Runaway guard. |
| Vast credit admission | `provider_credit_admission.py:125` | Funding guard. |
| Provider spend pages | `provider_spend_alerts.py:92` | Alerts, not ceilings. |

### Pipeline: other lanes' campaign budgets (not on the website job path)

`production_gpu_campaign_budget.py:25`, `judge_spend_governor.py:45`,
`isaac_g1_spend_guard.py:9`,
`policy_ranking_cosmos_reasoner_gpu_admission.py:61`. These belong to
development or research lanes. Keep them as runaway guards; stage 2 does
not touch them.

### WebApp

| # | Item | File:line | Stage 2 | Risk |
|---|---|---|---|---|
| W1 | Website job ceiling, $40 default | `server/utils/websiteJobCeiling.ts:22`, `:41`, `:192`; callers `server/utils/websiteSceneSponsorship.ts:1043`, `server/routes/internal-capture-worlds.ts:346` | Remove the refusal. Keep `websiteJobSpend` (`:169`) as the job page's read-only metered view. | Medium. Both callers are files another agent is editing now; sequence after that work lands. |
| W2 | Atlas automatic grant, at most $100 and 32 requests | `server/utils/websiteAtlasAuthorization.ts:91`, `:92`, `:100` (`BLUEPRINT_WEBSITE_ATLAS_GRANT_POLICY_JSON`) | Remove the dollar figure; keep the request count (runaway) | Low. |
| W3 | Atlas owner authorization rows, at most $1,000 and 1,000 requests | `server/utils/websiteAtlasAuthorization.ts:29`, `:30`, `:68` (`BLUEPRINT_WEBSITE_ATLAS_AUTHORIZATIONS_JSON`) | Remove the money fields (per-job confirmation) | **High.** The same rows carry rights: provider terms, private processing, training and retention (`:24`–`:28`). Keep those. |
| W4 | Atlas review cost, at most $5 per review | `server/utils/websiteAtlasAuthorization.ts:230` | Keep (runaway, per call) | Low. |
| W5 | Website scene sponsorship caps: upstream, native, total, 1–32 paid attempts, TTL | `server/utils/websiteSceneSponsorship.ts:51`–`:63` | Remove the dollar caps; keep `max_paid_attempts` (runaway) and the job window | **High.** The same grant carries owner and provider terms (rights). Edit only the money fields. |
| W6 | Upstream-ledger owner amendment, up to 3×; request-limit amendment | `server/utils/websiteSceneSponsorship.ts:677` (`preparationSpendLimit`), `:729`, `:766` | Remove (per-job confirmations) | Low once W5 is done. |
| W7 | Preparation reservations and settlement | `server/utils/websiteSceneSponsorship.ts:927` (`reserveWebsitePreparationSpend`), `:608` (`settleWebsitePreparationSpend`), `:829`; route `server/routes/internal-capture-worlds.ts:246`, `:274`, `:307` | Replace with the Pipeline meter (P6), or keep as a display mirror | **High.** A mirrored contract; the consent checks live in the same transaction. |
| W8 | Screening site limit mirror, $30 | `server/utils/betaPolicyScreeningContract.ts:22` (`SCREENING_SITE_LIMIT_USD`) | Remove with P1 | Mirrored contract; change both repos together. |
| W9 | Open intake, 5 jobs a day | `server/utils/betaAbuseCaps.ts:44` | Keep: an abuse cap, not a job budget | Low. |

### Stage 2 order

1. Make `account_monthly_spend_limit_reached` a hold-and-wait in every lane:
   the screening coordinator, the scene progression and Atlas, like the
   existing GCP stale wait (`paid_resource_allocator.py:799`). Then reaching
   the limit pauses jobs instead of blocking candidates.
2. Pass a `meter` block (job id, held amount) at every chokepoint call. Call
   `record_settlement` from each lane's existing settlement evidence (P4, P7,
   P10, P12, P13). Check that per-job totals match the old ledgers for a week.
3. Separate rights from money in the WebApp grants (W3, W5, W7). Keep every
   consent, terms and retention check.
4. Remove the per-job dollar caps and confirmations in mirrored pairs: P1+W8,
   P5+W1, P8+W6, P6+W7, then W2 and W3's money fields.
5. Retire the scene project-exposure publication (P10) once the account report
   carries its holds, and the screening site budget (P2) once publications are
   versioned.
6. Keep every runaway guard listed as *Keep* above. Revisit the $5,000 cohort
   stop with the owner.

## Scene ceiling as an expected budget (2026-11-10, superseded)

Superseded on 2026-11-19 by [One cap at $40](#one-cap-at-40-2026-11-19): the
standing extension, its `standing-budget-extensions/` writer and the
`scene_budget_doubled` page are removed. Records already written stay on disk,
read by nothing. Settling at the bill is unchanged. The text below is the
2026-11-10 decision, for history.

Owner decision 2026-11-10. A website scene's spend ceiling is its expected
budget. The account monthly limit is the one hard money stop.

- **Standing extension.** The WebApp may set `automatic_budget_extension: true`
  on a newly issued grant. A reservation that does not fit such a job's
  ceiling then raises the ceiling by exactly the shortfall, when all of these
  hold:
  - the account's fresh report has the headroom, after counting every
    standing extension issued since that report;
  - the job has paid attempts left;
  - the new ceiling stays within the $1,000 schema bound.

  Records go in `<intent>/standing-budget-extensions/`
  (`scene_budget_standing_extension`). That store is separate from the owner's
  `execution-budget-extensions/` and keeps its own sealed chain under the same
  intake lock. An older release ignores it. Otherwise the job waits, and its
  next timed re-ask asks again. Every paid launch is still checked at
  `require_paid_resource_admission`. A flagged job sizes each attempt at its
  full standard allowance instead of shrinking compute into what is left.
- **Settling at the bill.** A settled GPU run keeps its final Vast charge
  instead of its whole GPU allowance, capped at the reservation
  (`scene_attempt_measured_compute`). A charge is final when the teardown is
  complete, Vast's charges were collected at least 48 h after the teardown
  (the snapshot's `source_collected_at`, not the time it was last projected),
  the snapshot names no missing or partly paged Vast source, and the
  instance's rows cover every day of the run.
- **Early warning.** `scene_budget_doubled` pages once per job per whole
  multiple of the grant's original figure (`scene_budget_alert`, in the stall
  tick). It gates nothing.

## One cap at $40 (2026-11-19)

Owner decision 2026-11-19, "One cap at $40". It replaces the per-job money
machinery: the four per-job ledgers as separate stops, the sponsorship's
dollar figures, the Atlas grant and authorization figures, the automatic
extensions, the held-in-full extensions and the owner's grants.

### The rule

- **One number.** A website job may spend at most $40 in total, across every
  paid provider (Gemini, Meta SAM, World Labs, OpenAI including ARTISAN, Vast)
  and every retry. The account's monthly limit still applies on top.
- **One source.** `per_job_cap_usd` in `config/website_job_spend_cap.v1.json`
  (`website_job_spend_cap.py`). Blueprint-WebApp mirrors it byte for byte in
  `contracts/pipeline/website-job-spend-cap.v1.json`; a test in each repo and
  `npm run pipeline:website-job-spend-cap:verify` pin the copies together. A
  file that is missing or does not validate refuses (money fails closed).
  Changing the figure is an owner money decision in both files.
- **Before each paid call** the job's recorded spend, plus what its calls in
  flight hold, plus this call's quote must fit under $40. Where:
  - every preparation call (Gemini, SAM, OpenAI planner and reviews, World Labs,
    Vast renders and probes) reserves its quote on the job's WebApp ledger
    (`reserveWebsitePreparationSpend`), which counts every ledger of the job
    (`websiteJobSpend`) and refuses past the cap;
  - a scene intake holds its sealed construction allowance on the same ledger,
    admitted only if it fits; the Pipeline then holds each scene attempt to that
    allowance, never above $40 (`scene_spend_budget`), every retry counted;
  - every paid launch still passes `require_paid_resource_admission` (the
    account limit, GCP, the provider guards).
- **Release.** A preparation row counts its settled cost once its call ends
  (`preparation-settlement`), else its quote. A scene attempt counts its
  measured or retained hold once settled (`budget_retained_hold`). A scene
  intake's allowance is held while it can still start an attempt and is
  released down to what its attempts hold once it ends, a terminal outcome
  included.
- **At the cap** no further paid call starts. The job ships what it already
  has, plainly flagged, and keeps going without the paid parts; it waits for no
  one:
  - a preparation step refused at the cap ships the room package flagged
    `spending_cap_reached` (`website_scene_handoff.goes_on`, `shipped_code`);
  - the Atlas room's clean-up refused at the cap keeps the room as filmed,
    flagged `spending_cap_reached` (`atlas_scene_automation`,
    `BACKGROUND_FLOOR_REASONS`);
  - a scene intent whose budget leaves no room ends with the terminal outcome
    `spending_cap_reached` (`task_evaluation_scene_outcome`); the site reads
    "We reached our spending cap for this job, so we stopped building the
    simulation of your site." No figure is stated.
  The account's monthly limit stays a wait: the next month frees it.
- **Nothing raises it.** Removed: `scene_budget_standing_extension`,
  `task_evaluation_scene_execution_budget` (the owner's grant writer) and
  `door extend-scene-execution-budget`, `scene_budget_alert`; in the WebApp the
  automatic extension, the $100 safety limit, the owner's upstream spend and
  Atlas figure amendments and their scripts.
- **Kept:** the account's monthly limit, paid admission, the provider and
  runaway guards (per-call and per-attempt caps, ARTISAN's $12 per object, the
  paid-attempt and request counts), the intake abuse caps, one billable event
  per introduction, and no price stated anywhere.

### A job in flight across the switch

- **Its past spend counts.** Every preparation row, scene attempt hold and
  screening publication it has is read exactly as before and counts against the
  $40. Nothing is reset, refunded or rewritten.
- **Its grants raise nothing.** Owner grants (`execution-budget-extensions/`)
  and standing extensions (`standing-budget-extensions/`) stay on disk, and an
  attempt reserved under an owner grant still validates against it
  (`validate_attempt_execution_budget`), so status reads and settlement work as
  before. A new reservation is checked only against the intent's sealed figure,
  never above $40. The status still reports the owner chain under
  `effective_execution_budget`, so the WebApp keeps counting its larger figure
  while the intent is open (it only counts more).
- **A job already past $40** (capture-447: $52.23 kept of a $70 ceiling) starts
  no further paid call. Its next scene reservation is refused
  (`spend_cap_exhausted`), its outcome becomes `spending_cap_reached`, and its
  next preparation reservation is refused and ships flagged.
- **A job under $40** keeps going, inside $40 and no further, whatever its
  grant names (a grant with `automatic_budget_extension: true` still validates
  and changes nothing).
- **A stored outcome** of the old wait (`awaiting_spend_approval`) is still
  read, never written: the next progression pass replaces it.
- **Money history stays readable.** Ledgers, settlements, receipts, extension
  records and stored alerts are kept; stored safety-limit and over-budget
  alerts are still reported once.

### Known edges

- **Order inside the $40.** Preparation (Atlas, SAM, Gemini, planner) spends
  first; the scene intake then needs its whole construction allowance to fit.
  The Atlas grant's own figure stays the planning share the Pipeline buys Atlas
  inside (never more than the job has left), which leaves room for the object.
  If preparation holds too much at intake time, the intake is refused and the
  job ships without the object, flagged.
- **A scene attempt inside the allowance is not checked against the WebApp
  ledger per attempt.** The intake's whole allowance is held there instead, so
  the total stays under $40.
- **The WebApp's own agent runs** (the first look, brief reading, footage
  review) are not on this ledger: they run before the packet factory spends
  and are bounded by the agent runtime's rolling guards. They are named
  overhead that counts toward the account's month
  ([Every paid AI call against its job](#every-paid-ai-call-against-its-job-2026-11-20)).
- **Shrunk compute.** Near the cap a scene attempt's compute shrinks to what is
  left (`spend_block`); below about $4 no GPU offer qualifies and the attempt
  waits for capacity until the job's window ends.

## Every paid AI call against its job (2026-11-20)

Owner decision 2026-11-20: every paid AI call counts against its job, so the
$40 cap and the account's month are exact; the WebApp's first look and brief
reading stay outside the $40 cap as named overhead that still counts toward the
account's month.

What it found (November 2026, read 2026-11-20): OpenAI billed $84.68 for the
month and the meter tied $26.03 of it to jobs. Every one of the 345 journaled
admissions of the month read `unattributed` with no price; all 289 Gemini rows
on job ledgers (every job so far) sat at their quotes ($16.93), none ever
settled; the per-job meter had no Gemini source at all.

- **Before each call.** Unchanged: every Gemini, OpenAI, SAM, World Labs and
  Vast preparation call reserves its quote on the job's WebApp ledger
  (`reserve_website_preparation_spend`), which counts every ledger of the job
  against the $40 (`websiteJobSpend`). ARTISAN runs inside a scene attempt held
  within the scene intake's allowance on the same ledger.
- **Named in the journal.** Each preparation admission names its job and the
  bill it lands on (`gcp` for Gemini), without a price, so no call reads
  `unattributed` and nothing is added to the account's count twice.
- **Gemini settles at its usage.** `retained_gemini_call` collects the usage of
  every answer of the call (`note_gemini_usage`, a repair turn included),
  records it on the completed receipt, settles the job's ledger row at that cost
  (`preparation-settlement`, provider `google`; the receipt is kept as
  `<receipt>.settlement.json`) and journals the cost against the job. A call
  whose usage is not fully reported keeps its quote and is journaled at it; a
  dispatch with no answer is journaled at its quote when it is counted as spent.
  A WebApp that does not accept a Gemini settlement leaves the row at its quote:
  the cap over-counts, never under-counts.
- **OpenAI counts once.** The journal settlement of an OpenAI preparation call
  keeps it attributed after its workspace is retired (in November,
  capture-447ae4f4 and capture-5b067498 were retired and two other jobs were no
  longer on the host; up to $6.63 they settled on their ledgers was missing from
  the meter, some of it perhaps settled in late October).
- **Named overhead.** The WebApp reads the month from its agent runs' own
  records (`agentRuns`, each with the cost the runtime stored for it), so no run
  can be missing; a finished run with no recorded cost is counted as unpriced
  and an unreadable record marks the month incomplete. The capacity tick reads
  the month per run kind and provider and the meter keys it
  `overhead:<name>`. It is in no job's figure and counts toward the account's
  month like any settled row (`max(bill, meter)` per provider).
- **Reconciliation.** Each provider's row splits the ledger into
  `attributed_usd` (jobs) and `overhead_usd`, and shows `unattributed_usd`,
  the bill less both, with `totals` across the providers whose bill was read.
  A negative figure means the ledger counts more than the bill shows yet.

Known edges:

- ARTISAN is inside the job's cap through the scene attempt's hold. The
  website job's journal records the priced OpenAI usage from the attempt's
  retained meter, including any design-board estimate, and separately records
  the Anthropic subtotal at list price when it supplied the text calls. OpenAI
  call IDs prevent overlapping archives from adding the same usage twice. A
  continuation contributes only its own meter's calls.
  OpenAI request upper bounds without usage remain in the attempt's cap
  accounting and the provider bill owns their final cost. An attempt with no
  readable usage archive leaves no new OpenAI journal row. Earlier attempts,
  including capture-447's $17.02 on November 1 and 2, have no journal replay.
- Spend before this change keeps its old shape: Gemini rows already on job
  ledgers stay at their quotes, and earlier calls have no journal settlement.
- The organization's OpenAI bill also carries traffic that is neither a job
  nor WebApp overhead (operator and development runs, such as the 27
  `adp_run_operator` runs of November 2–12 with no recorded cost). It shows as
  `unattributed_usd`.

## Extra objects inside the $40 (2026-11-23)

Owner decision 2026-11-23: keep the $40 per-job cap
(`config/website_job_spend_cap.v1.json`, mirrored byte for byte in the WebApp)
and do not change the figure. The simulation may spend whatever the scan leaves
under it.

- **The first object is unchanged.** The build plan's first object (its
  top-ranked buildable one, `website_build_plan.built_object`) is built under
  the scene intake's allowance, held in full on the job's ledger as before.
- **Each extra paid object is its own reservation.** Every further object
  compile builds with ARTISAN (at its frozen per-object cap, $12) reserves that
  cap on the job's WebApp ledger, one object at a time in the plan's order, with
  the scene intake's allowance counted (held, or held ahead: below). What an
  object is built with is read from compile's own stage-3 configuration for it (`configurations`, `route_of`), or, reserved
  before the room is reconstructed (stage 6, below), from the removal's own
  reading of the object (`free_before_reconstruction`), never from the plan's
  `sourcing` (stress round 2, 2026-11-24): the library comes first
  whatever the plan said, and a parametric shape that does not fit hands its
  object to ARTISAN. An extra object is authored with ARTISAN only under its own
  admitted reservation (`authoring_allocation` refuses any other entry):
  `website_build_budget.admit_extra_objects` →
  `website_task_context.reserve_website_preparation_spend` (resource
  `openai_api_candidate`, provider `openai`, one request) → WebApp
  `reserveWebsitePreparationSpend` → `checkWebsiteJobCeiling`, which counts
  everything the job holds or has settled on every ledger. It is the existing
  preparation path: no new money channel. The one WebApp change (stage 6) is the
  hold ahead it counts beside the quote and never holds.
- **Free objects reserve nothing:** library objects (Google Scanned Objects,
  SimReady) and parametric shapes (boxes, totes, bins, trays, cans).
- **When the WebApp refuses** (`website_scene_preparation_budget_exhausted`),
  the refused object and every paid object ranked below it are kept as filmed,
  each by name, under the machine reason `spending_cap_reached`. The WebApp
  sends that one code for both of the job's limits on paid work: the $40 dollar
  cap (`checkWebsiteJobCeiling`) and the native ledger's paid-request count
  (`preparationRequestLimit`, the sponsorship's `max_paid_attempts`, a host
  value not verified). It does not say which one refused, and no record or
  sentence claims one:
  - the build budget record (`pipeline/atlas/build_plan/budget/build_budget.json`,
    beside the plan) and each object's refused reservation keep
    `refusal_code` exactly as received, with
    `refusal_code_means_one_of: ["job_dollar_cap", "paid_request_count"]`;
  - the handoff's `build_plan` disclosure carries the same fields beside
    `kept_at_spending_cap` (`website_build_plan_notes.kept_disclosure`);
  - the company README's plain notes say what is true of either limit:
    "Kept as filmed: <name>, the job reached its limit on paid work." The
    name is the object's in plain object words only, never the plan's own
    phrase, which may name a person (`website_build_plan_notes.plain_name`).

  The job goes on without them. A refusal is final: money a later settlement
  frees brings no refused object back. The account's monthly limit, privacy,
  rights and outages are raised exactly as every reservation raises them: a
  wait or a wall, never a kept object.
- **Partial spend.** An admitted row settles at what the object's authoring
  cost (`settle_object`, the existing OpenAI `preparation-settlement`), never
  above its reservation; until then it holds its whole quote.
- **Retries, resumes and new plans.** Each reservation is written once
  (`reservations/<binding>.json`, keyed by the job and the object, its target
  and name, never by the plan, revision `website_build_budget.r2`) as soon as
  the WebApp admits it, before the local paid recheck. A rerun or a new plan
  reuses it and never asks again, so a superseded plan's $12 is never held
  beside the new plan's for the same object, and the WebApp keys its row by the
  same binding. Before a written reservation counts again, the capture's
  current source is read (`require_current_website_source`): after the site
  withdrew, nothing is authored under it. A resumed run of an object spends only what its reservation's frozen
  cap leaves (`authoring_allocation`, the same `resumed_authoring_allocation`
  the first object's successor uses in `website_native_submission`).

Why not a bigger allowance: raising the grant's native allowance up front was
tried and reverted (it broke nine money tests). The scan can spend past its
nominal upstream figure (a $20.50 Atlas hold), and the WebApp holds the intake's
whole allowance up front, so a bigger allowance is refused at the cap and builds
nothing.

### Paid further objects, live (several objects per job, stage 6, 2026-11-26)

A paid further object has to leave the scan before the room is reconstructed,
which is before the scene intake's allowance is held, and only under its own
admitted reservation, or a refusal could not keep it in the scan as filmed. So
the reservation moves to the removal, and the WebApp counts the scored
object's money ahead of it:

- **When.** The Atlas job reserves each paid further object as it seals its
  job-object decision (`website_atlas_pipeline._build_plan` →
  `website_build_budget.reserve_at_removal` → `admit_extra_objects`), one at a
  time in rank order, before the scene editor erases anything. A paid one is a
  further object the decision would otherwise keep in the scan as needing
  ARTISAN because no free shape fits it (no parametric shape, or a can that may
  miss its size); one that opens stays in the scan as filmed, as before (a
  further object is composed as one rigid body). Ranks are the intake
  request's: the scored object 1, each further object 2 to 8
  (`website_build_plan.built_rank`).
- **The hold ahead.** Each reservation names `held_ahead_usd`: what the scored
  object still needs from the job's $40, its scene intake's allowance (the
  grant the capture runs under, `max_total_spend_usd`, the figure its intake
  holds in full) plus the scan's share left (the Atlas configuration's
  `remaining_cost_usd`, what the Pipeline still plans Atlas purchases within,
  never more than the job has left). WebApp `reserveWebsitePreparationSpend`
  counts it beside the $12 in `checkWebsiteJobCeiling` and never writes it as a
  hold: the row counts only its quote. That is the guarantee "once the scene
  intake is held" gave, given before the intake. The figure is frozen once per
  job (`build_plan/budget/hold_ahead.json`), so a run that asks again asks with
  the same command. The admission echoes it; a WebApp without the field refuses
  it (its request schema is strict) and writes nothing, and then that object
  and each paid one ranked below it are not reserved (`not_reserved`,
  `website_build_budget_hold_ahead_unconfirmed`) and stay in the scan as filmed
  under the stage 5 reason, which claims no limit refused them. The owned-capture
  ledger refuses a reservation that names a hold ahead.
- **Admitted** → the object leaves the scan with the job's object (its decision
  row `removed`, naming its reservation under `paid`), and compile authors it
  with ARTISAN under that reservation alone (`website_further_artisan.author`,
  from `website_further_objects.place`), one at a time in rank order: what one
  run may spend is what its frozen cap leaves (`authoring_allocation`), after the
  capture's current source and the account's month are read again. It settles
  at what its authoring cost (`settle_object`), before the scene intake is sent,
  and is composed beside the scored object like a free one (`source: artisan`;
  the README says it is a 3D model Blueprint generated, the generator's
  estimate).
- **Refused** at a limit on the job's paid work → it and each paid one ranked
  below it stay in the scan as filmed under `spending_cap_reached`, named in the
  build budget record; the README says "Kept as filmed: <name>, the job reached
  its limit on paid work."
- **Every reservation is settled.** A run that fails settles at what it spent
  (the rest released at once) and its object is named not built
  (`further_object_generation_failed`, in neither the scan nor the simulation);
  a failed run is final. An object not built for any other reason (not
  placeable, the editor could not erase it, no runner) settles at what any
  earlier run spent, $0 when none started; so does every reservation of a job
  that ships a room package (`website_further_artisan.close_all`). A run whose
  spend cannot be read keeps its whole hold (over, never under), as does a row
  the WebApp cannot settle now (a later pass settles it). A settled reservation
  is never authored under again.
- **Never a stop.** A further object's failure never stops the scored object's
  job. At compile only a privacy or rights stop on its path is raised; anything
  else leaves that object not built. At the removal the account's month and
  outages are raised as every reservation raises them: a wait, which every paid
  step of the job meets too. A hold ahead that cannot be read reserves nothing.

**What is live today.** All of the above is on the live route, and it engages
only on a host that can run ARTISAN for one further object
(`website_further_artisan.installed_runner`). None can: ARTISAN runs only inside
a scene attempt, under that attempt's OpenAI gate and meter, and a further
object's usage must never be on that meter. So today nothing is reserved, and a
paid further object stays in the scan as filmed, exactly as since stage 5. A
runner takes the object, its estimated size and physics bounds, its task
masks' target and frames, and what its reservation leaves; keeps its spend in
its own meter; and returns one self-contained USD rigid body.

Known edges:

- **No paid further object is reserved on today's hosts** (above). Since
  several objects per job stage 5, a job whose Atlas decision is sealed under
  `atlas_job_object_rule.v3` builds its free further objects (a library model
  or a parametric shape; nothing is reserved for them), and each one that would
  need ARTISAN stays in the scan as filmed, named, under a reason that claims no
  limit refused it (`further_object_needs_artisan`). Taking a free further object out
  of the scan does add the scene editor's own visibility checks for it
  (`atlas_removal_visibility`: one retained Gemini call for each selected view
  segmentation left without its outline, at most 12 per object), reserved on the
  job's preparation spend like every other editor call. When the editor cannot
  take the further objects out with the job's object (a stop that would keep the
  room as filmed, never the cap), the Atlas job erases the job's object alone,
  once, in its own folder (`website_atlas_pipeline._erase_alone`): that erase is
  bought again at what it costs for the one object, admitted inside the job's
  $40 like any other editor call; at the cap the room goes as filmed, as ever.
- **One code for two limits.** Above: the WebApp contract is unchanged, so the
  Pipeline cannot tell a dollar-cap refusal from a paid-request-count one, and
  says only what is true of both.

- **The hold ahead covers the scan's Atlas share and the intake, not every
  later call.** The handoff's own small paid calls after the removal (a build
  choice, spec research, a clarification; Gemini, cents each) are not in it: at
  the cap each is refused and flagged as it always was. The native ledger's
  paid-request count is not held ahead either: each further object's row takes
  one of the sponsorship's `max_paid_attempts` (a host value not verified).
- **A job that never reaches its handoff** (withdrawn, its Atlas job ended)
  keeps its further objects' holds counted: over, never under, on a job that
  spends nothing more.

Notes for the several-objects build:

1. **Call `admit_extra_objects` only after the scene intake's allowance is
   held, or with it held ahead.** The WebApp holds that allowance in full once
   the intake is admitted; reserving an extra object before it, without the hold
   ahead, would let the extra object take money the first object's intake
   needs. Stage 6 reserves before it, with the hold ahead
   (`reserve_at_removal`).
2. **Settle an extra object's ARTISAN usage through `settle_object` only.** A
   scene attempt's meter must never also record that usage: the object's row
   and the job's journal would count it twice.
3. **The lost-local-record gap exists here, as it does for every preparation
   step.** A row whose local record was lost (a crash between the WebApp's
   commit and the record) is never reserved twice: the WebApp answers the row
   it holds, which pays for nothing, and the job's retry raises. Its hold stays
   counted: over, never under.
