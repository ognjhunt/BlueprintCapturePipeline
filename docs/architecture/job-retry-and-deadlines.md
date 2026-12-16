# Retries and deadlines: how a job keeps going and how it ends

> **Update, 2026-12-16.** The Pipeline was cut to its core with SpAItial
> Proxima-1 as the only reconstruction and simulation provider. The Atlas,
> screening, scene-configuration, team-scene and GPU controllers named below
> were removed, and so were the paid-launch gate and the deploy's wait on their
> work in flight. What remains: `job_retry_policy` (this module is unchanged),
> the intake listener, whose retry is Pub/Sub redelivery with deferral plus the
> dead-letter policy, and the next change's simulation tick, which uses the
> policy instead of its own rule. Read the sections on removed controllers as
> history; they describe code that is no longer in the tree.

An audit on 2026-11-10 found three reasons a website job stops being
autonomous. This note records the rule that answers each, where the rule
lives, and what is still not covered. It describes code, not a plan.

| Root cause | Rule | Status |
|---|---|---|
| The code stops by default | One retry policy. Only privacy, rights and money stop a job. | Built for the controllers in section 2. |
| A deploy is the retry mechanism, and it destroys work | Every retry is timed. A deploy waits for work in flight. | Timed retries: built for the controllers in section 2. Waiting for work in flight, paid or not: section 3 (needs a door upgrade). Attempts are still bound to a commit: section 5. |
| No job has a deadline | The job's window is its deadline, and the job ends there by itself. | Built in the WebApp (section 4). Pipeline gaps: section 5. |

## 1. One retry policy

`src/blueprint_pipeline/job_retry_policy.py`. Pure: no I/O, no clock.

| A step fails with | What the job does | What ends it |
|---|---|---|
| A refusal that protects privacy or rights | Ends or holds at once, as before. | The refusal. |
| A refusal that protects money | Waits and asks the same gate again. | The job's deadline, or the owner raising the limit. |
| An outage (429, 5xx, transport, storage) | Retries with capped backoff. No attempt count. | The job's deadline. |
| Anything nobody has classified | Six timed retries: 15 min, 1 h, 3 h, 6 h, 12 h, 24 h. | The schedule: after about 46 hours the job ends by itself with the refusal's own code. |

Why a retry is safe: a retry never bypasses a gate, it asks it again. Consent,
withdrawal and every paid admission are checked by the step itself on each
attempt, so the gates stay fail-closed while the job keeps going. A paid call
with a retained receipt is reused, not bought again.

Why about 46 hours: the schedule spans two daily deploy windows (`AGENTS.md`,
"Beta Deploy Policy"). A fix that ships in the next window, or the one after,
is picked up by a timed retry. No deploy and no operator command is needed to
trigger a retry; a deploy only changes what the next retry finds.

`hard_stop_kind` reads the first two rows from a refusal code's words. It errs
toward naming a hard stop. A controller uses it only to stop or wait sooner,
never to skip a check.

Since 2026-11-17 the step that guards a wall also raises it as a type
(`hard_stops.py`: `PrivacyRightsStop`, `MoneyStop`, with the code unchanged;
`is_wall` also counts `PaidResourceAdmissionBlocked` and a withdrawal). Since
2026-11-24 the Atlas preview step reads a refusal's type first and its words
second (`website_atlas_preview._failed_step`), and keeps a typed wall on the job
(`wall`), so a wall whose code's words name none (such as
`website_atlas_pose_disclosure_not_authorized`) ends or waits as the table says
and is never reopened as a stop on no wall. A room-step result that names its
wall keeps its own code the same way. Codes whose words read as a wall but
guard none are listed in `job_retry_policy.NOT_WALL_CODES`. Two catches in
the Atlas room step raise a wall instead of absorbing it: the windowed
re-pose's selection, and the original views' pose when the windowed re-pose
asks for it (it would otherwise go on to buy). The refined splat's form loop
raises a wall where it would have asked for the next form; that form's own
reservation refused it before, so this only raises it earlier. Every other
path holds a wall as before.

## 2. Where the policy is used

| Controller | Before | Now |
|---|---|---|
| Atlas reconstruction (`website_atlas_preview.py`; owned captures share it) | Any refusal off a short list was a permanent `failed`; an operator retry was the only way back. Eight transient failures (about three hours) ended the job. A step killed for memory re-ran every minute. | The explicit lists are unchanged. An outage retries until the job's 7-day deadline; since 2026-11-23 a provider SDK's own 429, 5xx, refusal of Blueprint's key or account, or answer that the account has no credit left is an outage here too, by the rule the preparation retry uses (`job_retry_policy.provider_error_waits`), and a refusal streak of the same code it was misread as is given back. A money refusal is `needs_input` with its code and is asked again every 30 minutes, like the other refusals an owner can lift. Any other refusal, a defect, or a step that never returned gets the six timed retries (twelve in a job's life), then `failed` with its own code. A privacy or rights refusal still fails at once. A step that stops for input on no wall (a room step's blocker) is reopened by the clock on the same six delays since 2026-11-24, a new release bringing the next reopen forward and counting as one, and a job ended `failed` by each new release, six automatic reopens in all; then the stop, with its own code, is the job's end and the preparation stops waiting on it (`_reopen_parked`; before, only deploys reopened it, and its preparation waited the job's seven days). Since 2026-11-24 a preparation whose own Atlas job has so ended (its reopens spent, or its window leaving no room for one: `atlas_preparation_job_control.ended_for_good`) is not run again by the host's retry, since no run can finish and a run could still buy work for a scene that cannot come: the retry records the attempt's ending once, bound to it (`website_preparation_terminal.atlas_job_ending`), and its status reads `failed_terminal` with `retry_exhausted` at that new revision (`website_reconstruction_resume.atlas_job_ended`; the Austin test job was retried for its whole window). `retry_failed_job` reopens a job that has ended, and its preparation runs again at the next tick, a new attempt past that ending. |
| Beta screening (`beta_policy_screening_coordinator.py`) | A candidate refused before any allocation was planned again only after a deploy. One candidate's harness failure held every other candidate until a deploy. | #3550 on `main` added the self re-plans: a transient failure on the rented machine retries at the same commit, a policy-load failure holds only its candidate and other harness failures hold same-backend siblings, and a row out of GPU offers or with an expired quote is planned again by itself, three times each. This work adds the default beside them: any other refusal before allocation that no rule owns is planned again on the six timed retries, per site and candidate, only for its own reason. Privacy, rights and money refusals, and answers about the candidate, are never retried by the clock. |
| Team scene packet (`team_scene_packet_worker.py`) | A refusal not on the transient list went back to pending once per deployed release. | It also goes back on the six timed retries. The count is on the status and nothing resets it. |
| Rigid probe (`rigid_robot_free_probe_runner.py`) | A staging refusal was set aside once per deployed release. | It is also set aside on the six timed retries, through the same supersession markers, which are the count. |
| Scene configuration (`task_evaluation_scene_launch_recovery.py`, from `_recover_configuration_capacity`) | A launch refused before renting anything (no GPU offer, an object-storage or bundle staging error, a watchdog that would not arm, a Vast inventory query error) or one that ended with no allocator result waited at `scene_configuration_failed` for a deploy. A machine lost mid-run ended the job (`max_retries: 0`). | When the launch's own records prove no machine and no paid API call, a $0 successor follows on the six timed retries, then the job ends by itself (`capacity_recovery_cap_exhausted`). The same failure without that proof keeps its named blocker. The wait's blocker names the hours left, so it changes hourly and the stall alarm does not page it. A lost machine spends the intent's signed `max_retries` (1 for a Website grant issued since 2026-11-10), inside the same dollar cap and `max_paid_attempts`. Credit, disk and authentication refusals keep their measured gates. |
| WebApp scene intake (`taskEvaluationSceneIntake.ts`) | Forwarding gave up for good after 20 one-minute tries. | It backs off from 1 to 15 minutes and retries until the job's window ends (WebApp #1257). |

What stays as it was, on purpose:

- A harness defect that spent money is planned again only after a deploy
  (`HARNESS_RETRY_LIMIT`). A second paid run at the same commit would usually
  fail the same way and use one of the candidate's seven retries. A transient
  failure on the rented machine is different and retries at the same commit
  (#3550).
- A funded rigid-probe attempt that failed in our runtime keeps its
  once-per-release rule and `MAX_RUNTIME_REDRIVES`.
- Every cap, limit, grant and reservation. A timed retry changes when money
  can be spent, never how much.

## 3. A deploy waits for work in flight

Each scene attempt is bound to the commit of the release that created it, and
later stages refuse work bound to another release. So a deploy retires the
in-flight attempt.

A deploy kills no worker: every run in flight finishes on the old release.
What is lost is whatever the new release then refuses and rebuilds.

- The operator door holds a deploy while a paid stage is live on the running
  release: a scene-configuration activation (as before), a submitted
  scene-configuration launch, a held paid-launch slot, or a screening candidate
  `launching` or `running`
  (`deploy/operator-door/operator_door/activation_hold.py`).
- It also holds for work that is not paid yet and that the new release would
  refuse: a scene attempt in its factory, publication or submission, a
  scene-configuration preparation (pending, claimed, or finished and not yet
  activated), and a screening candidate `preparing` with no blocker.
- Two bounds. Paid work holds for 285 minutes, counted from the first moment a
  paid stage was live, so a hold that began during the preparation still
  outlives the activation. Work that is not paid yet holds for 60 minutes in
  all. No hold lasts longer than the two together.
- `--activation-hold-override <reason>` deploys at once for a fix to money,
  privacy, rights or the stuck stage. The hold reads only, and anything it
  cannot read means "deploy now".
- The installed door gets this only after the owner's door upgrade
  (`docs/OPERATOR_DOOR.md`). A normal deploy does not update the door.
- `scripts/operator_door.py deploy` does not send a deploy whose only
  difference from the active release is under `docs/launch-readiness/`. Such a
  deploy changes no code a job runs and would only retire attempts.
  `--even-if-no-runtime-change` sends it anyway.

## 4. Every job has a deadline

The deadline is the job's window: the grant's expiry with the owner's one
extension. The WebApp half landed as WebApp #1257.

- The WebApp worker's sweep (`websiteJobWindowSweep.ts`) ends each website job
  whose window has passed with no outcome on record. One transaction writes the
  stored ending the job pages show and queues one email, which is never sent
  twice. It runs in the WebApp, so it does not depend on the Pipeline host
  being alive.
- It never ends a job that already has an outcome, a withdrawal or an owner
  closure on record, or whose window an extension moved into the future.
- A window that ended before 2026-11-11T00:00Z gets the stored ending and no
  email.
- On the Pipeline, the same window already ends an Atlas job
  (`atlas_preview_expired`), a scene intent (`authority_expired`) and a silent
  preparation whose grant the WebApp refuses as expired (WP-03).
- A job that never received a grant is ended by the WebApp after the same
  length of time (WebApp #1260), and the host then ends its own preparation.
  Before the host would ask for a capture's first grant it asks without
  creating one, and the answer `website_scene_job_no_grant_ended` ends the
  job through the one terminal path. The silence sweep asks the same question
  for a preparation that has stopped retrying, at most once per silence window.
  The host sends the WebApp no status report for this ending: the WebApp
  recorded it itself.

## 5. Not covered

1. **Attempts are bound to a commit.** A deploy now waits for work in flight
   (section 3), so an attempt is retired only when the hold's bound passes or
   the override is used. Three kinds of in-flight work are not held for: a
   preparation waiting on its SAM child job (that child's work, which may be
   paid, is lost); a preparation waiting for disk; and the robot-team episode
   compilation and scene object discovery requests. New attempts can also keep
   starting while a deploy is parked. The complete fix is that the old
   release drains its own attempts. The pieces exist: each release is its own
   tree, kept at least 24 hours and longer under a lease; every queue document
   names its commit; workers act only on documents of their own commit. What
   is missing: a pass per draining release for each worker, and new-release
   workers that skip a foreign document instead of blocking it. This needs the
   host to validate and was not built.
2. **Preparation after Pub/Sub's five deliveries: now built**
   (`website_preparation_retry.py`). Every claimed website attempt keeps its
   message bytes beside its ledger, and the listener's tick re-runs a
   `failed_retryable` preparation on this policy: an outage or a money refusal
   until the grant's expiry (a provider's own 429 or 5xx is an outage, read
   from the error's status before its text, and never re-run sooner than its
   `Retry-After`, the run in the window's last two hours included), anything
   unclassified on the six timed retries,
   then left for the grant-expiry ending and the WebApp's window sweep. A
   privacy or rights refusal is never re-run. A dead process's attempt is
   recorded `failed_retryable` once its lease has expired and its process is
   gone, and runs again within 10 minutes. A delivery refused before its claim
   keeps its bytes until a run claims it. An unanswered paid call is sent
   again only under a new reservation: SAM resends once (the owner's
   2026-11-07 rule). Gemini (owner approval 2026-11-10, every call site through
   `retained_gemini_call`): a dispatch with no answer may have been billed, so
   it is counted as spent (its reservation stays held at its maximum, which the
   WebApp ledger debits; there is no Google settlement route) and the call is
   sent once more under one new reservation, which the WebApp admits only
   inside the job's ceiling and the account limit. A refused reservation, or an
   unanswered call with no reservation on record, is a money wait, never a
   send. After three dispatches with no answer nothing more is sent
   (`website_gemini_unanswered_dispatches_exhausted`); in the scene
   preparation (`website_scene_handoff`) the job then ships the room package
   with that code as a flag, and buys nothing more (since 2026-11-17).
   Gemini's 402 "prepayment credits are depleted" is a refusal before any
   work: like a 429 or 503 it is kept on the receipt, its hold pays the next
   dispatch and it is not counted toward that bound. It is a money wait
   (`website_gemini_provider_credit_depleted`), asked again on the money
   schedule until the account has funds; in the scene preparation, only when
   the job's window (read when the answer comes: the retained grant and any
   extension on its scene intent) ends before it can be asked again does the
   job ship the room package with that flag. A dispatch whose receipt holds
   no answer is counted as spent, whatever the job's ledger says. The WebApp ledger has no settlement for a
   Google hold, so a refused dispatch's hold stays counted against the job's
   ceiling until one exists. A Gemini error in the clean-plate analysis is raised
   (`GeminiProviderError`) and retried by this policy, never retained as a
   completed "blocked" plan; a "blocked" plan an older release retained is
   still read and reused as it stands.
3. **Three preparation states with no ending on the Pipeline at expiry**
   (readiness plan G50). The WebApp now ends the job for the site; the
   Pipeline ledger stays as it was.
4. **Refusals cached by a revision constant** (Atlas levelling). A timed retry
   of the same inputs and code gives the same answer.
5. **A job that never received a grant.** The WebApp ends it after the job
   window (WebApp #1260) and the host then ends its preparation (section 4).
   Until then the host retry gives every failure of a grant-less job, an
   outage included, only the six timed retries (`has_deadline` in
   `website_preparation_retry.py`). Once ended it stays ended on the host: if
   the owner later issues a grant, the WebApp shows the job live again, but
   the host does not run that delivery again. It needs a new handoff.

## 6. Reconstruction refusals: continue on an estimate, or wait on a key (2026-11-10)

A reconstruction quality refusal decided only by retained inputs and code repeats on every timed
retry: the same video and release give the same answer. Two changes answer it.

- **Continue on a labelled estimate.** Levelling with nothing observed to level on takes the
  provider's +Y, unverified, with both observed tilts recorded (`scene_estimate:level`); a splat with
  view-dependent colour keeps it, turned with the splat (since 2026-11-18; before, it kept its base colour,
  `scene_estimate:splat_view_dependence_dropped`). A
  mesh that fits no declared frame, or two, takes the frame of smallest median residual and keeps
  only faces near observed geometry (`scene_estimate:collider_registration`; no splat-aligned
  collider exists at $0 today). A scene review's citation of an unusable frame is dropped
  (`scene_estimate:review_citations_dropped`); a surrounding view past the frame budget is left out
  and reported uncaptured (`scene_estimate:surrounding_views_dropped`). Since 2026-11-16 a task-area view
  that connects to no other, or a blurry one that is not the anchor, is left out the same way
  (`scene_estimate:task_views_left_out`), and
  a room no surrounding view connects to leaves the task area's views as the scene
  (`scene_estimate:surroundings_not_connected`). Since 2026-11-18 a job's destination surface the scan
  does not show (glass and other see-through or shiny surfaces often do not) is estimated from its visible edges in
  the frames, checked across them, and added to the collider only
  (`scene_estimate:destination_surface_estimated`, `website_unscanned_surface`); one the frames do not
  agree on stops as before. A job object whose box does not fit its own masks is sized again from its
  points the frames agree on, its masks' spill onto what lies under or behind it left out
  (`scene_estimate:object_size_from_its_points`, `website_object_extent`); an exact model's published
  size only cross-checks it (`scene_estimate:object_size_disagrees_with_published`). An object no
  destination surface holds whole is set down, in the pose it is placed in, with its centre, the scorer's
  disc and at least half its footprint over one surface and no other geometry in its box (slid along the
  surface when there is), read again where it finally lands, the overhang recorded
  (`scene_estimate:destination_overhang`, `website_destination_overhang`); otherwise it stops as before.
  Each estimate is named on the
  base scene (`atlas_scene_estimates`), copied into the screening plan, and published in v3
  `scene_feasibility.flags`; the website names each in its own sentence. Counts and intervals are
  shown as measured: no estimate adjusts them.
- **Wait on a key, not a timer.** What still refuses on retained inputs alone raises
  `DeterministicRefusal` (`deterministic_refusal.py`): its key binds the code, the step's revision
  constant and the input digests. The Atlas controller and the preparation retry keep the record and
  do not run the step again while the running release computes the same key, so nothing is bought or
  redone; a release that changes the step's revision runs it once. The job's deadline still ends it.
- **End with a site ask.** A video with fewer than two overlapping views, or a blurry task anchor
  (`atlas_insufficient_overlapping_distinct_views`,
  `atlas_coverage_anchor_quality_insufficient`), and a scale no reference supports
  (`atlas_scale_review_unresolved`), already end at once; the website now tells the site what to film.
  Since 2026-11-24 a room mesh that lies on none of its splat ends the same way
  (`atlas_mesh_not_registered_to_splat`, `atlas_mesh_frame_ambiguous`: after the closest-frame estimate
  above, no face is near observed geometry). It is not a finding about the video: the provider makes
  the mesh from the very splat it is compared with, and the one live case (capture-5b067498,
  2026-11-07) was Blueprint's own limit, fixed in #3437. But it leaves the rebuild with no collider,
  and the room's levelling, its base scene, the room package and the company README all need one, so
  nothing can truthfully ship; it waited on its key, nothing shipped and nothing asked, until a release
  or the job's deadline. A new video is a new rebuild, the one way on that needs no deploy. A job an
  earlier release left waiting on that key ends at its next check, and the website is told again.
  The website must word the ask without blaming the video (WebApp `RECAPTURE_SENTENCES`); until it
  lists these codes it shows its generic "a step on our side stopped" card.
  Since the second stress round (2026-11-24) two facts about the video file end the same way, where
  each took the refusal schedule, ended failed and was reopened six times for nothing: a survey
  with fewer than two sharp, well-exposed frames (`atlas_insufficient_sharp_static_views`, worded by
  the website as frames it could not use) and a file whose display rotation is not a quarter turn
  (`atlas_source_rotation_unsupported`; a phone's camera writes only quarter turns, so a video as
  the phone recorded it moves on).

This replaces item 4 of section 5 for the refusals named here.

## 7. Preparation stops only a new video can clear (2026-11-11)

`website_front_normal_undetermined` and five `website_registration_*` fit codes (`ambiguous`,
`poor_fit`, `conflicts_provider_anchor`, `anchor_deviation`, `ground_plane_inconsistent`) are decided
by the video alone. The handoff keeps the stop (`website_recapture_required`), the stage completes as
a hold, so Pub/Sub acknowledges it and the preparation retry never arms, and preparation status v7
names the code as the outcome; the website asks the site to film again. A new video is a new
capture (the owner's "update video" issues a replacement capture, which becomes the active one) and
runs from the start. `website_registration_anchor_frame_missing`, `..._anchor_frame_invalid` and
`..._scale_conflicts_declared` are not video faults and keep their earlier handling.

Since 2026-11-22 the five fit codes and `website_front_normal_undetermined` no longer ask for a new
video: they are found after the room was built, so the job ships the room package, flagged, under
section 8 (`website_recapture_required.ROOM_BUILT_CODES`, read by `website_scene_handoff.goes_on`);
the site can still send a new video. Only the scene review's abstentions, found before any room is
bought (`website_task_object_not_observed`, `website_capture_frames_unusable`), still ask the site to
film again. A hold an earlier release wrote is looked at again once per release by the held hand-off
replay, which then ships the room.

## 8. A preparation blocker that is no wall ships the room package (2026-11-18)

Owner direction 2026-11-17: accept every job, then decide what is needed. In the scene
preparation (`website_scene_handoff.goes_on`), a blocker ships the room package, flagged, and
buys nothing more, unless it is a wall (`hard_stops.is_wall`, or a code the retry policy reads as
privacy, rights, money or the owner's closing of the run), the job's sentence is still to come, only
a new video clears it, the job is a development test, or the room package would be wrong
(`KEEP_HOLDING_SUFFIXES`, since 2026-11-22 only codes that protect privacy or money, read from the
codes' own wording: privacy, a changed or mismatched record or a path outside the capture, which may
be another job's, and a step still pending, which covers the clean plate's privacy check; money, an
invalid or missing receipt or paid result, a call that needs reconciling, an invalid settlement),
judged on every `:`-separated part of the code. Only facts about the job's own scene or wording that compile finds
(`website_task_preparation.SCENE_FACT_BLOCKERS`) ship at once, and the end of a provider's bound of
unanswered sends. Everything else, an unknown code included (a configuration fault, a missing key or
profile, a website refusal, an outage, a defect with no typed code: `website_preparation_defect`),
ships the same once the run that fails is the last of its first retry cycle (since 2026-11-22: six
failed attempts in a row already, the first of them at least the whole six-step schedule, about 46
hours, ago; `website_scene_handoff.first_retry_cycle_spent`), or earlier if the job's window, read
when it fails, ends within two hours; the retry lane runs a waiting job once more in that last stretch, and `preparation_fault_alert` pages the
faults ours to fix. The rule covers preparation and compile only: once the prepared scene is sent to
the website, or may have been (a marker written before the write and settled by the answer, or an
earlier handoff's receipt kept as that marker), a failure keeps the job waiting. The record names each piece left out (object, destination,
success rule) with its code, and the package's README says so. If the room itself cannot be
packaged, the job keeps waiting with the step's code.

Since 2026-11-23 (owner: "once the room is built and the sharing rights hold, the room floor ships
flagged immediately; retries continue, and a better package replaces it") the room does not wait for
that cycle. A run that stops, once the room is built (`room_ready`: the Atlas scene source is ready
with a levelled, scaled base scene and the clean plate's privacy check passed), on blockers for which
a spent cycle would ship the room package (`website_scene_handoff.floor_ships`) writes the room floor,
flagged with those blockers, and names them on the handoff; the company pass ships that floor at once.
The job keeps its status and retries on its schedule; a later room package or compiled half replaces
the floor. A wall, a privacy or money hold, a development test, or a room that is not built (an Atlas
scene source that is not ready, such as a source pose that could not be established) writes no floor.

## 9. A refined splat that keeps failing waits for a fresh attempt (2026-11-18)

When every refined-splat form of a website job has failed at World Labs (the task runner's three
operations on outages and one resubmit of `EXECUTION_FAILED`, then the real-frames-only form), the job
no longer takes the depth-fused draft as its look at once (`atlas_refined_splat_retry`). It waits at
`refined_splat_retry_wait` (a scheduled wait the Atlas worker and the stall alarm honour) and then
buys a fresh real-frames-only attempt under its own root, reservation and idempotency key, on this
policy's six timed retries and then daily while the window is open. The draft becomes the look for
good, recorded as `refined_splat_retry` on the result's `appearance` and as `look_fallback` on the
ready Atlas job (paged once, `website_atlas_look_draft_final`), only when the job's remaining
allowance cannot cover another splat and the mesh after it, when a money wall refuses an attempt
with nothing in flight (the job has a usable draft, so it takes it rather than park; nothing more is
bought for the look), when the job's deadline is within two hours, or, with no deadline readable,
after the six timed retries. The deadline is the window, read live
(`website_preparation_terminal.retained_window_end`), never later than the Atlas job's own seven-day
life (`MAXIMUM_JOB_SECONDS`, which ends it `atlas_preview_expired`): a grant issued after enqueue,
renewed or extended can end after it. An attempt that has sent anything is always resumed from its
receipts; a new one is recorded only once every earlier operation is proven failed. A privacy or
rights refusal stays a stop.

## 10. A job that waits for its simulation to be asked for (2026-11-28)

Owner decision, 2026-11-28: the simulation of the site is built only when an approved deployment company
asks for it on that job. A job whose task context carries `simulation_on_request: true` and has no request
yet ends its preparation stage as a **completed stage that waits** (`website_simulation_request`, handoff
status `awaiting_simulation_request`). It has normalized the video, kept the task context, its evidence and
the grant, and bought nothing: no Atlas job is created, so its seven days have not started.

- Nothing retries it, pages on it or ends it on the Pipeline. The ledger is `completed`, so the host's retry
  (`website_preparation_retry`), the overdue observation and both silence endings (section 4) leave it alone;
  the preparation fault page reads only stopped ledgers; there is no Atlas job for the Atlas stall check.
  The status reads `awaiting_inputs`, and, to a WebApp that lists the new reasons, the outcome reason
  `awaiting_simulation_request`. The wait needs no rule here: it is not a failure.
- The request is its fact. The WebApp's signed push writes `pipeline/simulation_request/request.json` once,
  and the listener's held-handoff drain runs the stage again for it, once per request digest
  (`website_held_handoff_replay`, kind `simulation_request`). The run is today's path, under every admission
  and the job's cap. A failure of that run is retried by this policy like any preparation's
  (`failure_retry`; a replay of the other held kinds stays the drain's own, as before).
- The window is the grant's, as in section 4. The grant was issued at upload, so a request that comes late
  would meet `consent_expired` at the replay's grant read, which ends the job. Nothing issues or extends a
  grant for a request. The WebApp records and pushes a request only while the job's grant has at least three
  days left to run (or the job has no grant yet), checks again before every push, and otherwise refuses the
  company's press and tells both pages no simulation will be built
  (`Blueprint-WebApp/server/utils/simulationRequest.ts`). So a company can ask in about the first four days
  after a site's video arrives. Whether a request should start a window of its own is the owner's decision
  and has not been made. The WebApp's window and no-grant sweeps leave a waiting job alone.
- The workspace stays while a company can ask: a site's job while it is listed for companies, an internal
  test job while its grant is live (`website_scene_workspace_retention.waiting_for_simulation_request`).
