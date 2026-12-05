> **Superseded 2026-11-12.** This describes the frame "the simulation test's result is the site's answer", which the owner replaced. Current frame: the shared block of PLATFORM_CONTEXT.md.

# Beta launch tracker (November 2026)

Goal: make Blueprint ready for its invited beta, then its product launch. Every
item keeps the ID from the 2026-11-02 goal brief. Times are UTC unless marked.

Status: **done** (verified, with evidence) · **in progress** · **owner** (waits
on an owner decision or action) · **next deploy** (merged, ships with the next
batched Pipeline deploy) · **not started**.

Last updated: 2026-11-06 22:40Z (library-aisle run and the 11-06 deploys). Pipeline live: `8dc96bee0` (22:32Z). Earlier header as of 2026-11-03 14:49Z: Pipeline live: `333b1f74a` (11-03 14:29Z). Door: `2ace7c2d6` (11-03 03:49Z). WebApp live: `58677f751` (11-03 04:03Z, verified at the exact SHA), which includes #1203. Next Pipeline deploy: see the checklist below.

Readiness plan (2026-11-09): [`2026-11-beta-readiness-plan.md`](2026-11-beta-readiness-plan.md) holds exit criteria E1–E9 with thresholds, the gap register from a recon of both repos, the owner list and the work packages. Its two pressing facts, from `door status` on 11-09: November spend is $136.43 of the $200 account limit, and `/mnt/blueprint-work` had 3.55 GB usable above its 15.8 GB floor (7.9 GB at 13:11Z on 11-10; it is not below the floor, as an earlier version of the plan wrongly said).

From the readiness plan's waves 1 and 2 (2026-11-09, merged to `main`, shipping with the next deploy): [#3517](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3517) runs the import-closure tests on every pull request; [#3520](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3520) normalizes each NEW website clip to at most 1920 px and 30 fps before preparation (jobs in flight keep their original clip; an owner row in `BLUEPRINT_WEBSITE_ATLAS_AUTHORIZATIONS_JSON` for a new job must name the normalized digest from `pipeline/source_video/normalization.json`). WebApp [#1245](https://github.com/ognjhunt/Blueprint-WebApp/pull/1245) adds an invitee allowlist that does nothing until `BLUEPRINT_INVITEE_ALLOWLIST` is set. Merged on 2026-11-10 16:33Z on the owner's "merge it": [#3516](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3516). **After the next Pipeline deploy, a website preparation that has been silent for the silence window and whose grant the WebApp refuses as expired is ended permanently by the hourly sweep** (`terminal_authority_ended`); no door mode resumes an ended job. The WebApp stays the only authority: a grant that is extended or renewed there is not ended, and a job running under a live lease is not touched. Library-aisle and G1 sessions: if your job's grant is close to its end, renew it BEFORE it expires (`scripts/renew-website-scene-sponsorship.ts` in the WebApp), not after.

## Autonomy audit and fixes (2026-11-10)

An end-to-end audit of both repos on 2026-11-10 asked one question of every step: does the job move, or end, with no person? This section lists what merged to `main` from it. **None of the Pipeline changes is deployed**; the Pipeline deploys only through the operator door. The WebApp deploys from `main` after green CI when automatic deployment is enabled.

**Merged, Pipeline**

- [#3547](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3547): the Bandit finding that kept `main` red since #3515, which blocked every deploy.
- [#3550](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3550): screening re-plans and ends by itself; the monthly limit file must exist in production; a failed billing read is carried forward for 24 hours; the replay set runs at its own recorded clock.
- [#3552](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3552): no wait for the site to confirm Blueprint's own thresholds; one memory bound for batch units (`MemoryHigh=5G`, `MemoryMax=5.5G`); start timeouts; unit-failure alerts.
- [#3554](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3554): set-up flags published as publication v3; a deploy leaves a job alone while its paid launch is in flight; the host retries a website preparation; a scene launch that spent nothing recovers on the timed schedule; one paid retry after a lost machine when the grant allows it; `max_paid_attempts` counts scene-configuration rows.
- [#3555](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3555): withdrawal deletion planned hourly and run under one standing approval file; a per-site index of nine roots and a receipt that says complete, complete with provider retention, or incomplete; the stall alarm covers Atlas, team scene packets, rigid probes and screening; a Gemini call never stops for an operator; Vast credit held across launch slots; a $0 drill of the monthly limit; a spend forecast and a ledger-to-billing reconciliation.
- [#3556](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3556): a job's scene ceiling extends by itself when its grant allows it and the monthly limit admits it; kept holds settle at the final billed charge, collected at least 48 hours after teardown; one scripted reference check per website campaign that never blocks a job; a reconstruction refusal continues on a named estimate or waits on a key instead of a timer; a new release can adopt a $0 preparation of the previous release (off by default).
- [#3557](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3557), from another session: a deploy waits for work in flight, paid or not; the host ends a preparation once the WebApp has ended a job that never got a grant.

**Merged, WebApp**

- [WebApp #1255](https://github.com/ognjhunt/Blueprint-WebApp/pull/1255): outbox email is retried after a failed send and deduplicated by an idempotency key; `/health/outbox`; ops pages for undelivered email.
- [WebApp #1257](https://github.com/ognjhunt/Blueprint-WebApp/pull/1257): a job ends by itself when its grant window closes; the result page names screening set-up flags.
- [WebApp #1258](https://github.com/ognjhunt/Blueprint-WebApp/pull/1258): wording for unconfirmed thresholds.
- [WebApp #1259](https://github.com/ognjhunt/Blueprint-WebApp/pull/1259): a new grant allows one retry after a lost machine.
- [WebApp #1260](https://github.com/ognjhunt/Blueprint-WebApp/pull/1260): a job that never receives a grant ends by itself.
- [WebApp #1261](https://github.com/ognjhunt/Blueprint-WebApp/pull/1261): a new grant names `automatic_budget_extension: true`; the job's own dollar figures become a warning for reservations the host asks for.
- [WebApp #1262](https://github.com/ognjhunt/Blueprint-WebApp/pull/1262): sentences for the scripted reference check and for estimated parts of a scene; four refusals now ask the site for a new video and say what to film.

**Owner actions before any of this takes effect**

1. Deploy the Pipeline through the door. The WebApp must be live first (it is, if automatic deployment is on).
2. Decide the monthly account limit. It was $200; the door read $141.08 spent on 11-10 at 15:10Z. The owner raised it to $300 on 2026-11-12.
3. To turn on automatic deletion after a withdrawal: install `/etc/blueprint/website-withdrawal-deletion-approval.json` with a cool-off of 0 to 720 hours. Until then the unit only plans.
4. To let a deploy adopt an in-flight $0 preparation: run the read-only checks in `docs/runbooks/beta-operations.md` once after a deploy, then set `BLUEPRINT_RELEASE_PREPARATION_ADOPTION=enabled` in `/etc/blueprint/pipeline-control-plane.env`. It has not run on a host.
5. `BLUEPRINT_WEBSITE_AUTOMATIC_BUDGET_EXTENSION=false` on Render turns the automatic extension off for new grants. It is on by default.

**Changed owner decisions, for the record**

- The 2026-11-04 decision that a website job never runs a scripted baseline is narrowed: one scripted row per website campaign runs as a reference check. It is never a candidate, never part of the estimate, and never stops a job. `CONTROLS_PAUSED` (2026-09-21) is unchanged.
- A job's dollar ceiling no longer waits for a person on a grant issued after these changes. The account's monthly limit is the one hard money stop.

**Not done**

- The six API-priced call sites that were not behind the account check (three capture-enrichment runners, two World Labs preview calls, the Gemini capture review) ran only in the capture app's pipeline. That pipeline was deleted on 2026-11-11 (see the next section), and the six with it. Of the other 38 sites: 17 are not reachable from an automatic job, 5 run only inside an admitted rental or session, and 16 now check the account limit at the start of their step (WP-23). The WebApp route `/creator-captures/:id/world/reconstruct` has no account check; its caller is in the BlueprintCapture repo.
- `website_registration_anchor_frame_missing`, `_anchor_frame_invalid` and `_scale_conflicts_declared` are a mismatch inside Blueprint's own records. The site is not asked for anything; the stage takes its timed retries, the stall alarm pages the owner once per capture and code, and the job's window ends it.
- The replay set covers five stops before scene preparation (level estimate, view-dependent colour, mesh registration, coverage gap, deterministic wait). It has no record for the scale review (it follows a paid pose no synthetic record carries), dropped review citations or dropped surrounding views.
- Content-store blobs that nothing links to are never deleted by a withdrawal. Their clean-up only plans until the approval file names `garbage_collection_policy_class`; while such a blob predates a withdrawal, that withdrawal's receipt stays incomplete.
- A provider upload with no recorded id keeps its withdrawal incomplete until the owner records the provider's answer with `python -m blueprint_pipeline.website_capture_withdrawal_provider_copies resolve`.

**Fixed after the first list was written (same day)**

- A job whose object's facing or position cannot be found ends at once and asks the site for a new video; the email for every new-video stop now says what the job page says ([WebApp #1264](https://github.com/ognjhunt/Blueprint-WebApp/pull/1264)).
- A preparation whose job never received a grant is ended on the host once the WebApp has ended the job ([WebApp #1263](https://github.com/ognjhunt/Blueprint-WebApp/pull/1263); the Pipeline half merged from another session as [#3557](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3557), which also makes a deploy wait for work in flight).
- Shared content stores: a blob linked only from the withdrawing site's own directories is deleted with them; one another site also links is kept and named.

## Keeping the system alive, and one way to capture (2026-11-11)

**Owner decisions, 2026-11-11**

- The capture app is not in use. A person who works at the site films the job with their own phone and uploads in the browser ("BlueprintCapture is irrelvant - we dont use the app/ask other people to capture"). The statement is in `doctrine/platform-context.md`, "How Capture Works".
- Blueprint filming visits are retired, and the capturer payout and account routes are switched off ("switched off/retired - we need this as simple as possible"). The switch-off is [WebApp #1266](https://github.com/ognjhunt/Blueprint-WebApp/pull/1266). The owner also asked for the capturer-only WebApp code to be deleted ("delete the 170 files of capturer code too"): [WebApp #1267](https://github.com/ognjhunt/Blueprint-WebApp/pull/1267) removes 48 files and about 19,700 lines. Most of the files first counted are shared with site jobs and stay.

**Built in the pull request that adds this section.** None of it is deployed, and nothing here has run against a real bucket, host or cloud project.

- **State backup** (`control_plane_state_backup.py`, `blueprint-control-plane-state-backup.timer`, every 15 minutes). Job state, money records, receipts and standing approvals go, encrypted with AES-GCM, to a dedicated B2 bucket; seven days are kept. Site video and scene data are never included. The unit is skipped until the owner's key and bucket files exist. A ledger whose newest complete generation is more than 2 hours old pages `control_plane_backup_stale`.
  - After a withdrawal, older generations are deleted and the withdrawal stays incomplete (`backup_copies_not_purged`) until that is proven.
  - A restore onto the production root closes paid admission (`restored_from_backup_reconciliation_pending`) until a spend-guard reap and a billing reconciliation both postdate it. Then it opens by itself.
- **Rebuild** (`scripts/rebuild_control_plane_host.sh`, with `--dry-run`). It refuses until every secret in `deploy/host/rebuild-owner-secrets.txt` is supplied or waived by name. It has never run on a fresh host.
- **Off-host GPU reaper** (`off_host_gpu_reaper.py`, a Cloud Run job every 10 minutes; `off_host_gpu_reaper_heartbeat.py`, a host unit every 2 minutes). Off unless Terraform's `off_host_gpu_reaper_enabled` is set.
  - A Blueprint machine past its published deadline plus 15 minutes is destroyed, host alive or not.
  - With no heartbeat for 30 minutes: a machine past its deadline is destroyed; a machine absent from a complete deadline list that started more than 10 minutes before the last heartbeat is destroyed (its watchdog was already gone); one that started later, or any absent machine under an incomplete list, waits for the longest deadline the code can arm.
  - A machine inside its deadline is never destroyed. Nothing is done when no heartbeat was ever published or a list cannot be read.
  - CI runs `terraform fmt` and `terraform validate` on it and both pass. It has not been through `terraform plan` against the real project.
- **A stop is never refused for a budget reason** (`paid_resource_admission.py`): two stop callers could be refused by the GCP monthly budget check.
- **Checks before merge.** Lint, type check, Bandit and source governance run on every pull request and the required gate fails without them. `foundation-prerequisites` stays after merge, because it reads external hosts. A test that pins a complete set is selected whenever a member can change (`impacted_pinned_sets.py`). The dependency install gets three attempts. `scripts/dev/nonroot_pytest.sh` runs tests as CI's user would.
- **The capture app's pipeline is removed.** First it was closed by a default-off switch (#3559); then the code was deleted: about 29,000 lines, 16 whole modules, and `site_package_orchestrator` cut from 5,660 lines to about 300. What stays, unchanged, is everything deployed to the cloud: the two Cloud Functions' source, Terraform, `deploy.sh` and the container targets, because how production forwards an upload to the listener is still unverified. The Cloud Run job's entry is a permanent no-op that writes one record. A message with capture-app ids at the listener is acknowledged and ended with `device_capture_pipeline_removed`: no retry, no dead letter, no page. Readers of old stored records stay. `docs/CAPTURE_BRIDGE_CONTRACT.md` records the hand-off, with a contract test.
- **WebApp.** A video too large for the upload function gets the new-video ask in the same job ([WebApp #1265](https://github.com/ognjhunt/Blueprint-WebApp/pull/1265)).

**What the host showed (read-only, through the door, 2026-11-11)**

- Every hand-off message on record is 9 to 10.8 KB: the upload function's full message. The repository defaults would deliver only the trigger's short message, which cannot start a job. Production is wired differently, and that is written down nowhere. The read-only checks that settle it are in `docs/CAPTURE_BRIDGE_CONTRACT.md`.
- Twenty deliveries gave up between 09-20 and 11-06: 15 `handoff_processing_exception`, 2 `capture_source_membership_unavailable`, 1 `capture_owner_observation_unavailable`, 2 `required_stage_not_complete:task_evaluation_supervisor:skipped`.
- All 1,567 Vast charge rows in the spend snapshot carry no observation time, so hold settlement reads the collection time (#3556).
- The host runs `19e409cbd` (#3524), deployed 11-10 at 03:31Z. Work volume 92% used. Account spend $145.40 of $200 for November.

**Owner steps**

1. Backup: create a dedicated B2 bucket with no object lock and a key scoped to it. Install `encryption_key`, `b2_key_id`, `b2_application_key`, `b2_bucket`, `b2_s3_endpoint_url` and `b2_region` under `/etc/blueprint/control-plane-backup/`. Keep a copy of the encryption key off the host. Run one restore drill into a temporary root.
2. Reaper: create the Vast key secret, set `off_host_gpu_reaper_enabled` and the secret name, run `terraform plan` and apply. Install the heartbeat key at `/etc/blueprint/credentials/off-host-gpu-reaper-heartbeat.json` and add `BLUEPRINT_OFF_HOST_GPU_REAPER_BUCKET` to `/etc/blueprint/pipeline-control-plane.env`.
3. Cloud side: run the read-only checks in `docs/CAPTURE_BRIDGE_CONTRACT.md`. Then redeploy the trigger functions and the job so the closed switch applies, or remove `swap-dispatch-worker`, the `blueprint-pipeline` job, its Cloud Tasks queues and the large-video topic. Keep `extractFrames`: every website upload goes through it.
4. Terms and Privacy: the revised text drops filming visits and carries a placeholder effective date, 2026-11-25. Terms section 12 promises account holders an email before a material change takes effect. Set the date and decide the email. Counsel has not reviewed it (G-01).
5. Render: unset `IOS_APP_STORE_ID`, `IOS_APP_CLIP_BUNDLE_ID` and `APPLE_TEAM_ID`. The WebApp no longer reads them.
6. BlueprintCapture: its shared doctrine block is stale. The session that made this change could only read that repository.
7. After WebApp #1267: remove the six capturer Firestore triggers that are still deployed (`firebase functions:delete`) and deploy `firestore.rules`. BlueprintCapture's copy of the rules still has the old grants and would restore them if deployed from there.
8. Paperclip: `field-ops-daily` is paused in the WebApp repo's config only. Run `scripts/paperclip/reconcile-blueprint-paperclip-company.sh` on the Paperclip host to apply it. That agent can send messages to people outside Blueprint by itself; its route now answers 410.

**Not done**

- No backup, restore, rebuild or reaper pass has run for real.
- Withdrawal deletion does not cover `_pipeline_failures/` at the bucket root (capture ids and error text) or Cloud Run logs.
- Terraform still defines the capture app's cloud resources: the `pipeline` Cloud Run job, the storage-trigger and swap-dispatch functions and their source archive, two Cloud Tasks queues, two service accounts and two alerts (possibly also `pipeline_runner` and four privacy services). Removing them is an owner step, after the read-only checks in `docs/CAPTURE_BRIDGE_CONTRACT.md`. Keep the `pipeline_trigger` topic and the dead-letter topic.
- No automatic check finds a test that breaks when the date moves. A run with the clock shifted forward would.
- The default local test run deselects tests marked `slow`. Two failures on #3556 reached CI for that reason.

## Segmentation upload path: open faults (2026-11-11)

**not started.** Steps that give the hosted segmentation provider a whole source video (`video_artifact`: the clean-plate task masks, the robot-access measurement) upload it with `meta_sam31._upload_video`, which leaves a copy at the provider until it is deleted by its file id. Two reviews on 2026-11-11 established these faults of that path on `main`:

- At the end of a run the copy is deleted only by a run that had prompts to send. A delete that fails is recorded as not deleted. The job tries it again only if a later run of the same request still has prompts to send. Otherwise only a site withdrawal deletes it: that path deletes every recorded file id and retries a failed delete.
- An upload with no clear outcome (no answer, a server error, or an answer without a usable file id) leaves an intent with no file id. Every later run then stops with `meta_sam_video_upload_requires_reconciliation` until a person resolves it. The reservation made before the upload stays held. A withdrawal lists such an intent as a copy whose id is unknown.
- A 404 on a prompt is always taken to mean that the uploaded file is gone, and the next run uploads again; the code does not check that this is what the provider meant.
- Outside a withdrawal, nothing deletes a copy whose run was killed between the upload and the delete.

The reviews did not check how long the provider keeps an uploaded file, or whether it deletes files by itself.

Intended design: every upload is written to one record before it is sent, and stays there until the provider confirms its delete. One periodic sweep empties that record, skipping runs that still hold their lock.

## Deploy on 2026-11-11 (15:00 UTC window, D-08)

- **Before, 15:00Z (door status and requests):** active release `a0a6360` (#3558). No activation hold, no paid-launch lock held, no screening candidate launching or running, no deploy pending. The last deploy had finished at 04:32Z.
- **15:00:39Z, head of main `13b48cc` (#3562): refused before anything changed.** Receipt `blocked`, `deploy_scene_retirement_runtime_unproven`, phase `await_attestation`, reason `ci_finished_without_attestation`. Main's CI (run 43032464587) and the Sim-Only Local Gate (run 43032464446) failed on that commit; both had passed on the commit before it. No provider change was made. The cause was not the code: between about 13:49Z and 14:01Z the runners could not install system packages (the gate's `apt-get install` stalled until its 12-minute limit; the four wide shards' Playwright dependency install failed with "Temporary failure resolving 'archive.ubuntu.com'"), so no test ran in either workflow. On a clone at `13b48cc` the commit's own four test files pass (84), and the branch's impacted selection passes (845). Re-running the two workflows gives the commit a passing run; the cloud session's GitHub access cannot re-run a workflow (403), so that is an owner click, or the next merge to main supersedes it.
- **15:06:25Z, `8add0da` (#3561), the newest commit on main with a passing CI: deployed at 15:18:23Z.** It carried #3556 (a job extends its own ceiling; the scripted reference row, which still cannot run on today's catalog), #3559 (state backup and rebuild, the off-host GPU reaper, checks before merge), #3560 (the reach rule: a stance counts only when the grasp contact is in reach at the pick-up and the put-down; stance search version 4) and #3561 (the capture app's pipeline deleted). After it: `commit_proven` true, no blockers, the same candidate counts as before.
- **Not live after the first deploy:** #3562 (publication v4, how far each policy got); it went out with the second deploy below. The WebApp has accepted v4 since `bdd5bdc`.
- **Second deploy the same day, outside the window, on the owner's word ("deploy now", about 17:45Z):** requested at 17:47:08Z for `49759e2` (#3563), which waited for main's CI to attest the commit and was deployed at 18:18:26Z. Before it: nothing launching, running, preparing or pending, no hold, no paid-launch lock held, the last deploy more than two hours earlier. It carried #3562 (publication v4: how far each policy got) and #3563 (the scripted reference check on a fitting body with its $3.00 cap, 11 more robots in the spec catalog, recording-rights statement version `2026-11-11.v3` accepted, the CI mirror fallback). After it: `commit_proven` true, no blockers. The owner had re-run #3563's failed checks once the runners could resolve Ubuntu's package hosts again; all twelve full-suite shards passed.
- **Third deploy the same day, outside the window, on the owner's word ("yes release the pipeline today once it passes review"):** requested at 22:20:58Z for `0027a74` (#3564), deployed at 22:50:26Z. It carried the segmentation upload fix (a smaller clip sent inline under the provider's size limit, the retained clip reused, a typed schedule for the provider's refusals) and the corrected job state while reconstruction resumes. After it: `commit_proven` true, no blockers.
- **Blueprint's reference job (capture `39ecdc97`) restarted after that deploy, on the owner's word ("yes restart the reference job after the release"):** it had stopped at the segmentation provider's HTTP 413. Retried through the door's selected handoff at 22:52Z; all eleven segmentation answers were back by 22:55Z and the job was in reconstruction at 00:06Z on 2026-11-12. Its ceiling stays at the $25 it was granted.
- **Reference job, 2026-11-12:** its reconstruction was ready at 00:36Z; preparation restarted itself at 01:40Z and stopped at 01:43Z with `website_registration_ambiguous` (the best alignment was the room turned over; ratio 1.179 against the 1.2 it needs). The cause is the four-roll search on an alignment whose orientation is already measured; the fix goes out with the stage 6 change. Its video reading had used up its automatic attempts and was requeued at 01:05Z with the WebApp's requeue tool (completed 01:08Z).
- **Reference job's limit raised from $25 to $100, on the owner's word ("yes ok", 2026-11-12, to "OK to restart the reference job once the fix is live, and to raise its limit from $25 to $100"):** applied about 04:26Z with the WebApp's `scripts/amend-website-atlas-grant.ts` after a preview. Before applying it was shown that all 23 of the job's spend records carry their own observation binding, so none depends on the grant's digest and a resume reads them as before. The grant's expiry (2026-11-18) is unchanged. The operator resume must take its Atlas status after this raise.
- **Old development folders cleared, 2026-11-12, on the owner's word ("yes ok" to clearing the 354 measured folders):** #3565 (`6b47020`) shipped the approval record for 348 of them (six were dropped on the re-check because the released code, a unit or a sibling link names them) and moved the 2026-11-04 scenes manifest to `deploy/owner-approved-deletions/held/`, unchanged, so no run could read it: the owner has not answered whether to re-run it for the one workspace it skipped. Deploy requested 04:57:29Z, live about 05:09Z. Plan at 05:11Z: 345 eligible, 3 skipped (2 changed since approval, 1 pinned); the two 2026-11-04 development-folder manifests had nothing eligible (in use). Apply at 05:13Z: 345 deleted, 46,608,111,236 apparent bytes. The work disk's free space went from 19.3 GiB to 36.8 GiB; less came back than was deleted because the tree hardlinks files between stores.
- **Replay for #3560:** the recorded job's launch run had been offloaded and the work disk had no room to restore it, so the documented replay could not run. The merged stance search was run offline on that job's retained inputs instead; the result is in `2026-11-11-simulation-proof-fast-lane-plan.md` (the job is not held under the new rule; it continues, flagged).

## Incident, repair and releases on 2026-11-12

- **Incident: the folder clearance broke job progression on the host (05:15Z to 11:01Z).** The clearance above deleted 345 folders at 05:13 to 05:15Z. The list had been checked against open jobs, running processes, pins, queues, released code and age. It had not been checked against the host's own configuration (`/etc/blueprint`) or the registry of retained scenes, and 112 of the 345 folders were still named there. No site's job or data was touched: every deleted folder was a development input, and neither website job names any of them.
- **What broke:** the scene progression unit failed on every tick from 05:15Z, because one old development scene's installation record was in a deleted folder and one unreadable scene stopped the whole run; the scene-spend refresh went stale from 05:09Z for the same reason; the Franka model the configured-controls lane installs was gone and cannot be fetched again (its public address now serves different bytes).
- **`61ddd7c` (#3567, the registration fix), requested at 08:00Z: activated, then blocked at 08:44Z.** The release tool switched to the new code and then refused on `controls_autoprovision_asset_invalid`. The host was left half-switched: new code active, the intake service on the old process, no completed release record. Its record shows no provider change and no spend.
- **Repair: #3569 (`9277502`), merged 10:39Z, deployed 11:00Z, outside the window on the owner's standing word (release whenever a change has passed review).** The rule is the doctrine's own: a missing old input holds only its own scene or lane, by name; it never stops a release, every job, or the spend refresh. The controls lane is recorded `blocked` (`controls_autoprovision_asset_invalid`) and its adoptions are skipped. At 11:01Z scene progression ran to the end for the first time since 05:15Z, naming the scenes it holds. The scene-spend total refreshed to $2,441.63: 139 old holds whose release can no longer be proven are charged at their full cap, which adds $60.80. That total can only be over-counted, and no limit applies to it. An independent reviewer checked the repair on a frozen copy before release, money first.
- **Reference job restarted at 11:03Z on the repaired host** (the owner's earlier word covers it): the held preparation was replayed through the door's selected handoff. Registration, the step that stopped it at 01:43Z, passed at 11:10Z. Activation ran 11:18 to 11:41Z. The launch ran 11:46:42 to 12:41:35Z and ended `blocked` with `scene_configuration_stage_producer_failed:simready_native_import_qualification:1` before any test was bought. No instance was left running and the provider showed zero. Cause, traced the same day: the stage tool's own re-check of the sealed toolchain at the start of stage 5 (`scene_configuration_toolchain_not_read_only`) found that a folder inside the run's copy had become writable during stage 3; the object was never imported, and the check does not name the folder. It is an older fault in our own code, not the morning's clearance and not the object. The fix (name the folder, put the run's copy back to its sealed inventory, flag it, then require the full byte check) is in build. The job's limit ($100) and expiry (2026-11-18) are unchanged. Separately, building this job's simulation has its own cap of $20 from the website's scene sponsorship grant, and the failed attempt still holds $18 of it, so the next paid attempt is refused (`scene_intake_spend_cap_exhausted`) until the owner approves a higher cap.
- **13:17:55Z, `9a4caf5` (#3572): deployed at 13:29:56Z, outside the window on the owner's standing word.** It carried #3570 (the second release under the new frame: the disk check before a paid test, open jobs' runs kept readable, the owner-closed ending, the stage 7 measurements as flags), #3571 and #3572 (seven unreachable modules removed). Before it: nothing launching, running or pending, no instance live. The receipt's `paused_lane_disarm` reads `disarmed`: seven triggers of paused lanes stopped and disabled (the two humanoid team-campaign timers, the team-evaluation runner path, the SAM 3.1 preparation timer and path, the configured-controls progression timer and path), one left as it was because it carries the founder's explicit hold (`blueprint-agent-run-dispatcher.timer`), none failed. The early trial's own timer (`blueprint-beta-policy-screening.timer`) stays armed, so screening still runs every body type, humanoids included. Failed units stayed at 206; the month's counted spend stayed at $164.25 of $200.
- **So that a list cannot be wrong this way again:** the owner-approved deletion tool now reads the host's configuration and the scene registries itself and refuses any housekeeping folder that they still name, or that it cannot rule out because a naming file is unreadable. A privacy deletion is never blocked by a leftover reference: the folder goes and the reference is recorded as pointing at nothing. Replayed against the 2026-11-12 list from the naming files as they were, it refuses all 112 folders.
- **Still the owner's:** whether the configured-controls lane is wanted (its Franka file would have to be rebuilt and its setup re-sealed by hand); retiring the 30 old public development scenes whose inputs are gone; the 2026-11-04 privacy deletion held aside (one site workspace remains; its approval expires on 2026-11-18).

## Deploy on 2026-11-14 (D-08, simplification)

- **Before, 16:24Z (door status and requests):** active release `7b48486` (#3583). No activation hold, no paid-launch lock held, no screening candidate launching, running or preparing, no door request pending. The last deploy had finished at 12:52Z on 2026-11-13.
- **Why it did not go out when the window opened at 15:00Z:** the host still had `blueprint-pipeline-control-plane.timer` installed and enabled, a trigger this repository no longer ships. Every five minutes it ran `live_pipeline_control_plane` (its journal: `status=blocked` on every run), and that module left `main` in #3584, so a release of `main` would have made its service fail on every tick. The door's hold on it was refused at 15:05Z (`hold_unit_guard_missing`). #3590 makes a release stop and disable the triggers the repository no longer ships, before the release switches.
- **16:25:10Z, `7e4f6c6` (#3590), on the owner's word ("deploy when ready"):** requested after main's CI attested the commit at 16:24Z (request `20261114T162510Z-deploy-c650df94`); deployed at 16:43:53Z. It carried #3584, #3585, #3586, #3588, #3589 and #3590: the simplification batches (retired RunPod launch lanes, the allocator reduced to the three live lanes, the old robot-evaluation product line, the one-robot early trial, modules nothing reached, targeted cuts) and the trigger retirement. Triggers were paused for 757 s and the paid-launch gate for 760 s; no paid run was in flight and no provider change was made.
- **What the release turned off (its receipt):** unshipped triggers retired: `blueprint-pipeline-control-plane.timer` (was enabled and active) and `blueprint-capture-reconstruction-dispatcher.timer` and `.path` (were enabled, inactive). Paused lanes disarmed: `blueprint-task-evaluation-policy-canary-dispatcher.path`, `blueprint-task-evaluation-launch-supervisor.timer`, `blueprint-scene-object-discovery.path`, `blueprint-embodiment-preparation.path` and `.timer`, `blueprint-task-evaluation-episode-compilation.path` and `.timer`. Already off: the SAM 3.1 preparation execution triggers, the team evaluation runner and the configured-controls progression triggers. Held by the door, untouched: `blueprint-agent-run-dispatcher.timer`. None failed.
- **After, 16:44Z:** active release `7e4f6c6`, `commit_proven` true, no blockers, no new failed unit (206 historical before and after). The intake, scene progression, launch activation and dispatcher, the robot-free probe runner, beta screening, the spend guard, the off-host reaper heartbeat and the withdrawal deletion were active. The legacy control-plane service last ran at 16:37:54Z, on the previous release, and succeeded; it did not run on the new one.
- **Not checked yet:** no website job has passed through scene configuration on this release. The preflight summary read `preflight_summary_release_mismatch` at 16:44Z: it still belonged to the previous release.
- **Not live:** #3591 (targeted cuts, round 2); it goes out with the next deploy.
- **WebApp:** [#1300](https://github.com/ognjhunt/Blueprint-WebApp/pull/1300) (the robot-team evaluation product line leaves the WebApp) was held until the units above were confirmed stopped, and merged at about 16:46Z.

## Second deploy on 2026-11-14 (outside the D-08 window, on the owner's word)

- **Why outside the window:** the owner said "release now" at about 22:13Z. D-08 batches deploys because a deploy rebuilds a website attempt that is mid-flight and pauses paid launches for about seven minutes. Neither applied: no job was in flight and no GPU instance was live. This was one release on the owner's word, not a standing change to D-08.
- **Before, 22:13Z (door status and requests):** active release `7e4f6c6`. No activation hold, no paid-launch lock held, no door request pending. Screening ledger: nothing launching, pending, preparing, running or awaiting reconciliation; no publication pending; last ledger progress 4.7 days earlier. Spend guard passed with no live instance. 206 historical failed units.
- **22:14:05Z, `efefe8a` (#3596):** requested after main's CI attested the commit (request `20261114T221405Z-deploy-713daf66`); the door found no live scene-configuration activation to hold for; deployed at 22:28:08Z.
- **What this release carries since `7e4f6c6`:** #3591, #3593, #3594 and #3595 (robot-team lanes, humanoid leftovers and the canonical 3DGS lane removed; a smaller scene packet stage built beside the old one and not used) and #3596 (the scene stage's duties in their own unit; the early trial drains).
- **After, 22:29Z:** active release `efefe8a`, `commit_proven` true, no blockers, no new failed unit (206 before and after), spend guard passed, no live instance. All 14 retired triggers read off in the receipt.
- **The new unit:** `blueprint-scene-stage-maintenance.timer` is active. Its first run (22:28:06Z) took 12 s and 57 MB, delivered one hold update that the WebApp acknowledged (a hold released for a job whose scripted check had passed), and ran the success-rule confirmation exchange with nothing to ask.
- **The early trial in drain:** its first tick on this release (22:31:57Z, after the spend guard's run it is ordered behind) started nothing and took 18 s of wall time, 17 s of CPU and 34 MB. On the previous release a tick took about 3 minutes of CPU and up to 884 MB.
- **Not checked:** no website job has passed through scene configuration, the scene packet or the scripted check on this release. The operator door lists the new unit only after a door upgrade.

## Deploy on 2026-11-15 at 03:28Z (outside the D-08 window, on the owner's word)

- **Why outside the window:** the owner approved it at about 22:45Z on 2026-11-14 ("yes", to releasing the commit that merged #3597 that night, after the same reading of the host). No job was in flight and no GPU instance was live, so the two costs D-08 guards against did not apply. One release on the owner's word, not a standing change to D-08.
- **Before, 03:28Z (door status and requests):** active release `efefe8a`. No activation hold, no paid-launch lock held, no door request pending. Screening ledger: nothing launching, pending, preparing, running or awaiting reconciliation; no publication pending. Spend guard passed with no live instance. 206 historical failed units.
- **03:28:14Z, `16b596a` (#3597):** requested after main's CI attested the commit at about 03:27Z (request `20261115T032814Z-deploy-91ddc7df`); deployed at 03:40:54Z.
- **What this release carries since `efefe8a`:** #3597 — the early trial's timer retired and its unit files removed; readers we keep moved off trial modules; the scene's appearance read in bounded blocks; door and drawer jobs downloadable.
- **After, 03:41Z:** active release `16b596a`, `commit_proven` true, no blockers, no new failed unit (206 before and after), spend guard passed, no live instance. Receipt: `blueprint-beta-policy-screening.timer` was enabled and active and is now retired (stopped and disabled); the other 14 retired triggers were already off.
- **Still running:** `blueprint-scene-stage-maintenance.timer` (first run on this release at 03:40:51Z, clean, nothing to deliver), the intake, scene progression, the scripted check's runner, the Atlas preview timer, withdrawal deletion and the spend guard.
- **Not checked:** no website job has passed through scene configuration, the scene packet or the scripted check on this release.

## Deploy on 2026-11-20 in the D-08 window (`cbff06b`)

- **Late in the window:** the deploy was planned for 15:02Z. The cloud session's worker restarted three times between 14:10Z and 17:20Z, so it was requested at 17:24Z instead. The window had opened at 15:00Z, and nothing had deployed since `03dcd29` at 03:09Z, so this is the day's one window deploy.
- **Before, 17:22Z (door status and requests):**
  - active release `03dcd29`, `commit_proven` true;
  - no deploy unit, no activation hold, no paid-launch lock held, and the door queue empty (0 parked, pending or processing);
  - November counted spend $284.80 of the $400 limit, nothing held.
- **Which commit:** main's head `cbff06b` (#3678). Its "SBOM, license, and provenance contract" job attested it. The same run's nightly full lane was red on two tests that also fail on `03dcd29`, so they are older than this release. [#3679](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3679) fixes them; it changes only tests, merged after the request, and is not in this release.
- **17:24:20Z, `cbff06b`:** request `20261120T172420Z-deploy-8c098468`; deployed at 17:49:07Z.
- **What the release carries since `03dcd29`:**
  - #3666: the Atlas retry review accepts a remainder lowered by the job cap, which unparks the drawer job;
  - #3667: stall pages only for scheduled Atlas work;
  - #3668: the November limit in the runbooks;
  - #3669: the disk survey re-measures an emptied or refilled folder early;
  - #3670: ARTISAN spend is attributed by provider;
  - #3671: the retired trial snapshot leaves door status;
  - #3672: room-only package tests;
  - #3673: the stall page for a job stopped for input names its own reason;
  - #3674: a World Labs purchase survives workspace retirement;
  - #3676: an open job's scene run is kept by its window;
  - #3677: runbook trigger lists;
  - #3675 and #3678: deploy holds stop reading the trial ledger, and job video is required in the doctrine. #3675 is door code: it is live only after a `door-upgrade`, which has not been requested.
- **After, 17:49Z:**
  - active release `cbff06b`, `commit_proven` true, no blockers;
  - no deploy unit, no lock held, door queue empty;
  - failed units 206 (207 before);
  - receipt: no paused lane disarmed or failed (episode compilation was already off);
  - counted spend $284.85, admission allowed.
- **Drawer test job (`site-itest-917ca852…`):**
  - A fresh `--atlas-status` at 17:49:53Z (request `20261120T174953Z-selected-handoff-c265243a`) returned `atlas_status_returned`. The `selected_handoff_atlas_configuration_invalid` refusal of 03:10Z is gone.
  - The job was `needs_input` (`website_atlas_pose_release_not_admitted`, 0 retries), with $37.30 of the Atlas allowance left under the $40 cap and $2.40 reserved or settled.
  - `--atlas-retry` at 17:50:29Z (request `20261120T175029Z-selected-handoff-532225ff`), against status digest `sha256:1e39edd3…`, returned `atlas_retry_queued` at job revision 3. At 17:51Z the job read `processing`/`queued`.
  - The lamp test job stays parked.
- **Door gap found:** `selected-handoff` derives its operation key from the request body, so repeating `--atlas-status` after a deploy returns the earlier result (here, the 03:09Z refusal) until a new `--operation-key` is passed.

## Deploy on 2026-11-23 in the D-08 window (`8feb4e9`)

- **On the owner's word:** the owner asked for the window deploy on 2026-11-23 ("deploy the Pipeline"). Nothing had deployed since `cbff06b` on 11-20.
- **Before, 14:56Z (door status and requests):**
  - active release `cbff06b`, `commit_proven` true, no blockers;
  - no deploy unit, no activation hold, no paid-launch lock held, and the door queue empty (0 parked, pending or processing);
  - failed units 0;
  - November counted spend $302.03 of the $400 limit, admission allowed. The guard's own forecast says the account reaches the limit on 11-30.
- **Which commit:** main's head `8feb4e9` (#3700). Every check on it was green or skipped at 07:00Z, and the door's attestation gate accepted it.
- **15:00:09Z, `8feb4e9`:** request `20261123T150009Z-deploy-556fb13c`; deployed at 15:11:35Z (receipt `iteration_8feb4e96112b_door.json`).
- **What the release carries since `cbff06b`:**
  - #3685: companies get a job's sound-free video minutes after the upload hand-off, not after paid preparation;
  - #3686: a job's room ships to companies, flagged, while its object is still being built;
  - #3689: a blocked launch whose run folder was moved off the host settles its hold from the records that were kept;
  - #3690 and #3691: a fit or facing stop found after the room was built, and a preparation blocker that is no wall, ship the room flagged instead of asking the site to film again or waiting for the window's last two hours;
  - #3692: a provider key or billing refusal waits as an outage, and parked room builds retry by themselves;
  - #3684 and #3695: face blur follows one rule (unblurred only for a Privacy version on or after 2026-11-17.1), so a new Privacy version needs no Pipeline change;
  - #3698: recording statement `2026-11-23.v6` (the job's city and state are shared) is accepted. The website began recording it after this deploy (WebApp #1410);
  - #3693: a missing state backup warns, unit failures post once per cause, and disk-usage findings stop posting;
  - #3694: the episode-compilation lane no longer runs on the host;
  - #3696: two month pages above the account limit, the screening site limit and the Pipeline's own sharing list are removed;
  - #3699 and #3700: the door commands that confirmed success thresholds and extended a job's work window are removed;
  - #3687 and #3688: seven modules nothing runs and one retired console script are removed;
  - #3679, #3681, #3682, #3683 and #3697: tests, the repeated selected-handoff reading, doctrine, the simulation README's wording and test routing.
- **Door code not live yet:** the door changes in #3693, #3699 and #3700 reach the host only with a root `door-upgrade`, which has not been requested. Until then the installed door still accepts `confirm-owner-success-contract` and `extend-scene-execution-window`, and either would fail, because the release no longer has the code they call.
- **After, 15:11:58Z:**
  - active release `8feb4e9`, `commit_proven` true, no blockers;
  - no deploy unit, no hold, door queue empty;
  - receipt: no paused lane disarmed, failed or held;
  - failed units 1: `blueprint-gpu-spend-guard.service`. Its journal shows the run ending with status 2 after `runpod pod query failed`, at 15:08Z and again at 15:11Z. That is the retired RunPod key, not this release: the guard has been blocked on `runpod_inventory_query_failed` since 11-13, and the owner deletes the key on the host;
  - counted spend $302.04, admission allowed, 0 live instances.

## Deploy on 2026-11-26 outside the D-08 window, for privacy (`e8602a0`)

- **On the owner's word, for privacy:** the owner asked to merge #3759 and #3760 and deploy the withdrawal fix. D-08 allows a privacy fix outside the window. The request names it in its operation key, `privacy:withdrawal-plan-timeout:pr3759`.
- **Before, 19:40Z and 19:56Z (door status and requests):**
  - active release `ffa1e34`, `commit_proven` true, no blockers;
  - no deploy unit, no activation hold, no paid-launch lock held, and the door queue empty;
  - last deploy at 08:30Z (`20261126T083034Z-deploy-795c6a63`);
  - November counted spend $350.24 of the $400 limit, admission allowed.
- **Which commit:** `e8602a0` (#3759), not main's head `7214711` (#3760). #3760 is not a privacy fix, so it ships with the next window deploy. Main CI's "SBOM, license, and provenance contract" job attested `e8602a0` (run 45885314418).
- **19:56:16Z, `e8602a0`:** request `20261126T195616Z-deploy-50639c37`; deployed by 20:10Z (receipt `iteration_e8602a0655ee_door.json`).
- **What the release carries since `ffa1e34`:**
  - #3759: the withdrawal plan keeps what each run's records name, in `run-scan-cache/` under the withdrawal report root, and reads again only the runs that changed. The hourly pass reads for at most 25 minutes and keeps at least one new run; the site is then `scanning`, not failed.
  - Before it, the only withdrawal ever recorded (`site-capture-ceba4511…`) was killed at the unit's 45-minute start timeout on all four tries: 11-25 at 03:11Z, 05:58Z and 11:55Z, and 11-26 from 14:34Z to 15:19Z. Each plan read at least 9 GiB of run records, mostly the retired early trial's policy canaries.
- **After, 20:10:56Z:**
  - active release `e8602a0`, `commit_proven` true, no blockers;
  - the intake service reports the same commit;
  - no deploy unit, door queue empty;
  - receipt: no paused lane disarmed, failed or held;
  - failed units 1: `blueprint-gpu-spend-guard.service`. That is the retired RunPod key, as since 11-13;
  - counted spend $350.29, admission allowed.
- **The withdrawal:**
  - Its state from the old release is still `failed` (4 failures, `interrupted_while_planning`). Its 24-hour backoff makes the next attempt 2026-11-27 16:21Z, the first on this release. No door request kind brings it forward. It is inside the 30 days the privacy policy promises: the Pipeline acknowledged it on 11-25.
  - `door status` `website_withdrawal_deletion.approval_status` reads `absent`. Deletion waits for the owner's standing approval at `/etc/blueprint/website-withdrawal-deletion-approval.json`, which the owner installs by hand as root.
- **Next window:** `7214711` (#3760) ships with the next window deploy. A source-geometry view with no valid depth is left out and named, which unsticks the `austin-apartment-floors` test job.

## The owner's approval for withdrawal deletion ships with the release (2026-11-26)

- **Owner decision, 2026-11-26 about 20:15Z:** "i approve - lets fix this for now and future", on a readiness check's finding that the one withdrawal on the host had deleted nothing and that the approval file was absent.
- **What changed:** the approval is a committed file, `config/website_withdrawal_deletion_standing_approval.v1.json` (cool-off 72 hours, no expiry, no `garbage_collection_policy_class`). The hourly pass reads it when the host has no file of its own at `/etc/blueprint/website-withdrawal-deletion-approval.json`; a file there is read instead whenever it exists, so an expired one still stops deletion at once. Nobody installs anything by hand, and a rebuilt host has the approval. Runbook: `docs/runbooks/beta-operations.md` section 8.
- **The withdrawal (`site-capture-ceba4511…`):** acknowledged 2026-11-25 02:25Z, so its cool-off ends 2026-11-28 02:25Z. Its next plan is 2026-11-27 16:21Z (the 24-hour backoff from the old release). The first pass after both applies it. Not yet proven: no apply has run on the host.
- **Still open for a complete deletion:** `BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_BUCKET` is not known to be set on the host. Without it the source bucket prefix stays and the receipt names it under `remaining`. Read the first receipt before changing that.

## The withdrawal plan no longer waits on offloaded runs older than the site (2026-11-27)

- **Found by an offline proof on 2026-11-27:** the hourly pass never reads offloaded archives, so a pointer-only run whose sealed pointer names no site was always `unresolved` (`website_withdrawal_deletion_offloaded_run_binding_undetermined`). With any such row the pass never applies. The host has 144 readable pointers of that kind. So the one withdrawal (`site-capture-ceba4511…`) would have stayed `unresolved`, planned again every 6 hours, until the overdue page on 12-16 and past the 30-day promise on 12-25.
- **Read through the door (read-only) on 2026-11-27:** the newest readable no-site pointer says it was offloaded at 2026-11-23 01:22:43Z. The site's earliest record is 15:22:49Z that day (the oldest file time under the site; the job ledger's `started_at` is 15:22:51Z). That is about 14 hours later. There is no workspace retirement receipt for the site.
- **What changed:**
  - a pointer-only run that names no site is cleared when its sealed evidence-offload pointer says it left the host more than 6 hours before the site's earliest record there. That record is the earlier of the listener's job ledger times and every file time under the site. Equal times, a missing or odd time, another pointer kind, a leftover, an unreadable ledger or a retired workspace keep the run undetermined;
  - the rule only takes rows off the unresolved list. A cleared run, its pointer and its archive stay. The plan and the receipt list each one with its reason and both times;
  - the first plan seals the site's earliest record in the withdrawal journal, so a plan after the apply, when the ledger is gone, still has it;
  - an apply left `incomplete` only for want of the source bucket is not applied again until the bucket is named. Before, it wrote a second receipt 6 hours later and from the third try failed every hour on the write-once receipt (`lifecycle_artifact_conflict`), without ever reaching the failing alert. Now there is one receipt, and the state and `summary.json` carry `owner_action`;
  - the drill's world has an unrelated older run, and the drill fails unless it is cleared and left untouched.
- **Tests:** a host-shaped plan resolves; the hourly pass plans, waits out a 72-hour cool-off, applies and keeps the older runs; each unsafe case stays undetermined; the source bucket case writes one receipt and finishes once the bucket is set. Runbook: `docs/runbooks/beta-operations.md` section 8, "Offloaded runs older than the site".
- **Not proven, and still open:**
  - not deployed. Until it is, the plan due after 2026-11-27 16:21Z ends `unresolved`.
  - The door could not open 74 other pointer-only runs (`open_failed`). The door reads as `blueprint`, as the unit does. If the unit cannot read them either, the plan stays `unresolved` on `website_withdrawal_deletion_record_unreadable` until the owner gives them their run root's owner and group. Their file times are not used.
  - Whether the host sets `BLUEPRINT_WEBSITE_WITHDRAWAL_SOURCE_BUCKET`, and whether the unit has Google Cloud Storage credentials, is not known. Without the bucket the receipt is `incomplete` and the site pages as `website_withdrawal_deletion_unresolved` after 72 hours. With the bucket but no credentials every pass fails and backs off.
- **2026-11-27, review (not deployed, not pushed):** a review found one unsafe case and one older alerting defect.
  - Unsafe: a site whose workspace was retired and then made again by a later delivery. The retention code moves the old receipt aside, so the rule read the new ledger's late start and cleared the run that held the first life's footage. Narrowed: a receipt moved aside or a receipt temporary (`.<site>.retired.v1.json.*`), or a job ledger row with `source: scene_retirement_receipt`, now counts as a retired workspace, and nothing is cleared. A restored workspace leaves the same trace, so its runs stay undetermined too. The rule only became narrower.
  - Alerting: each clean plan set the failure count to 0 before the apply, so an apply failing on every pass never paged as failing, only as overdue at 21 days. Now a failed apply counts, and a failed pass keeps the time the site has been blocked.
  - Corrected: the pointer's time is the clean-up tick's start, not the moment of archiving. The 6-hour margin holds because the clean-up unit stops a tick at 3 hours. A plan writes `site_earliest_record.json` once; it is not read-only.
  - The rule never clears a run offloaded after the site came. Any such run whose pointer names no site makes the plan `unresolved` again. Runbook section 8 lists the owner's steps before the first apply: the 74 unreadable pointers, the source bucket before the apply, and reading the first plan before the cool-off ends.
- **2026-11-27, second review (not deployed, not pushed):** two older gaps, each closed by a stop-gap that only does less. A retirement receipt moved aside named a workspace archive the plan never listed, so an apply could leave it unmentioned; the plan is now `unresolved` on `website_withdrawal_deletion_moved_aside_retirement_receipt`, and deleting that archive is still owed. Retention could retire a withdrawn site's workspace with its tombstone, hiding the withdrawal from the pass; it now never retires a workspace with a tombstone (`withdrawal_tombstone_present`). The tracker's withdrawal has no retirement receipt on the host (read 2026-11-27), so neither gap has touched it.

## The host's state backup needs no hand-installed secret (2026-11-26)

- **Owner decision, 2026-11-26:** on the readiness check's finding that the control plane's state had no backup, "i approve - lets fix this for now and future". Asked how, the owner chose a key pair made in that session and the B2 bucket the host already uses.
- **Before:** the backup existed in code since 11-11 and never ran. It waited on six files the owner had to install as root under `/etc/blueprint/control-plane-backup/` (a dedicated bucket, its key and an encryption key). None was installed; `door status` showed `control_plane_backup_not_configured` on every tick.
- **What changed:**
  - each generation is sealed with its own key, and that key is sealed to the owner's public key, `config/control_plane_state_backup_recipient.v1.json` (RSA-4096, OAEP-SHA256; fingerprint `sha256:0cc6f1c5…e956b8`). The host holds no backup secret and cannot read a backup;
  - the bytes go under `control-plane-state/generations/` in the artifact store's bucket, through the files already in `/etc/blueprint/provider-secrets/`;
  - a restore needs the owner's private key (`BLUEPRINT_CONTROL_PLANE_BACKUP_PRIVATE_KEY_FILE`). The rebuild script reads it from `--secrets-from` and never installs it; it cannot be waived.
- **The private key:** handed to the owner as a file on 2026-11-26. It is in no repository and on no host.
- **Not proven:** no backup has run on the host yet, so it is not known that the artifact store's key may list and delete object versions under the new prefix, or what lifecycle rules the bucket has. No restore, drill or rebuild has run. Runbook: the last section of `docs/runbooks/beta-operations.md`.
- **Deploys on 2026-11-26 outside the D-08 window, for privacy:** `adcf33b` ([#3762](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3762), the standing approval for withdrawal deletion ships with the release). It also carries `7214711` (#3760).
- **Deployed 2026-11-26:** `adcf33b` by 22:59Z and `2d9de22` ([#3763](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3763)) by 23:26Z; each `commit_proven`, no blockers.
- **First run on the host, 23:33Z to 23:43Z (`g-20261126T233326415149Z-9164810d`):** `incomplete`, `control_plane_backup_time_bound_reached`, after 34,010 files and 3.33 GB of records in 4.5 CPU minutes. The state is far larger than the design assumed, and the stream was packed at gzip level 9.
  - Proven by that run: the artifact store's key writes, lists and deletes object versions under `control-plane-state/generations/`. Its uploaded parts were deleted and the ledger reads `deleted`.
  - `latest.json` was private to root, so `door cat` refused it and the per-root sizes could not be read.
  - The timer was stopped through the door (`20261126T234614Z-unit-56528866`) until the fix is live; a door hold on it is refused (`hold_unit_profile_refused`).
- **Fix:** gzip level 1 (about five times the records per CPU second), the run's reports readable like the ledger, the timer hourly instead of every 15 minutes, and the stale page at three hours. Each run reads and uploads all of the state, so the cadence is what CPU, outbound transfer and the bucket pay for. The full size is not known until a run completes.
- **Second run, 2026-11-27 00:43Z to 00:55Z on `f7d9d80` ([#3764](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3764)):** `incomplete` again at the time bound, after 51,090 files and 5.19 GB. Its report, now readable, names the cause: 5.16 GB and 48,141 files of that were under `gpu_spend_guard/`, still unfinished. `billing-audit/` there holds 72,235 folders of raw provider billing responses, about 1.4 MB each, and `metered-call-events/` 31,655 folders of the reconciler's call log.
- **Fix:** those two folders are left out of the backup and counted in each report. The spend ledger, the admission lock, the billing export and the daily snapshot beside them stay in. A lost host loses that history of raw provider responses; the next reconciler run refetches what admission needs.
- **Third run, 01:22Z to 01:32Z on `df641f5` ([#3765](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3765)):** the exclusion held (`gpu_spend_guard` 37 files, 14.5 MB) and the run walked 54 roots, but it was `incomplete` at the time bound once more: 100,641 files and only 496 MB, in 4.9 CPU minutes. The limit was now the number of small files (61,871 under `sam31-preparation-executions`, 25,292 under `completed-replay-cache-retention`), at about 3 ms of CPU each.
- **Fix:** `classify_path`, which the backup asks about every file, compared the path with all 145 storage roots and split each root's path again on every call. It now keeps the answer per directory. Measured on 12,000 record files: 0.58 ms of CPU a file before, 0.105 ms after. A test compares it with the plain rule on over 500 paths.
- **Fourth run, 02:08Z to 02:19Z on `439ebdb` ([#3766](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3766)):** 189,689 files in the same ten minutes and 3.2 CPU minutes, and `incomplete` at the time bound again. 149,169 of those files were under `sam31-preparation-executions/`: its queue holds 486 records, and `watchdog-cgroup-cleanup/` beside them holds 148,683 one-line sweep receipts, the last written 2026-11-12.
- **Fix:** that folder is left out and counted, and a run's time bound is 20 minutes (the unit's start timeout 30). With it and `billing-audit/` left out, the roots walked so far hold about 40,000 files and 0.5 GB.
- **First complete backup, 2026-11-27 02:56:52Z to 03:00:54Z on `b22546f` ([#3767](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3767)):** `g-20261127T025654406120Z-9e7008ad`, `complete` and `sealed` in the ledger.
  - 75 roots, 72,944 files, 1.01 GB before packing, 23 parts, in four minutes and 1.7 CPU minutes.
  - Sealed to `sha256:0cc6f1c5…e956b8`, the owner's public key.
  - Retention ran and found nothing older to delete; no withdrawal purge was pending.
  - Largest roots: `beta-policy-screening-work` 313 MB (15,189 records; 16,347 files that are not records left out), `scene-project-spend` 211 MB, `task-evaluation-configured-controls` 82 MB, `task-evaluation-scene-intents` 81 MB. Most files: `completed-replay-cache-retention`, 25,292.
  - The unit's failed state cleared and the timer is armed hourly.
- **Alerts this work raised:** the unit failed four times (23:43Z, 00:55Z, 01:32Z, 02:19Z), each reported by the failure notifier, and `control_plane_backup_stale` was in the capacity summary of 02:56:58Z, three hours after the first attempt and four minutes before the first complete run ended. The timer was stopped through the door between runs so that it did not fail on its own schedule.
- **Deploys on 2026-11-27 for this, outside the D-08 window (each `commit_proven`, no blockers):** `f7d9d80` by 00:30Z, `df641f5` by 01:22Z, `439ebdb` by 02:08Z, `b22546f` by 02:56Z. No paid launch lock was held and the door queue was empty before each.
- **Still not done:** no restore has run. The drill needs the owner's private key (runbook, last section). At one run an hour and seven days kept, the bucket holds about 168 generations.

## Deploy on 2026-11-28 in the D-08 window (`3352b21`)

- **On the owner's word:** the owner approved putting the deployment-offer release live on 2026-11-28. The website change ([WebApp #1469](https://github.com/ognjhunt/Blueprint-WebApp/pull/1469)) sets `simulation_on_request` on new jobs, so this release went first. Nothing had deployed in the window that opened at 15:00Z; the last deploy was `d8cff46` at 00:54Z.
- **Before, 21:12Z (door status):**
  - active release `d8cff46`, `commit_proven` true, no blockers;
  - no deploy unit, no activation hold, none of the 7 paid-launch locks held, and the door queue empty (0 parked, pending or processing);
  - launch activations and leases processing: 0; live GPU instances: 0 at Vast, DigitalOcean and GCP;
  - failed units 1: `blueprint-gpu-spend-guard.service`. It was already failed at 19:58Z, before this work. Its RunPod inventory query fails, so provider-zero is unverified for RunPod. Not caused by this release and not fixed by it;
  - November counted spend $355.46 of the $400 limit, admission allowed.
- **Which commit:** main's head `3352b21` ([#3776](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3776)). CI on it finished green at 21:10Z.
- **21:12:27Z, `3352b21`:** request `20261128T211227Z-deploy-eb3bc1a6`, operation key `d08-window:simulation-on-request:pr3776`; receipt `iteration_3352b21668fa_door.json` written at 21:24:12Z.
- **After, 21:24Z:** active release `3352b21`, `commit_proven` true, no blockers, queue empty, no lock held. Failed units: still only the spend guard.
- **What the release carries since `d8cff46`:** #3776 only. A website job whose sealed task context carries `simulation_on_request` ends its preparation waiting for a company's request, and a signed route records that request; every existing job builds as before. The doctrine fragment says "deployment offer".
- **Then:** WebApp #1469 was merged at about 21:26Z, after this release was active.
- **Not done here:** the installed operator door has not had its upgrade, so `test-job --simulation on_request` is not accepted yet.

## Deploy on 2026-11-30 in the D-08 window (`b3eee9b`)

- **Why now:** the daily window opened at 15:00Z and `main` held six pull requests the host did not run. Nothing else had deployed in the window; the last deploy was `3352b21` on 2026-11-28 at 21:24Z.
- **Before, 15:03Z (door status):**
  - active release `3352b21`;
  - no deploy unit, no activation hold, none of the 7 paid-launch locks held, and the door queue empty (0 parked, pending or processing);
  - failed units 1: `blueprint-gpu-spend-guard.service`, already failed on 2026-11-28. Not caused by this release and not fixed by it;
  - November counted spend $363.55 of the $400 limit, admission allowed;
  - withdrawal deletion: approval `valid`, 1 withdrawal, waiting.
- **Which commit:** main's head `b3eee9b` ([#3718](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3718)). CI on it finished green at 15:01:51Z (run 46440090689; "SBOM, license, and provenance contract" at 15:01:50Z).
- **15:04:12Z, `b3eee9b`:** request `20261130T150412Z-deploy-60ca04f2`, operation key `d08-window:2026-11-30:b3eee9b`; receipt `iteration_b3eee9b22130_door.json`, finished at 15:16:00Z.
- **After, 15:16Z:** active release `b3eee9b`, queue empty, no lock held, no deploy unit. Failed units: still only the spend guard. Counted spend unchanged.
- **What the release carries since `3352b21`:**
  - [#3779](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3779): recording statement `2026-11-30.v8` is accepted as a sharing statement, exactly as v6. The WebApp keeps v8 switched off until this is on the host; it is now.
  - [#3778](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3778): doctrine text only.
  - [#3719](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3719): an image edit, an image repair plan or an object research the provider refuses without billing is settled at $0 and asked again by the job's own retries; a research run refused after an answered turn keeps its full hold.
  - [#3717](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3717): a room shipped without a measured scale is asked its scale again once per release, and a measured room replaces it for companies by itself while the job's grant is live. A job waiting for a company's request is never asked or replayed.
  - [#3720](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3720): the README of a room whose scale was not measured calls its sizes relative, not estimates in metres. Unscaled room packages already delivered get a new revision and are built once more; measured packages keep theirs.
  - [#3718](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3718): CI only.
- **Spends by itself after this release:** one paid scale review per ready room whose review ended as `atlas_scene_planner_output_invalid`, once per release, only while the job's window and grant are live, under the Atlas step's admissions and the job's $40 cap (#3717). Nothing else new.
- **Not done here:** the WebApp's v8 switch is another session's change. The installed operator door has not had its upgrade.

## Deploy on 2026-12-01 at 01:24Z (outside the D-08 window, on the owner's word), the door upgrade and a production test job

- **Why outside the window:** the owner asked for it at once on 2026-12-01 ("do all this NOW...dont wait"), before the 15:00Z window, as one step of the launch checks. One release on the owner's word, not a standing change to D-08.
- **Before, 01:22Z (door status):**
  - active release `b3eee9b`, deployed 2026-11-30 at 15:15Z;
  - door queue empty (0 parked, pending or processing), no activation hold, none of the paid-launch locks held;
  - failed units 1: `blueprint-gpu-spend-guard.service`, as before, not caused or fixed by this release;
  - December counted spend $0, admission allowed.
- **Which commit:** main's head `b558c90` ([#3782](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3782)), attested by main CI (26 checks passed, 5 skipped).
- **01:24:18Z, `b558c90`:** request `20261201T012418Z-deploy-65811b66`, operation key `owner-now-20261201-b558c90-full`; receipt `iteration_b558c905fe15_door.json`, deployed. An earlier request with the short commit id was refused `commit_invalid` and did nothing.
- **After:** active release `b558c90`. Failed units: still only the spend guard.
- **What the release carries since `b3eee9b`:**
  - [#3781](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3781): a job's description of up to 5,000 characters reaches the build plan (it read 4,000), and the doctrine says "description", not "sentence".
  - [#3782](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3782): doctrine text only (up to three standing deployment offers, one per kind of job; the packet tells whether a site visit is worth making).
- **The installed door upgraded, 01:48:40Z:** `upgrade-door b558c90` (request `20261201T014840Z-door-upgrade-cf87a1bf`), finished with success. Before it, a test job with `--simulation on_request` was refused `test_job_fields_invalid`: the installed door predated the option.
- **A production test job, 01:49Z (owner-approved: "a small, controlled test in production"):**
  - `itest-0f79ebe0dae2f740467f8f0381c66de9668009a9`, label `launch-smoke-truck-unload`, footage `pexels-37546341`, `--simulation on_request`.
  - Its preparation reached `awaiting_simulation_request`, as a site's job does before a company asks, at $0 on the host.
  - Through the door's `test-company`:
    - `ensure`: the test company exists;
    - `send`: the new-job email was sent 01:51:22Z;
    - `page`: the job brief ran on the real model in about 10 s and titled the job "Unload and palletize sealed cartons"; the facts came from the description and the video;
    - `answer interested`: the site's "company answered" email was sent 01:52:22Z;
    - `accept`: the introduction was made at 01:52:35Z, and both introduction emails were sent at 01:53:23Z, the company's first.
  - Every email went only to the internal test inbox. The provider accepted each; inbox placement is for the inbox's owner to see.
- **Not done here:** no simulation was asked for, so the paid simulation path did not run.

## Deploy on 2026-12-05 (15:00 UTC window, D-08), withdrawal deletion can finish

- **Why:** one withdrawn site's deletion ran on 2026-11-28 and deleted every covered copy, but its receipt stayed `incomplete` and its hourly plan `unresolved`. A privacy fix, deployed in the normal window on the owner's word (2026-12-04: a fix with tests, and #3774 in a normal daily window).
- **Before, 15:02Z (door status):** active release `9ca8127`, door queue empty, no activation hold, none of the paid-launch locks held, no failed units; withdrawal deletion: 1 unresolved (`website_withdrawal_deletion_unresolved`).
- **Which commit:** main's head `763a404`. The owner merged [#3774](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3774) and [#3787](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3787) on 2026-12-05 at 00:47Z; main's CI finished green on `763a404`, the supply-chain contract included.
- **15:03:02Z, `763a404`:** request `20261205T150302Z-deploy-0e0c3247`; receipt `iteration_763a404e7258_door.json`, deployed, finished 15:14:08Z. No activation hold was live.
- **After, 15:14Z:** active release `763a404`, no failed units, no paid-launch lock held.
- **What the release carries since `9ca8127`:**
  - #3787: what kept the receipt open, none of it a copy of the site. Two offloaded launch runs name another site in their retained launch receipt (`scene_identity`), a form the plan did not read. Scene preparation staging keeps its records under their digests with no suffix, so the ownership index read nothing in 139 entries. One root never finished indexing for a dangling top-level link. The plan now reads that form; the index reads those records, lists a dangling link without blocking, and rules out an entry naming no site only when its directories, its files and its name's stamp are all more than 6 hours older than the site's earliest record. A site's own staging entry is now found and deleted.
  - #3774: a new offload pointer is readable to the service group, and the clean-up unit repairs older ones.
  - #3785, #3786: docs only.
- **Deletes by itself after this release:** the hourly withdrawal pass, under the standing approval, as before. New: an indexed-root entry whose records name only the withdrawn site. For the one waiting withdrawal none is expected.
- **Spends by itself after this release:** nothing new.
- **Next:** the run-scan cache and the ownership index both read again after the reader change, so the site is `scanning` for a few hourly passes before its next plan and receipt.

## Deploy on 2026-12-02 at 19:35Z (outside the D-08 window, money fix), the spend guard

- **Why outside the window:** a money fix (D-08 exception), on the owner's word ("open the pipeline PR and deploy it"). The GPU spend guard had exited 2 on every run since 2026-11-13 because the retired RunPod key's inventory query fails, so `blueprint-gpu-spend-guard.service` stayed a failed unit and a new failure of a live provider (a Vast query, a failed reap, the fleet cap) could not page.
- **Before, 18:54Z and 19:34Z (door status):**
  - active release `b558c90`, door queue empty, no activation hold, no deploy unit, none of the paid-launch locks held, 0 live GPU instances;
  - spend guard `blocked`, `["runpod_inventory_query_failed"]`, provider-zero unverified on `runpod` only; paid admission open;
  - withdrawal deletion: 1 unresolved (`website_withdrawal_deletion_unresolved`), unchanged by this release;
  - December counted spend $3.88 of $300.
- **Which commit:** main's head `9ca8127` ([#3784](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3784)). A GitHub Actions outage (16:26Z incident) held the pull request's checks; the owner merged it at 19:12Z, and main's CI then finished green on `9ca8127` (CI, CodeQL, Python Compatibility).
- **19:34:58Z, `9ca8127`:** request `20261202T193458Z-deploy-7b77c1b0`, operation key `money-fix:spend-guard-retired-provider:pr3784`; receipt `iteration_9ca8127a60fa_door.json`, deployed, finished 19:46:21Z.
- **After, 19:48:44Z (first guard run on the release):** guard `passed`, no blockers; provider-zero `verified` over Vast, DigitalOcean and GCP, with `runpod` and `aws` excluded as retired; the RunPod row reads `required: false`, `credential_present: true`, `status: failed`, `row_count: null`, `reason: runpod_provider_retired_inventory_query_failed`. Failed units: none. Paid admission open, 0 live instances.
- **What the release carries since `b558c90`:** #3784 only. A retired provider whose key exists but whose query fails is recorded as retired and not required, like a missing key; a key whose query succeeds is unchanged (required, its orphans reaped, a live pod keeps admission closed). Readers that need RunPod's absence proven still match only the keyless row.
- **Spends by itself after this release:** nothing new.
- **Owner step, unchanged:** close the RunPod account and delete the key file (`runpod_api_key`); the row then reads `runpod_provider_retired_credential_absent`.

## Metering and retry rollout on 2026-11-20

- **WebApp.** The site's journey changes ([WebApp #1330](https://github.com/ognjhunt/Blueprint-WebApp/pull/1330)) and named overhead with Gemini settlements ([WebApp #1331](https://github.com/ognjhunt/Blueprint-WebApp/pull/1331)) are live: `version.json` read `285edc01d172942e92f45beb496669c5bc8e3ca2` at about 02:46Z.
- **Pipeline.** The host ran `5c91221acad4733df26bbe604302d3f528195d95` with no deploy units, no held paid locks and an empty door queue. Request `20261120T024545Z-deploy-cdbc5001` deployed `03dcd29c6eb48f50f6e418d1ccc1cb6a35b5c427` under D-08's money-fix exception: the month's spend stood at $280.13 of the $300 account limit, and the owner had set $400 for November. `door status` at 03:09Z showed `03dcd29` active, `commit_proven: true` and no blockers, and the installed limit file carries `"2026-11": "400"`. The release also carries the release-switch self-retry, the disk-cleanup fixes and per-job metering. [Pipeline #3664](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3664) · [Pipeline #3665](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3665)
- **Found after release.** Reopening the parked drawer test job (`site-itest-917ca852…`) stopped at its read-only status: `selected_handoff_atlas_configuration_invalid`. Since the $40 cap, the WebApp reports the Atlas allowance's remainder never above what the job has left, and the recovery check still demanded exact equality with the allowance alone. The fix goes out in the 15:00Z window; the job stays parked until then, and the lamp job stays parked.

## Simplification rollout on 2026-11-19

- **WebApp.** At 22:43:37Z Render verified the website and worker both live at `42187f7bcc758e3e4f07d3f9146c15f01640e10f`. The public version, liveness, readiness, worker heartbeat, and outbox checks passed. [WebApp #1325](https://github.com/ognjhunt/Blueprint-WebApp/pull/1325) · [Render verification](https://github.com/ognjhunt/Blueprint-WebApp/actions/runs/44630947834)
- **Pipeline.** The host was running `1e6283d28d51aa3c3b937b4b5c9ccbc9dc2eb321` with clear deploy and work queues. Main CI attested `5c91221acad4733df26bbe604302d3f528195d95`. The 23:04:26Z request `20261119T230426Z-deploy-4477e4ef` used D-08's money-fix exception to enforce the job spending cap. The normal activation check cleared the deploy, and the host verified the target commit at 23:16:44Z. The release includes the website's single packet delivery path and the spend cap. [Pipeline #3661](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3661) · [Pipeline #3660](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3660) · [Main CI and attestation](https://github.com/ognjhunt/BlueprintCapturePipeline/actions/runs/44629973077)
- **Spending and delivery.** Full 3D objects are the default. The $40 job cap applies to Pipeline preparation and simulation alongside the $300 monthly account cap. WebApp first-look and brief-reading calls are outside the job cap. A capped job keeps its usable scene and records `spending_cap_reached`.
- **Operator Door and host health.** Request `20261119T231704Z-door-upgrade-5f0b51b1` upgraded the door at 23:17:24Z. Authentication and `/healthz` passed, the retired budget extension disappeared from the request list, and Pipeline intake was running. The existing `runpod_inventory_query_failed` spend-guard blocker and critical capacity status were observed after release. The periodic preflight was refreshing its summary for the new release.

## Library-aisle navigation run (2026-11-06)

The next production job, driven by a cloud session: a navigation task, chosen as the forcing case for "any job" (owner direction 2026-11-06). Its 14-step evidence matrix and the task-kind gate inventory live in WebApp `docs/library-aisle-navigation-e2e.md` on the session branch.

- **Clip and rights.** Pexels 854533, "Video Inside A Library", uploaded by Pixabay and dated 2016-10-30.
  - The 4K rendition measured 49,023,833 bytes, sha256 `3f1c177f586ca2b7b29a4c7e1e7bfca52afe159e4aac270408dd5c405c76e1c0`, 17.49 s, 3840×2160, 25 fps, 437 frames.
  - The page's license line reads "License: Free", linked to Pexels' Creative Commons page. It does not print "CC0".
  - Pexels terms §4 say CC0 items are marked "CC0" on the page, and §5 says other items are marked "Pexels License"; this page shows neither marker.
  - Terms §8 forbid data extraction "for all unauthorised purposes, including … machine learning".
  - The owner approved the clip with that evidence. The owner also believes capture-447's clip came from Pexels; if it was under the standard Pexels License, the same §8 question applies to it. Noted, not acted on.
- **Money, owner approval before 14:44Z ("yes i approve everything").** Hard ceiling $115, expected $15–35:
  - Atlas $40. The job's automatic grant is $25 / 32 requests.
  - Upstream $5.
  - Scene $40. Intake set $20; it is raised only when a stage needs it.
  - Preparation attempts 16 → 32, one-shot. Applied at 14:53Z, amendment `sha256:99ab7973…`.
  - Screening $30, the existing site limit.
  - Cloud Run $0.
  - A $30 Vast top-up is the owner's action and is still pending; credit is $7.07 against the $11 floor.
  - Standing approvals reconfirmed: merge when CI is green, deploy within D-08, GPU screening runs up to $4 each, site limit $30.
- **Intake.** Public site, ops email, 14:44–14:51:48Z. Request `capture-5b067498-c8b3-4549-9da9-ded4c391db1f`, capture `walkthrough-capture-5b067498…`, state `processing_ready`, eligibility `unscreened`. The Atlas preview was queued at 14:44:36Z.
  - The site country was entered as "United States". The clip's real filming location is unknown; the form requires a country.
- **Expected stop on today's code.** From reading the code, not from a run: the job buys the Atlas planner review, then holds with `website_task_operation_coverage_unresolved` before any World Labs purchase (`website_early_task_hold.hold_after_review`). The hold keeps the job, and a later deploy reopens it without buying the review again.
- **What the live job did on `9dd4e0dc4`** (JSON and journals read through the door). It stopped twice, and neither stop came from the task kind:
  - **Atlas preview, failed.** One worker tick ran 14:45:29Z to about 15:50Z, and the job records its start time.
    - Review 1 cost $0.079 and proposed frames outside the 29-frame survey.
    - The worker then decoded a 153-frame extended survey as 4K PNGs: about 11 MB and about 30 s per frame, with host load 8.4 on 4 CPUs.
    - Review 2 cost $0.141. Review 3 cost $0.120 and selected 7 frames, then cited an eighth (`decoded-000000300`) as evidence.
    - `proposal_review` failed the job with `atlas_automation_frames_not_selected`. Planner spend: $0.339, settled.
    - Every review read the job correctly: `subject_origin: no_manipulated_subject`, one `navigation` step.
  - **Clean plate (qualification lane), stopped for reconciliation.**
    - Gemini's removal plan found 4 targets (left, right and end shelves, and the floor), with 0 to remove and 0 people.
    - Hosted SAM 3.1 runs one request per target:
      - 15:01Z: target 0 answered.
      - 15:06:57Z: its 1.8 MB response timed out in the mask parser (fixed 300 s).
      - 15:29:14Z: target 1 named the first pass's video upload, and the provider answered HTTP 404.
      - 15:42:20Z: `meta_sam_submission_requires_reconciliation`.
  - The host copy's sha256 equals the source (`3f1c177f…`).
- **Fixes, all general.** Each case in this job is the test, not a special case.
  - #3419 (merged 15:46Z): one predicate scorer, the task compiler, and behaviour measurements.
  - WebApp #1226 (merged): no task-kind gate on spend or team evaluation, and an expired owner row raises no ceiling.
  - #3423 (merged 16:46Z as `02668f5`):
    - route by requirement, and compile a locomotion job from its preserved scene;
    - a hold that names each missing piece (`website_task_runnable_policy_missing`);
    - G2 prompt;
    - G7 ceiling re-read before every paid launch;
    - G4 base height;
    - re-dispatch a SAM prompt the provider refused, and scale the parser's time limit;
    - a review-cited frame becomes an input;
    - Codex review fixes: the launch money check counts the owning queue and the whole ceiling, compiled specs dispatch to the predicate scorer, and a forceless named contact is unscored;
    - the owner's Bandit sign-off and the [51] DeepInfra download fix.
  - Replay before merge (AGENTS.md), on `6429be8`, paying nothing. Inputs were the job's JSON records and this session's own download of the source clip; no frames were copied off the host. The failed Atlas job is retried in the overlay and advances from `queued` into `plan`, with `would_buy: []`. It then stops at `missing_input`, the survey's decoded frame `decoded-000000000.png`. The next planner review is a new attempt, because its inputs now include the cited frames.
  - Why capture-447 did not hit either stop, from its retained records:
    - Its two completed Atlas reviews cited only the 2 frames each selected.
    - Its clip was 1080p (a 5.8 MB upload). SAM answered 76 KB and 232 KB, both parsed within 35 s, and its second prompt went out 28 s after the upload.
    - Here the clip is 4K (a 30.8 MB upload). The first answer was 1.8 MB and decoded to 518 MB, with a peak of 4.6 GB of memory. The second prompt went out 28 min after the upload. The 404 record holds only the status; an expired upload is the likeliest cause.
  - It goes live with the batched deploy (D-08), which the G1 session requests once main's CI attests the merge. After it, the job resumes through `door selected-handoff --atlas-retry`, an operator requeue within its existing allowance.
- **Owner decisions, 16:05Z** ("Bandit OK as recommended", "switch G3", "yes retire the 7", "yes standard - rights are okay"):
  - Bandit: applied in #3423 (above).
  - G3: the arm rule becomes "the object's centre within a tolerance" in a new surface-target schema, so earlier results still score as before (next item).
  - Parked deliveries: see below.
  - Rights: clips under the standard Pexels License are cleared for this work. That covers capture-447's clip and the alternates, Pexels 4294436 (warehouse) and 3773483 (kitchen). The §8 note above is settled by this ruling.
- **G3, owner switched it on 11-06 ("switch G3").** The arm placement success rule was "every corner of the object inside the disc", which forced a disc bigger than the object (capture-447: 76 cm across on a 1.3 m table, partly under the tray's start). It is now "the object's centre ends within the disc's radius". Every website region sealed from now on is `task_evaluation_surface_target.v2` (`success_rule: subject_centre_within_radius`):
  - The disc is a 5 cm tolerance. The owner chose the rule, not the 5 cm: that is the harness default (`WEBSITE_TARGET_TOLERANCE_M`).
  - The disc is kept wholly off the start footprint of the largest admitted replacement (`website_target_reach`).
  - That replacement, centred on the disc at any yaw, must also lie on the surface.
  - A container keeps whole-volume containment.
  - Targets sealed before stay v1 and rescore exactly as before.
  - The WebApp must accept v2 before a Pipeline release emits it (WebApp #1228).
- **Second Bandit packet.** #3422, from another session, lists the 36 expired entries without assessing them. This session's packet assesses all 96. They agree on the gate result.
- **Bandit triage (owner).** Review packet: [`2026-11-06-bandit-triage-review.md`](2026-11-06-bandit-triage-review.md).
  - Verdicts across the 96 entries: 77 keep, 18 tighten, 1 fix now (`wam_compute_providers.py` `_deepinfra_download_file`), 0 orphaned, 0 new MEDIUM or HIGH.
  - The latest allowed expiry for an entry signed today is 2027-02-04.
  - Signed off by the owner at 16:05Z and applied in #3423.
- **Parked deliveries (owner, 11-06: "yes retire the 7").** The 7 parked preparation deliveries are owner test captures from 10-28/29 whose status read cannot succeed since WebApp #1113. The door operation `retire-parked-delivery` retires them once it is deployed and the door is upgraded (`upgrade-door`). It is general: any delivery parked for a day can be retired, with the owner's approval on its record. Nothing is deleted, and a newer revision starts a new delivery.
  - **Done 22:40–22:45Z on the `8dc96be` door** (the G1 session upgraded it at 22:33Z). All 7 were planned first (`planned`), then applied (`retired`), with the approval recorded as "Owner, 2026-11-06 16:05Z session: yes retire the 7".
    - 3 had delivery records parked since 11-02. Their status reads were failing with `website_run_closed_by_owner`, `capture_owner_changed` and `task_context_changed`: 05d7f712, 89d24b73 and cd43cdc3.
    - 4 were orphaned hints whose captures are absent: 36ad8b1d, 6940ee82, 70454ab0 and 8656e744. They were archived under `.website_preparation_pending/retired/`.

## Deploys on 2026-11-06 (library-aisle run)

Two cloud sessions share the `cloud-scene-runs` door token: the G1 session and the library-aisle session.

- `a14db1c2c` (live about 17:18Z; receipt 17:19:40Z; G1 session). It carried #3423 and #3425. The library job was requeued at 17:27Z with `door selected-handoff --atlas-retry` (Atlas revision 4).
  - It passed the planner review: two more reviews, $0.120 and $0.056.
  - Then the World Labs source pose ($0.41).
  - At 18:29Z it failed at the preserved-scene gap review, `atlas_source_gap_capture_identity_invalid`, before any gap purchase. The source pose had also been given the clean plate's 6 task-source frames, which no Atlas survey lists. #3428 fixes it.
- **Owner, 20:52Z: "deploy today".** This is an off-window exception under D-08, to unblock the library job.
- `dfd62ff59` (#3426 on top of #3428): **no attestation.** Its conftest change made main run the full suite. Shard 8 failed `test_pinned_client_imports.py::test_openwam_client_wins_over_a_host_importer_that_ignores_sys_path`, an order-dependent test: an earlier test in the shard had already imported `msgpack`. It is not from #3426. Fixed in #3430 (`9bf92f8`, test only, not yet deployed).
- `8dc96bee0` (22:20:23Z request `20261106T222023Z-deploy-86417da7`, live 22:32:27Z, library-aisle session). main's CI attested it at 22:19Z; it ran only the wide impacted lane.
  - Before the request: no paid-launch lock held, no activation hold, nothing launching, preparing or running, and no door request pending. The last deploy was `a14db1c` at 17:19Z.
  - It carried:
    - #3426: G1 automatic site registration with live consent; G1 copies deleted on withdrawal; the restore's target directory.
    - #3427: G3, the object's centre within a tolerance; the parked-delivery door fixes.
    - #3428: the gap review sees every frame the pose was given; navigation parts A1 and A2.
    - #3429: the G1 whole-body spawn check.
  - After it: `deployed.blockers: []`, `commit_proven: true`. The G1 session then upgrades the door and runs its G1 restore.
- At 22:34Z the library job was requeued again (`--atlas-retry`, status digest `sha256:b8fa16e3…`, Atlas revision 5) within its existing grant.
- **Job spend at 22:33Z, from the door's status read:**
  - Atlas grant: $0.93 of $25, 8 of 32 requests. That is $0.52 of planner reviews, $0.41 of World Labs source pose, and $0.005 held.
  - Clean plate: $0.39 held (SAM $0.26, Gemini $0.13).
  - Intake capture inference: $1.06 known, in a ledger marked `incomplete` with one call of unknown cost.
  - Known total: about $2.38, against the $115 ceiling.
- **23:08Z: second stop.** Preserved-scene completion ended `needs_input` with `atlas_preserved_completion_no_exportable_geometry`.
  - It had passed the planner ($0.28), the generation ($0.42), the review and the joint registration (41 frames, 33 agree).
  - The recovered view's 4,510 named gap pixels yielded 0 exportable samples.
  - Fixed by #3435: an empty recovery is flagged and the captured export goes on.
- **Owner, 11-07, about 00:55Z:** "we need to remove 'depth-fused draft' from an option (maybe can be fallback) - atlas only here (as long as we have money/credits)". In #3435, a scene kept as filmed now takes Atlas's refined splat (`posedImages2Splats`, minimal form) as its appearance, mesh source and export, with the draft only a named fallback.
- **`682d098` live at 02:01Z** (owner: off-window, recorded above). The job was requeued at 02:02Z (Atlas revision 7):
  - 02:08Z: the refined splat was bought, with 41 captured frames, no generated view and 2 M Gaussians;
  - 02:29Z: the $0.50 `splats2Mesh`;
  - 02:30Z: failed with `atlas_mesh_not_registered_to_splat`.
- **The cause.** The registration limit was 3 draft voxels (0.0198 here). The provider's mesh had 613,408 faces, against capture-447's 1.89 M. Fixed by #3437: the limit is max(3 draft voxels, 1.5 median mesh edges), and a refusal writes a failure record.
- **`69e48f8` (#3437)**, owner: "Tonight, after checks". Requested 02:59:15Z (`20261107T025915Z-deploy-5f0be5d3`), live 03:12:57Z, with no blockers. Main's CI was fully green. Before it: no paid lock, no hold, nothing launching or running, and the last deploy was this session's 682d098.
  - The job was requeued at 03:13Z and was `ready` at 03:18Z. The mesh registered in one frame: residual 0.0310 against the new limit 0.0504; median edge 0.0336. 398,036 of 613,408 faces were kept.
- **03:19Z: the native preparation was resumed** (`--resume-preparation`, attempt 6). That runs the clean plate inside the door unit.
  - 03:26Z: a global OOM. The kernel killed its python at 4.0 GB RSS; the host has 8.3 GB and no swap.
  - The ledger was left `processing`, with a $0.087 SAM reservation held. A plain resume now refuses, because it requires `failed_retryable`.
  - The likely cause: SAM mask decoding for the 4K, 437-frame video.
  - Owner: "Build tonight, deploy 9 AM". Two general fixes are being built: bounded mask-decode memory, and an operator resume that can recover an attempt whose process died after its lease expired.
- **Job spend at 03:30Z:**
  - Atlas: $7.38 of $25, including the $5 refined splat and the $0.50 mesh.
  - Clean plate: $0.48 held.
  - Intake capture inference: $1.06 known.
  - Known total: about $8.92.
- **`01ca433` (#3438)**, owner: "Deploy tonight", replacing the 9 AM plan. It adds compact SAM tracks, one resend of an unanswered SAM request (the first is counted as spent) and the expired-lease takeover.
  - Requested 05:29:33Z (`20261107T052933Z-deploy-f746a3cc`), live 05:42:50Z. Main's CI was fully green.
  - Before it: no paid lock, no hold, no door request pending, and the last deploy was this session's 69e48f8.
  - The G1 session was told first. It touches no G1 code and no registration contract.
  - 05:43:55Z: the first resume (`20261107T054355Z-selected-handoff-39afcb69`) was refused before any work, with `selected_handoff_atlas_preflight_blocked` (`atlas_current_budget_admission_blocked`).
    - The Google Cloud budget check accepts only a report under 5 minutes old, and this one was older: the spend guard that writes it did not run from 05:36Z to 05:45Z, while the deploy finished.
    - The month itself was fine: $9.77 of $100, admitted, in the 05:45:00Z report.
  - 05:46:45Z: resumed again on a fresh status read (`20261107T054645Z-selected-handoff-1692fcb8`). The lease had expired at 03:41Z.
- **05:52:50Z: the clean plate finished, then the scene handoff stopped** with `website_atlas_scene_level_unobserved`.
  - No out-of-memory this time: the host kept at least 5.5 GB free. The native preparation is `failed_retryable` (attempt 7).
  - The clean plate holds $0.69: SAM $0.35, including the counted-as-spent request and its resend, and Gemini $0.34.
  - **The cause.** Levelling found no single near-level plane holding 4% of the supported mesh (398,036 faces, 38% of the provider's area).
    - An aisle's level surface is split across the floor strip and the shelf boards on both sides.
    - The source views' depth also reaches about 11 m below the floor, so a reflective floor may have been trimmed from the supported copy.
    - The mesh cannot leave the host, so a replay cannot show which.
  - **The fix** (general): when no single plane passes, level on the parallel level surfaces together, and record what the search found, refusals included. Rough ground is still refused.
- **06:10Z: #3439 merged** (part C 1/2), after the G1 session's review. #3440, from another session, had merged at 06:02Z.
- **Owner, through the G1 session, about 05:50Z:** "yes a confirmed brief counts as consent". The consent rechecks stay as they are. The library job's brief is confirmed only on the website, by its owner.
- **Job spend at 06:10Z:** Atlas $7.38 of $25, clean plate $0.69 held, intake $1.06 known. About $9.13 in all.
- **`74e13f5` (#3441, with #3439 and #3440)**, live 06:38:25Z (`20261107T062523Z-deploy-1c182563`). Main's CI was fully green; no paid lock, no hold, no pending request; the last deploy was this session's 01ca433. The G1 session was told first.
  - The budget report was stale again after the deploy. The resume waited for a fresh one (06:40:34Z, `20261107T064034Z-selected-handoff-5a133a8f`).
  - **06:45Z: levelling refused again**, now with its numbers (v2 record): the largest single plane held 2.65% (4% needed), and along the face-normal direction, 1.38 degrees from +Y, no layer passed.
  - **The causes and the fix** (general, the next PR): the floor, as the lowest layer, was its own background; a 3x ratio to the clutter fails against shelves full of books; and a direction a degree off smears a long floor. Layers now need an excess over the clutter, are found coarse to fine, and the record keeps a height profile.
- **`8a3d0d3` (#3442)**, live 07:20Z (`20261107T070810Z-deploy-0234209d`). Pre-checks clear; the G1 session was told first. The resume waited for a fresh budget report and ran at 07:23:57Z (`20261107T072357Z-selected-handoff-d619d958`).
  - **07:29Z: levelling refused a third time** (v3 record). The face-normal direction was 1.75 degrees from +Y, with one layer of 0.61% excess. The largest single plane was tilted 44.5 degrees, with 0.74%.
  - The record's one height profile was taken along the candidate that held most, which was the 44.5-degree one, so it is not a vertical profile. The next PR keeps a 2 cm profile along +Y and every candidate. The search itself is unchanged.
- **#3443 (part C 2/2) merged 08:10Z** after the G1 session's review and re-review. The first-run allowance is deferred: the owner decides the `reviewed_checkpoint_terms` stand-in (a rights call) and one versus two funded navigation rows.
- **`e1dd95b` (#3443 and #3444)**, requested 08:22:56Z (`20261107T082256Z-deploy-fed70f2c`), after main's CI and a quiet door; the G1 session was told and agreed. The door's own registration contract copy stays on 8dc96be until a joint `upgrade-door`.
  - The resume ran at 08:39:47Z (`20261107T083947Z-selected-handoff-7a5acd04`). **Levelling refused a fourth time**, now with the v4 profiles.
  - Along +Y and along the face-normal direction, the scene runs from 1.6 m below the cameras to 1.6 m above, with nothing below the floor. The lowest band holds 6.3% of the points, spread evenly over 20 cm.
  - That is a flat floor seen a couple of degrees off its own normal. The next PR fits the floor as its own plane, coarse to fine.
- **`a8d1dc9` (#3445)**, requested 09:00:30Z (`20261107T090030Z-deploy-713aa1db`); resumed 09:15:21Z (`20261107T091521Z-selected-handoff-b7aca83e`). **Levelling refused a fifth time.**
  - The floor band's own plane is tilted 1.79 degrees from +Y, in agreement with the face-normal direction (1.75).
  - The floor is not tilted. It is uneven: its best 2 cm plane holds 1.5%, with 1.2% more than 5 cm below it.
  - The next PR levels on those two agreeing directions and declares no floor. Locomotion infers its own floor from the collider; the next stop will show how an uneven floor reads there.
- **`706255c` (#3446)**, requested 09:38:25Z (`20261107T093825Z-deploy-da130810`), live 09:50Z. This session's wait lost its connection (a 502 from the proxy tunnel), but the door had the request; a watcher saw the release change before resuming. Resumed 09:51:43Z (`20261107T095143Z-selected-handoff-86b5ad56`). **Levelling refused a sixth time.**
  - **Correction.** The floor band's plane (1.79 degrees from +Y) and the face-normal direction (1.75) tilt by about the same amount but in different directions: they are **3.13 degrees apart**. The commit and PR for #3446 compared only the sizes of their tilts and said "the same way". That was wrong; the v6 record measures it (`direction_agreement_degrees`). #3446's rule needs 0.5 and did not fire, as it should not have.
  - **Where the job stands:** held at levelling with a precise record.
    - The up direction is known to about 3 degrees: two estimates that bracket +Y.
    - The reconstructed floor is uneven: its best 2 cm plane holds 1.5%, while a 20 cm band holds about 6%.
    - This session stops tuning levelling here. More would be fitting one scene.
  - **Paid nothing since 06:10Z.** Atlas $7.38 of $25 (15 requests), clean plate $0.69 held, intake $1.06 known: about $9.13 against the $115 ceiling.
- **Owner, 11-07, about 13:00Z:** "build the flagged fallback floor and keep going".
  - The next PR adds it as a development-only estimate: up on the provider's +Y when both observed estimates lie within 3 degrees of it, and a flat floor at the uneven band's median height.
  - In the collider copy, that floor replaces the near-level faces within 12 cm of it; walls, shelf sides and the splat are kept. It is flagged in the levelling record and the base scene.
  - The owner's other questions are still open: the navigation intake kind (money), the brief confirmation, the `reviewed_checkpoint_terms` stand-in (rights), and one or two funded navigation rows.
- **Owner, 11-07, about 13:20Z, answered the four questions:**
  1. **Money: metered spend with one monthly cap, no per-job budgets.** In the owner's words: "i dont think all runs should need/have/be required to confirm budgets - that's not how prod services work". Every paid call is metered against its job. Alerts go at 50, 80 and 100% of one account-wide monthly limit, and spend stops only at that limit. Provider runaway guards stay.
     - **About 13:55Z: "set the monthly cap to $200".**
     - Stage 1 (metering, the cap at paid admission, alerts) is being built as an additive change. Until it ships, the existing limits hold.
     - The Google Cloud project's own USD 100 budget guard stays as a provider guard.
  2. **The brief is confirmed at upload.** The form requires the task description and one consent checkbox, and submitting is the confirmation. Inferences are disclosed as assumptions. An existing job needs one click.
  3. **A development-run allowance for every navigation site**, built by the G1 session with the estimated-floor flag.
  4. **Two funded navigation rows.**
- **`853f309` (#3448)**, requested 13:44:31Z (`20261107T134431Z-deploy-d9e1689d`), live 13:56:43Z.
  - Pre-checks: main's CI was green, with no paid lock, no hold and no pending request. The last deploy was this session's 706255c at 09:50Z, and the G1 session was told first.
  - Resumed 13:57:00Z (`20261107T135700Z-selected-handoff-5fe5304c`), on a fresh budget report at the first try. It finished 14:04:37Z with `terminal_success`.
  - **Levelling passed** on `fallback_fitted_floor`, tilt 0:
    - up estimates: band 1.79°, mode 1.38°, 3.13° apart;
    - band spread −13.1 to +10.5 cm, share 6.8%;
    - 3,167 faces (0.83% of the area) replaced by a 3.42 × 2.75 m flat floor of 336 faces.
    - The base scene carries `fallback_floor` with `claim: development_only_estimate`.
  - **The navigation half was written:**
    - the navigation task spec and scene assets;
    - the navigation scene inputs (`status: written`), with `robot_free_probe_status: passed`;
    - the registry's derived row.
  - **The handoff holds** at `website_task_runnable_policy_missing`, naming exactly three items. Both `_vision_navi` rows list the same three.
    - `embodiment:reviewed_checkpoint_terms` and `embodiment:verified_site_episode` clear with the G1 session's development-run allowance.
    - `pipeline:navigation_source_identity` clears with the navigation intake kind and per-job bindability (the G1 session's O5).
  - Paid nothing: still about $9.13.
- **The brief, about 14:00Z.** The owner opened the job page to confirm and found no Confirm button. While a job waits on Blueprint, the page showed the brief read-only, so an unconfirmed brief could not be confirmed. The WebApp fix keeps the confirmation on the page during the stop. Until the owner taps it, the brief stays unconfirmed.
- **14:15–15:30Z.**
  - **The brief.** WebApp #1232 (live 14:27Z) keeps an unconfirmed brief confirmable during a Blueprint-side stop. The owner confirmed it at 14:30:45Z.
  - **G1 allowance.** #3449 (the G1 development-run allowance and estimated-floor flag) merged 14:19Z as 637248b; owner: "merge #3449", then "deploy 637248b".
  - **Transparency-log outage.** Main's CI failed only at the attestation step: Rekor returned 500 from about 14:11Z until 14:49Z, and the owner's re-run hit the same. Nothing deployed.
  - **Account limit.** #3451 (metering and the USD 200 account limit; owner: "set the monthly cap to $200", then "deploy both together when ready") merged 15:02Z as ce5eeb3. Its Codex findings, all real, were fixed first:
    - a stop is never blocked;
    - a failed reading never lowers the month's count;
    - Atlas shows in the meter CLI.
  - **Bandit gate.** Main's Bandit gate then refused ce5eeb3, with `untriaged_medium:B103` on the report directory's 0755 traverse mode. PR CI skips that gate. #3452 annotated it inline, as the repo's other traverse-mode directories are, and merged 15:25Z as 4289556.
  - **Website intake.** WebApp #1233, the `goal_region_navigation` intake ($0, confirmed brief only), merged 14:59Z. Its main CI failed on a runner port clash in the reliability-intake step, which is not the code; it deployed with #1234 (live 15:24Z).
  - **Owner, about 15:00Z:** "keep working - non stop - i pre-approve everything so dont ask". Keeping the navigation intake's confirmed-brief check was the recommendation, so it stays.
- **A brief confirmed after preparation strands a held job.**
  - **What breaks.** The confirmation changes the task context digest (`confirmed` is in it), and nothing re-runs a held stage on that change. The job's status read now fails with `task_context_changed`.
  - **Why a plain re-run won't do.** It would buy the candidate ranking again (retained by digest) and still refuse at the planner's semantics (bound to the old digest).
  - **What was done.** The 4289556 deploy runs without the library job's resume. The general fix is being built: a context that differs from the sealed one only in `confirmed: false → true` is its confirmed successor. It inherits every artifact bound to the parent, and a replay re-runs the held stage once, paying nothing.
  - **Going forward.** Confirm-at-upload (WebApp #1235) makes new jobs arrive confirmed, so this mostly affects older jobs.
- **The G1 session, 13:43Z:** the owner confirmed to the G1 session directly ("Yes, both confirmed"):
  - each navigation checkpoint's own development rights review stands in for its checkpoint-terms review on every G1 navigation run, on all sites and scenes;
  - results stay development-only, and the first run to pass every check then counts;
  - both navigation rows are funded, $4 each.
  - [#3449](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3449) builds it, with the `g1_scene_floor_estimated` flag. Each run record quotes the owner with the session and UTC time.

- **15:30–21:45Z: confirmation, intake and restarts.**
  - **Fixes:**
    - #3453: the Pipeline half of the navigation intake.
    - #3454 and #3455, with WebApp #1236: a late confirmation is the sealed context's confirmed successor, and a held job replays once per arrived fact.
    - #3456: the operator replays a held, completed ledger.
    - #3457 and #3458, with WebApp #1237: a confirmation that accepts Blueprint's proposals keeps the successor's parent.
    - WebApp #1235: confirm at upload.
  - **Deploys:**
    - `4289556`: live 15:46Z, without the job's resume.
    - `9d77525`: owner, "deploy 9d77525".
    - `ad2776f` and `9a64834` (live 21:08Z): owner, "deploy main" both times.
    - WebApp `bf91ecc`: live 21:22Z.
    - Each deploy was checked first: no paid lock, no hold, no pending request, and the G1 session told.
  - **Restarts.** The 19:18Z and 20:03Z restarts were refused. Each refusal (`task_context_changed`, `native_resume_not_eligible`, `website_assessment_resume_binding_invalid`) led to one of the fixes above. The 21:22:51Z restart (`20261107T212251Z-selected-handoff-d9d9b63d`) completed at 21:24Z: `native_preparation` is at revision 101, `completed`.
  - **It changed nothing.**
    - `capture_pipeline` took 0.08 s, and `handoff.json` and `provider_run_manifest.json` stayed at 14:04Z, so the navigation intake was never sent.
    - The qualification lane's resume marker (`pipeline/lane_ledger`) keyed only on the delivered descriptor and raw manifest, which no replay changes. It had skipped the 20:04Z release replay the same way, and it would skip target corrections and robot-fit rechecks too.
    - #3460 (13dbd27) adds run_e2e's capture-stage binding to that key.
  - **View your scene.** #3459, with WebApp #1238 (merged 21:36Z): the job page opens a private, web-sized preview of the job's own scene.
  - **Owner, about 21:10Z:** "i pre-approve all deploys and stuff necessary - keep working without stopping".
  - **Next:**
    1. Deploy 13dbd27 (#3459 and #3460) once main attests and the door is quiet; the G1 session was told at 21:39Z.
    2. Run one restart, keyed by the release.
    3. Expected after that: intake sent → receipt bound → handoff → the two funded G1 runs.
  - **Paid nothing this afternoon.** Atlas $7.38 of $25.

- **21:45Z to 11-08 04:00Z: handoff, the first G1 attempts, the full scene preview.**
  - **Owner words, in order:**
    - "lets do option 2" (π0.5 language-file restore as a door operation);
    - "Gemma terms OK" (source: a verified copy on the host only);
    - "yes" (the `DISPATCHER_HOLD_ONLY` addition and an off-window door upgrade);
    - "deploy now" (said to the G1 session);
    - "deploy 9089cf2";
    - 11-08 about 02:05Z: "keep working for the next few hrs … i pre-approve all deploys/approvals needed".
  - **Restarts.**
    - The 22:04Z restart on 13dbd27 was refused `held_handoff_resume_not_eligible`: the hold was bound to the confirmed context's parent. #3462 (008142c, live 22:41Z) fixes it.
    - The 22:41Z restart really re-ran:
      - 22:46Z: handoff rewritten, intake `forward_pending`;
      - 22:47Z: receipt bound ($0) and the G1 registration made;
      - **22:55Z: `intake_ready`, `accepted`, lane `g1_navigation_screening` (step 13 done).**
  - **G1 attempts** (the first beta G1 runs to reach a rented machine):
    - DP attempt 1 (23:01–23:18Z, about $0.40) crashed at runtime import, `jsonschema` missing on the image. Fixed by #3463, which also carries the π0.5 restore operation and the profile re-read. It deployed with the door upgrade as 18bb85a, at 00:31Z.
    - The restore plan refused, correctly: the files are intact under `pi-tokenizer-f1eaa13/assets/`. Fixed by #3465.
    - DP attempt 2 (00:44–00:59Z, about $0.52) hit the same module through a function-level import. Fixed by #3466, which adds a reachability guard.
    - The G1 session's audit covered 75 functions and 107 modules on the runtime path: `jsonschema` was the only missing third-party import.
    - 9089cf2 went live at 02:12Z. The 02:22Z plan selected both rows; this was π0.5's first plan.
    - Both were refused at paid admission before any allocation ($0): DP for missing Vast billing in the report, π0.5 for a stale-lock wording the retry did not match. Fixed by #3468.
  - **Deploy held by red main CI.** 5fe0fdc (#3468) was not deployed: one main CI job, the GR00T external prerequisite pins check, hit GitHub HTTP errors. This session cannot re-run jobs (403), and a deploy over the red run was refused by its permission check. It ships instead with #3467 as 44d78b7, once main CI is green.
  - **Scene preview.**
    - v1 (#3459, WebApp #1238, 22:01Z) showed only the 599,168 largest of 2,000,000 Gaussians, and looked smeared.
    - v2 (#3464, WebApp #1240) is a compressed PLY with all 2,000,000, rebuilt at 00:32Z.
    - The remaining softness is Atlas input. Its grid maximum is 1280×720, per World Labs' docs. This job sent 41 frames: the selection's displacement rule dropped 122 of 152 candidates as near-duplicates on a forward-moving clip.
    - #3467 sends about 96 time-spread sharp frames for new splat jobs. Atlas pose above 64 frames is not yet proven.
  - **CI on main.** #3467 also fixes two full-suite failures already on main:
    - the account monthly-spend root was unclassified;
    - the intake lane imported GPU modules through the navigation intake and the scene preview.
  - **Spend this stretch:** G1 attempts about $0.92 (Vast). Total about $10.05 of the $115 ceiling.

- **11-08 04:00Z to 22:00Z: G1 runs reach episodes; the robot falls through; the splat's cause found.**
  - **Owner words, in order (11-08):**
    - "deploy anything waiting" (15:59Z);
    - "option 1" (17:52Z): the owner deletes an old internal folder themselves. Their command ran on their own computer, so nothing on the server changed;
    - "yes, add it" (18:44Z): a reviewed door operation that deletes only owner-approved folders (#3474, open, paused, see below);
    - "yes prune" (18:46Z): delete the bundle file of screening attempts that never reached a GPU provider, keeping every receipt;
    - "can we investigate why our atlas refined splat turned out so badly??" (20:29Z);
    - "fix the input first, then do the rebuild" (21:02Z);
    - "go ahead" (21:52Z), approving this order: merge the fixes; find the missing floor's root cause; build one general step that re-derives everything from a changed Atlas result; then rebuild the splat once.
  - **Deploys by this session:** a13381d (#3471, `20261108T161353Z-deploy-7df3ba7c`, live 16:30Z) and 985c482 (#3473, #3475, live 19:43Z). Each started with a quiet door, and the G1 session had notice. The G1 session deployed 6a181b1 (#3470) in the 15:00Z window. Its entries below give DP attempts 3 to 6.
  - **Disk.**
    - π0.5's first run was refused for collection capacity, 0.35 GB short on `/mnt/blueprint-work`.
    - The G1 session's audit showed a successful G1 output is about 2.2 GiB, so this session's idea of a 1 GiB cap was wrong. The fix sizes the reservation at 2 × the session bound + the bundle (#3475).
    - The prune, in the same PR, took headroom from 16.80 to 20.98 GB.
    - #3474 is paused: its one approved folder, `internal-team-evaluation-diagnostic-20261015` (11 GB), sits on `/`, not the work volume the G1 preflight measures. It would help the root disk only, which is the owner's call.
  - **First episodes, then a correction.** DP attempt 6 (19:59Z, about $1.14) queried the learned policy and scored cells 0 and 1 as failures.
    - Their root height drifted about 16 km and 15 km: the robot fell through the scene.
    - #3478 (merged dc56758, 22:02Z) voids such an episode (`g1_robot_fell_through_scene`) and raises the G1 harness revision to 2, so those two cells don't count.
  - **Floor root cause (open, G1 session).**
    - From retained JSON, the collision copy is already Z-up metres. Its box (x −5.02..6.54, y −2.54..2.67, z −0.52..3.99) covers the spawn at (1.04, 0.16), and the camera path runs x −1.70..3.91, y 0.03..0.29 at a floor near z 0.
    - The spawn check still found no collision near the robot, not even the shelves about a metre away. So the suspect is how the packet loads or places that copy.
    - A host-side diagnostic, reading JSON only, and a `g1_spawn_floor_absent` refusal before any spend are being built.
  - **Why the refined splat is soft** (investigated at the owner's request, compared with a kitchen job that looked clear):
    - World Labs did not accept pose refinement, and the opening frames' poses and depth disagree with their neighbours.
    - The pan frames have no parallax, and the opening frames are soft.
    - The scene is large, and faces are blurred.
    - Frame count was the least of it.
  - **#3477 (merged 05f0883, 22:02Z):**
    - Frames softer than 0.6 × the clip's median sharpness are dropped.
    - The splat gets only views whose pose agrees with their neighbours. For this clip that is 19 dolly views.
    - A ready job whose splat was bought from disagreeing views can be rebuilt once, beside the original, through `--atlas-status` and `--atlas-retry`. Expected about $6.56, at most $10.88, inside the Atlas grant (window ends 11-13 14:44Z). It stops after the pose (about $1.06) if refinement isn't accepted.
  - **Order (owner, "go ahead"):**
    1. merge #3477 and #3478 (done 22:02Z);
    2. the floor root cause and its pre-spend refusal;
    3. a general step that re-derives the levelled scene, colliders, navigation packet and registration when a job's Atlas result changes;
    4. one deploy, after π0.5 settles;
    5. the rebuild.
  - **π0.5** launched at 21:35:33Z on 985c482, without #3476 or #3478, so the same fall-through is expected and would be void.
  - **Spend:** G1 $3.35 of the $30 site limit, before π0.5. Atlas $7.38 of $25. Total about $12.48 of the $115 ceiling.

- **11-08 22:00Z to 11-09 12:20Z: the walked floor, the re-derive, the re-issued intake, and the runs that still found no episode.**
  - **Owner words (CST in brackets):**
    - "yes" (11-09 04:32Z, 10:32 PM): retry a run refused only for a missing provider billing reading once the reading is back. Every money check runs again.
    - "yes, deploy" (12:15Z, 6:15 AM): fe6a58c, after this session's permission check refused the deploy command. That refusal was reported, not worked around. (An earlier version of this entry gave about 08:00Z; 12:15Z is the time of the owner's message.)
  - **Floor root cause:**
    - The G1 diagnostic (#3480) found no collision face over the spawn. A camera never films the floor under its own feet, and the 11-07 fallback patch sat where the scan saw floor, not where the walk began.
    - #3484 fills a flat floor at the levelled floor height within 0.5 m of every camera footprint, disclosed as `walked_floor` (`development_only_estimate`) and flagged `g1_scene_floor_estimated`. #3485 words that flag.
  - **Splat rebuild (#3477):**
    - The 105-view pose came back at 23:59:52Z with `poseRefinementAccepted: false`, costing about $1.05.
    - The Atlas worker was then OOM-killed each tick (5.4 GB) fusing a draft the rebuild would not use. A door hold on its timer was refused by this session's permission check and not worked around.
    - #3487 stops a rebuild right after an unrefined pose; it stopped cleanly at 02:26Z, and the job keeps its parent splat.
    - #3488 makes the draft fusion hold one view at a time: peak 2.7 GB to 1.3 GB at 105 views, byte-identical.
  - **Re-derive:**
    - #3481 re-derives a completed preparation on a republished Atlas result. #3487 adds a levelling revision newer than the base scene's.
    - #1243 (WebApp) and #3486 re-issue the navigation intake under its own submission (`website-reissue-…`), same capture, $0.
    - Deploys d337b41 (02:10Z) and then `--resume-preparation` (02:27–02:38Z) re-levelled the scene at v8: 71 cells, 142 faces, from 41 cameras. The re-issued intake was accepted, and the job was `intake_ready` at 02:47Z.
    - The G1 spawn check now reads **clear**: both soles have floor at 0.0 m at the spawn and all four offsets.
  - **Runs on the floored scene:**
    - **DP, 02:51Z, about $0.49:** no episode. The rented machine could not fetch ffmpeg from archive.ubuntu.com. #3489 adds retries and a mirror fallback; #3490 does the same for the team lane.
    - **DP 6th try, 05:51–06:24Z, about $0.64:** passed GPU sanity and the Isaac smoke, then the provider log stopped at the entrypoint start and no output came back. It counts as harness failure 6 of 7, and two runs remain under the rule.
    - **π0.5:** each attempt was refused before any rental ($0), for a stale spend lock and then a missing billing reading. Its re-admission hit an execution-control identity conflict (409) because the run id ignored the attempt; #3492 binds the run to the attempt.
    - #3491 adds the owner-approved billing-gap re-admission.
    - #3494 prints install and step progress lines so a slow install is not taken for a dead machine. #3495 adds stage markers and runs a near-limit candidate after a same-backend sibling, so π0.5 goes before DP.
  - **Deploys this stretch:** d337b41 (02:10Z), f1d69a9 (03:53Z), b85ac9e (05:25Z). fe6a58c (#3494, #3495) did not deploy: main CI failed only on GitHub release downloads of ffmpeg-static (HTTP 504, 07:58–08:00Z), and this session cannot re-run jobs (403). This tracker update gives main a fresh CI run to deploy from.
  - **Spend:** G1 about $4.48 of the $30 site limit. Atlas about $8.43 of $25. Total about $14.7 of the $115 ceiling.

- **11-09 12:20Z to 14:30Z: the deploys before π0.5's walking run, and a standing deploy permission.**
  - **Owner words (CST in brackets):**
    - "yes, deploy latest main" (12:26Z, 6:26 AM): 9b9bd6e (#3493 to #3496, so #3494 and #3495 from fe6a58c too), live 12:43Z.
    - "yes, deploy latest main" (14:12Z, 8:12 AM): 74d0af8 (#3497, the G1 runtime's progress lines while a worker's episodes run), live 14:26:57Z. The door was quiet (no paid lock, hold, pending request or active unit), and the G1 session was told before and after.
    - "you can deploy latest main when green - for next 48 hrs" (14:26Z, 8:26 AM): a standing deploy permission until 14:26Z on 11-11 (8:26 AM Wednesday). It covers deploying the latest main once main's CI is green. Every other deploy rule still holds: a quiet door, no deploy during a paid stage, telling the G1 session before each deploy, a line here for each deploy, and never `install-native-g1-policies`. It widens no money grant, cap, retry limit or allowance.
  - **π0.5 runs first.** π0.5 has 1 harness failure and DP has 6 of 7, so π0.5 goes before DP (#3495). The G1 session was told at 14:27Z that 74d0af8 is live.
  - **#3498 (G1 session):** a $0 planning-time projection of the yellow goal disc through the head camera. A walking row whose goal starts out of frame is flagged `g1_goal_marker_not_in_initial_view`, never gated. It is not needed for π0.5's run and deploys at the next quiet window.
  - **Control-plane disk, 14:28Z:** headroom reads `low`, with 12.9 GB available against a 15.8 GB floor. Two roles are refused: `embodiment_preparation` and `g1_checkpoint_cache` (a new checkpoint download). A checkpoint already in the cache needs no reservation (`cache_ready`). Any other refusal on disk headroom goes in this tracker as it happens.
  - **Splat retry, windowed (owner "yes", 11-09 about 14:45Z, at most about $6.55 of the Atlas allowance):**
    - Why the second splat never came: the rebuild re-selected views across the whole clip, so World Labs got the same stationary opening and pose jump that broke the first pose, and again did not accept refinement.
    - The fix (`atlas_splat_rebuild_window`): one windowed retry of a rebuild stopped at an unrefined pose. Before anything is bought, it reads the earlier pose, keeps the segments `select_splat_frames` keeps, and poses only that footage, densely. Reviewed frames left outside the window are named in `uncaptured_regions`, and the anchor moves to the nearest frame in the window.
    - If there is no usable window, the retry stops by name with nothing bought. Money is unchanged: the same expected and maximum cost, allowance check and paid admission.
    - New jobs: owner "yes", 11-09 15:27:24Z, to one windowed re-pose (about $1) before the refined splat when a new job's first pose is not refined and its motion analysis finds a jump or a stationary run.
      - Built as `website_atlas_windowed_repose`. A new job records the term before its first purchase: the maximum cost includes 128 views at the per-view price, which the selection budget holds back; the expected cost leaves it out.
      - In-flight jobs have no term and keep their quote. The re-pose is used only when World Labs refines it; anything else leaves the job on its first pose, never a third.
  - **The windowed retry worked (11-09):**
    - **Pose.** The pose went to World Labs at 17:55Z: 85 views from 8.08–17.44 s, $0.85. It came back with `poseRefinementAccepted: true`, the first accepted refinement on this capture.
    - **Splat and mesh.** Bought for $5 and $0.50, published 19:14:51Z as result `797ab5aa…`: 83 sent views and 2 held out, with held-out PSNR 17.4 dB against 17.3 dB training. Atlas spend is about $14.78 of $25.
    - **Re-derive.** `--resume-preparation` ran 19:23–19:37Z. The owner's job-page preview showed the new splat from 19:34Z, and the re-issued intake was accepted, `intake_ready`, at 19:48Z.
    - **New G1 campaign** `screening-359d33ff…` was created at 19:46Z and held both rows at $0 with `g1_spawn_overlap`. At the new start (2.965, 0.196), 1.93 m further down the aisle, the scanned floor sat 6.5–9.4 cm above the levelled plane and sloped 5–10 cm/m, so the soles and knees were inside it.
    - **Cause.** The levelling now finds an observed floor (tilt 1.82°), but a forward-only dolly warps a long floor, and the walked floor of #3484 was added only where the scan had none.
  - **Owner, 20:01Z (2:01 PM): "flatten the corridor floor, go ahead".** Levelling v9 planarizes the scanned floor inside the walked corridor, the floor analogue of `rigid_support_pad`:
    - a smooth surface is fitted to the corridor's near-level faces;
    - faces within 5 cm of it are replaced by the flat walked floor at y = 0;
    - shelf boards, objects and everything outside the corridor stay;
    - it's disclosed as `walked_floor.planarized`.

    The revision change re-derives the scene with `--resume-preparation`. The spawn check and the goal-marker view then confirm the new packet before any rent.
  - **The corridor floor took four revisions (11-09, each on a quiet door with the G1 session told):**
    - **v9** (#3508, `8f32a2a` live 20:37:02Z, re-derive 20:49:07Z): one fitted surface. The floor under the start lay outside its layer, so the spawn check still read `overlap`.
    - **v10** (#3511, `7723c8d` live 21:31:04Z): the floor is found cell by cell from each cell's lowest layer. A second sheet 6–9 cm up remained.
    - **v11** (#3514, `f05431e` live 22:13:31Z): everything up to 12 cm above the local floor is cleared inside the corridor. Both soles stood on the flat floor; the knees touched steep fins.
    - **v12** (#3521, `53c97c1` live 23:13:39Z, re-derive done by 23:25Z): steep low pieces joined to the floor are removed. **Spawn check: `clear`** at the start and all four offsets (read by the G1 session).
  - **Disk, option A done** (#3510, live in `7723c8d`): `/mnt/blueprint-work` available went from 5.16 GB to 11.03 GB, above the 8.8 GB a G1 run holds.
  - **Money stop, 11-09 about 23:30Z, the owner's to decide.** Campaign `screening-ac715863…` deferred π0.5 and DP with `website_job_ceiling_insufficient`:
    - the job's `maximum_cost_usd` is 25 (`source: atlas_authorization`);
    - preparation 15.48 + screening 7.89 = 23.37, so 1.63 remains against a $4 reservation;
    - the library session asked the owner whether to raise this job's cap (suggested $45). No answer yet, and nothing is widened without one.
  - **The v12 re-derive shortened the task.** The start moved to (0.216, 0.185), 0.51 m from the goal at (−0.295, 0.175): the first filmed point with 0.35 m of room lay 2.7 m down the walk, and the old rule let an anchor move any distance.
  - **Route anchors** (#3524, `19e409c` live 11-10 03:31:17Z, levelling v13 with no levelling change, re-derive 03:34–03:46Z):
    - an anchor moves to clear an obstacle only within a quarter of the filmed path's length from its end;
    - beyond that it is the best-cleared filmed point in that quarter, flagged `start_clearance_below_robot_radius` (or the goal's), and the spawn check decides;
    - `route_clearance.json` beside the compiled spec records each filmed point's room and its nearest obstacle's height range (heights only).
  - **Result on the library scene:** start (2.890, 0.201), goal (0.115, 0.183) with radius 0.5, 2.77 m apart, start flagged.
    - The record shows why no filmed point read clear: the nearest "obstacles" are faces 1–2 cm thick, 3–8 cm above the single floor height. They are walked floor that sits just above the 5 cm obstacle band, not shelving.
    - Open, $0: obstacle selection should not count walkable floor faces on a floor that isn't one height. Until then the flag over-reports on such floors; it gates nothing.
  - **Next:** the G1 session re-reads the spawn check and goal view on the new packet. No run can reserve until the owner answers on the job cap. Spend: about $24.40 of the $115 ceiling (G1 $7.89 of $30, Atlas about $14.78 of $25, clean plate $0.69, intake $1.06).

## Deploys on 2026-11-05 (capture-447 screening)

- Two cloud sessions share the `cloud-scene-runs` door token today. Both merge and deploy on capture-447, so check `door requests` and `deploys.recent_receipts` before deploying.
- `2f688aa98` (14:48Z request, live 15:22Z): $30 site allowance, harness retries 6, offer-taken retry (#3395); website scene configuration from its own tick (#3196).
- `c5e03634a` (live about 16:27Z, the other session): screening review videos (#3396). WebApp #1218 had been live since 16:11Z.
- `63fa4d739` (16:48Z request, live 17:01Z, this session). It shipped as a money fix while pi05 was running: without a door hold on the screening timer (`hold_unit_profile_refused`), the next candidate (cosmos3, same OpenPI client) would have launched on the bug within a tick. It carried:
  - the OpenPI websocket `ping_timeout` fix (#3399);
  - withdrawal deletion of screening work (#3397);
  - every run keeps its review videos, plus the backfill (#3398);
  - the Cloud Run team-scene lane, inert until configured (#3331).

  The re-plan froze 63fa4d739 for cosmos3, molmoact2 and pi0_droid_jointpos_100k_polaris. WebApp #1220 (practice-run cache privacy fixes) had been live since 16:30Z.
- `64e25c2cd` (live about 17:25Z, the other session): #3401, harness retry limit 7.
- `3aa16eda8` (21:16Z request, live 21:37Z, this session). Deployed as a money fix while pi0_droid_jointpos_100k_polaris was running (it closed at 21:27Z); cosmos3 and molmoact2 were waiting for GPU capacity with no machine allocated. It carried:
  - #3404: DROID policies on the RoboLab path had been fed their gripper state inverted. The adapter measured Robotiq inner-finger body origins (0 m open, 0.083 m closed) against the probe's pad-centre endpoints, so open read as closed. Rigid release was scored the same way. The fix binds the servo's pad readback. Plans now carry `screening_harness_revision` 1, and robolab.v1 results under revision 0 are not counted: each such candidate is planned again once, inside the site's allowance (owner approval 2026-11-05).
  - #3403: a simulator start-up crash on the rented machine is a machine fault, never a harness retry.
  - #3402: this tracker's earlier entry.

  capture-447 results made before it are not counted: pi05 9 scored / 0 succeeded, groot 10 / 0 (two runs moved the tray), pi0_droid_jointpos_100k_polaris 10 / 0. Site spend at deploy: $16.18 of $30.
- Merged after it, not yet deployed: #3405 (the same pad readback in the controls gate, controls worker, policy worker and `controlled_native_isaac`; no beta screening path).
- After `3aa16eda8` went live, cosmos3 launched at 21:42Z on a bundle it had staged at 21:34Z, on `64e25c2cd`, while the deploy was building. Its plan predates revision 1, so its result does not count; it failed to load the policy ($0.60). #3408 closes that gap. The revision-1 re-plan (`screening-acf7fbcd…`, 22:16Z) ran on the fixed gripper:
  - pi05: 9 scored, 0 succeeded, one void episode (joint command out of bounds); $1.39.
  - groot: 10 scored, 0 succeeded; $1.51.
  - The run data shows the pad readback working: 0.085 m open, 0 m closed. In 18 of 19 episodes the tray never moved and had no robot contact; the gripper closes over or near the tray's rim, typically about 7 cm above it (measured 11-06, below). Every run carries `droid_wrist_task_pixels_below_threshold`.
  - cosmos3 failed in provisioning, before any policy ran: the cuDNN wheel download hit the total time limit on its machine ($0.54). As a harness failure, it held molmoact2 and the three other pi0 variants (`beta_screening_held_after_launch_failure`).

  Site spend: $20.22 of $30.
- `9dd4e0dc4` (06 03:06Z request, live 03:19:56Z, this session). Nothing was preparing, launching or running at any site, and the last deploy was `3aa16eda8`. It releases the held candidates, which are planned again at the new commit. It carried:
  - #3405;
  - #3408: preparation compares the running commit before it reuses a staged bundle, so a bundle staged during a deploy's build never launches the old code after the switch;
  - #3406: this tracker's previous entry.

  The Atlas $130 row expires 11-06 10:16Z; every paid screening run must start before then.
- The re-plan (`screening-050fe4a7…`, 03:27Z) launched cosmos3 alone at 03:29Z. Its run failed at 03:55Z with `policy_canary_session_setup_failed:policy_load` ($1.45). That is the same check as its 21:42Z run: `cosmos_droid_client_dependencies.py:57`, `cosmos_policy_client_dependency_precedence_invalid`. cosmos3 now has 8 harness failures at this site, past `HARNESS_RETRY_LIMIT` (7), so it is not planned again. Its failure held molmoact2 and the three pi0 variants. Site spend: $21.67 of $30.
- `5e826deba` (06 03:57Z request): **blocked**, `deploy_scene_retirement_runtime_unproven` (`ci_finished_without_attestation`). main's CI for it failed the Bandit gate. 36 entries in `docs/bandit_triage.json` expired on 11-05 (`triage_expired`), and 60 more expire 11-12; their owner is @ognjhunt. **owner**: until they are re-reviewed, no new main commit gets a source attestation, so none can deploy. 9dd4e0dc's CI passed at 11-05 21:59Z, before the expiry.
- `304e8aa97` (06 04:05Z request, live 04:18:11Z, this session). This is the last main commit with an attestation that is not live. Nothing was preparing, launching or running at any site, and the last deploy was this session's. The changed commit re-plans the four held candidates without cosmos3. It rolls back #3408 only, which guards bundles staged during a deploy's build; none was staged. #3408 returns with the next attested deploy.
- The re-plan (`screening-b67f815a…`, 04:24Z) launched molmoact2 at 04:26Z. It ran all ten episodes, and its 3.36 GB output was promoted and verified in B2. Streaming the needed members back then stopped after 146 of them on one `provider_output_http_failed`, so the run sealed blocked (`beta_screening_native_result_missing_or_invalid`, $1.90; settled 07:09Z). It counts as molmoact2's second harness failure and held the two pi0 variants. Nothing retried that stream: #3411 (merged, not deployed) now runs it again on transient transport codes, up to three passes. The five score receipts that arrived (episodes 0–4) are not counted; all five read `never_moved`, with no contact and the gripper never closed. The 60 review videos were retained. Site spend: $23.57 of $30.
- `9dd4e0dc4` again (06 07:14Z request, live 07:28:48Z, this session). main's head still has no attestation (Bandit triage, above). Nothing was preparing, launching or running at any site, and the last deploy was this session's 304e8aa at 04:18Z. The changed commit re-plans the held candidates and restores #3408.
- The re-plan (`screening-f3d50fae…`, 07:35:38Z) launched molmoact2's harness retry first, at 07:37:54Z ($4 reserved; $27.57 of $30 committed). The two pi0 variants wait for its settlement, and pi0_fast is waitlisted on budget. The run should settle around 10:20Z, after the Atlas row expires at 10:16Z. The owner does not want that row extended. Nothing in the coordinator checks it: the pi0 quotes stay valid until 11-07 07:34Z. **owner**: if a candidate can still launch at 10:14Z, this session holds `blueprint-beta-policy-screening.timer` through the door (at most 24 h). That pauses the trigger, not the running job, so no paid run starts after the cutoff. Releasing the hold settles molmoact2 and lets the next pi0 launch.
- At 10:14Z the door refused that hold with `hold_unit_profile_refused`: this door profile holds only `blueprint-agent-run-dispatcher.timer`. Nothing else was tried. The owner was notified at 10:14Z.
- molmoact2's retry completed at 10:17Z: 10 scored, 0 succeeded ($1.69; GPU torn down 09:44Z). In all ten episodes the tray never moved and had no robot contact. The gripper stayed open in seven; in the other three it closed 4–10 cm above the tray's rim. Flags: `droid_wrist_task_pixels_below_threshold`, `policy_canary_task_semantic_visibility_failed`, and composition/occlusion review on the external and overview cameras. Site spend: $25.26 of $30.
- pi0_droid_jointpos_100k_polaris launched at 10:23:01Z ($4 cap, attempt `screen-f7511ceb…`), seven minutes after the Atlas row expired. **owner**: it started after the cutoff the owner set, and this session could not stop it. It is the last run the $30 site limit admits: after it settles, $4 more would exceed $30, so pi0_droid_jointpos_polaris and pi0_fast_droid_jointpos_polaris stay waitlisted.
- That first attempt found no GPU offer and closed at 10:32Z with no machine ($0). The second (`screen-ace7e697…`) launched at 10:39Z and ran all ten episodes on one Vast GPU, torn down at 12:36Z. It settled at 12:58Z: 10 scored, 0 succeeded ($1.37). In all ten episodes the tray never moved and had no robot contact. The gripper closed away from the tray, a median 27 cm from it. The flags are molmoact2's. 60 review videos were retained.
- capture-447's screening is finished. The website acknowledged the final publication (`screening-f3d50fae…`, revision 18) at 12:57Z, and its outcome is `estimate`: molmoact2 and pi0_droid_jointpos_100k_polaris each scored 0 of 10, likely between 0% and 28% (Wilson 95%). pi05 (0 of 9, 0–30%) and groot (0 of 10) were scored in the earlier run on the same fixed gripper. cosmos3 has no score: it hit 8 harness failures on `policy_load`, at `cosmos_droid_client_dependencies.py:57`. Across the 39 counted episodes the tray moved in one: groot pushed it 0.18 m without a grasp (`moved_below_success_contract`). pi0_droid_jointpos_polaris and pi0_fast_droid_jointpos_polaris are deferred with `beta_screening_site_budget_exhausted`. Site spend is $26.63 of $30 with nothing reserved, and the $3.37 left is less than one $4 run, so nothing else starts at this site.
- #3416 (merged 13:54Z, not deployed) fixes the cosmos3 `policy_load` check. Isaac Kit's fast importer resolved Kit's own older websockets ahead of `sys.path`, so the pinned 16.0 client lost inside the Kit worker; the same install passed in the bare `python.sh` provisioning process. A finder at `sys.meta_path[0]` is now the only source of the pinned names, for Cosmos and OpenWAM. cosmos3 is out of retries at capture-447, so a re-screen there is an owner money decision.
- `a5b47bd11` (06 15:00:59Z request, the 15:00Z window, this session): **blocked** at 15:08:34Z, `deploy_scene_retirement_runtime_unproven` (`ci_finished_without_attestation`). Nothing was paused (`provider_mutation_performed: false`); `9dd4e0dc4` stays live. Before it, nothing held a paid-launch lock, no activation hold was set, nothing was launching or running, and no other deploy was pending. It would have carried #3407, #3409–#3418, and #3411 and #3416 among them. main's CI for `3d1cd4dd2` and `a5b47bd11` fails only the Bandit gate (its "Scan and enforce expiring triage" step), so the provenance job that attests is skipped. On `3d1cd4dd2` that gate lists 36 blockers, all `triage_expired` (high 0, medium 96), and no new finding; the 36 expired entries are B108 ×18, B103 ×11, B102 ×4, B104 ×2 and B608 ×1. `9dd4e0dc4` is still the newest attested commit, so `--latest-attested` has nothing newer to ship.
- Open after capture-447:
  - **owner**: Bandit triage re-review: the 36 entries in `docs/bandit_triage.json` that expired 11-05 (60 more expire 11-12), listed for review in [`../audits/2026-11-06-bandit-triage-expired.md`](../audits/2026-11-06-bandit-triage-expired.md). Until it is done, no main commit gets an attestation, so #3411 and #3416 cannot deploy.
- Wrist-camera study (11-06, from the 39 counted episodes; JSON read through the door only). The wrist camera is not the main reason the policies fail:
  - **At reset**:
    - The robot base sits at table height with the tray centre 0.92 m straight ahead; the home grasp point is 0.36 m ahead and 0.34 m up.
    - From there, the wrist camera sees the tray only in the bottom strip of its image, behind the gripper's own fingers. It saw 0, 86 or 94 tray pixels against a minimum of 120, except at start position 02 (1,943 px, centred).
    - At the policy's 224 px input, 94 px is about 7 × 0.5 px.
    - The external camera sees the tray at every start (16,390–18,056 px).
  - **During the rollout**: every policy moved the arm toward the tray, ending its closest approach 0.21–0.48 m nearer than at reset. Projecting the tray's measured box through each recorded wrist-camera pose puts at least 120 px of it outside the gripper's region in 22–44 of 45 policy steps per episode.
    - This is geometry, not a rendered count: per-frame segmentation is not recorded.
  - **The failure is the grasp**:
    - Of their gripper closes, groot made 13 of 14 over the tray (11 within 4 cm of its rim), pi05 9 of 58 and molmoact2 2 of 3. They close a median 7 cm above the rim (2.3–14.5 cm), on air.
    - groot's 0.18 m push (episode 02) came from a close about 1 cm from the tray.
    - molmoact2 kept the gripper open in 7 of 10 episodes.
    - pi0_droid_jointpos_100k_polaris went to the tray once: in episode 02 its grasp point closed 2.4 cm above the tray's box, over its footprint (step 264). In the other nine its nearest approach was 13–31 cm, and its 33 closes were a median 27 cm from the tray.
    - pi0's and groot's closest approaches came at start position 02, the one start where the wrist camera sees the tray. pi05's and molmoact2's did not. That is one start, not a measured effect.
  - **Correction**: the score's `gripper_closed` is evaluated only over the final settle window, and only for tasks that must end closed, so it is always false here. Earlier entries that read it as "the gripper never closed" are corrected above. The 5 uncounted molmoact2 episodes of 04:26Z did keep the gripper fully open (measured).
  - **Also seen, not measured as causes**:
    - The prompt the policies get is "Pick up and place the wooden tray on the dining table on the wooden dining table."
    - The destination marker is a policy-visible flat green disc of 0.39 m radius. Its edge comes within 4–7 cm of the tray's centre, and 31–38% of the tray's footprint sits over it.
    - The robot base is 1.3 cm above the surface the tray rests on.
  - **Reach** (second pass, 11-06; JSON only). The place is likely beyond the arm, and the pipeline flagged it before any paid run:
    - The scene's CPU check `native_task_robot_arm_path_clearance.v1.json` is `flagged` in all four counted attempts (plan `ccebae51…`): `scripted_carry_path_not_found`, advisory `robot_rigid_pick_place_unreachable:carry`. The scripted pick-and-place found no path past sample 15 of 42.
    - At the place, the task's grasp contact is 1.086 m from the shoulder, beyond the arm's reach bound of 0.990 m. At the pick it is 0.970 m.
    - Some point of the tray is inside the bound at both ends (0.735 m at the pick, 0.729 m at the place), so a policy holding the near rim is not ruled out. The bound is a triangle-inequality maximum, so being inside it does not prove a point is reachable.
    - That flag is not in the screening ledger or any run summary, so it was not visible beside the results.
    - Measured in the runs: the destination marker's centre is 1.04 m from the robot base, horizontally, and the nearest point of the 10 cm destination box is 0.97 m. No policy took its grasp point more than 0.81 m from the base in any of the 39 episodes.
    - The gripper opens to 0.104 m between its pads, and the tray's narrowest side is 0.313 m, so the tray can only be held by its rim.
  - **Placement numbers**, for the check below:
    - At the DROID home pose, the centre of the wrist image looks at the table 0.43 m ahead of the base.
    - A tray-top point 0.45 m ahead appears at row 391 of 720, above the gripper's own pixels, which start at row 432. At 0.55 m it appears at row 518. Beyond about 0.75 m it is below the frame.
    - The pick and the place are 0.45 m apart. A stance 0.5 m from the midpoint of that line, facing it, would put both 0.55 m from the base, if the table allows it.
  - **Next**, before any new paid screening:
    - Check the scene planner's robot placement, so the tray starts nearer the middle of the policy's view and the place is within reach. Run the free CPU arm-path check on the new plan and record its result beside the run. A `flagged` result is evidence, not a stop: the code keeps it advisory (`rigid_carry_verdict`), because a policy may hold the tray in a way the scripted carry did not try.
    - Check the prompt text.
    - Check the marker size.
    - Carry the scene's arm-path flags into the screening run summary, beside `observation_quality_flags`, as a flag and not a gate.

## G1 humanoid on website screening (audit, 2026-11-06)

This session owns the G1 rows (branch `claude/modest-hopper-102z18` in both repos). It read the code at `7f8728b` and read the host through the door between 14:26Z and 14:50Z. Nothing was launched, registered or paid.

**Where it stands.** The four HumanoidArena G1 rows have never run on the website path. In all 24 campaigns in the ledger (all capture-447), every G1 row is `unavailable` with `g1_beta_scene_packet_missing` and `runtime_candidate_binding_missing`. Both codes have one cause: the site has no G1 registration. The first is raised at `beta_policy_screening_capabilities.py:292-293`; with no binding, the plan then adds the second (`beta_policy_screening_plan.py:469-470`).

**What is built** (code and CPU tests only):
- planning;
- the automatic packet recipe;
- the one-shot paid session;
- the independent watchdog and scoped closeout;
- the controller's re-score;
- the `learned_policy` summary.

`test_beta_policy_screening_g1.py`, `test_beta_policy_screening_g1_prepare.py` and `test_operator_door_g1_registration.py` give 69 passed and 1 skipped (the skip needs an unprivileged fixture owner).

**What stops it, in order:**
1. **Nothing registers a website site.**
   - The only writer of `site_screening_candidates` is the door installer (`deploy/operator-door/operator_door/native_g1_registration.py:67-77`), and it needs a person's `authorization_reference`.
   - The natural automatic hook is `team_scene_packet.record_team_scene` (`team_scene_packet.py:1268-1291`). It runs as `blueprint`, which cannot write the root-owned `/etc/blueprint/team-evaluation-registry.json`.
2. **New: the shared G1 runtime source is gone from the host.**
   - The shared registry (`g1-team-campaign-registry.json`, `sha256:16fa2ace…`) points at `/mnt/blueprint-work/g1-cuda-runtime-source-7c1f528-20260926/native_task_runtime_source_packet.v1.json`, and the door returns `not_found` for that directory.
   - Only its build record remains: `g1-cuda-runtime-source-7c1f528-20260926-build.json`, a 4,638,507,022-byte packet with sha `8128c868…`.
   - The two G1 retirement records (09-27 and 10-23) do not list it, so how it was removed is unknown.
   - Until it is rebuilt or restored, every registration ends `g1_shared_source_verification_failed`, the manual door install included (`native_g1_registration_contract.py:449-466`).
   - The publisher source (receipt `4170b783…`) and the 38,195,671-byte robot USD are still present.
3. **No money check for G1 at planning.**
   - `candidate_gpu_blockers` skips G1 (`beta_policy_screening_gpu.py:110,112`), and no candidate gets a rate check before launch.
   - G1 takes the profile's shared cap, rate and TTL. The site overlay accepts only `native_g1` per row, so there is no G1-specific setting.
4. **Rights:** see the owner decisions below.
5. **Only rigid pick-and-place can reach G1.**
   - Mobile and navigation jobs are held before the scene build (`website_early_task_hold.py:94-114`).
   - On the website, mobile wording is more than a hint: `websiteSceneSponsorship.ts:240` gives such a job preparation spend but no execution grant (`website_scene_site_not_qualified`).
6. **A scored G1 row would be ranked.**
   - `website_candidate_selection.py:82-84` does not look at `ranking_eligible`, so a completed G1 row could be shown as chosen in simulation.
   - The WebApp's `choice_blocker` enum (`betaCandidateSelection.ts:38`) has no development-only value.
   - The task page shows no development-only boundary on any row.
7. **One generic error after the run.** `beta_policy_screening_launch.py:568-575` turns every `g1_beta_result_*` reason into `g1_beta_native_result_missing_or_invalid`.

**Corrections to the 11-06 map.** The rest of it checked out.
- The fit precheck maps `articulated_open_close` too (`website_robot_fit_precheck.py:68`).
- The site overlay compares 4 of the 6 source fields (`team_candidate_registry_reader.py:116-119`); `capabilities.py:287` checks all six.
- The registration contract and installer live in `deploy/operator-door/operator_door/`, not `src/`. A change to them needs a door upgrade.
- In `beta_policy_screening_g1_launch.py`, the gpu-canary arguments are at lines 64-68 and `join_result` at 78-107.
- The launch credit check needs the cap plus $1 (`provider_credit_admission.py:87`), which is $5 for a $4 cap. The $7.07 balance admits one G1 launch; $11 is the page line, not a launch floor.
- At planning the G1 quote is just the cap.
  - The 200 GB disk and the transfer quote are set when the bundle is prepared.
  - When an offer is chosen, compute plus 200 GB of storage must fit the hourly rate, and rate × minutes plus transfer must fit the cap (`vast_provider_adapter.py:1553-1555, 1816-1819`).
- 841757 is fixed in three places on the beta path:
  - the model-terms review receipt (`beta_policy_screening_g1.py:219`, `native_g1_beta_authority.py:38-43, 80`);
  - the authorization basis string (`native_g1_beta_authority.py:60`);
  - the tokenizer fallback folder (`native_g1_beta_tokenizer.py:19`).
- The native G1 team campaigns have 11 dispatch records under `/mnt/blueprint-work/pipeline-control-plane/native-g1-team-campaign-work/`. None completed. Besides the blockers already listed they include `vast_cuda_runtime_host_image_incompatible` and `vast_paid_launch_lock_busy`.
- `g1_provider_manipulation_pair_blocked` comes from the G1 pair runner (`native_g1_provider_runtime.py:450`): a pair fails unless both of its candidates complete. It cannot occur on the beta path:
  - the beta runtime never imports that runner (`native_g1_beta_bundle.py:23, 54, 60`);
  - the beta lane skips the policy-query checks (`adp_isaac_lab_arena_vast.py:1169`).

**The 09-27 DP trial, measured.** Read from `controller-fe6061cc-blueprint-run-20260927d3`, JSON and logs only.
- **Machine and money:**
  - one RTX A6000 at $0.5485/h, live 4,988 s (83 min);
  - Vast's posted charge was $0.903: GPU $0.675, disk $0.097, bandwidth $0.131;
  - provider zero was confirmed;
  - its limits were that lane's: $5 cap, $1.25/h, 4 h.
- **Setup:** about 12 min, from instance start at 23:17:24Z to the first worker at 23:29:05Z. It downloaded all four checkpoints (about 20.8 GB), 4.4 GB of runtime dependencies and the 339 MB bundle.
- **DP cell:**
  - the worker started at 23:29:05Z and reached its episode about 6.8 min later (cold Kit);
  - the next worker started at 00:18:48Z, so one 150-query episode (60 s simulated) with its media took at most 50 min;
  - the per-query records carry no wall-clock time, so the episode alone is not measured.
- **π0.5 cell:**
  - with Kit warm it reached its episode in about 1.5 min;
  - the run's output was 2.39 GB.
- **Why DP failed.** This was not a measurement of the policy:
  - Robot–background contact forces of 104–8,677 N appear in steps 1–9 (0.02–0.18 s), with the contact pair not identified.
  - From step 8 to the end the robot was outside the workspace.
  - The book never moved (translation 1.4 × 10⁻⁸ m, lift 0.9 mm), and task contact force stayed 0.
  - At its second query the policy already saw a state far outside its training range (raw values −37 to +22).
  - The retreat clearance reads −17.6 km.
  - That is a physics blow-up at spawn. The score's `collision_or_containment_failure` does not show it.
- **Prompt mismatch:** the policy got the site's sentence ("Pick up the open book…"). The checkpoint's trained prompt, which the server logs as its default route, is "Move the box from the table onto the shelf."
- **π0.5 result:**
  - its weights loaded ("All keys loaded successfully!");
  - it received its first query with 12.5% of state values outside the normalization range;
  - it returned no action before the worker's timeout;
  - the cause is not proven.

**Estimated cost and time per G1 beta session:**
- Setup: about 10–12 min.
- Cells: at most 50 min each, measured once; the code caps a cell at 55 min (`native_g1_beta_runtime.py:314`).
- A 4 h session therefore fits about 4 cells, not the 10 the plan lists. The session also stops at the first cell that does not complete (L319-322).
- At today's A6000 prices ($0.46–0.60/h with 200 GB disk), a full 4 h session costs about $1.9–2.4 plus about $0.1 transfer, under the $4 cap.

**Vast today** (14:32Z; free public offer search, verified on-demand, single GPU; nothing created):
- 48 GB RT parts the lane accepts:
  - RTX A6000: 4 offers at $0.40–0.51/h base, 2 of them with ≥ 200 GB disk;
  - RTX 6000 Ada: 2 offers at $0.51–0.53/h, both under 200 GB disk;
  - L40 and L40S: none.
- RTX PRO 6000 starts at $0.97/h.
- $0.80/h rents, but the pool is thin.

**Tokenizer folder:**
- The door refuses the folder and every receipt with "tokenizer" in its name (`secret_name_refused`).
- The only door code that checks those six files is inside `install-public-trlc-policy`, which also installs TRLC, so it is not a read-only check.
- Planning is the sanctioned check: once π0.5 has a registration, its row shows `g1_beta_selected_pi_tokenizer_unavailable`, `…_invalid`, or nothing.
- Not verified today.

**Host:**
- Disk headroom is `ok`, with 38.7 GB available above the floor and no refused roles.
- `/var/lib/blueprint` is 86.7% used and `/mnt/blueprint-work` 82.8%.
- A G1 collection reserves 4 × 4 GiB plus the bundle (`native_g1_beta_paid.py:97-104`).
- Rebuilding the runtime source needs about 4.6 GB more.

**Where to watch a G1 run.** All reads are JSON or text through the door.
- Queue: `/var/lib/blueprint/pipeline-control-plane/beta-policy-screening/`, holding `screening_ledger.v1.json`, `plans/`, `publications/<campaign>.json` and `attempts/<id>.attempt_dir.json`.
- Attempt `A`: `/mnt/blueprint-work/beta-policy-screening-work/attempts/screen-<id>/`:
  - `runtime_inputs/session_authority.json`;
  - `bundle/native_g1_beta_provider_bundle.v1.json`;
  - `prepared.json`, `paid_admission.json` and `allocator_result.json`;
  - `provider_absence/<digest>.json` (the scoped closeout).
- Provider run: `A/allocator/attempts/attempt_001/`:
  - `vast_provider_run/vast_onstart_container.log`, `vast_budget_ledger.json` and `vast_runtime_phase_log.jsonl`;
  - `independent_vast_watchdog/groot_oscar_runpod_canary_watchdog.json` (a legacy name);
  - `immutable_execution/native_g1_beta_session_result.v1.json`;
  - per cell: `cells/<cell_id>/episode/native_g1_shared_scene_episode_trace.v1.json` and `query_checkpoints/`.
- Read behaviour from the trace and the score's `event_ledger` (contacts, forces, workspace steps, object motion), not from the outcome string.

**Owner decisions, asked 11-06** (each with this session's recommendation):
1. **Rights scope.**
   - The 09-25 approval covers internal development simulation of scene 841757 only. Its non-scope excludes a production profile.
   - Recommendation: decide model by model.
     - DP: HumanoidArena source MIT, ModelScope label Apache 2.0, SONIC weights under the NVIDIA Open Model License. If you are satisfied with those terms for private customer-site screening (a private count summary, no media, no redistribution), approve DP.
     - π0.5: hold it. Its config says `license: null`, its `pi05_base` terms are inherited, and its tokenizer is the gated Gemma one.
   - **Until you answer, no G1 launch for a customer site.**
2. **Who registers a site.** Recommendation: one standing approval, recorded once and scoped by decision 1, so the service registers each pick-and-place site after its scene packet completes.
   - Registration grants no spend.
   - Planning and launch still re-check consent live.
   - The alternative keeps a one-tap door request per site.
3. **Money.**
   - Recommendation:
     - keep the $4 cap, $0.80/h and a 4 h TTL for G1;
     - plan 4 cells per session instead of 10;
     - G1 shares the $30 site budget, with no increase.
   - Top up Vast to clear the $11 page; $7.07 covers one $4 launch at a time.
   - For the first proof, capture-447 has $3.37 left, less than one G1 run. Recommendation: the next new pick-and-place site rather than raising capture-447.
4. **Navigation goal authority.** Recommendation: yes.
   - Let the site's confirmed task brief plus a machine-composed authority replace the named `human_reviewer` / `confirmed_by_team_id`.
   - It would be recorded as a disclosed assumption, still `development_only`.
   - That requirement protects task truth, not privacy, rights or money.

**Owner answers, 11-06 15:07Z (09:07 CST), in this session:**
1. **Rights.** The owner's words: "sept 25 is out of date - we're being far too strict/have far too many rules - g1 should be an option to choose to eval for all sites/tasks".
   - This session reads it as: all four G1 candidates, DP and π0.5, are approved for private screening on every site and task.
   - The authority's `authorization_basis` is now `owner_approved_g1_screening_for_all_sites_and_tasks_2026_11_06`.
   - The 841757 receipts still pin the exact model artifacts.
   - Public media, model redistribution, ranking, qualification and physical claims stay false; the owner did not change them.
2. **Registration:** approved. One standing approval; the service registers each site by itself.
3. **Money:** approved.
   - $4 cap, $0.80/h and 4 h for G1, with 4 cells per session.
   - G1 shares the $30 site budget, with no increase.
   - The owner tops up Vast.
   - The first proof is the next new pick-and-place site.
4. **Navigation goal:** approved. The site's confirmed task brief replaces the named human reviewer, recorded as a disclosed assumption and still `development_only`.
- **Runtime source:** "approve the rest" is read as approving the byte-identical restore, this session's stated preference.
- **"All tasks" is not yet true in code.** The G1 packet recipe and the runtime support only `rigid_pick_place`. Navigation is Phase D of the plan, and other task families (articulated, pouring and so on) have no G1 recipe yet.

**Next, without waiting on the decisions:**
- the G1 money check at planning;
- the development-only choice blocker (WebApp first, then the Pipeline);
- the runbook's stale $15;
- a plan to rebuild the runtime source from its build record.

**Progress, 11-06:**
- WebApp [#1225](https://github.com/ognjhunt/Blueprint-WebApp/pull/1225), merged 14:55Z. The website accepts `development_only_reference` and shows such a row as a development check, never ranked or chosen. Nothing emits the value until the Pipeline change below deploys.
- In the Pipeline PR from this branch:
  - the selection marks scored G1 rows `development_only_reference`;
  - planning checks G1 against its own GPU lane;
  - the G1 runbook and screening docstrings say $30;
  - `docs/G1_WEBSITE_ENABLEMENT_PLAN.md` holds the plan: restore or rebuild the runtime source, automatic registration, money, a spawn check, and navigation.
  - It ships with the first attested deploy after the owner's Bandit review.
- Automatic G1 registration (owner answer 2): the screening worker registers each pick-and-place site itself into a service-owned overlay from the pinned `config/native_g1_shared_inputs.v1.json`; planning stays the verifier. It registers nothing until the runtime source is restored and the change is deployed.
- [#3420](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3420) merged (92de2d9): the owner's decisions, the `restore-g1-runtime-source` door operation, and the Bandit triage renewal. The owner chose to renew all 96 entries; each now reads reviewed 2026-11-06, expiring 2027-02-04.
- [#3424](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3424) merged (3f2ceb6), on the owner's "make g1 eligible to be chosen as the winner too". A scored G1 row now competes like any learned policy and can be chosen; the `development_only_reference` marking from #3420 is gone. The claim ceiling stays `development_only`.
- Door and deploy, from the door's request log:
  - 16:31:42Z: `door-upgrade` to 92de2d9.
  - 17:04:34Z: `deploy` of a14db1c, the receipt at 17:19:40Z. It ran outside the 15:00Z window, on the owner's explicit "do all this", with no paid stage active, 2 h after the 15:00Z deploy.
  - 17:20:18Z: `door-upgrade` to a14db1c.
- Runtime source restore:
  - The plan (17:21:04Z) passed: the object is present, its sha and size match, and 34 GB is free against 4.9 GB needed.
  - The apply (17:21:38Z) refused, because the service user cannot create the target directory under the root-owned `/mnt/blueprint-work`. Nothing was copied.
  - The fix (the door script creates only the pinned directory, as root) is in #3426 and needs a door upgrade.
- [#3426](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3426) (open) holds automatic registration plus four more changes:
  - **Privacy:** consent is read live before every registration row, and a refusal removes the row. Withdrawal deletion now deletes the site's registration files and G1 packets (`website_capture_withdrawal_native_g1`).
  - **Main's reds, carried so its full suite can pass:**
    - #3427's `success_rule` is now admitted by the retirement observer.
    - #3428's hold split, ported.
    - Withdrawal deletion is now its own command (`python -m blueprint_pipeline.website_capture_withdrawal_deletion`), so the intake no longer reaches the hot lane. That had been red in the nightly since 11-04.
- **Privacy finding, decided by the owner:** withdrawal deletion had never deleted a site's compiled team scene halves (`task-evaluation-inputs/team-scene-halves`). These hold collision and appearance data derived from the capture, and earlier receipts were silent about them.
  - The owner decided "yes delete the team scene halves on withdrawal too". Withdrawal now deletes the site's halves and every record pointing at them (`website_capture_withdrawal_team_scene`): the team registry's derived rows, the team scene packet queue's records, and the probe queue's entries.
  - Probe copies: each robot-free probe run keeps a sealed bundle built from the half. The owner chose "Delete once settled", so withdrawal deletes a run's bundle and output once its money is final, and keeps the records settlement replays from (`website_capture_withdrawal_rigid_probe`).
  - Unsettled probe money: a funded run not yet settled when the deletion ran could never settle afterwards, because the scene-file deletion removes the capture's task context that settlement reads. The owner decided "make the deletion wait until probe runs settle", so any job whose money may still settle is now `unresolved` (`rigid_probe_money_not_final`) and the apply refuses until the runner settles it. A held settlement keeps the deletion waiting.
- Spawn check merged ([#3429](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3429), 8dc96be). Before funding, Codex's review added a live consent read ahead of measuring an older packet.
- 8dc96be (#3426, #3428, #3429) deploy requested by the library-aisle session at 22:20:23Z, after main's attestation at 22:19Z. dfd62ff got no attestation because of an order-dependent pinned-client test, fixed in #3430.
- 8dc96be became active at 22:32:27Z (deployed, `commit_proven`), with no paid stage active.
- Door and restore, from the door's request log:
  - 22:32:56Z: `door-upgrade` to 8dc96be, finished 22:33:17Z.
  - 22:33:44Z: restore plan, `planned`. The object was present with sha and size matching; 32.3 GB free against 4.9 GB needed.
  - 22:34:20Z: restore `--apply`, `restored` at 22:37:38Z. The packet matches `sha256:8128c868…` (4,638,507,022 bytes) and the receipt matches `sha256:b303f301…` (44,943 bytes). No provider mutation.
- First automatic registration, capture-447 at 22:40:34Z:
  - DP and π0.5 manipulation: `registered`.
  - Both navigation rows: `g1_current_navigation_goal_authority_missing`, as expected for a pick-and-place site.
  - The site has $3.37 of $30 left, below one $4 G1 run, so its G1 quotes defer with `site_screening_budget_insufficient`. The first paid G1 proof stays the next new pick-and-place site.
- First spawn check on the real 38 MB Arena USD, on capture-447's G1 packet:
  - `clear`: 71,464 scene samples, no overlap, no unreadable collider, the first searched stance kept.
  - 7 bodies have no collider and are ignored: `d435_link`, two IMUs, `mid360_link`, `pelvis`, and two waist links.
  - The left sole is 1.4 mm above the floor. The right sole has no upward-facing scene surface within 10 cm of it: a hole or steep patch in the scanned floor.
  - The check measures overlap, not support, so this was neither a gate nor a flag. The owner asked for a warning ("add the foot warning"): [#3433](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3433) flags a foot with no floor within 10 cm, or a sole more than 2 cm above the floor, as `g1_spawn_foot_unsupported` in `setup_quality_flags`, never a gate. Capture-447's existing report raises it for the right foot.
- Merged 11-06 and 11-07 on the owner's word: [#3432](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3432) (50038e2), [#3433](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3433) (de33929) and [#3434](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3434) (74d5275, "make the deletion wait until probe runs settle").
- 682d098 (#3431-#3435) deploy:
  - The owner approved it off-window ("approve the off-window deploy for 3435"); #3432 and #3434 are privacy fixes.
  - The library-aisle session requested it at 01:48:25Z on 11-07 (request 20261107T014825Z-deploy-b391aab8), with no paid stage active.
  - It was active at 02:01:08Z: `deployed`, no blockers, `commit_proven`.
  - Main's CI on 682d098 failed only "GR00T OSCAR external prerequisite pins", on an HTTP fetch of three external repositories. That job passed on the three commits before, and the door's own attestation check passed. No door upgrade was needed, because the release has no door code.
- Scene retirement leaves the G1 overlay row and `native-g1/` packets in place. That is storage, not privacy, because withdrawal now deletes both. It is a follow-up.
- **pi0.5 language files, 11-07.**
  - **Problem.** Screening holds both pi0.5 rows with `g1_beta_selected_pi_tokenizer_invalid`. The retained folder (`native_g1_beta_tokenizer.RETAINED_TOKENIZER_DIR`) exists, but its files fail the pinned inventory. The inventory's own pin (`PI_AUXILIARY["inventory_file_sha256"]`) still matches.
  - **Owner, relayed by the library-aisle session:** "lets do option 2" (about 23:05Z), a door operation that restores and verifies the files the way `restore-g1-runtime-source` did; then "Gemma terms OK" (about 23:10Z), approving development-simulation use of pi0.5's Gemma tokenizer under Google's Gemma terms. The source is a verified copy from a retained bundle on the host only: no Hugging Face, no credential, no network, no money.
  - **Operation.** `restore-g1-pi-language-assets` (module `native_g1_pi_language_asset_restore`; plan, then `--apply`).
    - It searches only `native-g1-team-campaign-work/g1-<64 hex>/bundle/` for the two G1 bundle names and takes the first whose six embedded files all verify. None verifying refuses `g1_pi_language_assets_no_verified_source`, listing every bundle checked with a reason.
    - It sets the invalid folder aside as `.pi-tokenizer-f1eaa13.invalid-<UTC>` after recording its file names, sizes and hashes. It writes the verified files into a fresh sibling, verifies them, renames that into place and verifies again. Nothing is deleted or overwritten.
    - A folder that already verifies is a no-op.
    - Records: `results/<id>.g1-pi-language-assets.json` and `g1-841757-development/pi-language-assets-restore-<UTC>.json`. Neither name contains the word the door refuses to read.
  - **Ships** with a joint `upgrade-door` and a deploy after the current paid DP run settles. Until then the door answers `kind_unknown`.
- **First G1 run on a website job, 11-07 (library aisle, `site-capture-5b067498…`).**
  - **Registration, 22:47:43Z (release 008142c):** the service registered both `_vision_navi` rows by itself (`service_automatic`), bound to the confirmed brief's context (1535db…), with 0 allocations. The manipulation rows were refused as `task_mismatch`.
  - **Plans:**
    - The 22:48:54Z plan had both navigation rows unavailable (`g1_beta_scene_packet_missing`): the family pass read the profile before registering (fix in #3463).
    - The 22:55:48Z plan (`screening-83766945…`) selected DP: 4 episodes, $4.00 cap, `setup_quality_flags: ["g1_scene_floor_estimated", "g1_spawn_foot_unsupported"]`.
    - π0.5 navigation was `g1_beta_selected_pi_tokenizer_invalid`; see the language files above.
  - **Paid run:** attempt `screen-baf4d7ec…`, Vast instance 59633791, launched 23:01:22Z, settled 23:18:40Z.
    - Spend: an estimated $0.40 of the $4 cap ($0.09 runtime, $0.31 transfer; the actual figure isn't available from the provider API). No continuing spend, staged objects absent.
    - Outcome: the GPU sanity check and the Isaac smoke test passed. The G1 runtime then exited 2 at import (`ModuleNotFoundError: jsonschema`, via `native_g1_beta_runtime._inputs` → `beta_policy_screening_g1` → its catalog module → `beta_policy_candidate_catalog`).
    - No first observation, no policy query, no episode. Ledger: `blocked`, `g1_beta_native_result_missing_or_invalid`.
  - **Fix:** #3463 imports `seal_catalog` lazily and adds a guard test with `jsonschema` blocked. The blocker is a harness failure, so after the deploy the DP row is planned again once under the existing bounded retry, inside the site's allowance.
- **Deploy 18bb85a (#3463, #3464), 11-08.**
  - The owner said "deploy now" to this session (about 23:57Z), off-window. Earlier, relayed by the library-aisle session at about 23:55Z, they had said "yes" to the off-window `upgrade-door` and to adding the restore to the restricted door profile.
  - Pre-checks at 00:14Z: release 008142c, no hold, no request, no paid lock, nothing active. The library-aisle session had notice.
  - `20261108T001424Z-deploy-27d110dc` made 18bb85a live and proven, with no blockers; the deploy held the paid-launch gate while it ran. `20261108T003142Z-door-upgrade-48bf112f` upgraded the door to 18bb85a.
- **pi0.5 restore plan, 00:32Z: refused, and the real cause found** (`20261108T003244Z-restore-g1-pi-language-assets-fc397a01`, plan, nothing written).
  - None of the 12 campaign bundles carries the files (`bundle_member_missing`).
  - The folder's six files sit under `assets/`, at the pinned sizes, with both sha256-pinned files matching. The resolver read the parent, so every file was "missing" there.
  - Fix (next PR): `RETAINED_TOKENIZER_DIR` points at `assets/`. Every use still verifies each file. No host write is needed, and the restore becomes a no-op.
  - The TRLC pi0.5 readers (`trlc_pi05_assets.RETAINED_TOKENIZER_DIR`, the door's `TRLC_TOKENIZER_ROOT`) read the same parent; that's left to the TRLC lane.
- **DP attempt 3, 11-08: the runtime got past start-up and stopped at the policy's dependencies.**
  - 44d78b7 (#3467, #3468) was live at about 04:38Z. Campaign `screening-744c13fa…` (04:47Z) selected DP. π0.5 was queued behind it.
  - **Paid run:** attempt `screen-5c16f94b…`, Vast instance 59667028, launched 04:53:46Z, settled 05:25:31Z.
    - Spend: an estimated $0.67 of the $4 cap ($0.23 runtime, $0.43 transfer; the provider API gives no actual figure). No continuing spend, staged objects absent.
    - The GPU check, Isaac smoke, bundle, native provisioning and the import preflight all passed. All four cells were void at `policy_dependencies` (`g1_beta_policy_dependencies_failed`): no policy query, no episode scored. Flags: `g1_scene_floor_estimated`, `g1_spawn_foot_unsupported`.
  - **Cause:** the runtime collapsed the exception to the stage's generic code, so the G1 session worked it out from the code and the host's JSON.
    - A free local re-run of the 55 public wheel downloads, with the production code, verified all 55.
    - The other 41 wheels are reused from the runtime source packet. On the host packet's receipt, 40 match the dependency profile and triton 3.6.0 does not: the profile pinned PyPI's build (188,266,850 bytes, `74caf5e3…`), while the packet carries the PyTorch index's build of the same version (188,273,546 bytes, `6f5928e6…`, listed on the index with that sha).
    - `verify_wheelhouse` refuses the mismatch. Its code ends `:<file name>`, which the projection drops. π0.5 uses the same profile and would have failed the same way.
  - π0.5 is `blocked` with `beta_screening_held_after_launch_failure`, unspent. Both rows are planned again after the next deploy: DP's all-void run is its third harness failure of the 7 allowed.
  - **Fix (PR below):**
    - the profile reuses the packet's triton, with the manifest resealed;
    - the bundle compares every reused wheel with the packet before any spend (`g1_beta_dependency_runtime_packet_wheel_mismatch`);
    - the runtime keeps a bounded specific reason, such as `g1_beta_dependency_wheel_file_invalid__triton_…`, or the stage plus the exception class. No URL or path is kept.
  - G1 spend on this site so far: $1.59 ($0.40 + $0.52 + $0.67), inside the $30 site limit.
- **Deploy 6a181b1 (#3470), 11-08, in the 15:00 UTC window (D-08).**
  - The library-aisle session merged #3470 at 06:33Z, with CI green and Codex clean. The two sessions agreed the G1 session would deploy it in the window. It was not a money, privacy or rights fix, so it was not deployed overnight.
  - Pre-checks at 14:57Z: release 44d78b7 proven, no activation hold, no active units, every paid-launch lock free, no screening row running, launching or preparing, no door request pending. The library-aisle session had notice.
  - `20261108T150013Z-deploy-3c635fc8` (requested 15:00:13Z, waits for idle) made 6a181b1 live and proven by 15:18:00Z, with no blockers. Receipt: `iteration_6a181b180efb_door.json`.
  - The coordinator re-planned by itself: campaign `screening-bbb6ab8b…` at 15:26:48Z, superseding `744c13fa`. DP launched at 15:31:26Z. π0.5 waited, one run at a time.
- **DP attempt 4, 11-08: through the dependencies to the first cell, stopped at the media toolchain.**
  - Attempt `screen-a5b35b46…`, launched 15:31:26Z, settled 15:56:15Z.
  - Spend: an estimated $0.62. G1 spend on this site is now $2.21 of $30.
  - **The triton fix held.** The policy runtime built (`offline_import_probe_passed`), the selected models staged, and the SONIC CUDA sessions were ready.
  - **Where it stopped:** cell 0's native worker failed its dependency preflight (`g1_worker_dependency_preflight_failed:native_task_dependency_missing:ffmpeg,…:ffprobe`) at `scene_build`. Cells 1–3 were not attempted. No policy query, nothing scored, all four cells void. Flags as before.
  - **Cause:** the pinned Isaac image has no ffmpeg. The development and team G1 entrypoints install it with apt before provisioning (`native_g1_provider_bundle`, `native_g1_team_provider_bundle`). The screening entrypoint never had that step.
  - **Fix (this PR):** the screening entrypoint installs ffmpeg the same way, before provisioning. If ffmpeg or ffprobe is still missing, it writes a typed failure (`g1_beta_media_toolchain_unavailable`) within the first minute and exits.
  - This is DP's fourth harness failure of the 7 allowed. π0.5 will be held unspent again. Both are planned again after the next deploy.
- **a13381d (#3471) live, 11-08 16:30Z; DP attempt 5 and π0.5's first run: neither reached a machine, $0.**
  - The library-aisle session deployed it under the owner's "deploy anything waiting" (`20261108T161353Z-deploy-7df3ba7c`). The coordinator re-planned at 16:38:35Z (`screening-b652ad8f…`).
  - **DP, 16:43Z** (`screen-1fbd8851…`): no Vast offer qualified. Of 25 offers with ≥48 GB at ≤ $0.80/h, 2 had a known-good Isaac driver, and neither fit the $4 cap once transfer was added. The offer-shortage retry made a fresh attempt on the same reservation.
  - **DP retry, 17:04Z** (`screen-bedc625e…`): refused before spawn, recording only `beta_screening_prelaunch_refused:ValueError`.
    - The class's capital letter failed the ledger's code rule, so the row shows `beta_screening_not_allocated`.
    - The cause can't be recovered. It isn't the quote (valid until 11-09) or the G1 registration (unchanged since 11-07).
    - #3473 makes such a refusal record its typed reason.
  - **π0.5, 17:14Z** (`screen-ef4ed3cd…`): its first G1 run passed the pre-launch checks. The G1 paid preflight then refused with `g1_beta_collection_capacity_insufficient`.
    - It reserves 4 × the output bound plus the bundle (17.38 GB) on the work volume to collect results, and 17.03 GB of headroom was left above the floor.
    - DP passed the same check at 16:43Z. Each attempt keeps its bundle under `beta-policy-screening-work/attempts` (18.4 GiB), so retries shrink the headroom.
  - **Host disk:** `/mnt/blueprint-work` is at 90%. Alerts are paging for unclassified storage over budget (206 GB vs 32 GB), unowned scratch (88 GiB in 406 folders) and ineffective reclaim. The largest roots:
    - `atlas-beta-dishwasher-20261021`: 28 GB
    - `scene-retirement-runtime-sdk-inputs`: 27 GB
    - `flora-episode-benchmarks`: 25 GB
    - `internal-team-evaluation-diagnostic-20261015`: 11 GB
  - **Owner's call:** what to reclaim. No sanctioned door operation deletes these, and nothing was deleted. A smaller collection reservation would be a capacity decision too: real outputs so far were 10 KB–40 MB against the 16 GiB bound.
  - Both rows are blocked unspent and are planned again after the next deploy. G1 spend on the site is still $2.21 of $30.
- **Owner decision, 11-08 about 18:50Z** (12:50 PM CST), relayed by the library-aisle session, verbatim: "yes prune".
  - **The question put to them:** delete the bundle file only from attempts that provably never reached a GPU provider (refused before spawn, no qualifying offer, a preflight refusal). Keep every receipt, the bundle's sha256 included. Attempts that ran keep their bundle as evidence.
  - It amends the "never evicted" note on `beta-policy-screening-work` for those attempts only.
  - **Change (this PR):** `beta_screening_unspent_bundle_prune` runs once per screening worker tick, before any launch, and writes a `bundle_pruned.v1.json` receipt.
  - **Measured on the host:** today's three $0 bundles are 195–202 MB each, about 0.59 GB together, not the 1 GB first estimated. The 18.4 GiB under `attempts/` is spent runs' evidence, which stays.
  - **Effect:** the prune clears the 0.35 GB shortfall for DP's next attempt, but only just. A durable fix needs work-volume space or an audit of the collection reservation's 4× multiplier; both are owner calls.
  - The approved 10-15 diagnostic folder (11 GB) is on `/`, while the G1 preflight measures `/mnt/blueprint-work`. Deleting it helps the root disk, not G1.
- **G1 collection reservation audit, 11-08** (asked for by the library-aisle session; capacity accounting, not money):
  - **Writes during collection:** the run's hold covers the downloaded output ZIP (`vast_provider_run/`) and its extraction (`immutable_execution/`). Both are bounded by the 4 GiB session limit: the runtime stops retaining past it, and the transport refuses an oversize ZIP by name. Staging is emptied after upload. Measured on DP attempt 4: nothing else large stayed.
  - **Defect found:** the extraction takes its own reservation, but the G1 lane never exported its hold as "enclosing" (the embodiment lane does). So the extraction counted the run's hold as another writer's too, and a real output (2.2 GiB for past G1 runs) would have been refused right after a paid run.
  - **Fix:** the lane exports its hold to its collection, and reserves 2 × the session bound + the bundle (about 8.8 GB) instead of 4 × + bundle (17.4 GB). Today's 17.03 GB admits DP and, after a full 2.3 GiB run is kept, π0.5. Both refusals stay.
- **985c482 live, 11-08 19:43Z** (#3473, #3475, deployed by the library-aisle session).
  - The first worker ticks pruned 16 older $0 bundles, then today's three (195.6, 195.6 and 202.6 MB, each with its receipt). Work-volume headroom went from 16.80 to 20.98 GB.
  - Re-plan: `screening-a3b3c62f…` at 19:49:30Z.
- **Milestone: DP attempt 6, the first G1 episodes scored on a website job, 11-08.**
  - Attempt `screen-2185c755…` on Vast 59772559: up at 19:59Z, settled at an estimated $1.14. G1 spend on the site is now $3.35 of $30.
  - The learned policy was queried (3 rollouts, no scripted controller).
    - Cells 0 and 1 scored failure (`g1_native_deterministic_task_score`): 0 of 2, success rate 0.0.
    - Cell 2 is void with `g1_beta_output_byte_budget_exhausted`; cell 3 was not attempted.
    - Flags: floor estimated, spawn foot unsupported. Development-only, under the navigation allowance.
  - Collection worked under the new hold: a 3.94 GB output ZIP was downloaded and extracted.
  - **Cause of the void cells:** each cell keeps 4,000 PNG frames under `episode/media/<candidate>/frames/` (948 MiB) beside the `head.mp4` and `overview.mp4` encoded from them (26 MiB). Two cells' frames fill the 4 GiB session budget.
  - **Second finding:** review videos were reported `none_found`. Retention recognized only the DROID layout (`cell_runs/NN/episodes/media/…`), not G1's `cells/<cell>/episode/media/<candidate>/<camera>.mp4`.
  - **Fix (this PR):**
    - the runtime drops a closed cell's frames once its MP4s exist, keeping the frame manifest; nothing verifies against the frames;
    - retention recognizes the G1 layout.
    - DP attempt 6's own videos aren't backfilled, because a recorded `not_retained` is never retried. Future runs keep theirs.
  - **Correction, the same day: the two "failures" measured the scene, not the policy.** Both cells recorded root height drift of 16,139 m and 14,653 m over 3,001 samples, ending 3,360 m and 3,046 m from the goal. That is free fall: the robot fell through the scene.
    - The packet's spawn check had found no collision near the spawn (`g1_spawn_background_empty_near_robot`, both soles with no floor, hence `g1_spawn_foot_unsupported`).
    - The derivation disclosed `g1_pelvis_0.79m_above_compiled_floor_profile_height_not_measured_from_this_usd`.
  - **Fix (this PR):** a navigation score with root drift past 3 m is void (`g1_robot_fell_through_scene`). The screening harness revision rises to 2, so G1 results made before are not counted and DP is planned once more.
  - **Root cause (narrowed, open):**
    - The library session's levelling records show the collision copy already normalized to Z-up metres, with world bounds that cover the spawn, and the spawn on the walked path.
    - The packet's per-offset spawn reports find collision 15 cm left and right (1,028 and 2,507 samples) but no floor under either sole at any of the four stances. So the scene is roughly in place and the levelled floor patch is not under the robot: either it sits elsewhere, or it lacks an enabled collision API.
    - The levelling stores only the patch's extent, not its centre.
  - **Guard and diagnostic (this PR):**
    - A start offset with no floor under either foot is not funded (`g1_spawn_floor_absent`), and a row with none left is refused before any rental.
    - Planning then writes `native_g1_spawn_background_diagnostic.v1.json` once beside the packet: per mesh by index, the collision flag, face count, transform scale and world bounds; faces within 1 and 2 m; their height histogram; and faces over the spawn with their height range. Counts only, never mesh bytes.
    - The patch is the mesh with about 336 faces, so the next planning pass on this site shows which case it is.
    - Review fix: the plan's descriptor check had accepted only `g1_spawn_overlap` as a dropped-offset reason. It now also accepts `g1_spawn_floor_absent`; both reasons are imported from the spawn check.
- **π0.5's first G1 run, 11-08 21:35Z: refused at spend admission, $0.**
  - Attempt `screen-dffb7257…` on 985c482. The money gate refused with `spend_admission_lock_required_provider_billing_missing:vast`: no provider call, no allocation, reservation released.
  - The gap was temporary. At 22:13Z the lock's billing export covers Vast again ($475.29) and admission is open. The same refusal hit DP at 02:27Z, so it recurs.
  - The row stays blocked, unspent, and is planned again after the next deploy. With the floor guard live, this navigation row will be refused at planning (`g1_spawn_floor_absent`) and the diagnostic written, which is the next step anyway.
  - Retrying a `billing_missing` refusal automatically is a money-policy change; it stays the owner's call.
- **c855bf4 live, 11-08 23:03:53Z** (#3476, #3477, #3478 and #3480, deployed by the library-aisle session).
  - Re-plan `screening-2f2c4f5f…` at 23:09:34Z. Both navigation G1 rows (DP and π0.5) are refused at planning with `g1_spawn_floor_absent`, at $0. The guard works: no rental for a robot with no floor.
  - **Floor diagnostic** (`native_g1_spawn_background_diagnostic.v1.json`, counts only):
    - The packet's scene collision is **one mesh**: 395,205 faces, collision enabled, scale 1, Z-up, metres. Its bounds (x −5.02 to 6.54, y −2.54 to 2.67, z −0.52 to 3.99 m) contain the spawn (1.04, 0.16).
    - **No face lies over the spawn point**, not even by its xy bounds.
    - Within 2 m of the spawn there are 72,560 faces. Their mid heights sit mostly between 0.5 and 2.75 m (shelving and walls). Only 2,630 are between −0.75 and +0.25 m, so floor fragments exist nearby but not under the robot.
  - **Root cause** (corrected by the library session the same evening): the reconstruction has a hole in the aisle floor where the walk began, because a camera never films the floor under its own feet. The 11-07 fallback patch (336 faces) **is** merged into the mesh (398,036 − 3,167 + 336 = 395,205), but it sits where the scan did see floor, not under the spawn. My first reading here, that the patch was missing, was wrong.
  - **Fix:** [#3484](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3484) (levelling v8) fills a flat floor at the levelled floor height in every 25 cm cell within 0.5 m of a camera footprint. This covers a stance and its ±15 cm offsets. It is disclosed as `walked_floor` (`development_only_estimate`, basis `floor_under_the_filmed_path`) and raises `g1_scene_floor_estimated`. The G1 preparation's disclosed assumption now describes that floor too. The re-derive also waits for the re-issued navigation intake, then one deploy and `--resume-preparation`. The spawn check confirms the floor at planning.
- **d337b41 live, 11-09 02:10Z; library re-derived on levelling v8, 02:27–02:38Z** (deployed and run by the library-aisle session).
  - The floor is filled under the filmed path: 71 cells, 142 faces, from 41 cameras. Handoff `intake_ready` at 02:47:08Z.
  - Plan `screening-9d066aab…` at 02:46:05Z. The new packet's spawn check reads **clear**, with both soles' floor at 0.0 m at the spawn and at all four start offsets. No `g1_spawn_floor_absent`.
  - **DP's walking run** (`screen-4430854d…`, Vast, launched 02:51Z, settled at an estimated $0.50): **no episode**. Every cell is void with `g1_beta_media_toolchain_unavailable`, and the policy was not queried.
    - The run's own install log shows that, after the index update worked, every package fetch from `archive.ubuntu.com:80` timed out or could not connect. This depends on the machine: attempt 6 installed ffmpeg on another one.
    - This is DP's fifth harness failure of the 7 allowed. π0.5 is held, unspent (`beta_screening_held_after_launch_failure`). Both are planned again after the next deploy.
  - **Fix (this PR):** the entrypoint sets apt retries and fetch timeouts and bounds each apt step (180 s update, 300 s install). After a failed install it rewrites the Ubuntu sources to `https://mirrors.edge.kernel.org/ubuntu` (which carries noble, noble-updates and noble-security, and the same ffmpeg build) and tries once more. The typed refusal stands when neither delivers.
- **f1d69a9 live, 11-09 03:53:55Z** (#3488, #3489, deployed by the library-aisle session). Re-plan `screening-82f7c4d3…` at 04:00:11Z.
  - **DP, 6th try** (`screen-1d379227…`, 04:05Z): refused at spend admission with `spend_admission_lock_required_provider_billing_missing:vast`, $0, no provider call. It is not a harness failure, so DP stays at 5 of 7. This is the third such refusal in about 26 hours (11-08 02:27Z, 21:35Z, 11-09 04:05Z); each waited for a deploy.
  - **π0.5's first walking run** (`screen-a279bdb2…`) launched at 04:19:11Z.
- **Owner decision, 11-09 about 04:32Z (10:32 PM CST), relayed by the library-aisle session: "yes".** The question put to the owner, verbatim: "Should the system automatically retry a run refused only for this reason [`spend_admission_lock_required_provider_billing_missing:<provider>`, $0 spent, reservation released] once the billing reading is back? All the money limits would still be checked exactly as now."
  - Scope as relayed:
    - the only trigger is a refusal whose sole cause is a missing provider billing reading in the spend-admission lock, with nothing spent and no provider call;
    - the row becomes eligible again once the lock covers that provider on a later tick;
    - every money check runs again unchanged: per-run cap, $30 site limit, job ceiling, $200 monthly cap, spend admission;
    - it is not a harness failure;
    - it is bounded, and each re-admission is recorded with its reason;
    - no other refusal class changes.
  - **Built (this PR):** the coordinator re-admits such a row under a fresh identity holding the same reservation.
    - It launches only once `billing_covered_provider_ids` in the lock includes the provider, and the launch preflight then runs every money check again.
    - At most 6 re-admissions per row, 2, 4, 8, 16, 30 and 30 minutes apart, and none more than 24 h after the row's first such refusal. Past either bound the refusal stands.
    - Each closed attempt keeps `terminal_reason` `spend_admission_lock_provider_billing_missing` and the provider, and the row counts `billing_missing_retries`.
- **π0.5's first walking run, 11-09: no rental, $0.**
  - Attempt `screen-a279bdb2…` (04:19Z) was refused by the G1 allocator with `spend_admission_lock_stale`. The coordinator's stale-lock wait re-admitted it as `screen-7be27d37…` (generation 1).
  - At 04:33Z the website's execution control refused the fresh attempt with HTTP 409 (`beta_screening_prelaunch_refused:beta_screening_execution_control_http_409`). The row is blocked, unspent, and is not a harness failure (π0.5 at 0 of 7).
  - **Cause:** the G1 session derived its run id, and so its resource name, from the plan, candidate and admission only. Every re-admitted attempt therefore reused the first attempt's resource name. The website refuses a control binding that repeats an earlier attempt's resource as `screening_control_identity_conflict`, which it returns as a 409. The native-arena lane binds its run to the attempt directory and never hit this.
    - Every in-campaign G1 re-admission was affected: the stale-lock wait, the GPU-offer wait, transport retries, and the billing wait above.
  - **Fix (this PR):** the G1 session authority takes the attempt id, and its run id and resource name are bound to it. A restart of the same attempt rebuilds the same run, and an attempt already prepared keeps its own.
- **b85ac9e live, 11-09 05:25:12Z** (#3490, #3491, #3492). Re-plan `screening-be4b1182…` at 05:33Z.
  - DP's 6th try hit `spend_admission_lock_stale` (`screen-314469ef…`). It was re-admitted as `screen-bea675d4…`, which **passed the execution control** (the run-id fix works) and launched at 05:49:39Z on Vast 59843942 (RTX A6000).
  - Heartbeat, GPU sanity, Isaac smoke, bundle download and dependency cache all passed. The provider log then stopped at `BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED`.
  - After about 32 minutes live (1,943 s) the controller stopped waiting, found no upload (`provider_output_get_url_download_failed`, 404) and tore the instance down, confirmed absent. Result: `g1_beta_native_result_missing_or_invalid`, **$0.64, no episode, no output**. This is DP's sixth harness failure. A candidate is planned again while its failures are 7 or fewer, so DP has two runs left. π0.5 is held unspent (0 failures).
  - **Likely cause:** a G1 run has no remote progress probe, so the controller counts only new provider-log lines as progress and ends a run silent for 600 s. The media install (#3489) logs only to its own file, and with a slow archive its bounds allow up to about 16 silent minutes. Attempt 6, before #3489, passed this point. This can't be proven: the install log never left the machine, and the door refused the startup probe manifest (`secret_content_refused:json_secret_field`).
  - **Fix (this PR):** the install prints a marker at start, at each try and at the outcome, and a line every 60 s while apt runs. These lines carry no `_PROGRESS:` payload, so the controller keeps its log-change tracking. On failure the last 15 install-log lines go to the provider log. No limit changes.
  - **Also (this PR):**
    - The entrypoint prints `BLUEPRINT_G1_STAGE:<stage>` as provisioning and the runtime start, and as each exits. Each stage gets the controller's no-progress window afresh, and the provider log names where a run stopped. There is no ticker after the install, so a hung stage still ends at that window.
    - The coordinator's launch order: a candidate with at most two runs left (`SCARCE_RUNS_LEFT`) goes after a sibling on the same backend with fewer harness failures. The one-at-a-time retry guard and the sibling hold then mean π0.5 proves the release before DP spends another run. A candidate with runs to spare keeps today's order. No limit changes.
- **9b9bd6e live, 11-09 12:43:51Z** (#3493–#3496, deployed by the library-aisle session on the owner's "yes, deploy latest main"). Re-plan `screening-d5253cb3…` at 12:53Z.
  - **The ordering worked:** π0.5 launched first (`screen-ef1b9db9…`, 12:58:49Z) and DP waited. The provider log reached `BLUEPRINT_G1_MEDIA_TOOLCHAIN_READY` on the default try (no heartbeat lines needed), then `runtime_source_provisioning`, `…_exit:0` and `runtime_start`. Nothing after that.
  - About 36 minutes live (2,156 s): no upload, torn down, `g1_beta_native_result_missing_or_invalid`, **$0.82, no episode**. That is π0.5's first harness failure. DP was held unspent (`beta_screening_held_after_launch_failure`) and still has two runs left.
  - **Cause:**
    - The arena lane ends a run after `heartbeat_no_progress_seconds=1800` with no new provider-log line.
    - The G1 runtime sends its worker's output to a per-cell log file and prints nothing to the provider log. Every session longer than 30 minutes is therefore ended, here and in DP's b85ac9e run, each about 30 minutes after its last line.
    - Attempt 6 (11-08, 82 minutes) was just as silent and survived: its provider log has nothing between the entrypoint start and the final lines, consistent with a log channel that delivered nothing while it ran, which leaves the watchdog on the output store.
    - The media install was not the cause (#3494 still helps diagnosis).
  - **Fix (this PR):**
    - While a worker runs, the runtime prints `BLUEPRINT_G1_RUNTIME_WORKING:cell=…:log_bytes=…:output_bytes=…` every 60 s, but only if the worker's log or output grew. A stalled worker prints nothing, so a hung run still ends at the window.
    - Markers at each cell's start and exit, and around the policy runtime build. While that build (a wheel fetch, then an 8 GB local install, bounded only by the session deadline) grows its directory, a growth-gated line too.
- **The goal the walking checkpoints see, 11-09** (asked by the owner through the library-aisle session before π0.5's next run):
  - Both `_vision_navi` checkpoints were trained on "Avoid obstacles and move to the yellow marked area." For navigation candidates the episode sends exactly that prompt and refuses any other. The site sentence in `compiled_task_spec` ("Move to the green marked area…") is not sent.
  - The scene spawns one flat yellow disc (radius 0.43 m) at the goal. The compiled green marker is not spawned.
  - In the library packet the robot starts facing the goal dead-on, 1.78 m away. Worked through the plan's head camera (45° down, 640×480, f = 500 px), the disc sits well inside the frame at reset.
  - **Built (#3498):** `native_g1_goal_marker_view.v1`, a $0 planning-time projection of the disc's centre and rim through the plan's head camera at the reset pose (status, centre pixel, in-frame fraction, pixel radius), written once beside the spawn check. A walking row whose disc centre starts out of frame carries `g1_goal_marker_not_in_initial_view`. It is a flag, never a gate, and it does not check occlusion by the scene.
- **74d0af8 live, 11-09 about 14:25Z** (#3497). Re-plan `screening-f68661c6…` at 14:32:35Z, with no disk, billing or lock refusal.
  - **π0.5's third walking run** (`screen-18953a74…`, launched 14:36Z, π0.5 first, DP pending) **reached the policy for the first time**:
    - the policy runtime built (8.09 GB, with growth lines), SONIC loaded, and the server lease was `server_ready_process_bound` with the checkpoint loaded and verified;
    - the cell's progress lines printed (#3497 works);
    - the first inference failed after 21 s with HTTP 500. The server's log has `torch._inductor.exc.InductorError: RuntimeError: Failed to find C compiler` from `modeling_pi05.predict_action_chunk`, which runs torch.compile because the checkpoint's config sets `compile_model: true`.
  - Inference count 0, so the policy was never queried; cells 1–3 were not attempted. About 2,510 s live, **$0.90, no episode**. That is π0.5's second harness failure. DP (6) is held for the next deploy.
  - **Cause:** the pinned Isaac image has no C compiler, and Inductor/Triton needs one to build kernels. Any policy server that compiles hits this.
  - **Fix (#3503, merged as `08371e4`):**
    - The entrypoint's toolchain install now also brings `gcc` and `libc6-dev`, with the same retries, time bounds and mirror fallback, and it runs if either ffmpeg or gcc is missing. A missing compiler is never the media refusal.
    - Before the first episode, when the selected checkpoint's config sets `compile_model: true`, the runtime compiles and runs a tiny function with torch.compile on the GPU in the policy runtime. A failure ends the run with `g1_beta_policy_compile_toolchain_unavailable` before any episode (about 15 minutes in instead of 40), and the probe's last lines go to the provider log.
    - No `_PROGRESS:` payload, and no limit changes.
    - The compile probe runs isolated like the beta policy server (`-I`, without `PYTHONPATH`, `PYTHONHOME`, `PYTHONEXE`, `VIRTUAL_ENV`), so it tests the venv's own torch (Codex P1 on #3503).
- **661c780 live, 11-09 15:52:14Z** (#3498, #3502). Re-plan `screening-33b7858f…` at 16:01:36Z.
  - **π0.5 went first, not DP.** The near-limit ordering (#3495) puts DP (6 harness failures) behind a sibling with fewer, and π0.5 had 2. The compiler fix (#3503) was not live. The library session did not deploy under π0.5's $4 reservation (a paid stage under D-08).
  - **π0.5's fourth walking run** (`screen-9439d7b7…`, Vast instance 59911312 created 16:09:46Z) failed the same way as the third:
    - markers: `MEDIA_TOOLCHAIN_INSTALL_STARTED`, `ATTEMPT:default`, `READY`; `runtime_source_provisioning_exit:0`; `policy_runtime_build` with growth lines (6.4 GB) and `policy_runtime_ready`; `CELL_STARTED` for cell 000 with six `RUNTIME_WORKING` lines; `CELL_EXITED:…000:0:exited`; `runtime_exit:1`;
    - the provider diagnostics have `torch._inductor.exc.InductorError: RuntimeError: Failed to find C compiler.`, then the server stopped on SIGTERM. The last Isaac line before it is 16:49:16Z, so the first inference came about 40 minutes after the machine was created;
    - the policy was never queried; cells 001–003 were not attempted.
  - About 2,695 s live at $0.599/h, **$0.92 estimated** ($0.45 runtime, $0.47 transfer), **no episode**. Teardown destroyed the instance (HTTP 200), with no continuing spend.
  - That is π0.5's third harness failure. DP (6) stays held, and neither re-plans until the next deploy changes the commit.
  - The library session started deploying `08371e4` (#3503, #3504) at about 16:56Z. π0.5 re-plans first on it, with the compile check.
- **08371e4 live, 11-09 17:10:28Z** (#3503, #3504). Re-plan `screening-d3956788…` at 17:18:17Z, with π0.5 first.
  - **π0.5's fifth walking run** (`screen-3e9f1064…`, Vast instance 59921455 created 17:23:34Z) never reached the compile check:
    - markers: media toolchain `READY` on the default mirror (the install now also waits for `gcc`); `runtime_source_provisioning_exit:0`; `policy_runtime_build` (6.9 GB) and `policy_runtime_ready`; then `runtime_exit:1`;
    - every cell is void with `g1_beta_selected_model_staging_failed__timeouterror`, at about 17:50Z. One selected-asset read went 45 s without a byte (urllib's read timeout). `_fetch` made one transfer per file with no resume, so one stall ended the run;
    - the policy was never queried.
  - About 1,614 s live at $0.599/h, **$0.74 estimated** ($0.27 runtime, $0.47 transfer), **no episode**. Teardown destroyed the instance (HTTP 200).
  - That is π0.5's fourth harness failure; DP (6) is held. Site: $7.89 spent of $30, nothing reserved.
  - **Cause:** the largest selected file is π0.5's 9.35 GB `model.safetensors`, served from a ModelScope CDN in China (`cdn-lfs-cn-1.modelscope.cn`). Which file stalled is not in the diagnostics.
  - **Fix (#3506, merged as `13cb94d`):**
    - A stalled or dropped transfer resumes from the byte it reached, up to 3 times per file, inside the same deadline. It asks only for the bytes still missing (`Range: bytes=N-`) and accepts only a 206 whose `Content-Range` is exactly those bytes. Anything else ends the transfer, and the full-file SHA-256 check before publication is unchanged.
    - Model staging now prints `selected_model_staging` / `selected_models_ready` and growth lines, so a stall shows which stage it is in.
    - No limit changes: the transfer byte bound, hard cap and deadline are unchanged. Both sources return 206 with that exact `Content-Range` (checked 11-09 with 16- and 20-byte ranges).
- **Re-posed splat, 11-09** (library session). World Labs accepted the windowed pose refinement (85 views). Atlas published `797ab5aa…` at 19:14:51Z, and `--resume-preparation` re-derived the scene at 19:23–19:37Z.
  - The new G1 packet's navigation start moved 1.93 m down the aisle to (2.965, 0.196), now 2.85 m from the goal (it was 1.78 m).
  - **Spawn check: `overlap`.** The scanned floor stood 6.5–9.4 cm above the levelled floor under the soles at the start and all four offsets (knees about 1.8 cm in). Campaign `screening-359d33ff…` (19:46:04Z) left π0.5 and DP `unavailable [g1_spawn_overlap]`, **$0**.
  - **Route floor profile** (#3507, live in 8f32a2a at 20:37:02Z): `native_g1_route_floor_profile` writes the scanned floor's heights along start→goal beside the packet (heights only, never a gate).
    - v1 read only faces wound upward and under-reported. #3509's v2 reads `|n_z|`, as the spawn check does.
    - Even as lower bounds, it showed scanned floor 3.5–6.7 cm above the goal disc's plane at the disc's centre and rim, so the non-colliding disc was under the floor.
  - **Goal view:** `partly_in_view`. The disc centre is above the frame (pixel y −30) from 2.85 m with the head camera 45° down, and 22% of its rim is in frame. The library session kept the start, since the task starts at the near end of the aisle: `g1_goal_marker_not_in_initial_view` stays a flag.
  - **Levelling v9** (#3508, owner: "flatten the corridor floor, go ahead", 20:01Z): the walk corridor's scanned floor faces within the floor layer of a fitted surface are replaced by the flat walked floor. The re-derive finished at 20:49:07Z.
- **Disk, 11-09:** `/mnt/blueprint-work` was critical, with 5.16 GB available against a 15.8 GB floor. A G1 run's collection hold is 2 × 4 GiB + bundle, about 8.8 GB, checked before any provider call, so the next G1 admission is refused at **$0** (`g1_beta_collection_capacity_insufficient`, not a harness failure).
  - **Owner, 20:50:12Z (relayed by the library session): "go with option A for the disk cleanup".** The existing bundle prune also removes the sealed `bundle/` of settled spent attempts sealed more than two days ago, keeping every receipt and output (this PR).
  - Measured from door listings at about 20:55Z: 38 settled spent attempts in campaigns with nothing live, 27 of them sealed more than two days ago, about **7.68 GB**.

## Operating notes (2026-11-02)

- A second operator (the cloud session) uses the shared `cloud-scene-runs` door token. It deployed `b631b23fa` at 14:05:57Z and `ed6d0befb` at 15:18Z. This session makes no Pipeline deploys while it drives capture-447; merged fixes ship with the next deploy. At 15:32Z no paid launch lock was held.
- 17:23–18:54Z, the cloud session (same door token) deployed `470bf0cc9` (#3277, 17:37Z) and `b04975ca7` (#3284, 18:38Z). Both are B-04 money fixes, which D-08 allows outside the window. It upgraded the door to `c5c3a12ee` (18:39Z). At 18:54Z it applied a $90, 16-attempt execution budget to capture-447's new job, recorded as approved by the owner in that session. The job was admitted at 19:36Z on Vast ($0.80/h, $31 hard cap, 7.5 h TTL) and has been in its CPU prestage since 19:47Z; no GPU was live at 21:04Z.
- 22:31Z, the cloud session (same door token) deployed `e86f4e545`, `main` through #3292. That deploy shipped everything this session had queued for the 11-03 window (E-02, D-05, the G-02 retry cap, #3285–#3289). The door was not upgraded, so `door status` still lacks the #3288 sections.
- 01:40Z, from the cloud session's WebApp [#1198](https://github.com/ognjhunt/Blueprint-WebApp/pull/1198) (draft): capture-447's ARTISAN task object cost $4.21 of its $12 cap; stages 5–6 ran on one Vast GPU (about $1.16), and teardown reached provider zero. Website publication waits for #3297 (merged as `ceddd0220`) to deploy. That deploy will also carry this session's #3294, #3296 and #3298 (see the checklist below).
- Five `footage_before_account` emails, the first ever, went to the owner at 14:05–14:08Z about old guest-uploaded test jobs. Each job gets one. The email promises "We email you when that changes", but nothing will change for those jobs (wording follow-up under F-03).

## Next Pipeline deploy (2026-11-03, 15:00 UTC window)

Deploys through the shared door token on 11-03: `ceddd0220` (01:59Z), `2ace7c2d6` (03:48Z; the door was upgraded
to it at 03:49Z), `6cec9f9b9` (04:15Z), `6e9141fe5` (04:44Z), `d2b17f8c9` (11:03Z), `9ea18d41e` (13:48Z) and `333b1f74a` (14:29Z). They shipped
[#3298](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3298) (doctrine), [#3303](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3303) and [#3305](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3305) (the geometry-only route and its
fit check, off by default), [#3307](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3307) (status v5: the robot fit table for the site) and
[#3309](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3309) (E-02), [#3318](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3318) (the team packet reads the room collider once) and
[#3320](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3320) (fit step 3). Another operator requested `333b1f74a` at 14:15Z, before the window, so
this session did not stack a second deploy. `333b1f74a` is `main` through [#3321](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3321); the next
deploy carries what merges after it.

Before: follow `AGENTS.md` "Beta Deploy Policy". At 11:04Z no paid launch lock was held.

Checked at 14:30Z: `active_release` is `333b1f74a` with its receipt, no paid launch lock is held, the spend
guard passed, no failed unit is new, and the live `robot_arm_chains.v1.json` is byte-identical to `main`'s.
Checked at 11:04Z: `active_release` was `d2b17f8c9` with its receipt. Done since 04:15Z: the door upgrade (`door
status` now shows `capacity.provider_spend`, `capacity.stall` and `capacity.reclaim_outlook`), the post-deploy
check, and E-02 (the listener reuses its stored verdict on about 9 passes in 10; see its row).

Still to do:
1. G-02: run the withdrawal drill on a test job.

## Owner decisions (2026-11-02)

The owner delegated every decision to the recommendations in the brief, except
where an action strictly needs the owner. That covers D-03, D-04, D-05, D-07,
D-08, D-12, D-13, D-15, D-16, D-17, D-19, D-20, D-21, D-22 and D-23.

about 15:45Z, the owner, on the Privacy/Terms correction and the doctrine line: "change it so it doesn't say this anymore" (G-04).

About 16:35Z, the owner: the corrected Privacy/Terms take effect today (G-04), and no volume growth for now (D-10).

Money and data-deletion items still need an explicit, specific approval:

| Ask | Amount or scope | Status |
|---|---|---|
| D-02: raise capture-447's job ceiling | $70 → $110 (Render `BLUEPRINT_WEBSITE_ATLAS_AUTHORIZATIONS_JSON` row) | owner |
| D-10: grow the work volume | +200 GiB (about +$20/month). **Declined for now** (owner, about 16:35Z: "NO - dont grow rn"). Reclaim instead (E-01). At the floor, launches refuse at $0 and resume by themselves (C-02) | owner |
| D-10: evict the SAM-3.1 preparation cache | 22 directories, 10.1 GB, idle 47–51 days, rebuildable. `#2380` requires a separate owner decision | owner |
| D-09: Vast auto-recharge | owner account setting; suggested: recharge to $50 below $25 | owner |
| D-01 / D-06 / B-04 defaults | amounts come from the B-03 cost model | not started |
| D-11: host resize | E-02 removed the listener's CPU waste (see its row). Load at 10:53Z: 3.88 / 2.88 / 3.00 on 4 CPUs. Resizing to 8 vCPU is the owner's call | owner |

Facts and actions only the owner has: counsel status before 2026-11-15 (G-01),
the on-call backup (D-24), the invitee allowlist (D-13), credential rotation
(G-05), and repo visibility (both repos are public; making them private moves CI
onto paid Actions minutes).

## Owner requests beyond the brief (2026-11-02)

The owner's goal: a place where anyone can post a job for a robot, and Blueprint connects them with robots that
can do it at the best price. It starts with a quick, cheap check of whether a robot model fits a physical job.

| Item | Status | Evidence / next step |
|---|---|---|
| Introduction by reply in place of booking | done (live) | See F-09. |
| Spec-feasibility tier, step 1: robot spec catalog and a fit table per job | live | Pipeline [#3294](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3294), live in `ceddd0220` (01:59Z): 22 robot models from their spec sheets, each figure with its source; 17 sampled figures were checked again at the source. At the website handoff, on the CPU only, each model gets fits, fits on figures, doesn't fit or unknown, with reasons. It gates nothing. On the test room with a 1 kg item, the Franka Panda fits (path-checked) and 9 more arms fit on figures. |
| Step 2: Atlas geometry-only mode (skips object removal, the refined splat, ARTISAN and the GPU scene build) | built, test job next | Owner, 11-03 about 02:20Z: "Yes, start step 2". [#3303](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3303) adds the route behind `BLUEPRINT_WEBSITE_ATLAS_ROUTE`: the job keeps the scene as filmed and buys only the pose, its scale review and the $0.50 mesh. [#3305](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3305) cuts the filmed object out of the collider, fills the counter it hid at the height of the counter around it, writes the capability verdict and the fit table, and stops before anything paid; the capture stage and the status sync accept that end. On the test scene the real check returned `clear`, with 7 models fitting on spec. [#3307](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3307) (status v5) and WebApp [#1203](https://github.com/ognjhunt/Blueprint-WebApp/pull/1203) (live 04:03Z) show the site a "Robots that may fit this job" card for both routes, send no needs-attention email for a geometry-only end, and word that end as a result. A replay of an old job (c33427c3) cannot spend its $0.50: a finished job keeps its route. Owner, 11-03 about 04:05Z: one fresh test job instead (about $1.50 of Atlas, plus the usual per-upload model steps under the existing $5 upstream cap). Order: `6cec9f9b9` live, then the owner adds `BLUEPRINT_WEBSITE_ATLAS_ROUTE=geometry_only` to `/etc/blueprint/website-atlas-preview.env` (read by both Atlas units, no deploy), uploads one short video, and removes the line after the run. 11-03 14:49Z: steps 1–3 are live; the owner will run the test job later today (switch on, upload one video, switch off once the job records its route). |
| Step 3: a URDF-chain reach reader for the recipe arms | live | Owner, 11-03 about 12:50Z: "Yes, start step 3". [#3320](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3320) reads each catalog arm's kinematic chain from the URDF the pipeline prepared from its pinned sources (13 arms; UR10e, CRX-10iA/L, GP20 and GoFa 12/127 were prepared for this). The fit table now solves those arms with the tool pointing down at the grasp and the place across the scale band, instead of a sphere of the published reach. It fails an arm only on the chain's own reach bound, or when no pose was found and the published reach fails too; otherwise it is unknown. Pointing down at a 0.1 m object, the CRX-10iA reaches 1.05 m (published 1.249 m) and the Kinova Gen3 0.70 m (published 0.902 m), and the GP12, iiwa 14 and M-710iC/45M cannot reach within 0.40, 0.45 and 0.55 m of their own base. On the step 2 replay job, no robot's overall verdict changed; the M-710iC/45M's reach went from pass to unknown and the GoFa 5/95's from unknown to pass. No collision, scene or self, is checked, so a pass stays a fit on paper. Live in `333b1f74a` (14:29Z); the host's chain catalog is byte-identical to `main`'s. |

## A. Prove one website job end to end

| ID | Status | Evidence / next step |
|---|---|---|
| A-01 | owner | **Driven by the cloud session (branch prefix `bold-darwin-iketye`)**. It deployed `b631b23fa` at 14:05:57Z and `ed6d0befb` at 15:18Z (the active release at 15:32Z), and merged [#3259](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3259), which sizes the CPU prestage by what it writes. This session stood down on capture-447 at 14:45Z to avoid two drivers. History: the export-only relaunch was refused before allocation at $0 (13:39:42Z, `scene_configuration_provider_output_disk_budget_exceeded`: needs 35.19 GB on the work volume, had 8.06 GB). The scene intent was then revoked at 14:08:33Z. Root cause (cloud session, WebApp #1182): the brief-reading lane, idle since 10-24, drained its backlog from 14:03Z, and one reading folded an inferred answer into the unconfirmed brief. That moved the task-context digest the scene grant is bound to (`website_scene_sponsorship_changed` → revoke). |
| A-02 | not started | Runs in the same GPU session after stage 3. The 10-31 destination gates are fixed on main (#3136; `ef276779a` for the stage-5 bind tolerance; `ae0e4ae2b`). |
| A-03 | owner | WebApp #1168 merged 14:04Z (deploy pending CI). capture-447 still needs the D-02 ceiling row ($110) before its screening plan can fit. |
| A-04 | not started | Host has never created the team-scene-packet status or rigid-probe roots. |
| A-05 | not started | Pre-flight (read-only):<br>• The 10-26 canary's 8.4 GB output failed its single signed PUT (probably the 5 GB single-upload limit). The automatic pinned-SSH fallback (`vast_provider_output_recovery`, 900 s) covers the screening lane, which writes about 4.2 GB per candidate. Multipart upload remains a SHOULD.<br>• Fixed: candidate order. [#3260](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3260) (D-20) funds π0.5-DROID, Cosmos3-Edge-DROID and GR00T-N1.7-DROID first when there is no intake ranking.<br>• Fixed: the job ceiling's native over-count. WebApp [#1184](https://github.com/ognjhunt/Blueprint-WebApp/pull/1184) bounds it by the budget the Pipeline enforces; it had counted about $361 against a $70 cap.<br>• Still open: ingest needs a confirmed `siteTaskBriefs/<job>`. Root has 4.58 GB of headroom for screening attempt folders (13:19Z). |
| A-06 | not started | After A-05 and C-01…C-07. |

## B. Velocity, cost model, money correctness

| ID | Status | Evidence / next step |
|---|---|---|
| B-01 | in progress | Phase 1 merged: [#3256](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3256), `python -m blueprint_pipeline.task_evaluation_downstream_replay` replays completion → readiness → team packet → probe enqueue → screening plan offline, with paid calls, network and WebApp stubbed (18 tests). Phase 2 (stages 3–6) needs a Linux mount namespace (absolute `/workspace` paths); the cloud session's #3253 covers the stage-3/4 ARTISAN export replay. |
| B-02 | not started | |
| B-03 | done | [`2026-11-cost-model.md`](2026-11-cost-model.md): capture-447 measured spend $25.08 vs about $83 held across caps (scene holds 2.8× actual). Modelled job: p50 about $27 (plus unread upstream), p90 about $44, $59 with screening. Recommended defaults are listed in section 7; they need owner money approval (D-01/D-06). Found by code reading, not runtime-tested: `max_paid_attempts` never binds website scene-configuration reservations. |
| B-04 | owner | Accounting policy change; needs owner approval once implemented. 11-03: the cloud session's Pipeline [#3315](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3315) and WebApp [#1204](https://github.com/ognjhunt/Blueprint-WebApp/pull/1204) (open since 06:01–06:05Z) report the hold that a settled attempt keeps, and count it in the WebApp's job ceiling. For capture-447 the Pipeline commits $39.63, where the ceiling counted $18. |
| B-05 | done | [#3265](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3265) merged: a "Spend limits" table in `AGENTS.md` lists 18 money ceilings with the file that sets each. Every code value was checked against `main`. Values that live only in Render or on the host are marked unverified. The B-03 defaults are not applied; they wait for the owner (D-01/D-06). |
| B-06 | not started | |
| B-07 | not started | `door status` 13:19Z: internal ledger $165.55; billing reconciled DigitalOcean $325.38 + Vast $455.88. The spend guard's RunPod inventory call succeeds (no errors in its journal over the last hour), so the audit's "1,065 failing RunPod calls a day" does not reproduce there; its source is unknown. |
| B-08 | done (live) | [#3279](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3279) is live in `b04975ca7`. The capacity summary at 21:01Z reads all three providers: OpenAI $27.90 month-to-date, all on 11-02 (Costs API, so the Admin key is on the host); World Labs $0 (no Atlas attempts this month); GCP `blueprint-8c1ca` $1.43 of $100. None is near its line, so no page. `door status` drops the section until the next `door-upgrade` ([#3288](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3288)). Owner facts still open: OpenAI and World Labs auto-recharge settings, and whether the Gemini key bills to `blueprint-8c1ca`. |

## C. Unattended operation

| ID | Status | Evidence / next step |
|---|---|---|
| C-01 | not started | #3196 merges after capture-447 settles. The configured-controls timer, path and service are all inactive (13:30Z). |
| C-02 | done (live) | [#3251](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3251) is in the active release `ed6d0befb`: a $0 pre-allocation disk refusal of a website scene resumes like credit and auth refusals, bounded by the 6-recovery ceiling. The new defaults from B-03 still need owner money approval (D-01/D-06). |
| C-03 | owner | WebApp #1180 merged: the sponsorship TTL may be up to 7 days. The Pipeline refuses any grant window over one day (`load_website_scene_sponsorship`, `validate_preparation_authority`) and any intent staged more than a day after consent until the website job window change ships (Pipeline `website_job_window.py`, WebApp `websiteJobWindow.ts`; 7 days, owner-approved 2026-11-03). **Owner action, in this order:** deploy that Pipeline change, then the WebApp change, then set `ttl_seconds: 604800` in Render `BLUEPRINT_WEBSITE_SCENE_SPONSORSHIP_JSON` (or leave it out for the 7-day default). Set earlier, it stops new jobs (the deployed Pipeline refuses a 7-day grant) and jobs in flight (the deployed WebApp refuses their grants as `website_scene_sponsorship_changed`). |
| C-04 | done (live) | WebApp [#1190](https://github.com/ognjhunt/Blueprint-WebApp/pull/1190) has been live since 16:27Z, and Pipeline [#3266](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3266) since the 17:37Z deploy. Checked at 21:15Z: a revoked job now carries a sealed `outcome.json` with exactly the 9 fields (for example `scene-929717a8…`: `withdrawn`, `privacy_rights`, `authority_revoked`, terminal). No outcome email has been sent and none is pending (Firestore `captureOutbox`, `taskEvaluationSceneIntakes`). The WebApp emails only for jobs it still follows, so old ended test jobs send nothing. |
| C-05 | not started | |
| C-06 | in progress | Deploy policy written ([#3272](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3272), D-08): one batched deploy of `main` a day in a 15:00 UTC window; held while an external job is in a paid stage (held paid-launch lock, activation hold, or screening launching or running); outside the window only money, privacy, rights or stuck-paid-stage fixes. The door already holds deploys during a live scene activation. Not started: a door-enforced paid-stage hold, release succession reusing unchanged preparations, and automatic keep-last-3 release retirement. |
| C-07 | done (live) | [#3257](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3257) is in the active release `ed6d0befb`: a Vast balance under $11 (two launches' $5 compute plus the $1 reserve) pages hourly, with the balance in the alert. Still open: a credit reservation across concurrent launches, needed once dispatcher concurrency is above 1. Auto-recharge is the owner's Vast setting (D-09). |

## D. Observability and operations

| ID | Status | Evidence / next step |
|---|---|---|
| D-01 | done (live) | #3226 is in the active release `ed6d0befb`: stall paging on the capacity alert route (D-12 approved by delegation). Follow-up: page daily on cap exhaustion. |
| D-02 | in progress | WebApp [#1176](https://github.com/ognjhunt/Blueprint-WebApp/pull/1176) merged: the external uptime probe also checks the door `/healthz`. Pending: the WebApp deploy, then a manual deploy of the `blueprint-uptime-probe` Render cron (`autoDeploy: false`). Capacity-tick freshness is a follow-up. |
| D-03 | done (live) | WebApp [#1200](https://github.com/ognjhunt/Blueprint-WebApp/pull/1200) is live in `a2bc22f9a` (02:14Z). For each job with footage, the ops console reads Blueprint's scene the way the job page does (`loadWebsiteSceneProgression`). It names five new stages (Scene preparation, Screening, Estimate, Held, Ended), each with the next owner. Money and setup waits (spend approval, setup repair) and a published estimate appear as attention notes. Team runs and withdrawal still come first. The `unclaimed` line no longer says a scene is built only for a claimed site. |
| D-04 | done (live) | [#3267](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3267) is live: the preflight summary is published again (generated 20:34Z for `b04975ca7`). It lists 186 blocker, 430 warning and 14 info findings, and 17 units have unknown coverage. Most blockers are path checks: `path_read_only` 98, `path_unreadable` 52, `path_permission_denied` 29. The rest: 5 `unit_trigger_inactive`, 1 `activation_intent_missing_for_active_release`, 1 `controls_robot_binding_unresolvable`. The live chain still ran activation and dispatch for capture-447 at 19:06–19:36Z, so most findings look like classifier gaps. Triage is a follow-up; until then the blocker count is not a health signal. |
| D-05 | done (live) | [#3286](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3286) is live in `e86f4e545` (22:31Z). At 01:11Z the 7 old deliveries were parked with typed reasons, 0 were due, the queue was not overloaded and no stall alert was raised. Root cause, from the host's files: WebApp [#1113](https://github.com/ognjhunt/Blueprint-WebApp/pull/1113) (10-27) changed the digest of unconfirmed job-brief context, so six old test captures can never match the one they saved. Follow-up: accept the older context digest. |
| D-06 | done | Each inactive trigger has a recorded decision in [`beta-operations.md` section 7](../runbooks/beta-operations.md#7-triggers-that-are-off-on-purpose-d-06), checked on the host at 01:58Z on 11-03:<br>• The billing reconciler timer is not needed, because the spend guard pulls the reconciler (E-02).<br>• The launch supervisor spends OpenAI money, so it waits for an owner decision.<br>• The terminal resource release watcher stays off. Its queue has been empty since 08-12; arm it if anything writes there again.<br>• The capture reconstruction dispatcher is a legacy queue that is empty; it is retired in H-03.<br>Not done: `reset-failed` on the transient failed units (O-24), which waits for a deploy window. |
| D-07 | owner | Runbooks done: [#3265](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3265) adds `docs/runbooks/beta-operations.md` (stuck job, Vast credit, full work volume, door or host down, deploy rollback). Still needs the on-call backup's name (D-24). |
| D-08 | not started | |
| D-09 | not started | |

## E. Capacity, infrastructure, security

| ID | Status | Evidence / next step |
|---|---|---|
| E-01 | done (live) | Live in `b04975ca7`. The first timer run (18:38:35Z) retired the 10-31 claim, and a later GC tick removed its 14.8 GB directory. capture-447's new activation (19:07Z) took about the same space, so `/mnt/blueprint-work` still has 30.75 GB free. That job's running CPU prestage reserves 18.3 GB, which leaves 0 GB above the 15.8 GB floor (21:01Z). Other launches refuse at $0 until it ends, then resume by themselves (C-02). `/var/lib/blueprint` is 92.6% used, 3.7 GB above its floor. The GC still keeps the result registry (17.1 GB, 29 runs), 13 activation pins (6.7 GB) and hot evidence (3.1 GB). Volume growth stays declined (D-10). Orphan scratch (26 GB in the earlier survey) needs the owner's OK. The GC's stranded-rows phase moves off root first (follow-up). 11-03 11:04Z: `/var/lib/blueprint` is 93.5% used (10.7 GB free) and `/mnt/blueprint-work` 87.8% (38.6 GB free). `door status` raises `reclaim_ineffective` (page) and names the result registry, hot and pinned data as the top retained reasons. |
| E-02 | done (live) | [#3278](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3278) (22:31Z) cut the billing reconciler to 389 CPU-s an hour (before: 1,279–1,511). [#3296](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3296), live in `ceddd0220` (01:59Z), stopped the catalog pass's WebApp reads, so the listener's guard could store its catalog verdict. Most passes still ran in full, because the verdict bound `gpu_spend_guard/latest.json`, which the spend guard rewrites every 1–2 minutes. [#3309](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3309), live in `6e9141fe5` (04:44Z), binds a resolved path by its type and link target only. Checked at 10:54Z: since that deploy, 212 of 243 listener passes logged `reused_phases=launch_profile_catalog,launch_input_residency`. The 31 full passes logged `expired` (21), `absent` (8), `path_changed` (1) and `entry_stale_or_invalid` (1). In the hour to 10:54Z the listener used 358 CPU-s over 35 runs (median 7.4 s a run). Before #3296 it used about 950 CPU-s an hour (median 28.6 s a run, 00:34–01:13Z). Host load at 10:53Z: 3.88 / 2.88 / 3.00 on 4 CPUs (01:15Z: 4.16 / 4.04 / 4.41). A resize (D-11) stays with the owner. |
| E-03 | not started | |
| E-04 | owner | Credential rotation (G-05). |
| E-05 | not started | |
| E-06 | in progress | The Full Test Lane run at 18:23Z (`5aa04e713`) failed two tests in shard 1. The import leak from #3277 is fixed by [#3287](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3287) (19:04Z). The bundle CLI contract (`stat_only_toolchain_host_validation`, added by eccf83d9c) is fixed by [#3289](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3289). The earlier two failures were fixed by #3261 and #3263. The door now runs `c5c3a12ee` (18:39Z), so the G1 `stance_reach` contract is live. A manual Full Test Lane run on `314a0c01e` passed at 21:21Z. Next: 7 green nightlies and a documented beta deploy gate. |
| E-07 | not started | |

## F. Website: result delivery, truthfulness, journey

| ID | Status | Evidence / next step |
|---|---|---|
| F-01 | done | WebApp [#1179](https://github.com/ognjhunt/Blueprint-WebApp/pull/1179) is live: one deduplicated email per terminal screening outcome (estimate, reference_only, held, infeasible, no_match). It re-checks the page at dispatch, is cancelled on consent withdrawal, and carries the simulation disclaimer. No backfill (0 production campaigns). |
| F-02 | done | The job-evidence index is READY. Created `creatorCaptures(creator_id, created_at desc)` (READY 14:10Z) for the website's capturer page. 16 other declared indexes serve ops, growth and payout routes and were never deployed (H-03). |
| F-03 | done | WebApp [#1177](https://github.com/ognjhunt/Blueprint-WebApp/pull/1177) merged and deployed (`ba27cd6e4`, 14:33Z): one sentence per outcome on both the headline and the body; reference-only runs are not called estimates; no raw codes, budgets or operator text reach sites; exhausted allowances now read as ended (the prefix bug). Follow-up: the `footage_before_account` email promises "We email you when that changes". |
| F-04 | in progress | WebApp #1181 merged: the default intake cap is 5 a day. **Owner checks:** Render must not pin `BLUEPRINT_INTAKE_DAILY_LIMIT=50`. The allowlist needs the invitee list. App Check `monitor` needs `VITE_FIREBASE_APPCHECK_SITE_KEY`. |
| F-05 | done | [#1199](https://github.com/ognjhunt/Blueprint-WebApp/pull/1199) (02:05Z) and [#1202](https://github.com/ognjhunt/Blueprint-WebApp/pull/1202) (live 02:32Z, verified at the exact SHA `25a11a196`). The workspace Results tab shows Blueprint's own results for the owner's job: an owner-only `GET /api/workspace/tasks/:id/results` returns the same site-redacted runs the job page shows, rendered with the job page's component. |
| F-06 | done (live) | Pipeline [#3281](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3281) is live in `b04975ca7`: the owner observation accepts exactly `2026-09-18.v1` and `2026-11-02.v2`. WebApp [#1193](https://github.com/ognjhunt/Blueprint-WebApp/pull/1193) merged 21:10Z (`fa335b441`) and deployed at 21:23Z, verified at the exact SHA; the live site bundle carries `2026-11-02.v2`. The site now attests v2 and shows it verbatim where it attests: "I am authorized to record this site and to let Blueprint use the recording to draft the job brief, build a simulation of the work area and run candidate robot policies in it." It restates Terms `2026-11-02.1` section 3. |
| F-07 | done (mitigated) | WebApp #1068 (10-18) accepts footage only for a saved job, so a new guest upload cannot strand mid-run. Old guest jobs get one `footage_before_account` email; the first five were sent 14:05–14:08Z, all to the owner's test jobs. |
| F-08 | in progress | WebApp [#1185](https://github.com/ognjhunt/Blueprint-WebApp/pull/1185) documents the 10 website-beta settings in `render.optional.env.example`. Readiness checks are a follow-up. |
| F-09 | in progress | WebApp [#1195](https://github.com/ognjhunt/Blueprint-WebApp/pull/1195) (live since 11-02 23:10Z) removed the pilot booking and proposal features. An estimate's result email now offers an introduction to a deployment company by reply; replies reach hello@tryblueprint.io, and a person makes any introduction (D-17). [#1196](https://github.com/ognjhunt/Blueprint-WebApp/pull/1196) (live 02:04Z): the robot-team page and the cohort guide now say every candidate is first screened with up to 10 episodes, and a full evaluation of 200 hidden episodes runs only with Blueprint's approval. Doctrine: the shared vision now describes the introduction by reply (Pipeline [#3298](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3298), WebApp [#1197](https://github.com/ognjhunt/Blueprint-WebApp/pull/1197), BlueprintCapture [#94](https://github.com/ognjhunt/BlueprintCapture/pull/94)). Checked and kept: "We usually reply within an hour" holds on measurement (all 111 outbox emails, 09-19 to 11-02: `task_received` 19 of 19 within 60 s; `video_received` 18 of 23 within 1 h, median 24 s; the 10 failed sends were all 09-19 to 09-22). "Policies served through APIs" is a supported screening path (hosted HTTPS policies). "Simulation of your site" is the owner's 10-28 doctrine wording. Left: "booking records" in `Privacy.tsx` needs a policy version, so it goes with the next privacy revision (G-01 packet). |
| F-10, F-11 | not started | |

## G. Privacy, rights, legal

| ID | Status | Evidence / next step |
|---|---|---|
| G-01 | owner | Counsel status before 2026-11-15 is still open. Add to the counsel packet: Terms §12 and the Privacy Policy's "Changes" section promise an email to account holders before a material change. On 2026-11-02 the owner made the corrected documents effective at once and no one was emailed (G-04). |
| G-02 | in progress | WebApp [#1178](https://github.com/ognjhunt/Blueprint-WebApp/pull/1178) and [#1194](https://github.com/ognjhunt/Blueprint-WebApp/pull/1194) (a 409 for refusals that will not clear) are live. Pipeline [#3262](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3262) is live in `b04975ca7`. The retry cap [#3283](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3283) (3 fresh attempts per candidate, backoff of 1, 2 and 4 min) is live in `e86f4e545` (22:31Z). Not done: the withdrawal drill on a test job (screening is idle, with no campaign). |
| G-03 | superseded | D-16 (owner, 14:15Z): no blurring or person screening. The residual-person check in #1980 is moot; its stage-reuse part can be revisited separately. |
| G-04 | done | Owner, about 15:45Z and 16:35Z: correct the text, effective today. WebApp [#1183](https://github.com/ognjhunt/Blueprint-WebApp/pull/1183) (the corrected wording) and [#1192](https://github.com/ognjhunt/Blueprint-WebApp/pull/1192) (versions `2026-11-02.1`, effective at once) are live in `282ba6452`, verified in the site bundle. People are not removed from footage, faces are blurred only in the frames sent to World Labs, and Meta is listed. An acceptance of the earlier November 15 pairs no longer counts; the identical `2026-11-15.4`/`.5` text does. The previous versions stay frozen at `/terms/previous` and `/privacy/previous`. Doctrine line replaced ([#3269](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3269), WebApp [#1188](https://github.com/ognjhunt/Blueprint-WebApp/pull/1188)). |
| G-05 | owner | Rotation is the owner's action. Both repos are public (verified 13:30Z). |

## H. Cleanup and consistency

| ID | Status | Evidence / next step |
|---|---|---|
| H-01 | done | Pipeline [#3268](https://github.com/ognjhunt/BlueprintCapturePipeline/pull/3268) archives four obsolete launch gates (one moved; three keep their paths with a banner because tests read them). WebApp [#1187](https://github.com/ognjhunt/Blueprint-WebApp/pull/1187) brings the beta guides and README to the 10-28 model. Found false but needing code or an owner call: robot-team copy says 200 episodes per evaluation (screening plans at most 10 per candidate); `main` had the delivery-proposal screen and booking route (removed by WebApp #1195, F-09); `docs/beta/ROBOT_TEAM_SUPPLY_AGREEMENTS.md` describes the old evaluate-and-deliver rule. BlueprintCapture had not received the owner's 10-28 platform doctrine; BlueprintCapture [#94](https://github.com/ognjhunt/BlueprintCapture/pull/94) synced it (11-03). |
| H-02 | in progress | 126 PRs and 3 issues closed (D-23). Also: WebApp #1142 was carried as #1178; #1103 was closed as superseded (main no longer caps Atlas requests, per the owner's 10-30 decision). 11-03 04:30Z: the other 56 open PRs in the three repos (all but the cloud session's) were checked against `main` by content. None is launch-critical ([`2026-11-03-open-pr-triage.md`](2026-11-03-open-pr-triage.md)). 10:50–10:52Z, on the owner's OK: the 33 PRs that the table marks Close were closed (Pipeline 13, WebApp 4, BlueprintCapture 16), and none was merged. The 23 deferred PRs stay open. Dependabot deleted the branches of 5 of its 6 closed PRs, as it does on close; their commits stay under each PR. DoD item 8 now waits only on the cloud session's #3196 and WebApp #1175. Its newer PRs (Pipeline #3315 and WebApp #1204, B-04) are also its to merge. |
| H-03, H-04 | not started | |
