# System map

What runs on the control-plane host, from the shipped units in `deploy/systemd/`.

| Piece | Entry | What it does |
|---|---|---|
| Intake listener | `blueprint_pipeline.pubsub_handoff_listener` (`blueprint-pubsub-handoff-listener.{service,timer}`) | Accepts only a website capture, stages the raw video, keeps the job ledger and lease, fetches and keeps the task context, then waits as `awaiting_simulation_request`. A non-website id ends `device_capture_pipeline_removed`. |
| HTTP service | `blueprint_pipeline.live_pipeline_intake_service` (`blueprint-pipeline-intake.service`) | Health, withdrawal, simulation request, company clip GET and recheck, company `simulation.zip` GET, preparation status. |
| Website tick | `blueprint_pipeline.website_tick` (`blueprint-website-tick.{service,timer}`) | The silent company clip pass. It has a marked spot for the simulation pass (`website_simulation.tick`). |
| Withdrawal | `blueprint-website-withdrawal-deletion.{service,timer}` | Deletes every retained file of a withdrawn capture, on every storage root, including records of retired lanes (`website_capture_withdrawal_retired_lanes`), and the provider copies. |
| Owner-approved deletion | `blueprint-owner-approved-deletion-plan.service`, `blueprint-owner-approved-deletion.service` | Deletes retained data only with the owner's approval. |
| Money | `blueprint-gpu-spend-guard.{service,timer}`, `blueprint-provider-billing-reconciler.{service,timer}` | The spend guard keeps only the Vast/RunPod inventory and reap code until the owner closes those accounts; the reconciler audits provider billing. |
| Housekeeping | `blueprint-control-plane-{capacity,preflight,release-lifecycle,state-backup,storage-gc}` | Capacity control, preflight, release lifecycle, state backup, storage GC. |
| Operator door | `deploy/operator-door`, `blueprint-operator-door*` | The only way an operator request (deploy, unit, hold, purge) reaches the host. |
| Unit failure | `blueprint-unit-failure@.service` | Pages when a unit fails. |

Retired units (their triggers are listed in
`DEFAULT_RETIRED_TRIGGER_UNITS` in `scripts/deploy_control_plane_commit.py`) stay
stoppable and holdable by the door.

Deploy: `scripts/deploy_control_plane_commit.py` through the operator door.
Terraform in `deploy/terraform` still describes the old Cloud Run services and
was not changed; removing them is an owner decision.
