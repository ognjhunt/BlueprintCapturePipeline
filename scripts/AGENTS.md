# Agent Guide For `scripts/`

Scripts are operational entrypoints: deploy, install, verify, evidence and the
GPU spend guard. Classify a script before running it: read-only check, local
artifact writer, or live deploy.

Do not create or extend a script unless it removes a named job-packet blocker.
Do not run deploy scripts, Terraform or anything that mutates the host without
explicit approval; cloud sessions reach the host through the operator door
(`scripts/operator_door.py`).

`gpu_spend_guard.py` keeps only the Vast and RunPod inventory and reap code. It
goes once the owner closes those accounts.

After any script that writes `output/` or staged capture artifacts, inspect
`git status --short --branch` and `git diff --stat`.
