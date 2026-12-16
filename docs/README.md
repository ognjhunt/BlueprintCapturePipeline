# Documentation

This repo is the packet factory for a job's video. A site posts a job from its
description, the video is optional, and when a deployment company asks for it
the pipeline builds a simulation of the site with SpAItial Proxima-1, the only
reconstruction and simulation provider. The plan is
[`architecture/proxima-only-pipeline.md`](architecture/proxima-only-pipeline.md).

Start here:

1. [`SYSTEM_MAP.md`](SYSTEM_MAP.md): what runs, and what each piece may touch.
2. [`architecture/proxima-only-pipeline.md`](architecture/proxima-only-pipeline.md): the plan.
3. [`architecture/metered-spend.md`](architecture/metered-spend.md): money, the per-job cap and the SpAItial row.
4. [`architecture/job-retry-and-deadlines.md`](architecture/job-retry-and-deadlines.md): how a failed job is retried.
5. [`OPERATOR_DOOR.md`](OPERATOR_DOOR.md): how an operator request reaches the host.
6. [`runbooks/`](runbooks/): operations that remain (capacity, break-glass, billing audit, release retention).
7. [`DOCTRINE_PRECEDENCE.md`](DOCTRINE_PRECEDENCE.md) and the root `AGENTS.md`: what binds an agent.

Policy records kept because they are rights, consent, retention or licence
decisions: the `BETA_DATA_*` policies, `SECRET_ARTIFACT_DISCLOSURE_POLICY.md`,
`runtime_dependency_license_policy.json`.

The 2026-12-16 simplification removed the documents of the lanes that went
(reconstruction, scene configuration, policy runs, GPU fleets, team scenes);
git history keeps them. Some operations documents still mention those lanes'
records because the host may still hold them; withdrawal still deletes them.
