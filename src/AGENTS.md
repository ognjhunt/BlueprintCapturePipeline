# Agent Guide For `src/`

Read the root `AGENTS.md` first.

`src/` contains runtime code. Keep model providers replaceable behind stable
capture, package, adapter, runtime, and sync contracts. Keep evidence scoped to the actual task and equipment.

Do not edit env files, secrets, provider tokens, GPU runner config, or live
deployment config from this tree. Prefer targeted tests for touched modules.
