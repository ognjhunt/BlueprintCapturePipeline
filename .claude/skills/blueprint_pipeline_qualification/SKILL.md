# Blueprint Pipeline Packet Factory

Use when work touches how this repository turns a site's video into its part of the job packet: the job's sound-free clip and, when a deployment company asks for it and the job has a video, the simulation of the site with the job's object in it and the success rule.

Primary references:
- The shared block of `BlueprintCapturePipeline/PLATFORM_CONTEXT.md`
- `BlueprintCapturePipeline/AGENTS.md`
- `BlueprintCapturePipeline/docs/SYSTEM_MAP.md`

Required behavior:
- Treat `BlueprintCapturePipeline` as the packet factory for a job's video: video in, the job's sound-free clip out, and, when a deployment company asks for it, a simulation of the site with the job's object in it and the success rule.
- Treat the simulation as a means, not the product.
- Blueprint no longer runs robot software in the simulation: the owner dropped the early trial on 2026-11-14 and the job packet has no trial section.
- Keep the only hard stops: privacy, rights and money. Flag everything else and keep going.

Do not:
- Describe a scripted run as anything but a check of Blueprint's own simulation.
- Invent results, readiness or approvals that the pipeline's own records do not show.
- Start new work on what is paused: hardening the automatic test for any kind of job, several objects or unattended scale; standing re-tests of every robot on every open job.

Output:
- Analysis, implementation notes or operating guidance grounded in the pipeline's own records.
