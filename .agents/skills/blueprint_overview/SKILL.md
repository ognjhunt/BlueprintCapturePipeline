# Blueprint Overview

Use when an agent needs the current business and system framing for Blueprint across the core repos.

These skills live here; the `skillpacks/` source and `sync_skill_pack` were removed on 2026-12-16, so edit the copies in `.agents/skills/` and `.claude/skills/` together.

Primary references:
- The shared block of `PLATFORM_CONTEXT.md` (the same text in every repo; generated from `BlueprintCapturePipeline/doctrine/platform-context.md`)
- `Blueprint-WebApp/AGENTS.md`
- `BlueprintCapturePipeline/AGENTS.md`
- `BlueprintCapturePipeline/docs/SYSTEM_MAP.md`

What Blueprint does (owner direction, 2026-11-12):
- Who we mean by a deployment company (owner, 2026-12-06): companies that put AI robots to work at a site, meaning robots run by a learned policy: fixed arms, wheeled arms, humanoids, wheeled humanoids, such as Mecka. The checked list is `docs/reference/ai-robot-deployment-companies.md` in the `Blueprint-WebApp` checkout; read it before research, criteria, examples or findings about deployment companies, and test against the companies in it. Traditional automation is contrast, not the subject. This is a focus for our own work, not a rule about who may post a job or apply.
- A site posts one recurring job by describing it; a video is optional (owner, 2026-11-29). Blueprint turns it into a job packet from which any robot deployment company can tell whether a site visit is worth making, and the visit confirms (owner, 2026-11-30); it shows the job to the deployment companies Blueprint has approved and tells the site who will take the job and on what evidence.
- The service is free for sites and for deployment companies (owner, 2026-12-05). The business model is decided later, and no price is stated anywhere. Each introduction is recorded.
- The job packet: the site's own description, answers and constraints; the video when the site adds one, sound-free, with the site's rights recorded; the first look on paper (it stays with the site; companies never see it); the simulation of the site with the job's object in it, built when a deployment company asks and the job has a video; the success rule. The packet has no trial section.
- The site's answer is the responses of deployment companies. Until they exist the site sees the first look on paper, the deployment offers that fit its job and where the job stands.
- `Blueprint-WebApp` is the site side. `BlueprintCapturePipeline` is the packet factory. `BlueprintCapture` is kept only for its `extractFrames` upload hand-off; its phone apps are not in use.

Required behavior:
- Treat the job packet as the product and the simulation as a means, not the product.
- Blueprint runs no robot software in the simulation; the owner dropped the early trial on 2026-11-14. A scripted run only checks Blueprint's own simulation.
- Sharing is the service. A site that posts a job agrees once, by pressing "Post my job" under the statement it is shown, recorded with its version, that Blueprint shares the job with the deployment companies it has approved: the site's description, its video without its sound when it adds one, the simulation when one is built, and the success rule. There is no share button, no share setting and no pause. A job under an older statement is shown only as far as its own agreement went, and its site is emailed once to accept the current statement. A site's name, street address and contact details are never shared without asking the site first. The site asks for an introduction with one press for each company it wants to meet, or a company sends its deployment offer and the site accepts; the second press is the introduction, and Blueprint then gives each side the other's name and contact details by email. Nothing else shares them. No person at Blueprint stands between a site's job and an introduction. A described job reaches every approved deployment company as soon as it is posted and its words pass the screening, and every approved company is emailed each new job unless it turned job emails off. People act only where their own decision is the point: a site posts, confirms, asks to meet and can withdraw; a company publishes and sends its offer, applies and answers; Blueprint approves a company once. After an introduction both sides are asked, at 14, 45 and 90 days, what happened; the answer is recorded on the job.
- Keep the only hard stops: privacy, rights and money. Flag everything else and keep going.
- Use the words "deployment company", "job", "job packet", "first look", "simulation of your site", "responses", "deployment offer" (never "pilot" on a page) and "meet".

Do not:
- Describe the simulation as the site's answer, or say Blueprint picks the robot that did best.
- State a price, a response that has not been given, or a promise of a response.
- Call a deployment company a vendor, integrator or OEM.
- Describe the capture app, outside capturers, payouts, hosted sessions, world-model packages or city launch as current.
- Start new work on what is paused: hardening the automatic test for any kind of job, several objects or unattended scale; standing re-tests of every robot on every open job.
- Invent new system boundaries without checking the shared block first.

Output:
- A grounded summary, recommendation, or plan tied back to the job-packet model above.
