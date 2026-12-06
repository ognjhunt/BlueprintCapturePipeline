# BlueprintCapturePipeline Claude Guide

Read [`AGENTS.md`](AGENTS.md); it applies to every agent.

In short: a site posts a job from its description (owner, 2026-11-29), and a
video is optional; Blueprint turns the job into a job packet from which approved
deployment companies can tell whether a site visit is worth making, and the
visit confirms (owner, 2026-11-30); the site learns who
will take the job and on what evidence. This repo is the packet factory for a
job's video: video in, the job's sound-free clip out, and, when a deployment
company asks for it (owner, 2026-11-28), a simulation of the site with the
job's object in it and the success rule. The simulation is a means, not the
product. Blueprint no longer runs robot software in the simulation: the owner
dropped the early trial on 2026-11-14 and the packet has no trial section. A
scripted run only checks the simulation. The only hard stops are privacy,
rights and money; everything else is flagged and keeps going. Don't make
things up.

```bash
python -m blueprint_pipeline.impacted_test_selection
ruff check <changed files>
```

## Focus: AI robots (owner, 2026-12-06)

The jobs and the deployment companies we mean are the new ones: robots run by
a learned policy (fixed arms, wheeled arms, humanoids, wheeled humanoids) and
the companies that put them to work, such as Mecka and the companies that
rent AI robots by the hour or the month. The owner: "we often forget that
we're not focused on traditional automation jobs which waste time and money
and tokens".

- Before research, criteria, examples or a finding about deployment
  companies, read `docs/reference/ai-robot-deployment-companies.md` in the
  `Blueprint-WebApp` checkout and test against the companies in it.
- Traditional automation is contrast, not the subject.
- This is a focus for our own work. It is not a rule about who may post a job
  or apply.

## Which model does what (owner, 2026-12-06)

The owner's preference: the most capable model plans and analyses only; the
working and the driving go to the next model down, for example by handing the
work to agents on that model. The owner named the models in the session; a
guide keeps no model names.

## Working with the owner: no rules (owner, 2026-12-05)

The owner's words: "you always take it way too far and reate a strict rule
about stuff - NO RULES - different A/B testing/ways of reaching out" and
"STOP WITH THE RULES".

- What the owner says is usually an option, a preference or an answer about
  one case. Use it for that case. Do not turn it into a standing rule, a gate,
  a checklist or a "never".
- Offer options and try several ways side by side. Do not pick one way and
  forbid the rest.
- The only hard stops are still privacy, rights and money.

What set this off: the owner wanted "an OPTION of reaching out with a
job/task specifically in mind". An agent made it a requirement, added more of
its own (a named person, two matched companies, the opening on the site's own
page) and turned away most of the sites it found. It was said about outreach;
that it holds for all work for this owner is the agent's own reading.
