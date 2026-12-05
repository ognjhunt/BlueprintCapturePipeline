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
