# Customer output contracts

This document concerns what a customer actually receives.

## 1. Anchor return kits

Calibration joins a real-world anchor to a prediction on four exact keys, and a
row that does not reproduce all four is rejected as `unmatched_actual_row`. The
failure that created was expensive and late: an operator ran physical trials for
days and discovered only at ingest that the rows could not join.

`blueprint_pipeline.anchor_return_kit` issues, per prediction per planned trial,
a row that already carries all four keys — leaving only the outcome fields to
fill in — and validates a returned file *before* ingest. A mistyped `task_id` is
now caught while the robot is still available, alongside duplicate trials,
incomplete rows, and trials that were never returned.

## 2. Frozen held-out splits in every training package

`grep` for `holdout|held_out|registered_split` across
`post_training_data_package.py` previously returned nothing. Blueprint sold
captured clips as training data with no indication of which to keep out of
training, so a buyer's evaluation set could overlap the clips they had just been
sold — invisibly, from inside the package.

Every package now ships `holdout_split.json` and `holdout_package_check.json`:

- the held-out cut is carved from the **same capture**, so it is in-distribution
  rather than a different site with different lighting and layout;
- assignment is deterministic from `sha256(split_id || clip_id)` ranked within
  each stratum, so it is reproducible, independent of clip ordering, and cannot
  be quietly reshuffled until a favourable split appears;
- partitions are provably disjoint, and a training payload containing a held-out
  clip **fails closed**; and
- clips outside the frozen split are reported as unknown rather than assumed
  safe.

A capture too small to yield a meaningful held-out cut is blocked rather than
shipped with a token one.

## 3. The OEM handoff reports its own completeness

`_oem_handoff_summary` returned six keys and degraded to a one-line prose string
when the skill returned nothing, against a `SKILL.md` naming ten required inputs.
A handoff missing most of its evidence was indistinguishable from a complete one.

It now enumerates the required inputs, reports `present_inputs` /
`missing_inputs` / `required_input_coverage`, and carries `status: incomplete`
with explicit blockers. Completeness means the inputs are present — not that
platform fit has been established.

The hosted runtime's placeholder card is also now labelled
(`X-Blueprint-Content-Kind: placeholder`, `X-Blueprint-Is-Site-Observation:
false`) so no client can present a status card as a rendered observation of the
site.

## 4. Per-site difficulty profiles

A policy scoring 80% at one site and 55% at another has not necessarily
regressed — the second site may have tighter clearances, more reflective floors,
or harder objects. Without a published description of that difference, every
cross-site comparison silently attributes site variance to the policy.

`blueprint_pipeline.site_difficulty_profile` derives six axes — spatial
constraint, geometric complexity, visual conditions, object difficulty, dynamic
environment, task horizon — entirely from measurements the pipeline already
computes and gates on. Scores are banded (`low` → `very_high`) because the
underlying measurements do not support distinguishing 0.61 from 0.64.

Two deliberate refusals: an axis with no inputs is reported `measured: false`
rather than scored as easy, and `compare_sites` publishes the **spread** rather
than a correction factor. Difficulty is a covariate for interpretation, never a
normaliser — dividing a success rate by a difficulty number would invent
precision nobody measured.

## Commands

```bash
python -m blueprint_pipeline.anchor_return_kit issue --input p.json --output kit.json --csv kit.csv
python -m blueprint_pipeline.anchor_return_kit validate --kit kit.json --returned filled.csv --output report.json
python -m blueprint_pipeline.post_training_holdout_split build --input clips.json --output split.json
python -m blueprint_pipeline.post_training_holdout_split check --split split.json --input pkg.json --output check.json
python -m blueprint_pipeline.site_difficulty_profile --input site.json --output profile.json
```

No command contacts a provider, allocates paid resources, or upgrades a claim.
