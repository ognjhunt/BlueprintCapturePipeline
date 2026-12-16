# The Pipeline with SpAItial Proxima-1 only (owner, 2026-12-16)

The owner, 2026-12-16: "edit/update our Pipeline (massively simplify) so instead
of using basically any other services/frameworks, etc. for
reconstruction/simulation, we're using this API only - keep nothing else ... so
if/when a site adds a video we can then just convert it using this and then any
team can access the sim".

Owner answers the same day:

| Question | Answer |
|---|---|
| Per-job cap | **$75**, a scan sends at most **1,500 frames** (a scan costs at most $65) |
| When a simulation is built | **When an approved deployment company asks** (unchanged) |
| How companies get it | **Download (one zip) + a 3D view on our site**; the SpAItial world stays private |
| Which jobs may go to SpAItial | **Only jobs under a Privacy Policy version that names SpAItial** |

## What the Pipeline does after this change

1. **Intake.** A site's video arrives as today (WebApp upload, then
   BlueprintCapture `extractFrames`, then the hand-off message). The Pipeline
   stages the raw video for the capture and keeps the job's task context.
2. **Sound-free clip.** Unchanged (`website_company_clip`): published to the
   WebApp as soon as the video is in.
3. **Simulation request.** Unchanged: the WebApp's signed push writes
   `pipeline/simulation_request/request.json` (`website_simulation_request`).
4. **Simulation build** (`website_simulation`, one tick-driven state machine
   per capture, state in `pipeline/simulation/state.json`):
   1. Gates, re-checked on every tick, nothing spent while one holds:
      not withdrawn; consent and sharing basis as for the clip; privacy:
      the job's `privacy_policy_version` (from the task context) is in
      `covered_privacy_versions` and `training_opt_out_confirmed` is true in
      `config/spaitial_provider.v1.json`; rights: `commercial_use_confirmed`
      is true there. A job held here reports `awaiting_inputs` with the reason
      `simulation_provider_not_cleared`.
   2. Frames: `spaitial_capture_bundle.build_capture_bundle` turns the video
      into the Proxima-1 capture ZIP (JPEG frames, per-frame intrinsics,
      EXIF timestamps, no poses). At most `max_frames` (1,500) frames, spread
      across the whole video. Intrinsics come from the video's own focal-length
      metadata when it has one, else an estimate; the estimate is flagged.
   3. Money: quote = `(5000 + frames)` credits at $0.01 (and the API's
      `process-quote`, the larger of the two). Reserve it on the job's WebApp
      ledger (`preparation-spend`, provider `spaitial`, resource class
      `provider_reconstruction_api`), then the account's monthly admission
      (`paid_resource_admission`). A refusal ends the job
      `spending_cap_reached`, flagged, nothing sent.
   4. Upload the ZIP, create the world (`POST /v1/worlds`, model
      `proxima-1`, `Idempotency-Key` bound to the capture and attempt), poll
      its status on later ticks (it takes 65 min to 4+ h).
   5. On `COMPLETED`: request the free exports `mujoco`, `isaac-usd`, `urdf`,
      `segmented-glb`; fetch the simulation artifacts `scene` (one GLB, for
      the viewer), `properties` and `curation`. Settle at the quoted credits.
      On `FAILED` or `CANCELLED`: settle $0; `WORLD_GENERATION_FAILED` retries
      by `job_retry_policy`, `INVALID_INPUT` and `SCENE_TOO_LARGE` end the job
      flagged.
   6. Package (`website_simulation_package`) and publish through the signed
      `company-simulation` operation, as today; the WebApp pulls the bytes
      from `/api/live-pipeline/website-company-simulations/{capture}/simulation.zip`
      and the viewer GLB from `.../scene.glb`.
5. **Withdrawal.** As today, plus a SpAItial deleter
   (`DELETE /v1/worlds/requests/{id}`, `DELETE /v1/files/{id}`) beside the
   existing World Labs, Gemini and Meta deleters, which stay for older jobs'
   copies.

### The package a company downloads

```
README.txt            what is in it, how to open each, the flags
success_rule.json     the site's numeric criteria (success rate, cycle time), neutral only
objects.json          SpAItial's per-object estimates: role, mass, material, dimensions
mujoco/               simulation_mujoco.zip, unpacked (open mujoco/.../scene.xml)
isaac_sim/            simulation_isaac_usd.zip, unpacked (OpenUSD + PhysX)
urdf/                 simulation_urdf.zip, unpacked (scene_layout.json + one .urdf per object)
glb/                  segmented_scene.zip, unpacked (room GLB + one GLB per object)
```

Format literal `zip_spaitial_mujoco_isaac_urdf_glb_success_rule`. At most
512 MiB: over it, `isaac_sim/` goes first, then `urdf/`, each named in the
README. The site's free text never goes in (the job page shows its own words
of what counts as done after the name check). The job's object: Proxima-1
separates every filmed object into its own body; the API names no labels, so
the package does not claim which body is the job's object (flag
`job_object_not_identified`).

### `config/spaitial_provider.v1.json`

The owner sets the three gates once each is true. The API key is the file
`spaitial_api_key` in the provider secrets directory (or the file
`SPAITIAL_API_KEY_FILE` names).

## What goes

Everything else that reconstructs or simulates: World Labs/Atlas, SAM, the
clean plate, ARTISAN and the other object authors, Gemini/OpenAI planning in
the Pipeline, Vast/RunPod/Lambda GPU lanes and the allocator's GPU launch,
Isaac/USD/MuJoCo scene compilation, splats, the team scene packet, the early
trial and every `adp*`/`native_*`/`task_evaluation_*` lane, their tests,
units, scripts, images and docs. Git history keeps them.

What stays because it guards privacy, rights or money, or runs the host: the
withdrawal code (with the older providers' deleters), consent and sharing
basis, the per-job cap, the account monthly limit, the paid admission and
meter, the GCP budget guard, the GPU spend guard until the Vast account is
closed, `job_retry_policy`, the signed WebApp transport, the artifact store,
the operator door and the deploy machinery.

## Owner steps before the first scan

1. Subscribe to SpAItial **Pro** ($99.99/month; commercial use), create an API
   key, put it on the host as `spaitial_api_key`.
2. Ask SpAItial in writing that Pro's commercial-use grant covers Proxima-1
   (terms clause 6.4 names "Echo-2, Echo HQ, Echo-3 and any future models"),
   then set `commercial_use_confirmed`.
3. Opt out of training on our uploads (privacy@spaitial.ai), then set
   `training_opt_out_confirmed`. Our Privacy Policy promises no provider
   trains on site footage.
4. Publish a Privacy Policy version that names SpAItial (draft in the WebApp
   PR), then list it in `covered_privacy_versions`.
5. Close the Vast and RunPod accounts once no instance is left; then the GPU
   spend guard can go too.
