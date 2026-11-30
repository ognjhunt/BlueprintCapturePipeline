# The Atlas job as the website scene source

Beta journey step: concurrent scene preparation. Owner direction, 2026-10-22:
website scenes rely on World Labs Atlas only; MapAnything is no longer part of scene preparation.

Each routed website capture has one Atlas job (`website_atlas_preview`, under
`pipeline/atlas/`). It is the capture's only paid reconstruction lane. Scene
preparation (`website_scene_handoff`) reads what the job retained and buys
nothing.

For an owner task that explicitly adds an absent synthetic subject, the current
production planner returns `subject_origin: synthetic_design` and covers the
planned interaction areas as `task_region`. Its validated plan must keep every
captured object and contain no removal instruction or selected transient to
erase. The controller then reconstructs the selected full-field source views
through the existing padded pose, scale and depth-fusion stages. When the required
prices are reviewed, the existing completion seam surveys the retained export
and original source gallery before proposing any novel views. It buys no
unconditional generation and leaves uncaptured regions explicit.
The same scene-source handoff reads this preserved environment directly; no
object-removal manifest is manufactured. Scale remains an estimate, and the
handoff does not qualify the task, robot, synthetic asset or native physics.
An uncertain origin or a conflicting edit plan refuses before reconstruction.

Tasks that do not move, alter or add an object use the explicit
`subject_origin: no_manipulated_subject` plan. Navigation, inspection and the
treatment of a surface where it stays (wiping, mopping, sweeping or vacuuming a
floor or counter) cover their route, stopping area, inspection region or treated
surface as `task_region`, alongside the wider scene, without inventing a task
object. A `captured` review that names no task object, covers a task region and
removes nothing is read as this plan, and keeps the origin it gave as
`subject_origin_proposed` (the Austin test job, 2026-11-24). This uses the same
preserved environment reconstruction and source handoff. Every observed object
stays in place; removal and inpainting are refused. Nothing is erased, so a frame
the review lists as showing a transient (a person, hands, a passing car) is left
out of the inputs as an unsafe frame is (`transient_frames_left_out`,
`required_frames_left_out`); a coverage row or anchor that only such frames show
still refuses with `atlas_scene_requires_preserved_capture`. A kept object whose
every cited view was left out stays in the scene and leaves the plan
(`automation_objects_dropped`).
An unobserved manipulated object is still uncertain, not a task without a subject.
This enables beta scene preparation;
it provides no navigation policy, metric registration, native physics admission
or successful episode evidence.

Preserved-scene completion uses captured RGB context with estimated depth, rather
than claiming that an object-removed background was supplied. Every proposed fill
must name a bounded geometry gap. Generated RGBD then passes independent visual
review, joint pose estimation against the retained source views, shared-source
registration and deterministic geometry recovery. An attractive image with no
exportable depth stops before another mesh purchase. Useful additional source
views identified in the original recording stop new generation with a retained
`source_recovery_required` action; they are not a request to film the site again.

The original depth fusion stays intact. A separately identified completed splat
binds the original export, generation, registration, geometry-recovery and review
digests. Its mesh and download bundle use that exact completed export. The scene
handoff verifies the bound admission and all retained evidence hashes, and labels
the result `captured_scene_with_bounded_completion`. An incomplete completion is
not published as a ready preview just because a partial source ZIP exists.
Generated geometry remains a development-only estimate with unproven metric,
physics and execution status.

With the reviewed native-splat policy, the final appearance of an
object-removal background comes from `posedImages2Splats`. The same handoff
reads `atlas_refined_splat_manifest.json` and its exact PLY/mesh bindings.
Provider refinement does not prove preservation of source geometry; scale,
registration, collision and physics gates are unchanged. Historical draft
bundles keep their original artifact names and authority.

## What the job buys, in order

For captured manipulated subjects, the existing replacement route is unchanged:

1. Review the survey, select views and prepare their pose inputs. The exact
   input document the pose binds is kept as `pose/atlas_geometry_inputs.json`.
2. Remove the task objects from the selected views, review the edited set,
   and pose it (`automation/`). This gives the object-removed background splat
   and its supported mesh. The original object's depth never sits under
   generated pixels.
3. Once the background is complete, pose the selected **original** views in
   `pose/` (`source_pose` in `result.json`). Scale is estimated from them,
   using the review's named scale references (`pose/scene_measurements.json`).
   A refused purchase is recorded as `source_pose.status: needs_input` with its
   reason. The finished background is kept.

## What scene preparation reads

`website_atlas_scene_source.atlas_scene_source` returns `ready`, `pending` or
`needs_input` with a reason.

- **Scene:** the background's PLY splat and supported GLB mesh, with up axis
  `Y` (Atlas worlds are right-up-back) and provider `world_labs_atlas`.
- **Source geometry:** the original views' pose, as `website_source_geometry.v1`
  (`atlas_source_geometry.atlas_posed_view_geometry`).
  - Each native upright view is resized by Atlas's cover scale, so one
    geometry pixel is one Atlas pixel. Crop margins stay invalid.
  - Depth and cameras are scaled to estimated metres. The scale basis is
    `reference_estimate`, bound to the measurement file's digest.
  - Frames keep their decoded frame identity and an exact source-to-geometry
    pixel transform, including the phone's display rotation.
  - A view where Atlas returned no pixel with positive depth and positive
    confidence is left out and named in `views_without_depth`; the others go
    on. The step stops (`atlas_source_geometry_no_valid_depth`) only when
    fewer than two views keep depth.
- **Alignment:** the background was posed separately, so it lives in another
  Atlas world. The cameras both poses share give the similarity between the
  two worlds. Rotation comes from the cameras' orientations, so a
  near-straight walk still fixes it; scale and translation come from their
  centres. This is the registration anchor (`source_world_alignment`). Without
  agreeing shared cameras, registration falls back to its search.
- **Task masks:** hosted SAM 3.1 tracks on the continuous source video's
  timeline, so its tracks name each posed view by decoded frame index. (The
  opt-in `BLUEPRINT_WEBSITE_VIEW_FIRST_SAM` mode chose views for a Marble world
  and is retired; its retained masks still bind.) They lift onto the Atlas geometry only when every
  geometry frame is the registry frame of that index, at the same presentation
  time and upright size. Only frames a track observed contribute, so a target
  no posed view observed fails rather than guessing.

## What it waits for

| Reason | Meaning |
|---|---|
| `website_atlas_job_required` | The capture was not routed to Atlas (`BLUEPRINT_WEBSITE_ATLAS_ROUTING`). |
| `website_atlas_job_processing` | The job is still running; the handoff returns `awaiting_reconstruction`. |
| `website_atlas_job_<state>` | The job ended `needs_input`, `failed` or `withdrawn`. |
| `website_atlas_background_unavailable` | Object removal or its review did not complete. |
| `website_atlas_background_mesh_unavailable` | No reviewed mesh price, so there is no collider. |
| `website_atlas_source_pose_unavailable` | The original views were not posed (see the job's reason) for any reason other than World Labs failing the pose attempt (a privacy, rights or money stop, or any other code), or the scene is preserved as filmed. |
| `website_atlas_scale_estimate_unavailable` | No named scale reference gave an estimate. |

Jobs that finished before the source pose existed have no source pose and
report `website_atlas_source_pose_unavailable`.

Since 2026-11-23 a built object-removed background whose source pose did not
complete for an ordinary reason (World Labs failing the pose attempt, the one
code on `website_atlas_pose.ORDINARY_POSE_FAILURES`, or the scale review
ending without a scale, the codes on
`atlas_unscaled_room.ORDINARY_SCALE_FAILURES`; with no wall recorded) does not wait: it is handed on `ready`, levelled in its own units, with
`meters_per_unit` None, no source geometry and the flag `scale_not_measured`
(`atlas_unscaled_room`). The handoff ships it as the room package, the job's
object not prepared; the package's sealed record and plan hold relative units
and no metres value, and its README says "Sizes in this room are relative; its scale was not
measured." In place of "Sizes, distances and positions are estimates from that
video, not measurements." it says "Shapes and proportions come from that video;
sizes, distances and positions are relative, not in metres." Its package
revision names `MADE_REVISION`, so a package delivered with the old words is
built once more; a measured room's revision is unchanged.

A scale review its provider cannot answer now (a 429 or 5xx, or a refusal
before any work such as no credit left: `job_retry_policy.provider_error_waits`)
is one of those ordinary codes too, `atlas_scale_review_waiting_on_provider`:
the built background is not held for it. The Atlas job asks the review again on
the outage schedule (2 min doubling to 1 h, never past the job's window;
`website_atlas_preview.SCALE_REVIEW_DUE`), each ask through every admission
again, and keeps the shipped room through any answer that is no privacy or
rights stop. Kept means the job and its `result.json` together: the shipped
result is copied to `shipped_result.json` before each ask and put back when the
ask cannot finish (an archive outage, a money stop, a process killed mid-step),
and the scene source reads that copy while an unfinished ask has overwritten
`result.json` (`website_atlas_preview_store.job_result`). When the review answers, the job's result is the measured room.

A room whose scale review ended with no valid answer from its planner call,
`atlas_scene_planner_output_invalid` (before 2026-11-23 every review the
provider refused for no credit ended so), is asked again once on each new
release (`website_atlas_preview.RELEASE_REASKED`): the planner reopens such a
call once on a changed release, and the ask keeps the shipped room exactly as
the outage re-ask does. Never after a wall on the pose, the spending cap, a money
stop or the owner's closing of the run on an earlier ask, a withdrawal, or once
the job's window or grant has ended. `atlas_scale_review_unresolved` (the review
answered; its receipt is reused) and `website_atlas_pose_attempt_failed` (a
failed pose attempt is closed and never bought again) are not asked again.

Once the measured room is the job's final result, the handoff built on the
unscaled one runs again by itself, once, on the listener's drain
(`website_held_handoff_replay.measured_room`), from the delivery kept beside the
job ledger and after the same status read as any replay (a withdrawal, a
refilmed or closed run: nothing runs), and only while the job's retained grant
is live. A job that waits for a deployment company's request
(`website_simulation_request`) has no room, so it never runs this way; its
request starts it. A paid step it reaches (the job's object,
now that the room has a scale) goes through the job's admissions and its $40
cap as on any run; the company package is built again from the new source on its
own pass, and the copy it replaces is retired. Any other republished result is
still replayed by the operator only
(`website_held_handoff_replay.superseded_atlas_result`).

A planner call the provider refuses before any work
(`job_retry_policy.provider_refusal_unbilled`) is settled at $0, which releases
its hold, spends no repair and never ends the call as
`atlas_scene_planner_output_invalid`; a 5xx or a timeout is still held at its
reservation as a call of unknown outcome. The same rule holds for the room's
other OpenAI calls: an image edit (`website_image_completion`), an image
repair plan (`website_image_repair_agent`) and an object research
(`website_object_spec_research`) refused this way are settled at $0, ask for
no reconciliation and are asked again by the job's next run under a new
reservation; an object research refused this way counts no refused attempt.
An object research runs several turns: only a refusal before any turn was
answered is settled at $0 (the SDK invoker's `answered_calls` is 0). A refusal
after an answered turn, whose response and web searches were billed, keeps the
research's hold for reconciliation, as a 5xx does. An image edit refused after
earlier edits of the same batch settles the batch at those edits' receipted
cost, the refused edit at $0.

Nothing here measures anything. Scale comes from named reference assumptions,
`metric_measurement_proven` stays false, and qualification still needs the
site's independent measurements (`docs/beta-site-task-simulation-qualification.md`).
