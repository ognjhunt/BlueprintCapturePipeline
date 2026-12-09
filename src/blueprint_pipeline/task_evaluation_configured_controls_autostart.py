"""Configured-scene controls autostart intents and the names their kept readers use.

The paid placement materializer, its intent-staging CLI and the placement
runner it called were retired with the configured-controls path (owner,
2026-12-09). What stays writes no placement result: the intent writer that
continuation provisioning calls, the native-feedback candidate universe and
the result path that completed-placement adoption reads, and the validator
re-exports. This module never allocates a GPU resource or submits a launch.
"""

from __future__ import annotations

from .task_evaluation_configured_controls_autostart_validation import (
    INTENT_SCHEMA_VERSION as INTENT_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION as RESULT_SCHEMA_VERSION,
    DEFAULT_MAX_PLACEMENT_INFERENCE_COST_USD as DEFAULT_MAX_PLACEMENT_INFERENCE_COST_USD,
    _COMMIT as _COMMIT,
    _DIGEST as _DIGEST,
    _FIXED_PATHS as _FIXED_PATHS,
    _artifact as _artifact,
    _intent_paths as _intent_paths,
    validate_configured_controls_autostart_intent as validate_configured_controls_autostart_intent,
    configured_controls_autostart_registry_name as configured_controls_autostart_registry_name,
    configured_controls_autostart_adoption_registry_name as configured_controls_autostart_adoption_registry_name,
    _validate_result as _validate_result,
)

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .configured_scene_run_identity import evaluation_scope
from .task_evaluation_team_run_authority import authority_scope
from .decision_evidence_contracts import canonical_digest
from .task_evaluation_robot_placement_agent import (
    _reject_infeasible_orientation_slew,
)
from .task_evaluation_robot_placement_agent import (
    ROBOT_PLACEMENT_AGENT_MODEL,
    ROBOT_PLACEMENT_AGENT_REASONING_EFFORT,
)
from .task_evaluation_robot_placement_geometry import (
    validate_robot_placement_trajectory_position_ik,
)
from .task_evaluation_robot_placement_trajectory import (
    validate_robot_placement_trajectory,
)
from .task_evaluation_configured_controls_autostart_validation import (
    OPENAI_PLACEMENT_PAID_RESOURCE_CLASS,
    VISUAL_REVIEW_CREDENTIAL_ROLE,
)
from .task_evaluation_native_construction_feedback_controller import (
    CANDIDATE_SCHEMA_VERSION as NATIVE_FEEDBACK_CANDIDATE_SCHEMA_VERSION,
    build_next_native_construction_inventory,
)
from .task_evaluation_native_interaction_variants import (
    build_native_interaction_variants,
)
from . import task_evaluation_openai_inference_usage as inference_usage
from .task_evaluation_configured_controls_autostart_support import (
    TaskEvaluationConfiguredControlsAutostartError,
    _materialize_placement_aware_cameras as _materialize_placement_aware_cameras,
    _placement_aware_camera_candidates,
    _read,
    _sha256,
)
from . import task_evaluation_configured_controls_autostart_validation as autostart_validation
from . import task_evaluation_configured_controls_destination_phases as destination_phases

_validate_configuration_adoption = autostart_validation.configuration_adoption_validator(TaskEvaluationConfiguredControlsAutostartError)


def _native_feedback_candidate_universe(
    *,
    run_id: str,
    inventory: Mapping[str, Any],
    trajectory: Mapping[str, Any],
    camera_template: Mapping[str, Any],
    source_commit: str,
    maximum_candidates: int,
) -> dict[str, Any]:
    """Compile bounded base/reset/entry/camera variants before GPU spend."""

    validated_trajectory = validate_robot_placement_trajectory(trajectory)
    phases = list(validated_trajectory["phases"])
    first = phases[0]
    authored_positions = [list(row["position_world_m"]) for row in phases]
    authored_ids = [str(row["phase_id"]) for row in phases]
    authored_orientations = [
        list(row["orientation_world_xyzw"]) for row in phases
    ]
    candidates: list[dict[str, Any]] = []
    for base_rank, raw in enumerate(inventory.get("candidates") or []):
        if not isinstance(raw, Mapping):
            continue
        proposal = {
            "candidate_id": str(raw.get("candidate_id") or ""),
            "pose": json.loads(json.dumps(raw.get("pose"))),
            "support_surface_id": str(raw.get("support_surface_id") or ""),
        }
        # The compact inventory deliberately retains only the digest of the
        # already-passed geometry gate.  Recompute the task-aware orientation
        # report without pretending that compact row is the full gate document.
        gate = _reject_infeasible_orientation_slew(
            gate={
                "status": "passed",
                "blockers": [],
                "source_geometry_gate_digest": raw.get("geometry_gate_digest"),
            },
            proposal=proposal,
            trajectory=validated_trajectory,
            robot_id="franka_panda",
            maximum_steps_per_phase=int(
                validated_trajectory["maximum_steps_per_phase"]
            ),
        )
        orientation_gate = gate.get("orientation_slew_feasibility")
        reset = (
            orientation_gate.get("task_aware_reset")
            if isinstance(orientation_gate, Mapping)
            else None
        )
        joints = (
            reset.get("joint_positions_rad")
            if isinstance(reset, Mapping)
            else None
        )
        if (
            gate.get("status") != "passed"
            or not isinstance(joints, list)
            or len(joints) != 7
        ):
            continue
        reset_variant: dict[str, Any] = {
            "schema_version": "task_evaluation_native_robot_reset_variant.v1",
            "robot_joint_reset_positions_rad": {
                f"panda_joint{index}": float(value)
                for index, value in enumerate(joints, start=1)
            },
            "source_orientation_slew_feasibility_digest": canonical_digest(
                orientation_gate
            ),
            "reset_variant_digest": "",
        }
        reset_variant["reset_variant_digest"] = canonical_digest(
            reset_variant, digest_field="reset_variant_digest"
        )
        camera_document = _placement_aware_camera_candidates(
            camera_template=camera_template,
            accepted_pose=proposal["pose"],
            selected_candidate_id=proposal["candidate_id"],
            trajectory=validated_trajectory,
            source_commit=source_commit,
        )
        camera_variant: dict[str, Any] = {
            "schema_version": "task_evaluation_native_camera_variant.v1",
            "cameras": camera_document["cameras"],
            "source_camera_document_digest": camera_document["document_digest"],
            "camera_variant_digest": "",
        }
        camera_variant["camera_variant_digest"] = canonical_digest(
            camera_variant, digest_field="camera_variant_digest"
        )
        base = list(proposal["pose"]["position_world_m"])
        precontact = list(first["position_world_m"])
        vector = [base[index] - precontact[index] for index in range(3)]
        planar_norm = math.hypot(vector[0], vector[1])
        radial = (
            [vector[0] / planar_norm, vector[1] / planar_norm, 0.0]
            if planar_norm > 1.0e-9
            else [0.0, 0.0, 0.0]
        )
        entry_options = (
            (
                "direct",
                [
                    {
                        "waypoint_id": "direct-precontact",
                        "position_world_m": precontact,
                        "orientation_world_xyzw": list(
                            first["orientation_world_xyzw"]
                        ),
                    }
                ],
                [],
            ),
            (
                "overhead",
                [
                    {
                        "waypoint_id": "overhead-clearance",
                        "position_world_m": [
                            precontact[0], precontact[1], precontact[2] + 0.12
                        ],
                        "orientation_world_xyzw": list(
                            first["orientation_world_xyzw"]
                        ),
                    },
                    {
                        "waypoint_id": "overhead-precontact",
                        "position_world_m": precontact,
                        "orientation_world_xyzw": list(
                            first["orientation_world_xyzw"]
                        ),
                    },
                ],
                [
                    "collision:precontact:robot_task_forbidden_collision",
                    "collision:precontact:robot_scene_contact",
                ],
            ),
            (
                "radial_standoff",
                [
                    {
                        "waypoint_id": "radial-standoff",
                        "position_world_m": [
                            precontact[0] + 0.10 * radial[0],
                            precontact[1] + 0.10 * radial[1],
                            precontact[2] + 0.08,
                        ],
                        "orientation_world_xyzw": list(
                            first["orientation_world_xyzw"]
                        ),
                    },
                    {
                        "waypoint_id": "radial-precontact",
                        "position_world_m": precontact,
                        "orientation_world_xyzw": list(
                            first["orientation_world_xyzw"]
                        ),
                    },
                ],
                [
                    "collision:precontact:robot_task_forbidden_collision",
                    f"phase_unreached:{first['phase_id']}",
                ],
            ),
        )
        interaction_options = build_native_interaction_variants(
            phases=phases,
            first_phase_id=str(first["phase_id"]),
            base_rank=base_rank,
            trajectory_digest=validated_trajectory["trajectory_digest"],
        )
        paired_options = (
            entry_options[0],
            entry_options[1],
            entry_options[2],
            entry_options[0],
        )
        for option_index, (
            (option_id, entry_waypoints, entry_feedback_codes),
            interaction,
        ) in enumerate(zip(paired_options, interaction_options, strict=True)):
            interaction_id = interaction["branch_id"]
            interaction_feedback_codes = interaction["feedback_codes"]
            combined_positions = [
                *[list(row["position_world_m"]) for row in entry_waypoints],
                *authored_positions,
            ]
            combined_ids = [
                *[f"feedback_{row['waypoint_id']}" for row in entry_waypoints],
                *authored_ids,
            ]
            combined_orientations = [
                *[list(row["orientation_world_xyzw"]) for row in entry_waypoints],
                *authored_orientations,
            ]
            entry_gate = validate_robot_placement_trajectory_position_ik(
                proposal=proposal,
                trajectory_waypoints_world_m=combined_positions,
                trajectory_phase_ids=combined_ids,
                trajectory_orientations_world_xyzw=combined_orientations,
            )
            if entry_gate.get("status") != "passed":
                continue
            entry_variant: dict[str, Any] = {
                "schema_version": "task_evaluation_native_entry_trajectory_variant.v1",
                "entry_strategy": option_id,
                "joins_authored_phase_id": str(first["phase_id"]),
                "waypoints": entry_waypoints,
                "cpu_position_ik_gate_digest": entry_gate[
                    "trajectory_position_ik_gate_digest"
                ],
                "native_swept_collision_and_orientation_required": True,
                "entry_trajectory_variant_digest": "",
            }
            entry_variant["entry_trajectory_variant_digest"] = canonical_digest(
                entry_variant, digest_field="entry_trajectory_variant_digest"
            )
            interaction_variant = interaction["variant"]
            candidate: dict[str, Any] = {
                "schema_version": NATIVE_FEEDBACK_CANDIDATE_SCHEMA_VERSION,
                "candidate_id": (
                    f"{proposal['candidate_id']}--{option_id}--{interaction_id}"
                ),
                "deterministic_rank": base_rank * 4 + option_index,
                "robot_base_pose_world": proposal["pose"],
                "support_surface_id": proposal["support_surface_id"],
                "reset_variant": reset_variant,
                "entry_trajectory_variant": entry_variant,
                "interaction_trajectory_variant": interaction_variant,
                "camera_variant": camera_variant,
                "source_placement_candidate_id": proposal["candidate_id"],
                "source_placement_geometry_gate_digest": raw.get(
                    "geometry_gate_digest"
                ),
                "addressed_feedback_codes": sorted(
                    set(entry_feedback_codes) | set(interaction_feedback_codes)
                ),
                "maximum_incremental_cost_usd": 0.12,
                "maximum_runtime_seconds": 360.0,
                "candidate_digest": "",
            }
            candidate["candidate_digest"] = canonical_digest(
                candidate, digest_field="candidate_digest"
            )
            candidates.append(candidate)
    return build_next_native_construction_inventory(
        run_id=run_id,
        round_index=0,
        source_native_feedback=None,
        prior_history=(),
        candidate_universe=candidates,
        maximum_candidates=min(int(maximum_candidates), 64),
    )


def _materialize_native_feedback_candidate_universe(
    *,
    root: Path,
    run_id: str,
    inventory: Mapping[str, Any],
    trajectory: Mapping[str, Any],
    camera_template_path: Path,
    source_commit: str,
    maximum_candidates: int,
) -> tuple[Path, dict[str, Any]]:
    value = _native_feedback_candidate_universe(
        run_id=run_id,
        inventory=inventory,
        trajectory=trajectory,
        camera_template=_read(
            camera_template_path,
            blocker="configured_controls_autostart_camera_template_invalid",
        ),
        source_commit=source_commit,
        maximum_candidates=maximum_candidates,
    )
    destination = root / (
        f"native-construction-feedback-candidates-{source_commit[:12]}.v1.json"
    )
    payload = (
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    try:
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o440)
    except FileExistsError:
        if destination.is_symlink() or destination.read_bytes() != payload:
            raise TaskEvaluationConfiguredControlsAutostartError(
                "configured_controls_autostart_native_candidate_universe_conflict"
            ) from None
    return destination, value


def materialize_configured_controls_autostart_intent(
    *,
    expected_production_commit: str,
    submitted_by: str,
    team_namespace: str,
    scene_id: str,
    task_id: str,
    target_position_world_m: Sequence[float],
    paths: Mapping[str, Any],
    phases: Mapping[str, Any],
    profile_dir: str | Path,
    output_path: str | Path,
    max_rounds: int = 2,
    candidate_inventory_cap: int = 24,
    max_input_tokens: int = 120_000,
    max_inference_cost_usd: float = DEFAULT_MAX_PLACEMENT_INFERENCE_COST_USD,
    expected_proposal_reuse_probability: float = 0.0,
    expected_visual_review_reuse_probability: float = 0.0,
    expected_proposal_reuse_count: int = 0,
    expected_visual_review_reuse_count: int = 0,
    openai_project_id: str,
    openai_api_key_id: str,
    configuration_source_commit: str | None = None,
    configuration_adoption: Mapping[str, Any] | None = None,
    visual_review_continuation: Mapping[str, Any] | None = None,
    completed_placement_adoption: Mapping[str, Any] | None = None,
    evaluation_run_id: str | None = None,
    evaluation_authority: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Seal all fixed downstream bytes before the configuration launch."""

    draft: dict[str, Any] = {
        **evaluation_scope(evaluation_run_id),
        **authority_scope(evaluation_run_id, evaluation_authority),
        "schema_version": destination_phases.schema_for_phases(phases),
        "enabled": True,
        "expected_production_commit": expected_production_commit,
        "configuration_source_commit": (
            configuration_source_commit or expected_production_commit
        ),
        "configuration_adoption": json.loads(
            json.dumps(
                dict(configuration_adoption)
                if configuration_adoption is not None
                else {"mode": "same_commit_automatic"}
            )
        ),
        "submitted_by": submitted_by,
        "team_namespace": team_namespace,
        "scene_id": scene_id,
        "task_id": task_id,
        "target_position_world_m": [float(item) for item in target_position_world_m],
        "placement": {
            "robot_id": "franka_panda",
            "max_rounds": int(max_rounds),
            "candidate_inventory_cap": int(candidate_inventory_cap),
            "max_input_tokens": int(max_input_tokens),
            "max_inference_cost_usd": float(max_inference_cost_usd),
            **inference_usage.prompt_cache_intent_values(
                proposal_probability=expected_proposal_reuse_probability,
                visual_review_probability=expected_visual_review_reuse_probability,
                proposal_count=expected_proposal_reuse_count,
                visual_review_count=expected_visual_review_reuse_count,
            ),
            "agent_selection_required": True,
            "agent_model": ROBOT_PLACEMENT_AGENT_MODEL,
            "reasoning_effort": ROBOT_PLACEMENT_AGENT_REASONING_EFFORT,
            "official_cost_authority": {
                "provider_id": "openai",
                "credential_role": VISUAL_REVIEW_CREDENTIAL_ROLE,
                "project_id": str(openai_project_id),
                "api_key_id": str(openai_api_key_id),
                "paid_resource_class": OPENAI_PLACEMENT_PAID_RESOURCE_CLASS,
                "maximum_cost_usd": float(max_inference_cost_usd),
            },
        },
        "profile_dir": str(Path(profile_dir).expanduser()),
        "paths": json.loads(json.dumps(dict(paths))),
        "phases": json.loads(json.dumps(dict(phases))),
        "artifact_inventory": {},
        "provider_mutation_performed": False,
        "paid_execution_requested": True,
        "intent_digest": "",
    }
    if visual_review_continuation is not None:
        draft['visual_review_continuation'] = dict(visual_review_continuation)
    if completed_placement_adoption is not None:
        draft['completed_placement_adoption'] = dict(completed_placement_adoption)
    flattened = _intent_paths(draft)
    draft["artifact_inventory"] = {
        name: _artifact(path) for name, path in sorted(flattened.items())
    }
    draft["intent_digest"] = canonical_digest(draft, digest_field="intent_digest")
    validate_configured_controls_autostart_intent(draft)
    destination = Path(output_path).expanduser()
    payload = (json.dumps(draft, sort_keys=True, separators=(",", ":")) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    try:
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o440)
    except FileExistsError:
        if destination.is_symlink() or destination.read_bytes() != payload:
            raise TaskEvaluationConfiguredControlsAutostartError(
                "configured_controls_autostart_intent_conflict"
            ) from None
    return draft


#: Registry that holds every installed autostart intent, keyed by its own id.
#: It outlives the activation launch set the launch profile binds.
AUTOSTART_INTENT_REGISTRY_ROOT_ENV = (
    "BLUEPRINT_TASK_EVALUATION_CONFIGURED_CONTROLS_AUTOSTART_INTENT_ROOT"
)
DEFAULT_AUTOSTART_INTENT_REGISTRY_ROOT = (
    "/etc/blueprint/task-evaluation-configured-controls-intents"
)


def _profile_intent(
    run_root: Path, *, intent_path_override: str | Path | None = None
) -> tuple[dict[str, Any], Path]:
    profile = _read(
        run_root / "launch_profile.json",
        blocker="configured_controls_autostart_profile_invalid",
    )
    matches = [
        row for row in profile.get("immutable_inputs") or []
        if isinstance(row, Mapping)
        and row.get("name") == "configured_controls_autostart_intent"
    ]
    if intent_path_override is not None:
        if matches:
            # Preserve and verify the original embedded bytes. A separately
            # sealed adoption may replace only the exact cancelled owner holds.
            _, original_path = _profile_intent(run_root)
            from .task_evaluation_controls_terminal_adoption import validate_embedded_intent_replacement
            try:
                validate_embedded_intent_replacement(
                    run_root=run_root, original_path=original_path,
                    replacement_path=Path(intent_path_override),
                )
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise TaskEvaluationConfiguredControlsAutostartError(
                    f"configured_controls_autostart_adoption_profile_conflict:{exc}"
                ) from exc
        path = Path(intent_path_override).expanduser()
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise TaskEvaluationConfiguredControlsAutostartError(
                "configured_controls_autostart_intent_binding_invalid"
            )
        return profile, path
    if len(matches) != 1:
        raise TaskEvaluationConfiguredControlsAutostartError(
            "configured_controls_autostart_intent_missing"
        )
    path = Path(str(matches[0].get("path") or "")).expanduser()
    digest = str(matches[0].get("digest") or "")
    if not path.is_absolute() or _DIGEST.fullmatch(digest) is None:
        raise TaskEvaluationConfiguredControlsAutostartError(
            "configured_controls_autostart_intent_binding_invalid"
        )
    if path.exists() or path.is_symlink():
        # Something is there. It must be the exact sealed bytes or nothing:
        # a present-but-wrong file is tampering, not loss, and still fails closed.
        if not path.is_symlink() and path.is_file() and _sha256(path) == digest:
            return profile, path
        raise TaskEvaluationConfiguredControlsAutostartError(
            "configured_controls_autostart_intent_binding_invalid"
        )
    # The bound copy lives in the activation launch set, whose storage pin is
    # released as soon as the launch receipt is written -- but this autostart
    # only runs after publication, which is later. Scene 840938, 2026-09-16:
    # the pin was released at 01:39:53, GC reclaimed the activation directory
    # at 01:44:47, and every autostart tick from 02:02 failed
    # configured_controls_autostart_intent_binding_invalid with the run
    # otherwise healthy and published.
    #
    # The registry holds the same sealed intent, so fall back to it -- but only
    # to a file whose bytes hash to the digest this profile already committed
    # to. Anything else still fails closed, exactly as before.
    recovered = _registry_intent(digest)
    if recovered is None:
        raise TaskEvaluationConfiguredControlsAutostartError(
            "configured_controls_autostart_intent_binding_invalid"
        )
    return profile, recovered


def _registry_intent(digest: str, *, registry_root: str | Path | None = None) -> Path | None:
    """Return the registry copy of an autostart intent matching ``digest`` exactly."""

    root = Path(
        registry_root
        or os.getenv(AUTOSTART_INTENT_REGISTRY_ROOT_ENV)
        or DEFAULT_AUTOSTART_INTENT_REGISTRY_ROOT
    ).expanduser()
    if not root.is_dir():
        return None
    for candidate in sorted(root.glob("*.json")):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            if _sha256(candidate) == digest:
                return candidate
        except OSError:
            continue
    return None


def _autostart_result_path(*, root: Path, intent_digest: str) -> Path:
    """Bind the autostart result to the intent that produced it.

    The result is validated against the intent digest on reopen, so a shared
    filename does not silently reuse a stale result -- it raises, and keeps
    raising for every successor intent. Give each intent its own destination so
    a redeploy derives fresh while its predecessor survives as evidence.
    """

    if _DIGEST.fullmatch(intent_digest) is None:
        raise TaskEvaluationConfiguredControlsAutostartError(
            "configured_controls_autostart_result_binding_invalid"
        )
    token = intent_digest.removeprefix("sha256:")[:16]
    return root / f"{RESULT_SCHEMA_VERSION}-{token}.json"


__all__ = [
    "INTENT_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION",
    "TaskEvaluationConfiguredControlsAutostartError",
    "materialize_configured_controls_autostart_intent",
    "configured_controls_autostart_adoption_registry_name",
    "configured_controls_autostart_registry_name",
    "validate_configured_controls_autostart_intent",
]
