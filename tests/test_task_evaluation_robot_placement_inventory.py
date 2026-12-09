"""Candidate inventory checkpoints are revalidated before they are reused."""

from types import SimpleNamespace

import pytest

from blueprint_pipeline.task_evaluation_robot_placement_inventory import (
    build_candidate_inventory_checkpoint,
    validate_candidate_inventory_checkpoint,
)


def test_candidate_inventory_checkpoint_revalidates_before_reuse(monkeypatch) -> None:
    trajectory_gate = {
        "trajectory_position_ik_gate_digest": "sha256:trajectory",
        "minimum_manipulability": 0.2,
    }
    candidate = {
        "candidate_id": "candidate",
        "support_surface_id": "surface",
        "pose": {
            "position_world_m": [3.0, -6.3, 0.75],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "geometry_gate_digest": "sha256:geometry",
        "shoulder_to_target_distance_m": 0.5,
        "trajectory_position_ik_gate_digest": "sha256:trajectory",
        "trajectory_minimum_manipulability": 0.2,
        "trajectory_position_ik_gate": trajectory_gate,
    }
    checkpoint = build_candidate_inventory_checkpoint(
        robot_id="franka_panda",
        target_position_world_m=[3.0, -6.7, 0.8],
        maximum_candidates=48,
        trajectory_digest="sha256:plan",
        geometry_summary_digest="sha256:geometry-summary",
        candidates=[candidate],
    )
    validation_calls = []

    def validate(**kwargs):
        validation_calls.append(kwargs)
        return {
            "status": "passed",
            "geometry_gate_digest": "sha256:geometry",
            "shoulder_to_target_distance_m": 0.5,
        }

    import blueprint_pipeline.task_evaluation_robot_placement_inventory as inventory

    monkeypatch.setattr(inventory, "validate_robot_placement_geometry_candidate", validate)
    rigid_index = SimpleNamespace(task_asset_bindings=())
    restored = validate_candidate_inventory_checkpoint(
        checkpoint=checkpoint,
        index=rigid_index,
        robot_id="franka_panda",
        target_position_world_m=[3.0, -6.7, 0.8],
        maximum_candidates=48,
        trajectory_digest="sha256:plan",
        geometry_summary_digest="sha256:geometry-summary",
    )

    assert restored == [candidate]
    assert validation_calls[0]["trajectory_gate_override"] == trajectory_gate

    with pytest.raises(
        ValueError, match="robot_placement_candidate_inventory_checkpoint_invalid"
    ):
        validate_candidate_inventory_checkpoint(
            checkpoint=checkpoint,
            index=rigid_index,
            robot_id="franka_panda",
            target_position_world_m=[3.1, -6.7, 0.8],
            maximum_candidates=48,
            trajectory_digest="sha256:plan",
            geometry_summary_digest="sha256:geometry-summary",
        )
    # A task that moves a part was searched with the arm-path gate; an inventory without it is not reused.
    moving_index = SimpleNamespace(task_asset_bindings=({"task_motion": {"joint_id": "door_hinge"}},))
    arguments = dict(index=moving_index, robot_id="franka_panda", target_position_world_m=[3.0, -6.7, 0.8],
                     maximum_candidates=48, trajectory_digest="sha256:plan",
                     geometry_summary_digest="sha256:geometry-summary")
    with pytest.raises(ValueError, match="robot_placement_candidate_inventory_checkpoint_invalid"):
        validate_candidate_inventory_checkpoint(checkpoint=checkpoint, **arguments)
    for record in ({"status": "passed", "scene_obstacles_digest": "sha256:room"}, {"status": "not_applicable"}):
        gated = dict(candidate, arm_path_clearance=record)
        reused = build_candidate_inventory_checkpoint(
            robot_id="franka_panda", target_position_world_m=[3.0, -6.7, 0.8], maximum_candidates=48,
            trajectory_digest="sha256:plan", geometry_summary_digest="sha256:geometry-summary", candidates=[gated])
        assert validate_candidate_inventory_checkpoint(checkpoint=reused, **arguments) == [gated]
    # A pass from before the gate measured the room is searched again.
    roomless = build_candidate_inventory_checkpoint(
        robot_id="franka_panda", target_position_world_m=[3.0, -6.7, 0.8], maximum_candidates=48,
        trajectory_digest="sha256:plan", geometry_summary_digest="sha256:geometry-summary",
        candidates=[dict(candidate, arm_path_clearance={"status": "passed"})])
    with pytest.raises(ValueError, match="robot_placement_candidate_inventory_checkpoint_invalid"):
        validate_candidate_inventory_checkpoint(checkpoint=roomless, **arguments)
