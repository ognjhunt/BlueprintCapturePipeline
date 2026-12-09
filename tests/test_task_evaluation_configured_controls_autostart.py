from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from blueprint_pipeline import task_evaluation_configured_controls_autostart as autostart


COMMIT = "a" * 40


def _write(path: Path, payload: bytes = b"{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path.resolve()


def _release_template() -> bytes:
    value = {
        "schema_version": "task_evaluation_configured_controls_release_window_template.v1",
        "status": "authorized_for_dynamic_release",
        "team_namespace": "blueprint-adp",
        "expected_production_commit": COMMIT,
        "allowed_mutations": [
            "profile_publication",
            "catalog_synchronization",
            "standing_authorization",
        ],
        "provider_allowlist": ["vast"],
        "maximum_hard_cap_usd": 1.0,
        "valid_for_seconds": 3600,
        "released_by": "configured-controls-coordinator",
        "release_reference": "ADP-009D Day-28 configured-controls continuation",
        "provider_resource_allocation_allowed": False,
        "paid_request_allowed": False,
        "template_digest": "",
    }
    value["template_digest"] = autostart.canonical_digest(
        value, digest_field="template_digest"
    )
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def _intent(
    tmp_path: Path, *, with_destination: bool = False, evaluation_run_id: str | None = None
) -> tuple[Path, dict[str, object]]:
    names = (
        "robot_asset_usd_path",
        "robot_mount_interface_path",
        "scene_camera_calibration_path",
        "native_trajectory_plan_path",
        "cameras_path",
        "runtime_binding_path",
    )
    paths: dict[str, object] = {
        name: str(_write(tmp_path / "inputs" / f"{name}.json")) for name in names
    }
    paths["overview_image_paths"] = [
        str(_write(tmp_path / "inputs" / "overview.png", b"png"))
    ]
    phases: dict[str, dict[str, str]] = {}
    phase_order = (
        ("destination", "construction", "controls")
        if with_destination
        else ("construction", "controls")
    )
    for phase in phase_order:
        phase_names = [
            "release_window_template_path",
            "authorization_path",
            "launch_authority_path",
        ]
        if phase == phase_order[0]:
            phase_names.append("lineage_path")
        phases[phase] = {}
        for name in phase_names:
            payload = _release_template() if name == "release_window_template_path" else b"{}\n"
            phases[phase][name] = str(
                _write(tmp_path / "inputs" / phase / f"{name}.json", payload)
            )
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    destination = tmp_path / "intent.json"
    value = autostart.materialize_configured_controls_autostart_intent(
        expected_production_commit=COMMIT,
        submitted_by="configured-controls-autostart",
        team_namespace="blueprint-adp",
        scene_id="interiorgs-839873",
        task_id="scene-839873-mug-planar-push",
        target_position_world_m=[2.9, -6.7, 0.8],
        paths=paths,
        phases=phases,
        profile_dir=profile_dir,
        output_path=destination,
        openai_project_id="proj_test",
        openai_api_key_id="key_visual_review",
        **({"evaluation_run_id": evaluation_run_id} if evaluation_run_id is not None else {}),
    )
    return destination, value


def test_intent_binds_every_fixed_cpu_and_paid_boundary_input(tmp_path: Path) -> None:
    path, value = _intent(tmp_path)

    assert path.stat().st_mode & 0o777 == 0o440
    assert value["paid_execution_requested"] is True
    assert value["placement"]["agent_model"] == "gpt-6.1-sol"
    assert value["placement"]["reasoning_effort"] == "high"
    assert value["provider_mutation_performed"] is False
    assert set(value["artifact_inventory"]) == {
        "robot_asset_usd_path",
        "robot_mount_interface_path",
        "scene_camera_calibration_path",
        "native_trajectory_plan_path",
        "cameras_path",
        "runtime_binding_path",
        "overview_image_paths.0",
        "phases.construction.release_window_template_path",
        "phases.construction.lineage_path",
        "phases.construction.authorization_path",
        "phases.construction.launch_authority_path",
        "phases.controls.release_window_template_path",
        "phases.controls.authorization_path",
        "phases.controls.launch_authority_path",
    }


@pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-5.6-sol"])
def test_signed_legacy_placement_model_remains_readable_after_model_upgrade(
    tmp_path: Path, model: str,
) -> None:
    _path, value = _intent(tmp_path)
    value["placement"]["agent_model"] = model
    value["intent_digest"] = autostart.canonical_digest(value, digest_field="intent_digest")
    assert autostart.validate_configured_controls_autostart_intent(value) == value

    value["placement"]["agent_model"] = "unadmitted-model"
    value["intent_digest"] = autostart.canonical_digest(value, digest_field="intent_digest")
    with pytest.raises(autostart.TaskEvaluationConfiguredControlsAutostartError,
                       match="configured_controls_autostart_intent_invalid"):
        autostart.validate_configured_controls_autostart_intent(value)


def test_destination_intent_binds_prequalification_as_first_paid_phase(
    tmp_path: Path,
) -> None:
    _path, value = _intent(tmp_path, with_destination=True)
    assert value["schema_version"].endswith(".v3")
    assert set(value["phases"]) == {"destination", "construction", "controls"}
    assert "lineage_path" in value["phases"]["destination"]
    assert "lineage_path" not in value["phases"]["construction"]
    assert autostart.validate_configured_controls_autostart_intent(value) == value


def test_intent_rejects_changed_robot_or_authority_bytes(tmp_path: Path) -> None:
    _, value = _intent(tmp_path)
    robot = Path(value["paths"]["robot_asset_usd_path"])
    robot.chmod(0o640)
    robot.write_bytes(b"changed")

    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_inventory_invalid",
    ):
        autostart.validate_configured_controls_autostart_intent(value)


def test_explicit_prior_configuration_adoption_is_separate_and_exact(
    tmp_path: Path,
) -> None:
    _, automatic = _intent(tmp_path)
    adoption = {
        "mode": "explicit_terminal_adoption",
        "source_launch_id": "scene-839873-2deff449-r1",
        "source_launch_receipt_digest": "sha256:" + "1" * 64,
        "terminal_result_digest": "sha256:" + "2" * 64,
        "configured_scene_revision_digest": "sha256:" + "3" * 64,
        "publication_result_digest": "sha256:" + "4" * 64,
        "webapp_sync_result_digest": "sha256:" + "5" * 64,
        "provider_zero_receipt_digest": "sha256:" + "6" * 64,
    }
    adopted = autostart.materialize_configured_controls_autostart_intent(
        expected_production_commit=COMMIT,
        configuration_source_commit="2" * 40,
        configuration_adoption=adoption,
        submitted_by="configured-controls-adoption",
        team_namespace=str(automatic["team_namespace"]),
        scene_id=str(automatic["scene_id"]),
        task_id=str(automatic["task_id"]),
        target_position_world_m=automatic["target_position_world_m"],
        paths=automatic["paths"],
        phases=automatic["phases"],
        profile_dir=str(automatic["profile_dir"]),
        output_path=tmp_path / "adoption-intent.json",
        openai_project_id="proj_test",
        openai_api_key_id="key_visual_review",
    )

    assert automatic["configuration_adoption"] == {
        "mode": "same_commit_automatic"
    }
    assert adopted["configuration_source_commit"] == "2" * 40
    assert autostart.configured_controls_autostart_registry_name(
        team_namespace=str(automatic["team_namespace"]),
        scene_id=str(automatic["scene_id"]),
        task_id=str(automatic["task_id"]),
    ) != autostart.configured_controls_autostart_adoption_registry_name(
        team_namespace=str(adopted["team_namespace"]),
        scene_id=str(adopted["scene_id"]),
        task_id=str(adopted["task_id"]),
        source_launch_id=str(adoption["source_launch_id"]),
    )

    evidence = {
        "source_launch_id": adoption["source_launch_id"],
        "terminal": {"result_digest": adoption["terminal_result_digest"]},
        "receipt": {"receipt_digest": adoption["source_launch_receipt_digest"]},
        "revision": {
            "revision_digest": adoption["configured_scene_revision_digest"]
        },
        "publication": {"result_digest": adoption["publication_result_digest"]},
        "sync": {"sync_result_digest": adoption["webapp_sync_result_digest"]},
        "zero": {
            "provider_zero_receipt_digest": adoption[
                "provider_zero_receipt_digest"
            ]
        },
    }
    autostart._validate_configuration_adoption(adoption=adoption, **evidence)
    evidence["sync"] = {"sync_result_digest": "sha256:" + "9" * 64}
    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_adoption_evidence_invalid",
    ):
        autostart._validate_configuration_adoption(adoption=adoption, **evidence)


def _bound_intent_run(tmp_path: Path):
    """A launch run whose profile binds an autostart intent by path and digest."""
    run_root = tmp_path / "launch-runs" / "scene-840938-launch"
    activation = tmp_path / "activation" / "launch-set"
    registry = tmp_path / "registry"
    run_root.mkdir(parents=True)
    activation.mkdir(parents=True)
    registry.mkdir(parents=True)

    payload = json.dumps({"schema_version": "x", "scene_id": "840938"}, sort_keys=True)
    bound = activation / "task_evaluation_configured_controls_autostart_intent.v1.json"
    bound.write_text(payload, encoding="utf-8")
    digest = "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    # The registry holds the same sealed bytes under its own id.
    (registry / "593b2252.json").write_text(payload, encoding="utf-8")

    (run_root / "launch_profile.json").write_text(
        json.dumps(
            {
                "immutable_inputs": [
                    {
                        "name": "configured_controls_autostart_intent",
                        "path": str(bound),
                        "digest": digest,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return run_root, bound, registry


def test_autostart_intent_recovers_from_the_registry_when_the_activation_set_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The activation pin is released at receipt time; autostart runs later.

    Scene 840938, 2026-09-16: the pin was released at 01:39:53, GC reclaimed the
    activation directory at 01:44:47, and every autostart tick from 02:02 failed
    on the missing intent while the run was otherwise healthy and published.
    """
    run_root, bound, registry = _bound_intent_run(tmp_path)
    monkeypatch.setenv(
        autostart.AUTOSTART_INTENT_REGISTRY_ROOT_ENV, str(registry)
    )

    # Bound copy present: it is used, and the registry is not consulted.
    _, resolved = autostart._profile_intent(run_root)
    assert resolved == bound

    bound.unlink()
    _, recovered = autostart._profile_intent(run_root)
    assert recovered.parent == registry
    assert recovered.read_bytes() == (registry / "593b2252.json").read_bytes()


def test_autostart_intent_still_fails_closed_without_a_matching_registry_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root, bound, registry = _bound_intent_run(tmp_path)
    monkeypatch.setenv(
        autostart.AUTOSTART_INTENT_REGISTRY_ROOT_ENV, str(registry)
    )
    bound.unlink()
    (registry / "593b2252.json").write_text("{\"tampered\": true}", encoding="utf-8")

    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_intent_binding_invalid",
    ):
        autostart._profile_intent(run_root)


def test_autostart_intent_refuses_a_present_but_altered_bound_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A present-but-wrong file is tampering, not loss: no registry rescue."""
    run_root, bound, registry = _bound_intent_run(tmp_path)
    monkeypatch.setenv(
        autostart.AUTOSTART_INTENT_REGISTRY_ROOT_ENV, str(registry)
    )
    bound.write_text('{"altered": true}', encoding="utf-8")

    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_intent_binding_invalid",
    ):
        autostart._profile_intent(run_root)


def _camera_template() -> dict[str, object]:
    intrinsics = {
        "cx": 159.5,
        "cy": 89.5,
        "fx": 172.88839142740494,
        "fy": 172.88839142740494,
        "height": 180,
        "width": 320,
    }
    world = {
        "policy_input": True,
        "scoring_input": False,
        "pose_frame": "world",
        "parent_prim_path": "{ENV_REGEX_NS}",
        "optical_convention": "opencv",
        "frame_from_camera_matrix": [
            1.0, 0.0, 0.0, 100.0,
            0.0, 1.0, 0.0, 100.0,
            0.0, 0.0, 1.0, 100.0,
            0.0, 0.0, 0.0, 1.0,
        ],
        "intrinsics": intrinsics,
    }
    return {
        "schema_version": "native_task_arena_packet_request.v1",
        "cameras": [
            {"role": "external", **world},
            {
                "role": "wrist",
                "policy_input": True,
                "scoring_input": False,
                "pose_frame": "robot_body",
                "parent_prim_path": (
                    "{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/base_link"
                ),
                "optical_convention": "opencv",
                "frame_from_camera_matrix": [
                    1.0, 0.0, 0.0, 0.011,
                    0.0, 1.0, 0.0, -0.031,
                    0.0, 0.0, 1.0, -0.074,
                    0.0, 0.0, 0.0, 1.0,
                ],
                "intrinsics": intrinsics,
            },
            {"role": "overview", **{**world, "policy_input": False}},
        ],
    }


def _trajectory() -> dict[str, object]:
    value: dict[str, object] = {
        "schema_version": "task_evaluation_robot_placement_trajectory.v1",
        "source_plan_schema_version": "native_rigid_construction_phase_plan.v1",
        "source_plan_digest": "sha256:" + "3" * 64,
        "task_kind": "rigid_pick_place",
        "manipulation_strategy": "planar_push",
        "arrival_tolerance_m": 0.02,
        "arrival_orientation_tolerance_rad": 0.08,
        "maximum_steps_per_phase": 64,
        "phases": [
            {
                "phase_id": "precontact",
                "position_world_m": [2.79, -6.76, 0.82],
                "orientation_world_xyzw": [0.0, 0.70710678, 0.0, 0.70710678],
                "gripper_state": "open",
                "gate_ids": ["precontact_reachability"],
            },
            {
                "phase_id": "push",
                "position_world_m": [3.03, -6.76, 0.82],
                "orientation_world_xyzw": [0.0, 0.70710678, 0.0, 0.70710678],
                "gripper_state": "closed",
                "gate_ids": ["push_path"],
            },
        ],
        "model_may_modify_trajectory": False,
        "native_ik_and_collision_readback_required_for_every_phase": True,
        "trajectory_digest": "",
    }
    value["trajectory_digest"] = autostart.canonical_digest(
        value, digest_field="trajectory_digest"
    )
    return value


def test_world_cameras_are_derived_after_exact_inventory_member_selection() -> None:
    template = _camera_template()
    wrist = template["cameras"][1]
    pose = {
        "position_world_m": [3.5442285, -6.7605156, 0.752958],
        "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
    }
    result = autostart._placement_aware_camera_candidates(
        camera_template=template,
        accepted_pose=pose,
        selected_candidate_id="geometry_0003_0.753_0.450_36",
        trajectory=_trajectory(),
        source_commit=COMMIT,
    )

    by_role = {row["role"]: row for row in result["cameras"]}
    assert by_role["wrist"] == wrist
    assert by_role["external"]["frame_from_camera_matrix"][3] == pose[
        "position_world_m"
    ][0]
    assert by_role["external"]["frame_from_camera_matrix"][7] == pose[
        "position_world_m"
    ][1]
    assert by_role["external"]["frame_from_camera_matrix"][11] == pytest.approx(
        pose["position_world_m"][2] + 1.35
    )
    assert by_role["external"]["frame_from_camera_matrix"][3] != 100.0
    assert result["camera_configuration_qualified"] is False
    assert result["native_observability_readback_required"] is True
    assert result["document_digest"] == autostart.canonical_digest(
        result, digest_field="document_digest"
    )


def test_articulated_world_cameras_face_drawer_below_fixture_desktop() -> None:
    trajectory = _trajectory()
    trajectory["task_kind"] = "articulated_open_close"
    trajectory["manipulation_strategy"] = "articulated_open_close"
    trajectory["phases"][0]["position_world_m"] = [-0.29, 0.0, 0.29]
    trajectory["phases"][1]["position_world_m"] = [-0.01, 0.0, 0.29]
    trajectory["trajectory_digest"] = autostart.canonical_digest(
        trajectory, digest_field="trajectory_digest"
    )
    result = autostart._placement_aware_camera_candidates(
        camera_template=_camera_template(),
        accepted_pose={"position_world_m": [-0.3, -0.65, 0.0], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
        selected_candidate_id="drawer-fixture",
        trajectory=trajectory,
        source_commit=COMMIT,
    )
    by_role = {row["role"]: row for row in result["cameras"]}
    for role in ("external", "overview"):
        matrix = by_role[role]["frame_from_camera_matrix"]
        # This fixture has a desktop slab at z=0.70..0.75 and cabinet front
        # near x=-0.324. Both camera-to-handle rays stay below the slab.
        assert matrix[3] > -0.324
        assert matrix[7] < -0.4
        assert matrix[11] < 0.7
    assert by_role["wrist"] == _camera_template()["cameras"][1]


def test_different_selected_pose_cannot_reuse_world_camera_bytes() -> None:
    common = {
        "camera_template": _camera_template(),
        "selected_candidate_id": "candidate-1",
        "trajectory": _trajectory(),
        "source_commit": COMMIT,
    }
    first = autostart._placement_aware_camera_candidates(
        accepted_pose={
            "position_world_m": [3.5, -6.7, 0.75],
            "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
        },
        **common,
    )
    second = autostart._placement_aware_camera_candidates(
        accepted_pose={
            "position_world_m": [3.1, -6.4, 0.75],
            "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
        },
        **common,
    )

    assert first["document_digest"] != second["document_digest"]
    assert first["cameras"][0] != second["cameras"][0]


def test_vertical_task_trajectory_still_gets_world_cameras_from_base_relation() -> None:
    trajectory = _trajectory()
    trajectory["phases"][0]["position_world_m"] = [3.0, -6.7, 0.8]
    trajectory["phases"][1]["position_world_m"] = [3.0, -6.7, 1.2]
    trajectory["trajectory_digest"] = autostart.canonical_digest(
        trajectory, digest_field="trajectory_digest"
    )

    result = autostart._placement_aware_camera_candidates(
        camera_template=_camera_template(),
        accepted_pose={
            "position_world_m": [3.5, -6.7, 0.75],
            "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
        },
        selected_candidate_id="vertical-task-candidate",
        trajectory=trajectory,
        source_commit=COMMIT,
    )

    assert {row["role"] for row in result["cameras"]} == {
        "external",
        "wrist",
        "overview",
    }


def test_camera_candidate_materialization_is_immutable(tmp_path: Path) -> None:
    template_path = _write(
        tmp_path / "camera-template.json",
        (json.dumps(_camera_template()) + "\n").encode(),
    )
    kwargs = {
        "root": tmp_path,
        "camera_template_path": template_path,
        "accepted_pose": {
            "position_world_m": [3.5, -6.7, 0.75],
            "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
        },
        "selected_candidate_id": "candidate-1",
        "trajectory": _trajectory(),
        "source_commit": COMMIT,
    }
    path = autostart._materialize_placement_aware_cameras(**kwargs)
    assert path.stat().st_mode & 0o777 == 0o440
    assert autostart._materialize_placement_aware_cameras(**kwargs) == path

    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_camera_candidate_conflict",
    ):
        autostart._materialize_placement_aware_cameras(
            **{
                **kwargs,
                "accepted_pose": {
                    "position_world_m": [3.2, -6.7, 0.75],
                    "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
                },
            }
        )


def test_autostart_result_is_bound_to_its_intent(tmp_path: Path) -> None:
    """The result is validated against the intent digest on reopen, so sharing one
    filename across intents fails closed forever instead of deriving fresh."""

    first = autostart._autostart_result_path(
        root=tmp_path, intent_digest="sha256:" + "a" * 64
    )
    second = autostart._autostart_result_path(
        root=tmp_path, intent_digest="sha256:" + "b" * 64
    )
    assert first != second
    assert first.parent == tmp_path == second.parent
    assert first.name.startswith(autostart.RESULT_SCHEMA_VERSION)
    assert first.name.endswith(".json")

    with pytest.raises(
        autostart.TaskEvaluationConfiguredControlsAutostartError,
        match="configured_controls_autostart_result_binding_invalid",
    ):
        autostart._autostart_result_path(root=tmp_path, intent_digest="not-a-digest")


def test_camera_candidates_are_scoped_to_the_source_commit(tmp_path: Path) -> None:
    """The camera document embeds source_commit, so a shared filename makes every
    redeploy collide with its predecessor and block the lane permanently."""

    template_path = _write(
        tmp_path / "camera-template.json",
        (json.dumps(_camera_template()) + "\n").encode(),
    )
    kwargs = {
        "root": tmp_path,
        "camera_template_path": template_path,
        "accepted_pose": {
            "position_world_m": [3.5, -6.7, 0.75],
            "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
        },
        "selected_candidate_id": "candidate-1",
        "trajectory": _trajectory(),
        "source_commit": COMMIT,
    }
    first = autostart._materialize_placement_aware_cameras(**kwargs)
    successor = "b" * 40
    second = autostart._materialize_placement_aware_cameras(
        **{**kwargs, "source_commit": successor}
    )

    assert first != second
    assert first.is_file() and second.is_file()
    assert COMMIT[:12] in first.name
    assert successor[:12] in second.name


def test_native_feedback_universe_expands_cpu_inventory_into_bounded_exact_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset = {
        "joint_positions_rad": [0.0, -0.62, 0.1, -1.36, 1.35, 1.75, -0.72]
    }

    def orientation_gate(*, gate, **_kwargs):
        return {
            **dict(gate),
            "status": "passed",
            "orientation_slew_feasibility": {
                "feasible": True,
                "task_aware_reset": reset,
            },
        }

    monkeypatch.setattr(
        autostart, "_reject_infeasible_orientation_slew", orientation_gate
    )
    monkeypatch.setattr(
        autostart,
        "validate_robot_placement_trajectory_position_ik",
        lambda **_kwargs: {
            "status": "passed",
            "trajectory_position_ik_gate_digest": "sha256:" + "e" * 64,
        },
    )
    inventory = {
        "candidates": [
            {
                "schema_version": "task_evaluation_robot_placement_geometry_gate.v1",
                "status": "passed",
                "blockers": [],
                "candidate_id": "candidate-42",
                "pose": {
                    "position_world_m": [3.54, -6.76, 0.753],
                    "orientation_xyzw": [0.0, 0.0, 1.0, 0.0],
                },
                "support_surface_id": "/Site/counter",
                "geometry_gate_digest": "sha256:" + "f" * 64,
            }
        ]
    }

    universe = autostart._native_feedback_candidate_universe(
        run_id="scene-839873-native-feedback",
        inventory=inventory,
        trajectory=_trajectory(),
        camera_template=_camera_template(),
        source_commit=COMMIT,
        maximum_candidates=8,
    )

    assert [row["candidate_id"] for row in universe["candidates"]] == [
        "candidate-42--direct--uniform_seed",
        "candidate-42--overhead--contact_ramp",
        "candidate-42--radial_standoff--push_contact_dense",
        "candidate-42--direct--release_retreat_dense",
    ]
    assert {
        row["interaction_trajectory_variant"]["interaction_branch_id"]
        for row in universe["candidates"]
    } == {
        "uniform_seed",
        "contact_ramp",
        "push_contact_dense",
        "release_retreat_dense",
    }
    assert all(
        row["interaction_trajectory_variant"][
            "preserves_authored_tcp_endpoints"
        ]
        is True
        for row in universe["candidates"]
    )
    assert all(
        row["reset_variant"]["robot_joint_reset_positions_rad"]["panda_joint4"]
        == pytest.approx(-1.36)
        for row in universe["candidates"]
    )
    assert all(len(row["camera_variant"]["cameras"]) == 3 for row in universe["candidates"])
    assert universe["inventory_digest"] == autostart.canonical_digest(
        universe, digest_field="inventory_digest"
    )
