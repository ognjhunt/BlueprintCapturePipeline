from __future__ import annotations

import hashlib
import json
import os
import pwd
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from blueprint_pipeline import task_evaluation_launch_activation_worker as worker
from blueprint_pipeline.control_plane_disk_budget import ControlPlaneDiskBudgetError
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.task_evaluation_launch_activation_contract import (
    launch_activation_intent_digest,
)
from blueprint_pipeline.task_evaluation_launch_activation_queue import (
    launch_activation_status,
    stage_launch_activation_request,
)
from blueprint_pipeline.task_evaluation_launch_activation_worker import (
    TaskEvaluationLaunchActivationWorkerError,
    process_launch_activation_queue,
    validate_release_window_uri,
)
from blueprint_pipeline.task_evaluation_launch_preparation_contract import (
    launch_preparation_request_digest,
)
from blueprint_pipeline.task_evaluation_launch_preparation_queue import (
    stage_launch_preparation_request,
    write_launch_preparation_record_exclusive,
)
from blueprint_pipeline.task_evaluation_launch_preparation_worker import (
    process_launch_preparation_queue,
)
from blueprint_pipeline.task_evaluation_configured_controls_autostart import (
    configured_controls_autostart_registry_name,
    materialize_configured_controls_autostart_intent,
)
from tests.test_task_evaluation_launch_activation_contract import (
    request as activation_request,
)
from tests.test_task_evaluation_launch_preparation_contract import (
    request as preparation_request,
    test_configuration_request,
)
from tests.test_task_evaluation_launch_preparation_worker import (
    fake_scene_render_inputs,
    fetcher as preparation_fetcher,
    production_request_with_fetchable_bytes,
    production_request_with_supplemental_destination,
)
from tests.test_task_evaluation_configured_scene_revision import revision
from tests.test_task_evaluation_scene_configuration_bundle import (
    _toolchain as scene_configuration_toolchain,
)
from blueprint_pipeline.task_evaluation_native_arena_preparation_adapter import (
    RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX,
    build_task_evaluation_runtime_source_bundle,
)


SERVICE_ACCOUNT = pwd.getpwuid(os.geteuid()).pw_name


def test_activation_refuses_low_disk_before_loading_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = activation_request()
    queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )
    preparation_queue = tmp_path / "preparation-queue"
    preparation_inputs = tmp_path / "preparation-inputs"
    preparation_queue.mkdir()
    preparation_inputs.mkdir()

    def refuse(*_args, **_kwargs):
        raise ControlPlaneDiskBudgetError(
            "control_plane_disk_budget_exceeded:launch_activation:"
            "need_bytes=2:available_bytes=0:free_bytes=8:"
            "floor_bytes=8:reserved_bytes=0"
        )

    monkeypatch.setattr(worker.disk_budget, "reserve_control_plane_disk", refuse)
    run = process_launch_activation_queue(
        queue_root=queue,
        preparation_queue_root=preparation_queue,
        preparation_input_root=preparation_inputs,
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "standing-authorizations",
        source_commit=request["expected_production_commit"],
        disk_reservation_root=tmp_path / "reservations",
    )

    assert run["results"][0]["blockers"] == [
        "control_plane_disk_budget_exceeded:launch_activation:"
        "need_bytes=2:available_bytes=0:free_bytes=8:"
        "floor_bytes=8:reserved_bytes=0"
    ]
    assert not (tmp_path / "activations" / request["activation_id"]).exists()


def test_activation_reservation_measures_its_own_activation_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    request = activation_request()
    queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )
    (tmp_path / "preparation-queue").mkdir()
    (tmp_path / "preparation-inputs").mkdir()
    calls: list[dict[str, object]] = []
    real = worker.disk_budget.reserve_control_plane_disk

    def roomy(_path):
        return SimpleNamespace(total=100 * 1024**3, used=0, free=90 * 1024**3)

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs, disk_usage=roomy)

    monkeypatch.setattr(worker.disk_budget, "reserve_control_plane_disk", recording)
    process_launch_activation_queue(
        queue_root=queue,
        preparation_queue_root=tmp_path / "preparation-queue",
        preparation_input_root=tmp_path / "preparation-inputs",
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "standing-authorizations",
        source_commit=request["expected_production_commit"],
        disk_reservation_root=tmp_path / "reservations",
    )

    activations = (tmp_path / "activations").resolve()
    # Admission reads the shared parent; the sample measures only this job's tree.
    assert calls[0]["target_root"] == activations
    assert calls[0]["workspace"] == activations / request["activation_id"]
    # Samples are labelled by lane, and the reservation never drops below the
    # references the request declares.
    assert calls[0]["workload"] == "activation_" + request["lane"]
    assert calls[0]["minimum_bytes"] > 0
    history = tmp_path / "reservations" / "history" / "launch_activation.jsonl"
    [sample] = [json.loads(line) for line in history.read_text().splitlines()]
    # The activation raised before loading its preparation: a failed sample.
    assert sample["outcome"] == "failed" and sample["workload"] == "activation_" + request["lane"]


def test_activation_terms_label_the_lane_and_floor_at_declared_references(tmp_path: Path) -> None:
    from blueprint_pipeline.task_evaluation_activation_runtime_layers import collect_request_references
    from blueprint_pipeline.task_evaluation_launch_activation_disk import (
        ACTIVATION_RESERVATION_MARGIN_BYTES,
        activation_reservation_terms,
    )

    request = activation_request(lane="native_task_arena_construction_after_destination")
    unique = {(row["digest"], row["size_bytes"]) for row in collect_request_references(request)}
    declared = sum(size for _digest, size in unique)
    assert activation_reservation_terms(request, tmp_path) == {
        "workspace": tmp_path / request["activation_id"],
        "workload": "activation_native_task_arena_construction_after_destination",
        "minimum_bytes": declared + ACTIVATION_RESERVATION_MARGIN_BYTES,
    }


def test_blocked_activations_never_pull_the_measured_footprint_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten activations blocked before writing anything once recorded ten empty
    "completed" samples, which set the activation footprint to the 64 MiB floor."""
    from types import SimpleNamespace

    disk_budget = worker.disk_budget
    real = disk_budget.reserve_control_plane_disk

    def roomy(*args, **kwargs):
        return real(*args, **kwargs, disk_usage=lambda _path: SimpleNamespace(
            total=100 * 1024**3, used=0, free=90 * 1024**3))

    monkeypatch.setattr(disk_budget, "reserve_control_plane_disk", roomy)
    queue = tmp_path / "activation-queue"
    base = activation_request()
    for index in range(10):
        stage_launch_activation_request(
            value={**base, "activation_id": f"{base['activation_id']}-{index}"},
            queue_root=queue, submitted_by="blueprint-webapp",
        )
    (tmp_path / "preparation-queue").mkdir()
    (tmp_path / "preparation-inputs").mkdir()
    ledger = tmp_path / "reservations"
    for max_messages in (8, 2):
        process_launch_activation_queue(
            queue_root=queue,
            preparation_queue_root=tmp_path / "preparation-queue",
            preparation_input_root=tmp_path / "preparation-inputs",
            activation_root=tmp_path / "activations",
            allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
            service_account=SERVICE_ACCOUNT,
            service_group=SERVICE_ACCOUNT,
            repository_root=tmp_path,
            destination_prefix="s3://blueprint-production-inputs/activated",
            release_window_prefix=(
                "s3://blueprint-production-inputs/coordinator-release-windows/"
            ),
            profile_dir=tmp_path / "profiles",
            webapp_catalog=tmp_path / "catalog.json",
            standing_authorization_dir=tmp_path / "standing-authorizations",
            source_commit=base["expected_production_commit"],
            disk_reservation_root=ledger,
            max_messages=max_messages,
        )

    rows = [json.loads(line) for line in (ledger / "history" / "launch_activation.jsonl").read_text().splitlines()]
    assert [row["outcome"] for row in rows] == ["failed"] * 10
    measured = disk_budget.measured_footprint("launch_activation", reservation_root=ledger)
    assert (measured["basis"], measured["bytes"]) == ("declared_default", 2 * 1024**3)
    # Only completed activations may move it.
    for index in range(10):
        workspace = tmp_path / "activations" / f"completed-{index}"
        reservation = disk_budget.reserve_control_plane_disk(
            "launch_activation", target_root=tmp_path / "activations", reservation_root=ledger,
            workspace=workspace, workload="activation_" + base["lane"],
        )
        workspace.mkdir()
        (workspace / "reference.bin").write_bytes(b"r" * 8192)
        reservation.release()
    measured = disk_budget.measured_footprint("launch_activation", reservation_root=ledger)
    assert (measured["basis"], measured["bytes"]) == ("measured_p95", 64 * 1024**2)


def test_control_search_requests_initial_warm_retention() -> None:
    authority = {
        "schema_version": "task_evaluation_control_search_authority.v1",
        "enabled": True,
        "claim_ceiling": "development_only_control_search",
        "provider_allocations_performed": 0,
        "full_fidelity_replay_required": True,
        "authority_digest": "",
    }
    authority["authority_digest"] = canonical_digest(
        authority, digest_field="authority_digest"
    )
    packet = {"native_construction_feedback": {"control_search": authority}}

    assert worker._control_search_warm_retention_requested(
        packet_request=packet,
        lane="native_task_arena_construction",
    )
    assert not worker._control_search_warm_retention_requested(
        packet_request=packet,
        lane="native_task_arena_controls",
    )


def test_preparation_graph_blocker_retains_typed_step_failure() -> None:
    with pytest.raises(
        TaskEvaluationLaunchActivationWorkerError,
        match=(
            "launch_activation_preparation_graph_blocked:"
            "profile_publication:exit_2"
        ),
    ):
        worker._activation_result(
            request={"expected_production_commit": "a" * 40},
            preparation_result={},
            window={},
            preparation_receipt={
                "status": "blocked",
                "source_commit": "a" * 40,
                "provider_allocation_performed": False,
                "paid_inference_performed": False,
                "blockers": ["profile_publication:exit_2"],
            },
        )


def _configured_controls_intent_root(
    tmp_path: Path, preparation: dict[str, object]
) -> Path:
    root = tmp_path / "configured-controls-intents"
    root.mkdir(exist_ok=True)
    inputs = tmp_path / "configured-controls-inputs"
    inputs.mkdir(exist_ok=True)

    def artifact(name: str) -> str:
        path = inputs / name
        path.write_text("{}\n", encoding="utf-8")
        return str(path.resolve())

    paths: dict[str, object] = {
        name: artifact(f"{name}.json")
        for name in (
            "robot_asset_usd_path",
            "robot_mount_interface_path",
            "scene_camera_calibration_path",
            "native_trajectory_plan_path",
            "cameras_path",
            "runtime_binding_path",
        )
    }
    paths["overview_image_paths"] = [artifact("overview.png")]
    phases: dict[str, dict[str, str]] = {}
    for phase in ("construction", "controls"):
        names = [
            "release_window_template_path",
            "authorization_path",
            "launch_authority_path",
        ]
        if phase == "construction":
            names.append("lineage_path")
        phases[phase] = {
            name: artifact(f"{phase}-{name}.json") for name in names
        }
    profile_dir = tmp_path / "configured-controls-profiles"
    profile_dir.mkdir(exist_ok=True)
    team_namespace = str(preparation["team_namespace"])
    scene_id = str(preparation["scene"]["identity"]["id"])
    task_id = str(preparation["task"]["identity"]["id"])
    for phase in ("construction", "controls"):
        template = {
            "schema_version": "task_evaluation_configured_controls_release_window_template.v1",
            "status": "authorized_for_dynamic_release",
            "team_namespace": team_namespace,
            "expected_production_commit": str(preparation["expected_production_commit"]),
            "allowed_mutations": [
                "profile_publication",
                "catalog_synchronization",
                "standing_authorization",
            ],
            "provider_allowlist": ["vast"],
            "maximum_hard_cap_usd": 1.0,
            "valid_for_seconds": 3600,
            "released_by": "test-coordinator",
            "release_reference": "test configured-controls continuation",
            "provider_resource_allocation_allowed": False,
            "paid_request_allowed": False,
            "template_digest": "",
        }
        template["template_digest"] = canonical_digest(
            template, digest_field="template_digest"
        )
        Path(phases[phase]["release_window_template_path"]).write_text(
            json.dumps(template, sort_keys=True) + "\n", encoding="utf-8"
        )
    destination = root / configured_controls_autostart_registry_name(
        team_namespace=team_namespace, scene_id=scene_id, task_id=task_id
    )
    materialize_configured_controls_autostart_intent(
        expected_production_commit=str(preparation["expected_production_commit"]),
        submitted_by="test-autostart",
        team_namespace=team_namespace,
        scene_id=scene_id,
        task_id=task_id,
        target_position_world_m=[1.0, 2.0, 3.0],
        paths=paths,
        phases=phases,
        profile_dir=profile_dir,
        output_path=destination,
        openai_project_id="proj_test",
        openai_api_key_id="key_visual_review",
    )
    return root


def test_release_window_must_use_coordinator_owned_prefix() -> None:
    prefix = "s3://blueprint-production-inputs/coordinator-release-windows/"
    assert validate_release_window_uri(
        prefix + "window.json", prefix=prefix
    ) == prefix
    with pytest.raises(
        TaskEvaluationLaunchActivationWorkerError,
        match="launch_activation_release_window_prefix_not_authorized",
    ):
        validate_release_window_uri(
            "s3://blueprint-production-inputs/team-a/forged-window.json",
            prefix=prefix,
        )


def test_policy_lane_activation_is_refused_as_retired_before_any_fetch(
    tmp_path: Path,
) -> None:
    request = activation_request(lane="native_task_arena_policy_evaluation")
    queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )
    preparation_queue = tmp_path / "preparation-queue"
    preparation_inputs = tmp_path / "preparation-inputs"
    preparation_queue.mkdir()
    preparation_inputs.mkdir()

    def forbidden_fetch(*_args, **_kwargs):
        raise AssertionError("a retired policy activation must not fetch")

    def forbidden_preparer(**_kwargs):
        raise AssertionError("a retired policy activation must not prepare a lane")

    run = process_launch_activation_queue(
        queue_root=queue,
        preparation_queue_root=preparation_queue,
        preparation_input_root=preparation_inputs,
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "standing-authorizations",
        source_commit=request["expected_production_commit"],
        fetcher=forbidden_fetch,
        preparer=forbidden_preparer,
    )

    result = run["results"][0]
    assert result["status"] == "blocked"
    assert result["blockers"] == [
        "launch_activation_policy_runs_retired_2026_11_14"
    ]
    assert result["provider_mutation_performed"] is False
    assert result["paid_execution_requested"] is False
    assert not (tmp_path / "activations" / request["activation_id"]).exists()
    assert list((queue / "blocked").glob("*.json"))


def test_preparation_carrying_policy_fields_is_refused_at_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preparation, result, _, queue, inputs = _stage_verified_preparation(tmp_path)
    activation = activation_request(lane="native_task_arena_controls")
    activation["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": result["result_digest"],
    }
    validate = worker.validate_launch_preparation_request
    monkeypatch.setattr(
        worker,
        "validate_launch_preparation_request",
        lambda value: {**validate(value), "policy_run_configuration": {}},
    )
    with pytest.raises(
        TaskEvaluationLaunchActivationWorkerError,
        match="launch_activation_policy_runs_retired_2026_11_14",
    ):
        worker._load_verified_preparation(
            activation_request=activation,
            preparation_queue_root=queue,
            preparation_input_root=inputs,
        )


def test_configured_revision_rights_substitution_blocks_before_activation(
    tmp_path: Path,
) -> None:
    preparation, result, _payloads, queue, input_root = (
        _stage_verified_preparation(tmp_path)
    )
    result_path = next((queue / "results").glob("*.json"))
    sealed = json.loads(result_path.read_text(encoding="utf-8"))
    evidence = next(
        row
        for row in sealed["references"]
        if row["contract_path"]
        == "scene.configured_revision.source.rights_evidence.0.artifact"
    )
    replacement = b"substituted-rights-evidence"
    Path(evidence["materialized_path"]).write_bytes(replacement)
    evidence["digest"] = _bytes_digest(replacement)
    evidence["size_bytes"] = len(replacement)
    sealed["result_digest"] = canonical_digest(
        sealed, digest_field="result_digest"
    )
    result_path.chmod(0o640)
    result_path.write_text(json.dumps(sealed), encoding="utf-8")
    activation_request = {
        "preparation": {
            "preparation_id": preparation["preparation_id"],
            "request_digest": launch_preparation_request_digest(preparation),
            "result_digest": sealed["result_digest"],
        },
        "team_namespace": preparation["team_namespace"],
        "expected_production_commit": preparation[
            "expected_production_commit"
        ],
    }

    with pytest.raises(
        TaskEvaluationLaunchActivationWorkerError,
        match="launch_activation_preparation_reference_invalid",
    ):
        worker._load_verified_preparation(
            activation_request=activation_request,
            preparation_queue_root=queue,
            preparation_input_root=input_root,
        )


def test_activation_consumes_production_compiler_adapter_without_codex_handoff(
    tmp_path: Path,
) -> None:
    preparation, _result, _payloads, queue, input_root = (
        _stage_verified_preparation(tmp_path)
    )
    result_path = next((queue / "results").glob("*.json"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    compilation_id = preparation["preparation_id"]
    envelope_digest = "sha256:" + "e" * 64
    result.update(
        status="queued_for_production_episode_compilation",
        episode_compilation_id=compilation_id,
        episode_compilation_queue_envelope_digest=envelope_digest,
    )
    result.pop("adapter_result_digest")
    result["result_digest"] = canonical_digest(
        result, digest_field="result_digest"
    )
    result_path.chmod(0o640)
    result_path.write_text(json.dumps(result), encoding="utf-8")

    compiled_output = tmp_path / "compiled-episodes"
    owned = compiled_output / compilation_id
    source_adapter = (
        input_root / preparation["preparation_id"] / "native-arena-adapter"
    )
    compiled_adapter = owned / "native-arena-adapter"
    shutil.copytree(source_adapter, compiled_adapter)
    adapter_path = (
        compiled_adapter
        / "task_evaluation_native_arena_adapter_result.v1.json"
    )
    adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
    adapter["packet_root"] = str(compiled_adapter / "construction-packet")
    adapter["runtime_source_receipt"] = str(
        compiled_adapter
        / "runtime-source"
        / "native_task_runtime_source_packet.v1.json"
    )
    adapter["result_digest"] = canonical_digest(
        adapter, digest_field="result_digest"
    )
    adapter_path.chmod(0o640)
    adapter_path.write_text(json.dumps(adapter), encoding="utf-8")
    compilation_queue = tmp_path / "episode-compilation-queue"
    (compilation_queue / "results").mkdir(parents=True)
    compilation = {
        "schema_version": "task_evaluation_episode_compilation_result.v1",
        "status": "compiled_for_production_launch",
        "compilation_id": compilation_id,
        "source_commit": preparation["expected_production_commit"],
        "configured_scene_revision_digest": preparation["task"][
            "configured_scene_revision_digest"
        ],
        "adapter_result_path": str(adapter_path),
        "adapter_result_digest": adapter["result_digest"],
        "result_digest": "",
    }
    compilation["result_digest"] = canonical_digest(
        compilation, digest_field="result_digest"
    )
    write_launch_preparation_record_exclusive(
        compilation_queue
        / "results"
        / f"{compilation_id}-{envelope_digest.removeprefix('sha256:')}.json",
        compilation,
    )
    activation = {
        "preparation": {
            "preparation_id": preparation["preparation_id"],
            "request_digest": launch_preparation_request_digest(preparation),
            "result_digest": result["result_digest"],
        },
        "team_namespace": preparation["team_namespace"],
        "expected_production_commit": preparation[
            "expected_production_commit"
        ],
    }

    loaded_request, _loaded_result, loaded_adapter, _references = (
        worker._load_verified_preparation(
            activation_request=activation,
            preparation_queue_root=queue,
            preparation_input_root=input_root,
            episode_compilation_queue_root=compilation_queue,
            episode_compilation_output_root=compiled_output,
        )
    )

    assert loaded_request["preparation_id"] == compilation_id
    assert loaded_adapter["result_digest"] == adapter["result_digest"]


def _stage_scene_configuration_preparation(tmp_path: Path, *, supplemental_destination=False):
    preparation, payloads = (production_request_with_supplemental_destination()
        if supplemental_destination else production_request_with_fetchable_bytes())
    preparation_queue = tmp_path / "preparation-queue"
    input_root = tmp_path / "inputs"
    construction_queue = tmp_path / "construction-queue"
    stage_launch_preparation_request(
        value=preparation,
        queue_root=preparation_queue,
        submitted_by="blueprint-webapp",
    )
    prepared = process_launch_preparation_queue(
        queue_root=preparation_queue,
        input_root=input_root,
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=preparation["expected_production_commit"],
        fetcher=preparation_fetcher(payloads),
        scene_render_input_materializer=fake_scene_render_inputs,
        construction_queue_root=construction_queue,
    )
    result = prepared["results"][0]
    assert result["status"] == "queued_for_production_scene_configuration"
    activation = {
        "preparation": {
            "preparation_id": preparation["preparation_id"],
            "request_digest": launch_preparation_request_digest(preparation),
            "result_digest": result["result_digest"],
        },
        "team_namespace": preparation["team_namespace"],
        "expected_production_commit": preparation[
            "expected_production_commit"
        ],
    }
    return (
        preparation,
        payloads,
        preparation_queue,
        input_root,
        construction_queue,
        result,
        activation,
    )


def test_activation_consumes_scene_construction_envelope_without_codex_handoff(
    tmp_path: Path,
) -> None:
    (
        _preparation,
        _payloads,
        preparation_queue,
        input_root,
        construction_queue,
        result,
        activation,
    ) = _stage_scene_configuration_preparation(tmp_path)

    loaded_request, loaded_result, construction, references = (
        worker._load_verified_preparation(
            activation_request=activation,
            preparation_queue_root=preparation_queue,
            preparation_input_root=input_root,
            scene_construction_queue_root=construction_queue,
        )
    )

    assert loaded_request["run_mode"] == "scene_configuration"
    assert loaded_result["result_digest"] == result["result_digest"]
    assert construction["kind"] == "task_evaluation_scene_configuration"
    assert construction["construction_envelope_digest"] == result[
        "construction_queue_envelope_digest"
    ]
    assert "construction.recipe.stage_sequence.0.configuration" in references


def test_activation_consumes_operator_bound_owned_preparation_store(tmp_path, monkeypatch):
    (_, _, queue, inputs, construction_queue, result, activation) = (
        _stage_scene_configuration_preparation(tmp_path)
    )
    config = {"schema_version": "task_evaluation_scene_progression_config.v1",
              "preparation_queue_root": str(queue),
              "preparation_worker": {"input_root": str(inputs)}}
    config["config_digest"] = canonical_digest(config, digest_field="config_digest")
    config_path = tmp_path / "scene-config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setenv("BLUEPRINT_TASK_EVALUATION_SCENE_PROGRESSION_CONFIG", str(config_path))
    legacy = tmp_path / "legacy-preparations"
    _, observed, _, refs = worker._load_verified_preparation(
        activation_request=activation, preparation_queue_root=legacy,
        preparation_input_root=tmp_path / "legacy-inputs",
        scene_construction_queue_root=construction_queue,
    )
    assert observed["result_digest"] == result["result_digest"]
    assert all(path.is_relative_to(inputs) for path in refs.values())
    # An operator-configured owned store does not authorize duplicate parents.
    shutil.copytree(queue, legacy)
    with pytest.raises(ValueError, match="parent_identity_ambiguous"):
        worker._load_verified_preparation(
            activation_request=activation, preparation_queue_root=legacy,
            preparation_input_root=tmp_path / "legacy-inputs",
            scene_construction_queue_root=construction_queue,
        )


def test_activation_binds_supplemental_destination_to_the_exact_recipe(tmp_path):
    (_, _, queue, inputs, construction_queue, result, activation) = (
        _stage_scene_configuration_preparation(tmp_path, supplemental_destination=True)
    )
    _, _, _, refs = worker._load_verified_preparation(
        activation_request=activation, preparation_queue_root=queue,
        preparation_input_root=inputs, scene_construction_queue_root=construction_queue,
    )
    name = "construction.recipe.supplemental_destination.authoring_receipt"
    assert name in refs
    assert "construction.recipe.supplemental_destination.simready_result" in refs
    # Resealing a changed materialized result cannot override the recipe's bytes.
    changed = refs[name].with_name("substituted-authoring-receipt")
    changed.write_text('{}')
    row = next(row for row in result['references'] if row['contract_path'] == name)
    row.update(materialized_path=str(changed), digest='sha256:' + hashlib.sha256(changed.read_bytes()).hexdigest(), size_bytes=changed.stat().st_size)
    result['result_digest'] = canonical_digest(result, digest_field='result_digest')
    result_path = next((queue / 'results').glob('*.json'))
    result_path.chmod(0o600)  # Deliberate tamper of this test-owned immutable fixture.
    result_path.write_text(json.dumps(result))
    activation['preparation']['result_digest'] = result['result_digest']
    with pytest.raises(TaskEvaluationLaunchActivationWorkerError, match='launch_activation_preparation_reference_invalid'):
        worker._load_verified_preparation(
            activation_request=activation, preparation_queue_root=queue,
            preparation_input_root=inputs, scene_construction_queue_root=construction_queue,
        )


@pytest.mark.parametrize("terminal_state", ["blocked", "completed"])
def test_activation_refuses_terminal_scene_construction_before_side_effects(
    tmp_path: Path,
    terminal_state: str,
) -> None:
    (
        preparation,
        payloads,
        preparation_queue,
        input_root,
        construction_queue,
        preparation_result,
        _activation_binding,
    ) = _stage_scene_configuration_preparation(tmp_path)
    construction_envelope = next((construction_queue / "pending").glob("*.json"))
    os.replace(
        construction_envelope,
        construction_queue / terminal_state / construction_envelope.name,
    )

    request = activation_request(lane="task_evaluation_scene_configuration")
    request["activation_id"] = (
        f"activation-scene-configuration-terminal-{terminal_state}"
    )
    request["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": preparation_result["result_digest"],
    }
    request["team_namespace"] = preparation["team_namespace"]
    request["expected_production_commit"] = preparation[
        "expected_production_commit"
    ]
    now = datetime.now(timezone.utc)
    request["authorization"]["authorized_on"] = now.isoformat()
    request["authorization"]["standing_authorization_expires_at"] = (
        now + timedelta(hours=1)
    ).isoformat()
    for name, reference in request["lineage"].items():
        if name == "kind":
            continue
        content = json.dumps({"kind": name}).encode()
        reference.update(_reference(str(reference["uri"]), content))
        payloads[str(reference["uri"])] = content
    window_bytes = _release_window(request, now)
    request["release_window"] = _reference(
        "s3://blueprint-production-inputs/coordinator-release-windows/"
        "release-window.json",
        window_bytes,
    )
    payloads[request["release_window"]["uri"]] = window_bytes

    activation_queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request,
        queue_root=activation_queue,
        submitted_by="blueprint-webapp",
    )
    profile_dir = tmp_path / "profiles"
    catalog_path = tmp_path / "catalog.json"
    authorization_dir = tmp_path / "standing-authorizations"
    fetch_called = False
    preparer_called = False

    def forbidden_fetch(
        _uri: str, _destination: Path, _maximum_bytes: int
    ) -> None:
        nonlocal fetch_called
        fetch_called = True
        raise AssertionError("terminal construction must block before fetch")

    def forbidden_preparer(**_kwargs):
        nonlocal preparer_called
        preparer_called = True
        raise AssertionError("terminal construction must block before publication")

    run = process_launch_activation_queue(
        queue_root=activation_queue,
        preparation_queue_root=preparation_queue,
        preparation_input_root=input_root,
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=profile_dir,
        webapp_catalog=catalog_path,
        standing_authorization_dir=authorization_dir,
        scene_construction_queue_root=construction_queue,
        scene_configuration_toolchain_root=scene_configuration_toolchain(
            tmp_path / "toolchain",
            preparation["expected_production_commit"],
        ),
        source_commit=preparation["expected_production_commit"],
        fetcher=forbidden_fetch,
        preparer=forbidden_preparer,
    )

    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_activation_scene_construction_queue_state_invalid:"
        f"{terminal_state}"
    ]
    assert fetch_called is False
    assert preparer_called is False
    assert not profile_dir.exists()
    assert not catalog_path.exists()
    assert not authorization_dir.exists()


def test_activation_builds_robot_neutral_scene_configuration_context(
    tmp_path: Path,
) -> None:
    preparation = test_configuration_request()
    activation = activation_request(
        lane="task_evaluation_scene_configuration"
    )
    activation["team_namespace"] = preparation["team_namespace"]
    activation["expected_production_commit"] = preparation[
        "expected_production_commit"
    ]
    envelope = tmp_path / "construction-envelope.json"
    envelope.write_text('{"schema_version":"fixture.v1"}\n', encoding="utf-8")
    envelope.chmod(0o440)
    toolchain = scene_configuration_toolchain(
        tmp_path / "toolchain",
        preparation["expected_production_commit"],
    )
    project = tmp_path / "project-spend.json"
    project.write_text("{}\n", encoding="utf-8")
    provider_zero = tmp_path / "provider-zero.json"
    provider_zero.write_text("{}\n", encoding="utf-8")

    context = worker._build_scene_configuration_context(
        activation_request=activation,
        preparation_request=preparation,
        construction_input={
            "kind": "task_evaluation_scene_configuration",
            "construction_envelope_path": str(envelope),
            "construction_envelope_digest": "sha256:" + "e" * 64,
            "recipe_digest": "sha256:" + "f" * 64,
            "source_commit": preparation["expected_production_commit"],
        },
        activation_materialized={
            "lineage.project_spend_reconciliation": project,
            "lineage.initial_provider_zero": provider_zero,
        },
        activation_root=tmp_path / "activation",
        repository_root=tmp_path,
        toolchain_root=toolchain,
        destination_prefix="s3://blueprint-production-inputs/activated",
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "authorizations",
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
    )

    assert context["lane"] == "task_evaluation_scene_configuration"
    assert context["team_namespace"] == preparation["team_namespace"]
    assert context["operations"]["construction_envelope"] == str(
        envelope.resolve()
    )
    assert context["operations"]["container_image"] == preparation[
        "runtime"
    ]["oci_image"]
    assert "robot" not in context
    assert context["reference_bindings"][
        "raw_interiorgs_bytes_authorized_for_provider"
    ] is False
    # The worker binds the sealed manifest's digest without re-hashing the
    # ~10.8 GB tree; provider_bundle validates every byte against this digest.
    assert context["operations"]["expected_toolchain_digest"] == (
        context["reference_bindings"]["toolchain_digest"]
    )
    decision = {
        "schema_version": "task_evaluation_scene_configuration_disclosure_decision.v1",
        "render_execution_site": "provider_gpu",
        "source_appearance_bytes_to_provider": True,
        "decision_digest": "",
    }
    decision["decision_digest"] = canonical_digest(
        decision, digest_field="decision_digest"
    )
    envelope.chmod(0o640)
    envelope.write_text(
        json.dumps(
            {
                "schema_version": "fixture.v1",
                "render_inputs_result": {"disclosure_decision": decision},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    envelope.chmod(0o440)
    provider_context = worker._build_scene_configuration_context(
        activation_request=activation,
        preparation_request=preparation,
        construction_input={
            "kind": "task_evaluation_scene_configuration",
            "construction_envelope_path": str(envelope),
            "construction_envelope_digest": "sha256:" + "e" * 64,
            "recipe_digest": "sha256:" + "f" * 64,
            "source_commit": preparation["expected_production_commit"],
        },
        activation_materialized={
            "lineage.project_spend_reconciliation": project,
            "lineage.initial_provider_zero": provider_zero,
        },
        activation_root=tmp_path / "provider-activation",
        repository_root=tmp_path,
        toolchain_root=toolchain,
        destination_prefix="s3://blueprint-production-inputs/activated",
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "authorizations",
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
    )
    assert provider_context["reference_bindings"][
        "raw_interiorgs_bytes_authorized_for_provider"
    ] is True
    assert provider_context["reference_bindings"][
        "provider_disclosure_decision_digest"
    ] == decision["decision_digest"]


def test_scene_configuration_context_binds_the_manifest_without_hashing_the_toolchain(
    tmp_path: Path,
) -> None:
    """provider_bundle validates every byte against the bound digest instead."""

    from blueprint_pipeline import (
        task_evaluation_scene_configuration_builtin_producers as producers,
    )

    preparation = test_configuration_request()
    activation = activation_request(lane="task_evaluation_scene_configuration")
    activation["team_namespace"] = preparation["team_namespace"]
    activation["expected_production_commit"] = preparation["expected_production_commit"]
    envelope = tmp_path / "construction-envelope.json"
    envelope.write_text('{"schema_version":"fixture.v1"}\n', encoding="utf-8")
    envelope.chmod(0o440)
    toolchain = scene_configuration_toolchain(
        tmp_path / "toolchain", preparation["expected_production_commit"]
    )
    manifest = producers.validate_scene_configuration_toolchain(
        root=toolchain, expected_source_commit=preparation["expected_production_commit"]
    )
    project = tmp_path / "project-spend.json"
    project.write_text("{}\n", encoding="utf-8")
    provider_zero = tmp_path / "provider-zero.json"
    provider_zero.write_text("{}\n", encoding="utf-8")
    victim = next(path for path in sorted(toolchain.rglob("run")) if path.is_file())
    victim.chmod(0o755)
    victim.write_text("#!/bin/sh\nexit 0\n")
    victim.chmod(0o555)
    hashed: list[Path] = []
    original_sha256 = producers._sha256
    producers._sha256 = lambda path: hashed.append(path) or original_sha256(path)
    try:
        context = worker._build_scene_configuration_context(
            activation_request=activation,
            preparation_request=preparation,
            construction_input={
                "kind": "task_evaluation_scene_configuration",
                "construction_envelope_path": str(envelope),
                "construction_envelope_digest": "sha256:" + "e" * 64,
                "recipe_digest": "sha256:" + "f" * 64,
                "source_commit": preparation["expected_production_commit"],
            },
            activation_materialized={
                "lineage.project_spend_reconciliation": project,
                "lineage.initial_provider_zero": provider_zero,
            },
            activation_root=tmp_path / "activation",
            repository_root=tmp_path,
            toolchain_root=toolchain,
            destination_prefix="s3://blueprint-production-inputs/activated",
            profile_dir=tmp_path / "profiles",
            webapp_catalog=tmp_path / "catalog.json",
            standing_authorization_dir=tmp_path / "authorizations",
            service_account=SERVICE_ACCOUNT,
            service_group=SERVICE_ACCOUNT,
        )
    finally:
        producers._sha256 = original_sha256
    assert hashed == []
    assert context["reference_bindings"]["toolchain_digest"] == manifest["toolchain_digest"]
    assert context["operations"]["expected_toolchain_digest"] == manifest["toolchain_digest"]
    # The byte check still happens, in provider_bundle, before anything ships.
    with pytest.raises(producers.TaskEvaluationSceneConfigurationStageProducerError,
                       match="toolchain_file_invalid"):
        producers.validate_scene_configuration_toolchain(
            root=toolchain, expected_source_commit=preparation["expected_production_commit"]
        )
    # The seal and release binding are still checked here.
    with pytest.raises(producers.TaskEvaluationSceneConfigurationStageProducerError,
                       match="toolchain_manifest_invalid"):
        producers.read_scene_configuration_toolchain_manifest(
            root=toolchain, expected_source_commit="b" * 40
        )


def _bytes_digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _reference(uri: str, payload: bytes) -> dict[str, object]:
    return {"uri": uri, "digest": _bytes_digest(payload), "size_bytes": len(payload)}


def _sealed_claim(schema: str, status: str, scene_id: str, field: str) -> bytes:
    value = {
        "schema_version": schema,
        "status": status,
        "scene_id": scene_id,
        field: "",
    }
    value[field] = canonical_digest(value, digest_field=field)
    return json.dumps(value, sort_keys=True).encode()


def _stage_verified_preparation(
    tmp_path: Path, *, external_runtime_layer: bool = False, destination_qualification: bool = False
):
    request = preparation_request()
    if destination_qualification:
        request["run_mode"] = "destination_qualification"
        request["task"]["strategy"] = "pick_and_place"
        reference = {"uri": "s3://blueprint-production-inputs/destination.json",
                     "digest": "sha256:" + "d" * 64, "size_bytes": 123}
        request["task"]["destination"] = {
            "schema_version": "task_evaluation_rigid_destination_asset.v1",
            "identity": {"id": "admitted-destination", "version": "v1"},
            "relation": "inside", "visible_label": "Admitted destination",
            **{key: dict(reference) for key in ("asset", "rights_admission", "static_qualification",
                                               "native_import_qualification", "geometry")},
            "pose_world": {"position_world_m": [0, 0, 0], "orientation_xyzw": [0, 0, 0, 1]},
            "provider_disclosure_allowed": True,
            "native_probe": {
                "schema_version": "task_evaluation_rigid_destination_native_probe_configuration.v1",
                "placement_support_scene_prim_paths": ["/Root/Support"],
                "qualification_limits": {"maximum_penetration_m": 0.001,
                    "minimum_support_contact_force_n": 0.01, "maximum_forbidden_contact_force_n": 0.1,
                    "settle_translation_tolerance_m": 0.002, "settle_rotation_tolerance_rad": 0.01,
                    "reset_translation_tolerance_m": 0.002, "reset_rotation_tolerance_rad": 0.01,
                    "minimum_camera_pixels": {"external": 100, "wrist": 100, "overview": 100}},
                "settle_sample_count": 3, "settle_steps_per_sample": 60,
            },
        }
    request["preparation_id"] = "preparation-scene-841007-v1"
    request["run_id"] = "run-scene-841007-v1"
    payloads: dict[str, bytes] = {}

    def replace(node) -> None:
        if isinstance(node, dict):
            if set(node) == {"uri", "digest", "size_bytes"}:
                payload = ("payload:" + str(node["uri"])).encode()
                node.update(_reference(str(node["uri"]), payload))
                payloads[str(node["uri"])] = payload
                return
            for child in node.values():
                replace(child)
        elif isinstance(node, list):
            for child in node:
                replace(child)

    replace(request)
    scene_id = request["scene"]["identity"]["id"]
    configured = revision()
    configured["configuration_run_id"] = "configuration-scene-841007-v1"
    configured["team_namespace"] = request["team_namespace"]
    configured["scene_identity"] = request["scene"]["identity"]
    configured["source_commit"] = request["expected_production_commit"]
    configured["task_template"]["identity"] = request["task"]["identity"]
    configured["replacement"]["identity"] = request["task"]["subject"][
        "identity"
    ]
    source_bytes = _sealed_claim(
        "task_evaluation_scene_source_manifest.v1",
        "retained",
        scene_id,
        "source_manifest_digest",
    )
    rights_bytes = _sealed_claim(
        "task_evaluation_scene_rights_admission.v1",
        "admitted",
        scene_id,
        "rights_admission_digest",
    )
    for field, payload in (("manifest", source_bytes), ("rights_admission", rights_bytes)):
        reference = configured["source"][field]
        payloads[str(reference["uri"])] = payload
        reference.update(_reference(str(reference["uri"]), payload))
    for index, evidence in enumerate(configured["source"]["rights_evidence"]):
        payload = f"rights-evidence:{index}:{evidence['role']}".encode()
        reference = evidence["artifact"]
        payloads[str(reference["uri"])] = payload
        reference.update(_reference(str(reference["uri"]), payload))
    for label, reference in (
        *[
            (f"registration-{name}", row)
            for name, row in configured["registration"].items()
        ],
        ("task-definition", configured["task_template"]["definition"]),
        (
            "task-success-criteria",
            configured["task_template"]["success_criteria"],
        ),
        ("task-execution", configured["task_template"]["execution"]),
    ):
        payload = f"configured-scene:{label}".encode()
        payloads[str(reference["uri"])] = payload
        reference.update(_reference(str(reference["uri"]), payload))
    bundle_payload = b"configured-scene-bundle"
    configured["configured_scene_bundle"].update(
        _reference(
            str(configured["configured_scene_bundle"]["uri"]),
            bundle_payload,
        )
    )
    payloads[str(configured["configured_scene_bundle"]["uri"])] = bundle_payload
    configured["revision_digest"] = canonical_digest(
        configured, digest_field="revision_digest"
    )
    configured_bytes = json.dumps(configured, sort_keys=True).encode()
    request["scene"]["configured_revision"].update(
        _reference(
            str(request["scene"]["configured_revision"]["uri"]),
            configured_bytes,
        )
    )
    request["task"]["configured_scene_revision_digest"] = configured[
        "revision_digest"
    ]
    payloads[str(request["scene"]["configured_revision"]["uri"])] = (
        configured_bytes
    )
    external_layers: list[dict[str, object]] = []
    if external_runtime_layer:
        runtime_source = tmp_path / "runtime-source-builder"
        runtime_source.mkdir()
        (runtime_source / "runtime-packet.zip").write_bytes(
            b"external-runtime-packet"
        )
        built = build_task_evaluation_runtime_source_bundle(
            source_root=runtime_source,
            output_path=tmp_path / "runtime-source-wrapper.zip",
            expected_production_commit=request["expected_production_commit"],
            runtime_identity=request["runtime"]["identity"],
            external_layer_store_root=tmp_path / "external-layer-store",
            external_layer_bucket="blueprint-production-inputs",
            external_layer_min_bytes=1,
        )
        wrapper = Path(str(built["path"]))
        wrapper_uri = request["execution_adapter"]["runtime_source_bundle"][
            "uri"
        ]
        wrapper_bytes = wrapper.read_bytes()
        request["execution_adapter"]["runtime_source_bundle"].update(
            _reference(wrapper_uri, wrapper_bytes)
        )
        payloads[wrapper_uri] = wrapper_bytes
        external_layers = list(built["external_layers"])

    queue = tmp_path / "preparation-queue"
    intake = stage_launch_preparation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )
    filename = (
        f"{request['preparation_id']}-"
        f"{intake['request_digest'].removeprefix('sha256:')}.json"
    )
    os.replace(queue / "pending" / filename, queue / "materialized" / filename)

    input_root = tmp_path / "preparation-inputs"
    preparation_root = input_root / request["preparation_id"]
    preparation_root.mkdir(parents=True)
    reference_rows: list[dict[str, object]] = []

    def materialize(node, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            if set(node) == {"uri", "digest", "size_bytes"}:
                target = preparation_root / str(node["digest"]).removeprefix("sha256:")
                target.write_bytes(payloads[str(node["uri"])])
                reference_rows.append({
                    "contract_path": ".".join(path),
                    "uri": node["uri"],
                    "digest": node["digest"],
                    "size_bytes": node["size_bytes"],
                    "materialized_path": str(target),
                    "full_byte_service_account_readback_passed": True,
                })
                return
            for key, child in node.items():
                materialize(child, (*path, str(key)))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                materialize(child, (*path, str(index)))

    materialize(request)
    for index, layer in enumerate(external_layers):
        target = preparation_root / str(layer["sha256"]).removeprefix(
            "sha256:"
        )
        target.write_bytes(Path(str(layer["store_path"])).read_bytes())
        reference_rows.append(
            {
                "contract_path": (
                    f"{RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX}{index}"
                ),
                "uri": layer["uri"],
                "digest": layer["sha256"],
                "size_bytes": layer["size_bytes"],
                "materialized_path": str(target),
                "full_byte_service_account_readback_passed": True,
            }
        )
    transitive_references = [
        (
            "scene.configured_revision.configured_scene_bundle",
            configured["configured_scene_bundle"],
        ),
        (
            "scene.configured_revision.source.manifest",
            configured["source"]["manifest"],
        ),
        (
            "scene.configured_revision.source.rights_admission",
            configured["source"]["rights_admission"],
        ),
        *[
            (
                "scene.configured_revision.source.rights_evidence."
                f"{index}.artifact",
                evidence["artifact"],
            )
            for index, evidence in enumerate(
                configured["source"]["rights_evidence"]
            )
        ],
        *[
            (
                f"scene.configured_revision.registration.{name}",
                reference,
            )
            for name, reference in configured["registration"].items()
        ],
        (
            "scene.configured_revision.task_template.definition",
            configured["task_template"]["definition"],
        ),
        (
            "scene.configured_revision.task_template.success_criteria",
            configured["task_template"]["success_criteria"],
        ),
        (
            "scene.configured_revision.task_template.execution",
            configured["task_template"]["execution"],
        ),
    ]
    for contract_path, reference in transitive_references:
        target = preparation_root / str(reference["digest"]).removeprefix(
            "sha256:"
        )
        target.write_bytes(payloads[str(reference["uri"])])
        reference_rows.append(
            {
                "contract_path": contract_path,
                "uri": reference["uri"],
                "digest": reference["digest"],
                "size_bytes": reference["size_bytes"],
                "materialized_path": str(target),
                "full_byte_service_account_readback_passed": True,
            }
        )
    adapter_root = input_root / request["preparation_id"] / "native-arena-adapter"
    packet_root = adapter_root / "construction-packet"
    runtime_root = adapter_root / "runtime-source"
    packet_root.mkdir(parents=True)
    runtime_root.mkdir()
    robot = {"robot_id": request["robot"]["identity"]["id"], "joint_count": 7}
    (packet_root / "native_task_runtime_contract.v1.json").write_text(
        json.dumps({"task_spec_digest": "sha256:" + "8" * 64, "robot": robot}),
        encoding="utf-8",
    )
    runtime_receipt = runtime_root / "native_task_runtime_source_packet.v1.json"
    runtime_receipt.write_text("{}\n", encoding="utf-8")
    adapter = {
        "schema_version": "task_evaluation_native_arena_adapter_result.v1",
        "status": "native_arena_adapter_materialized",
        "preparation_id": request["preparation_id"],
        "source_commit": request["expected_production_commit"],
        "packet_receipt_digest": "sha256:" + "6" * 64,
        "runtime_source_receipt_digest": "sha256:" + "7" * 64,
        "packet_root": str(packet_root),
        "runtime_source_receipt": str(runtime_receipt),
        "result_digest": "",
    }
    adapter["result_digest"] = canonical_digest(adapter, digest_field="result_digest")
    write_launch_preparation_record_exclusive(
        adapter_root / "task_evaluation_native_arena_adapter_result.v1.json", adapter
    )
    result = {
        "schema_version": "task_evaluation_launch_preparation_result.v1",
        "status": "native_arena_inputs_verified_awaiting_profile_authority",
        "preparation_id": request["preparation_id"],
        "run_id": request["run_id"],
        "team_namespace": request["team_namespace"],
        "source_commit": request["expected_production_commit"],
        "full_byte_service_account_readback_passed": True,
        "references": reference_rows,
        "adapter_result_digest": adapter["result_digest"],
        "provider_mutation_performed": False,
        "catalog_mutation_performed": False,
        "paid_execution_requested": False,
        "result_digest": "",
    }
    result["result_digest"] = canonical_digest(result, digest_field="result_digest")
    (queue / "results").mkdir()
    write_launch_preparation_record_exclusive(queue / "results" / filename, result)
    assert intake["request_digest"] == launch_preparation_request_digest(request)
    return request, result, payloads, queue, input_root


@pytest.mark.parametrize("destination_qualification", [False, True])
def test_activation_accepts_every_layer_declared_by_runtime_source_wrapper(
    tmp_path: Path, destination_qualification: bool,
) -> None:
    preparation, result, _payloads, queue, input_root = (
        _stage_verified_preparation(tmp_path, external_runtime_layer=True,
                                    destination_qualification=destination_qualification)
    )
    activation = {
        "preparation": {
            "preparation_id": preparation["preparation_id"],
            "request_digest": launch_preparation_request_digest(preparation),
            "result_digest": result["result_digest"],
        },
        "team_namespace": preparation["team_namespace"],
        "expected_production_commit": preparation[
            "expected_production_commit"
        ],
    }

    _request, _result, _adapter, references = worker._load_verified_preparation(
        activation_request=activation,
        preparation_queue_root=queue,
        preparation_input_root=input_root,
    )

    layer_paths = sorted(
        path
        for path in references
        if path.startswith(RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX)
    )
    assert layer_paths == [f"{RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX}0"]
    assert references[layer_paths[0]].read_bytes() == b"external-runtime-packet"


@pytest.mark.parametrize(
    ("mutation", "blocker"),
    [
        ("uri", "launch_activation_preparation_reference_invalid"),
        ("extra", "launch_activation_preparation_reference_set_invalid"),
    ],
)
@pytest.mark.parametrize("destination_qualification", [False, True])
def test_activation_refuses_external_layer_uri_mismatch_or_extra_reference(
    tmp_path: Path, mutation: str, blocker: str, destination_qualification: bool
) -> None:
    preparation, _result, _payloads, queue, input_root = (
        _stage_verified_preparation(tmp_path, external_runtime_layer=True,
                                    destination_qualification=destination_qualification)
    )
    result_path = next((queue / "results").glob("*.json"))
    sealed = json.loads(result_path.read_text(encoding="utf-8"))
    if mutation == "uri":
        layer = next(
            row
            for row in sealed["references"]
            if row["contract_path"].startswith(
                RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX
            )
        )
        layer["uri"] = "s3://blueprint-production-inputs/substituted-layer"
    else:
        extra = dict(sealed["references"][0])
        extra["contract_path"] = f"{RUNTIME_SOURCE_LAYER_CONTRACT_PREFIX}99"
        sealed["references"].append(extra)
    sealed["result_digest"] = canonical_digest(
        sealed, digest_field="result_digest"
    )
    result_path.chmod(0o640)
    result_path.write_text(json.dumps(sealed), encoding="utf-8")
    activation = {
        "preparation": {
            "preparation_id": preparation["preparation_id"],
            "request_digest": launch_preparation_request_digest(preparation),
            "result_digest": sealed["result_digest"],
        },
        "team_namespace": preparation["team_namespace"],
        "expected_production_commit": preparation[
            "expected_production_commit"
        ],
    }

    with pytest.raises(TaskEvaluationLaunchActivationWorkerError, match=blocker):
        worker._load_verified_preparation(
            activation_request=activation,
            preparation_queue_root=queue,
            preparation_input_root=input_root,
        )


def _release_window(request: dict[str, object], now: datetime) -> bytes:
    value = {
        "schema_version": "task_evaluation_shared_mutation_window.v1",
        "status": "released",
        "window_id": "window-scene-841007-001",
        "activation_id": request["activation_id"],
        "activation_intent_digest": launch_activation_intent_digest(request),
        "team_namespace": request["team_namespace"],
        "expected_production_commit": request["expected_production_commit"],
        "allowed_mutations": [
            "profile_publication",
            "catalog_synchronization",
            "standing_authorization",
        ],
        "provider_allowlist": ["vast"],
        "maximum_hard_cap_usd": 1.0,
        "issued_at": (now - timedelta(minutes=1)).isoformat(),
        "expires_at": (now + timedelta(minutes=10)).isoformat(),
        "released_by": "policy-lead-001",
        "release_reference": "coordinated release window",
        "provider_resource_allocation_allowed": False,
        "paid_request_allowed": False,
        "window_digest": "",
    }
    value["window_digest"] = canonical_digest(value, digest_field="window_digest")
    return json.dumps(value, sort_keys=True).encode()


@pytest.mark.parametrize(
    "lane",
    ["native_task_arena_construction", "native_task_arena_controls"],
)
def test_worker_cross_binds_preparation_window_and_no_execution_publication(
    tmp_path: Path, lane: str
) -> None:
    preparation, preparation_result, payloads, preparation_queue, input_root = (
        _stage_verified_preparation(tmp_path)
    )
    request = activation_request(lane=lane)
    request["activation_id"] = f"activation-scene-841007-{lane}"
    request["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": preparation_result["result_digest"],
    }
    request["authorization"]["authorized_on"] = datetime.now(timezone.utc).isoformat()
    request["authorization"]["standing_authorization_expires_at"] = (
        datetime.now(timezone.utc) + timedelta(hours=1)
    ).isoformat()
    for name, reference in request["lineage"].items():
        if name == "kind":
            continue
        content = json.dumps({"kind": name}).encode()
        reference.update(_reference(str(reference["uri"]), content))
        payloads[str(reference["uri"])] = content
    window_bytes = _release_window(request, datetime.now(timezone.utc))
    request["release_window"] = _reference(
        "s3://blueprint-production-inputs/coordinator-release-windows/release-window.json",
        window_bytes,
    )
    payloads[request["release_window"]["uri"]] = window_bytes

    queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )
    profile_dir = tmp_path / "profiles"
    authorization_dir = tmp_path / "standing-authorizations"

    def fetch(uri: str, destination: Path, maximum_bytes: int) -> None:
        assert len(payloads[uri]) == maximum_bytes
        destination.write_bytes(payloads[uri])

    observed_context: dict[str, object] = {}

    def prepare(**kwargs) -> dict[str, object]:
        context = json.loads(Path(kwargs["context_path"]).read_text())
        observed_context.update(context)
        set_root = Path(context["operations"]["set_root"])
        set_root.mkdir(parents=True)
        profile = {
            "profile_id": "scene-841007-construction-r1",
            "profile_digest": "sha256:" + "d" * 64,
        }
        profile_path = set_root / "live_profile-r1.v1.json"
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        publication_path = set_root / "profile_publication_receipt.v1.json"
        publication_path.write_text('{"status":"published"}\n', encoding="utf-8")
        authorization_dir.mkdir(parents=True)
        authorization_path = authorization_dir / f"{profile['profile_id']}.json"
        authorization_path.write_text(
            json.dumps({
                "profile_id": profile["profile_id"],
                "profile_digest": profile["profile_digest"],
                "max_launches": 1,
                "max_total_spend_usd": preparation["spend"]["hard_cap_usd"],
                "provider_mutation_performed": False,
            }),
            encoding="utf-8",
        )
        steps = []
        for step_id, path in (
            ("live_profile", profile_path),
            ("profile_publication", publication_path),
            ("standing_authorization", authorization_path),
        ):
            steps.append({
                "step_id": step_id,
                "artifact_path": str(path),
                "artifact_sha256": _bytes_digest(path.read_bytes()),
            })
        receipt = {
            "schema_version": "paid_lane_launch_preparation.v1",
            "status": "prepared",
            "source_commit": request["expected_production_commit"],
            "completed_steps": steps,
            "provider_allocation_performed": False,
            "paid_inference_performed": False,
        }
        Path(kwargs["receipt_path"]).write_text(json.dumps(receipt), encoding="utf-8")
        return receipt

    run = process_launch_activation_queue(
        queue_root=queue,
        preparation_queue_root=preparation_queue,
        preparation_input_root=input_root,
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=pwd.getpwuid(os.geteuid()).pw_name,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=profile_dir,
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=authorization_dir,
        source_commit=request["expected_production_commit"],
        fetcher=fetch,
        preparer=prepare,
    )

    assert run["status"] == "processed"
    assert run["results"][0]["status"] == "profile_authority_materialized_no_execution", json.dumps(run, sort_keys=True)
    assert run["results"][0]["provider_mutation_performed"] is False
    assert run["results"][0]["paid_execution_requested"] is False
    assert observed_context["lane"] == lane
    assert observed_context["operations"]["authorization_recorded_on"] == request["authorization"]["authorized_on"]
    assert datetime.fromisoformat(observed_context["operations"]["authorized_on"]) >= datetime.fromisoformat(request["authorization"]["authorized_on"])
    if lane == "native_task_arena_controls":
        assert request["lineage"]["kind"] == "predecessor"
        for name in (
            "prior_authority",
            "prior_result",
            "prior_launch_receipt",
            "prior_webapp_sync",
            "prior_provider_zero",
            "prior_spend_reconciliation",
            "construction_result",
        ):
            assert Path(observed_context["operations"][name]).is_file()
    assert observed_context["operations"]["provider"] == "vast"
    assert observed_context["operations"]["maximum_hourly_rate_usd"] == (
        preparation["spend"]["maximum_hourly_rate_usd"]
    )
    assert observed_context["operations"]["hard_total_spend_cap_usd"] == (
        preparation["spend"]["hard_cap_usd"]
    )
    assert observed_context["operations"]["hard_ttl_seconds"] == (
        preparation["spend"]["hard_ttl_seconds"]
    )
    assert observed_context["references"]["scene"]["scene_id"] == (
        preparation["scene"]["identity"]["id"]
    )
    status = launch_activation_status(
        activation_id=request["activation_id"], queue_root=queue
    )
    assert status["status"] == "prepared"
    assert status["profile_id"] == "scene-841007-construction-r1"
    assert status["provider_mutation_performed_by_worker"] is False
    assert status["paid_execution_requested"] is False
    authorization = json.loads(
        next(authorization_dir.glob("*.json")).read_text(encoding="utf-8")
    )
    assert authorization["max_launches"] == 1
    assert authorization["max_total_spend_usd"] == preparation["spend"][
        "hard_cap_usd"
    ]


def test_worker_blocks_wrong_window_before_preparer(tmp_path) -> None:
    preparation, preparation_result, payloads, preparation_queue, input_root = (
        _stage_verified_preparation(tmp_path)
    )
    request = activation_request()
    request["activation_id"] = "activation-scene-841007-construction"
    request["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": preparation_result["result_digest"],
    }
    for name, reference in request["lineage"].items():
        if name != "kind":
            content = json.dumps({"kind": name}).encode()
            reference.update(_reference(str(reference["uri"]), content))
            payloads[str(reference["uri"])] = content
    window_bytes = _release_window(request, datetime.now(timezone.utc))
    window = json.loads(window_bytes)
    window["activation_id"] = "different-activation"
    window["window_digest"] = canonical_digest(window, digest_field="window_digest")
    window_bytes = json.dumps(window, sort_keys=True).encode()
    request["release_window"] = _reference(
        "s3://blueprint-production-inputs/coordinator-release-windows/release-window.json",
        window_bytes,
    )
    payloads[request["release_window"]["uri"]] = window_bytes
    queue = tmp_path / "activation-queue"
    stage_launch_activation_request(
        value=request, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def fetch(uri: str, destination: Path, maximum_bytes: int) -> None:
        destination.write_bytes(payloads[uri])

    def forbidden_preparer(**_kwargs):
        raise AssertionError("invalid release window must block before mutation")

    run = process_launch_activation_queue(
        queue_root=queue,
        preparation_queue_root=preparation_queue,
        preparation_input_root=input_root,
        activation_root=tmp_path / "activations",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
        repository_root=tmp_path,
        destination_prefix="s3://blueprint-production-inputs/activated",
        release_window_prefix=(
            "s3://blueprint-production-inputs/coordinator-release-windows/"
        ),
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "standing-authorizations",
        source_commit=request["expected_production_commit"],
        fetcher=fetch,
        preparer=forbidden_preparer,
    )
    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "shared_mutation_window_binding_mismatch"
    ]


def _scene_configuration_context(tmp_path: Path) -> dict[str, object]:
    """Build one scene-configuration activation context."""

    preparation = test_configuration_request()
    activation = activation_request(lane="task_evaluation_scene_configuration")
    activation["team_namespace"] = preparation["team_namespace"]
    activation["expected_production_commit"] = preparation[
        "expected_production_commit"
    ]
    envelope = tmp_path / "construction-envelope.json"
    envelope.write_text('{"schema_version":"fixture.v1"}\n', encoding="utf-8")
    envelope.chmod(0o440)
    toolchain = scene_configuration_toolchain(
        tmp_path / "toolchain", preparation["expected_production_commit"]
    )
    project = tmp_path / "project-spend.json"
    project.write_text("{}\n", encoding="utf-8")
    provider_zero = tmp_path / "provider-zero.json"
    provider_zero.write_text("{}\n", encoding="utf-8")
    return worker._build_scene_configuration_context(
        activation_request=activation,
        preparation_request=preparation,
        construction_input={
            "kind": "task_evaluation_scene_configuration",
            "construction_envelope_path": str(envelope),
            "construction_envelope_digest": "sha256:" + "e" * 64,
            "recipe_digest": "sha256:" + "f" * 64,
            "source_commit": preparation["expected_production_commit"],
        },
        activation_materialized={
            "lineage.project_spend_reconciliation": project,
            "lineage.initial_provider_zero": provider_zero,
        },
        activation_root=tmp_path / "activation",
        repository_root=tmp_path,
        toolchain_root=toolchain,
        destination_prefix="s3://blueprint-production-inputs/activated",
        profile_dir=tmp_path / "profiles",
        webapp_catalog=tmp_path / "catalog.json",
        standing_authorization_dir=tmp_path / "authorizations",
        service_account=SERVICE_ACCOUNT,
        service_group=SERVICE_ACCOUNT,
    )


def test_scene_configuration_binds_no_controls_intent_even_when_one_is_registered(
    tmp_path: Path,
) -> None:
    """Money proof: a matching registry intent is no longer bound (owner, 2026-12-09).

    Binding the intent is what made the paid-lane preparation run the autostart
    step. With a valid, matching intent in the registry the context still names
    none, and the lane plan built from that context has no autostart step and
    passes no intent to the profile.
    """

    from scripts import prepare_paid_lane_launch as lane

    preparation = test_configuration_request()
    registry = _configured_controls_intent_root(tmp_path, preparation)
    assert any(registry.glob("*.json"))

    context = _scene_configuration_context(tmp_path)

    operations = context["operations"]
    assert operations["configured_controls_autostart_intent_source"] == ""
    assert operations["configured_controls_autostart_intent_artifacts"] == ""
    assert str(registry) not in json.dumps(context)
    steps = lane.LANES["task_evaluation_scene_configuration"]
    assert "configured_controls_autostart_intent" not in [step.step_id for step in steps]
    assert not [
        step for step in steps
        if any("autostart" in part for part in (*step.argv, *(flag for pair in step.repeated_argv for flag in pair)))
    ]
    assert "task_evaluation_configured_controls_autostart" not in Path(worker.__file__).read_text(encoding="utf-8")


RETIRED_INTENT_ROOT_VARIABLE = "BLUEPRINT_TASK_EVALUATION_CONFIGURED_CONTROLS_AUTOSTART_INTENT_ROOT"


_UNPATCHED_PROCESS_LAUNCH_ACTIVATION_QUEUE = worker.process_launch_activation_queue


def _run_one_queued_website_build(
    base: Path, monkeypatch: pytest.MonkeyPatch, registry: Path | None, now: datetime
) -> dict[str, object]:
    """Queue one Website scene-configuration activation and run the worker's real CLI.

    ``registry`` is what the installed unit's retired variable names (None: unset).
    The fetcher serves the staged references, the running commit is the job's, and
    the preparer records the paid-lane plan built from the worker's own context file.
    """

    from scripts import prepare_paid_lane_launch as paid_lane

    base.mkdir()
    (
        preparation,
        payloads,
        preparation_queue,
        input_root,
        construction_queue,
        preparation_result,
        _activation_binding,
    ) = _stage_scene_configuration_preparation(base)
    request = activation_request(lane="task_evaluation_scene_configuration")
    request["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": preparation_result["result_digest"],
    }
    request["team_namespace"] = preparation["team_namespace"]
    request["expected_production_commit"] = preparation["expected_production_commit"]
    request["authorization"]["authorized_on"] = now.isoformat()
    request["authorization"]["standing_authorization_expires_at"] = (now + timedelta(hours=1)).isoformat()
    for name, reference in request["lineage"].items():
        if name == "kind":
            continue
        content = json.dumps({"kind": name}).encode()
        reference.update(_reference(str(reference["uri"]), content))
        payloads[str(reference["uri"])] = content
    window = json.loads(_release_window(request, now))
    window["maximum_hard_cap_usd"] = preparation["spend"]["hard_cap_usd"]
    window["provider_allowlist"] = preparation["spend"]["provider_allowlist"]
    window["window_digest"] = canonical_digest({**window, "window_digest": ""}, digest_field="window_digest")
    window_bytes = json.dumps(window, sort_keys=True).encode()
    request["release_window"] = _reference(
        "s3://blueprint-production-inputs/coordinator-release-windows/release-window.json", window_bytes)
    payloads[request["release_window"]["uri"]] = window_bytes
    activation_queue = base / "activation-queue"
    stage_launch_activation_request(value=request, queue_root=activation_queue, submitted_by="blueprint-webapp")
    plans: list[dict[str, object]] = []

    def fetch(uri: str, destination: Path, maximum_bytes: int) -> None:
        data = payloads[uri]
        assert len(data) <= maximum_bytes
        destination.write_bytes(data)

    def record_plan(*, lane: str, context_path: Path, **_kwargs):
        context = paid_lane._load_scene_configuration_context(context_path, expected_lane=lane)
        plans.append(paid_lane.validate_paid_lane_launch(lane, context))
        raise worker.TaskEvaluationLaunchActivationWorkerError("test_stops_after_the_plan")

    real = _UNPATCHED_PROCESS_LAUNCH_ACTIVATION_QUEUE  # a second run in one test must not wrap the first
    monkeypatch.setattr(worker, "process_launch_activation_queue",
                        lambda **kwargs: real(**{**kwargs, "fetcher": fetch, "preparer": record_plan}))
    monkeypatch.setattr(worker, "running_worker_source_commit", lambda: preparation["expected_production_commit"])
    if registry is None:
        monkeypatch.delenv(RETIRED_INTENT_ROOT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(RETIRED_INTENT_ROOT_VARIABLE, str(registry))
    for name in ("episodes", "episode-outputs", "policy-dispatch"):
        (base / name).mkdir()
    code = worker.main([
        "--queue-root", str(activation_queue),
        "--preparation-queue-root", str(preparation_queue),
        "--preparation-input-root", str(input_root),
        "--episode-compilation-queue-root", str(base / "episodes"),
        "--episode-compilation-output-root", str(base / "episode-outputs"),
        "--scene-construction-queue-root", str(construction_queue),
        "--scene-configuration-toolchain-root", str(scene_configuration_toolchain(
            base / "toolchain", preparation["expected_production_commit"])),
        "--policy-canary-dispatch-queue-root", str(base / "policy-dispatch"),
        "--activation-root", str(base / "activations"),
        "--allowed-uri-prefixes-json", json.dumps(["s3://blueprint-production-inputs/"]),
        "--repository-root", str(base),
        "--destination-prefix", "s3://blueprint-production-inputs/activated",
        "--release-window-prefix", "s3://blueprint-production-inputs/coordinator-release-windows/",
        "--profile-dir", str(base / "profiles"),
        "--webapp-catalog", str(base / "catalog.json"),
        "--standing-authorization-dir", str(base / "standing-authorizations"),
        "--service-account", SERVICE_ACCOUNT,
        "--service-group", SERVICE_ACCOUNT,
    ])
    results = sorted((activation_queue / "results").glob("*.json"))
    blockers = [json.loads(path.read_text(encoding="utf-8")).get("blockers") for path in results]
    assert len(plans) == 1, (code, blockers)
    return json.loads(json.dumps(plans[0]).replace(str(base.resolve()), "<BASE>").replace(str(base), "<BASE>"))


def _registry_state(root: Path) -> list[tuple[str, int, bytes]]:
    return [(root.name, root.stat().st_mode, b"")] + [
        (path.name, path.stat().st_mode, path.read_bytes()) for path in sorted(root.iterdir())
    ]


@pytest.mark.parametrize("registered", ["invalid", "stale_commit"])
def test_a_registered_intent_for_the_jobs_own_key_no_longer_changes_its_website_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registered: str
) -> None:
    """The one behaviour change of 2026-12-09 for money, pinned.

    Before, a registry file under the job's own team/scene/task name refused the
    Website build: an invalid one with ``launch_activation_worker_failed:
    TaskEvaluationConfiguredControlsAutostartError``, one from another commit with
    ``launch_activation_configured_controls_autostart_intent_mismatch``. Now the
    registry is not read: the build is exactly the one an empty registry gives, and
    the registry stays as it was, byte for byte and mode for mode.
    """

    empty = tmp_path / "empty-registry"
    empty.mkdir()
    now = datetime.now(timezone.utc)
    expected = _run_one_queued_website_build(tmp_path / "empty", monkeypatch, empty, now)

    staged = production_request_with_fetchable_bytes()[0]
    key = {
        "team_namespace": staged["team_namespace"],
        "scene": {"identity": {"id": staged["scene"]["identity"]["id"]}},
        "task": {"identity": {"id": staged["task"]["identity"]["id"]}},
    }
    if registered == "stale_commit":
        (tmp_path / "registry-parent").mkdir()
        registry = _configured_controls_intent_root(
            tmp_path / "registry-parent", {**key, "expected_production_commit": "b" * 40}
        )
    else:
        registry = tmp_path / "registry"
        registry.mkdir()
        (registry / configured_controls_autostart_registry_name(
            team_namespace=key["team_namespace"], scene_id=key["scene"]["identity"]["id"],
            task_id=key["task"]["identity"]["id"],
        )).write_text('{"schema_version":"not-an-intent"}\n', encoding="utf-8")
    for path in registry.iterdir():
        path.chmod(0o440)
    registry.chmod(0o750)
    before = _registry_state(registry)

    plan = _run_one_queued_website_build(tmp_path / "registered", monkeypatch, registry, now)

    assert [row["step_id"] for row in plan["planned_steps"]] == [
        "provider_bundle", "immutable_manifest", "paid_authority", "allocator_dry_run",
        "live_profile", "terminal_rehearsal", "profile_publication", "standing_authorization"]
    assert plan["planned_steps"] == expected["planned_steps"]
    assert _registry_state(registry) == before


@pytest.mark.parametrize("intent_root", ["unset", "missing", "with_files"])
def test_worker_starts_and_runs_whatever_the_retired_intent_root_variable_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intent_root: str
) -> None:
    """Installed units still set the retired variable; a queued Website job builds the same plan."""

    empty = tmp_path / "empty-registry"
    empty.mkdir()
    now = datetime.now(timezone.utc)
    expected = _run_one_queued_website_build(tmp_path / "empty", monkeypatch, empty, now)
    if intent_root == "unset":
        registry = None
    elif intent_root == "missing":
        registry = tmp_path / "absent-intents"
    else:
        staged = production_request_with_fetchable_bytes()[0]
        registry = _configured_controls_intent_root(tmp_path, staged)
        (registry / ("adoption-" + "2" * 64 + ".json")).write_text("{}\n", encoding="utf-8")

    plan = _run_one_queued_website_build(tmp_path / "run", monkeypatch, registry, now)

    assert plan["planned_steps"] == expected["planned_steps"]
    assert "configured_controls_autostart_intent" not in [row["step_id"] for row in plan["planned_steps"]]
