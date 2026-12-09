from __future__ import annotations

import copy
import hashlib
import json
import os
import pwd
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from blueprint_pipeline import task_evaluation_launch_preparation_worker as worker
from blueprint_pipeline.control_plane_disk_budget import ControlPlaneDiskBudgetError
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.task_evaluation_launch_preparation_queue import (
    launch_preparation_status,
    stage_launch_preparation_request,
)
from blueprint_pipeline.task_evaluation_launch_preparation_worker import (
    TaskEvaluationLaunchPreparationWorkerError,
    collect_preparation_references,
    default_reference_fetcher,
    main,
    materialize_preparation_references,
    process_launch_preparation_queue,
    validate_allowed_uri_prefixes,
)
from blueprint_pipeline.task_evaluation_scene_construction_recipe import (
    CAPABILITY_ORDER,
    SCHEMA_VERSION as CONSTRUCTION_RECIPE_SCHEMA_VERSION,
)
from tests.test_task_evaluation_launch_preparation_contract import (
    request,
    test_configuration_request,
)


SERVICE_ACCOUNT = pwd.getpwuid(os.geteuid()).pw_name


def request_with_fetchable_bytes(
    value: dict[str, object] | None = None,
    *,
    configured_scene_source_commit: str | None = None,
) -> tuple[dict[str, object], dict[str, bytes]]:
    value = value or request()
    payloads: dict[str, bytes] = {}

    def replace(node) -> None:
        if isinstance(node, dict):
            if set(node) == {"uri", "digest", "size_bytes"}:
                payload = ("payload-for-" + node["uri"]).encode()
                node["digest"] = "sha256:" + hashlib.sha256(payload).hexdigest()
                node["size_bytes"] = len(payload)
                payloads[node["uri"]] = payload
                return
            for child in node.values():
                replace(child)
        elif isinstance(node, list):
            for child in node:
                replace(child)

    replace(value)
    if value.get("run_mode") == "episode_evaluation":
        def configured_ref(index: int) -> dict[str, object]:
            return {
                "uri": (
                    "s3://blueprint-production-inputs/configured-scene/"
                    f"object-{index}.json"
                ),
                "digest": f"sha256:{index:064x}",
                "size_bytes": 1000 + index,
            }

        configured_scene_bundle_bytes = b"configured-scene-bundle-bytes"
        configured_scene_bundle = {
            "uri": (
                "s3://blueprint-production-inputs/configured-scene-bundle.zip"
            ),
            "digest": "sha256:"
            + hashlib.sha256(configured_scene_bundle_bytes).hexdigest(),
            "size_bytes": len(configured_scene_bundle_bytes),
        }
        payloads[configured_scene_bundle["uri"]] = configured_scene_bundle_bytes
        configured_revision: dict[str, object] = {
            "schema_version": "task_evaluation_configured_scene_revision.v1",
            "status": "configured",
            "configuration_run_id": "scene-configuration-v1",
            "team_namespace": value["team_namespace"],
            "scene_identity": value["scene"]["identity"],
            "source_commit": (
                configured_scene_source_commit
                or value["expected_production_commit"]
            ),
            "source": {
                "manifest": configured_ref(1),
                "rights_admission": configured_ref(2),
                "rights_evidence": [
                    {
                        "role": "publisher_terms",
                        "artifact": configured_ref(25),
                    },
                    {
                        "role": "human_authority_record",
                        "artifact": configured_ref(26),
                    },
                ],
                "raw_source_sent_to_external_provider": False,
            },
            "appearance": {
                "observed_source": configured_ref(3),
                "object_removal_result": configured_ref(4),
                "configured_representation": configured_ref(5),
                "appearance_truth_source": "interiorgs_observed_plus_labeled_generated_edit",
            },
            "geometry": {
                "candidate_collision_source": configured_ref(6),
                "object_excision_result": configured_ref(7),
                "configured_collision": configured_ref(8),
                "validation": configured_ref(9),
                "observed_source_truth_claimed": False,
            },
            "replacement": {
                "identity": value["task"]["subject"]["identity"],
                "source_object": configured_ref(10),
                "asset": configured_ref(11),
                "static_qualification": configured_ref(12),
                "native_import_qualification": configured_ref(13),
                "physics_authority": "qualified_replacement_asset",
            },
            "registration": {
                "metric": configured_ref(14),
                "support_plane": configured_ref(15),
                "robot_mount_interface": configured_ref(16),
                "camera_calibration": configured_ref(17),
                "workspace_clearance": configured_ref(18),
            },
            "configured_scene_bundle": configured_scene_bundle,
            "task_template": {
                "identity": value["task"]["identity"],
                "definition": configured_ref(19),
                "success_criteria": configured_ref(20),
                "execution": configured_ref(21),
            },
            "robot_team_interface": {
                "scene_construction_repeated_per_evaluation": False,
                "configuration_run_executed_episode": False,
                "configuration_run_purpose": (
                    "build_and_publish_reusable_robot_neutral_scene"
                ),
                "episode_run_purpose": (
                    "evaluate_one_robot_or_policy_against_configured_scene"
                ),
                "episode_packet_compiled_by_production": True,
                "team_supplied_components": [
                    "robot_configuration",
                    "kinematics_and_joint_bounds",
                    "robot_to_scene_registration",
                    "controller_or_policy",
                    "camera_and_sensor_configuration",
                    "task_binding",
                    "episode_runtime",
                ],
                "configured_scene_components": [
                    "appearance",
                    "collision_geometry",
                    "replacement_assets",
                    "metric_registration",
                    "support_plane",
                    "robot_mount_interface",
                    "workspace_clearance",
                    "scene_camera_calibration",
                    "rights_and_provenance",
                    "task_templates",
                    "configured_scene_bundle",
                ],
                "production_route": (
                    "authenticated_webapp_to_task_evaluation_dispatcher"
                ),
            },
            "publication": {
                "bundle_manifest": configured_ref(22),
                "receipt": configured_ref(23),
                "full_byte_service_account_readback_passed": True,
            },
            "evaluation_admission": {
                "zero_action_required": True,
                "scripted_positive_required": True,
                "learned_policy_admitted": False,
            },
            "revision_digest": "",
        }
        for label, reference in (
            ("source-manifest", configured_revision["source"]["manifest"]),
            (
                "rights-admission",
                configured_revision["source"]["rights_admission"],
            ),
            *[
                (
                    f"rights-evidence-{index}",
                    evidence["artifact"],
                )
                for index, evidence in enumerate(
                    configured_revision["source"]["rights_evidence"]
                )
            ],
            *[
                (f"registration-{name}", reference)
                for name, reference in configured_revision[
                    "registration"
                ].items()
            ],
            (
                "replacement-source-object",
                configured_revision["replacement"]["source_object"],
            ),
            (
                "replacement-static-qualification",
                configured_revision["replacement"]["static_qualification"],
            ),
            (
                "replacement-native-import-qualification",
                configured_revision["replacement"][
                    "native_import_qualification"
                ],
            ),
            (
                "task-template-definition",
                configured_revision["task_template"]["definition"],
            ),
            (
                "task-template-success-criteria",
                configured_revision["task_template"]["success_criteria"],
            ),
            (
                "task-template-execution",
                configured_revision["task_template"]["execution"],
            ),
        ):
            payload = f"configured-revision-{label}".encode()
            reference["digest"] = (
                "sha256:" + hashlib.sha256(payload).hexdigest()
            )
            reference["size_bytes"] = len(payload)
            payloads[reference["uri"]] = payload
        configured_revision["revision_digest"] = canonical_digest(
            configured_revision, digest_field="revision_digest"
        )
        value["task"]["configured_scene_revision_digest"] = configured_revision[
            "revision_digest"
        ]
        revision_bytes = json.dumps(configured_revision, sort_keys=True).encode()
        revision_reference = value["scene"]["configured_revision"]
        revision_reference["digest"] = (
            "sha256:" + hashlib.sha256(revision_bytes).hexdigest()
        )
        revision_reference["size_bytes"] = len(revision_bytes)
        payloads[revision_reference["uri"]] = revision_bytes
    return value, payloads


def production_request_with_fetchable_bytes() -> tuple[dict[str, object], dict[str, bytes]]:
    value = test_configuration_request()
    value["construction"]["output_identity"] = {
        "id": "constructed-packet",
        "version": "v1",
    }
    value, payloads = request_with_fetchable_bytes(value)
    stages = []
    for index, capability in enumerate(CAPABILITY_ORDER):
        configuration_uri = (
            f"s3://blueprint-production-inputs/stage-{index + 1}.json"
        )
        configuration_bytes = json.dumps(
            {"stage": index + 1, "capability": capability}, sort_keys=True
        ).encode()
        payloads[configuration_uri] = configuration_bytes
        stages.append(
            {
                "stage_id": f"stage-{index + 1}",
                "capability": capability,
                "adapter": {"id": f"adapter-{index + 1}", "version": "v1"},
                "execution_class": "gpu_canary" if index in {0, 2, 4} else "no_spend",
                "configuration": {
                    "uri": configuration_uri,
                    "digest": "sha256:"
                    + hashlib.sha256(configuration_bytes).hexdigest(),
                    "size_bytes": len(configuration_bytes),
                },
                "depends_on": [] if index == 0 else [f"stage-{index}"],
            }
        )
    recipe: dict[str, object] = {
        "schema_version": CONSTRUCTION_RECIPE_SCHEMA_VERSION,
        "recipe_id": "source-object-replacement-v1",
        "team_namespace": value["team_namespace"],
        "scene_identity": value["scene"]["identity"],
        "task_identity": value["task"]["identity"],
        "subject_identity": value["task"]["subject"]["identity"],
        "source_manifest_digest": value["scene"]["source_manifest"]["digest"],
        "rights_admission_digest": value["scene"]["rights"]["admission"]["digest"],
        "stage_sequence": stages,
        "output_identity": value["construction"]["output_identity"],
        "provider_disclosure": {
            "raw_source_bytes_to_external_provider": False,
            "derived_runtime_processing_allowed": True,
            "provider_training_allowed": False,
            "public_redistribution_allowed": False,
        },
        "recipe_digest": "",
    }
    recipe["recipe_digest"] = canonical_digest(recipe, digest_field="recipe_digest")
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    recipe_ref = value["construction"]["recipe"]
    recipe_ref["digest"] = "sha256:" + hashlib.sha256(recipe_bytes).hexdigest()
    recipe_ref["size_bytes"] = len(recipe_bytes)
    payloads[recipe_ref["uri"]] = recipe_bytes
    return value, payloads


def fetcher(payloads: dict[str, bytes]):
    def fetch(uri: str, destination: Path, maximum_bytes: int) -> None:
        assert len(payloads[uri]) <= maximum_bytes
        destination.write_bytes(payloads[uri])

    return fetch


def fake_adapter(**kwargs) -> dict[str, object]:
    assert Path(kwargs["construction_bundle_path"]).is_file()
    assert Path(kwargs["runtime_source_bundle_path"]).is_file()
    result = {
        "status": "native_arena_adapter_materialized",
        "adapter_kind": "native_task_arena",
        "adapter_version": "v1",
        "packet_receipt_digest": "sha256:" + "c" * 64,
        "runtime_source_receipt_digest": "sha256:" + "d" * 64,
        "result_digest": "sha256:" + "e" * 64,
    }
    return result


def fake_scene_render_inputs(**kwargs) -> dict[str, object]:
    output = Path(kwargs["output_root"])
    output.mkdir(parents=True)
    result = {
        "schema_version": "task_evaluation_scene_configuration_render_inputs.v1",
        "status": "derived_method_inputs_materialized",
        "run_id": kwargs["envelope"]["request"]["run_id"],
        "derived_frame_count": 8,
        "raw_interiorgs_bytes_in_provider_packet": False,
        "provider_mutation_performed": False,
        "paid_execution_requested": False,
        "result_digest": "",
    }
    result["result_digest"] = canonical_digest(
        result, digest_field="result_digest"
    )
    return result


def test_materializes_every_reference_and_full_byte_reads_back(tmp_path) -> None:
    value, payloads = request_with_fetchable_bytes()
    result = materialize_preparation_references(
        request=value,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
    )
    assert result["status"] == "inputs_materialized_awaiting_construction_adapter"
    # The configured-scene bundle is discovered only after the revision itself
    # is read back and is materialized by the queue worker in the next step.
    assert result["reference_count"] == len(
        collect_preparation_references(value)
    )
    assert result["full_byte_service_account_readback_passed"] is True
    assert result["provider_mutation_performed"] is False
    assert result["catalog_mutation_performed"] is False
    assert result["result_digest"] == canonical_digest(
        result, digest_field="result_digest"
    )
    for row in result["references"]:
        path = Path(row["materialized_path"])
        assert path.read_bytes() == payloads[row["uri"]]
        assert path.stat().st_mode & 0o777 == 0o440


def test_reuses_digest_objects_across_release_bound_preparations(tmp_path) -> None:
    first, payloads = request_with_fetchable_bytes()
    second = copy.deepcopy(first)
    second["expected_production_commit"] = "b" * 40
    second["preparation_id"] = "team-a-scene-841007-zero-v2"
    second["run_id"] = "run-scene-841007-zero-v2"
    content_store = tmp_path / "inputs" / "content-addressed" / "sha256"
    fetch_count = 0

    def counted_fetch(uri: str, destination: Path, maximum_bytes: int) -> None:
        nonlocal fetch_count
        fetch_count += 1
        fetcher(payloads)(uri, destination, maximum_bytes)

    first_result = materialize_preparation_references(
        request=first,
        input_root=tmp_path / "inputs" / first["preparation_id"],
        content_store_root=content_store,
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=first["expected_production_commit"],
        fetcher=counted_fetch,
    )
    first_fetch_count = fetch_count
    assert first_fetch_count == first_result["unique_object_count"]
    assert first_result["source_commit"] == "a" * 40

    second_result = materialize_preparation_references(
        request=second,
        input_root=tmp_path / "inputs" / second["preparation_id"],
        content_store_root=content_store,
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=second["expected_production_commit"],
        fetcher=counted_fetch,
    )

    assert fetch_count == first_fetch_count
    assert second_result["preparation_id"] == second["preparation_id"]
    assert second_result["source_commit"] == "b" * 40
    assert second_result["content_addressed_reuse_count"] == second_result[
        "reference_count"
    ]
    assert all(
        os.path.samefile(first_row["materialized_path"], second_row["materialized_path"])
        for first_row, second_row in zip(
            first_result["references"], second_result["references"], strict=True
        )
    )
    assert second_result["result_digest"] == canonical_digest(
        second_result, digest_field="result_digest"
    )


def test_reused_digest_object_still_requires_full_byte_readback(tmp_path) -> None:
    value, payloads = request_with_fetchable_bytes()
    content_store = tmp_path / "inputs" / "content-addressed" / "sha256"
    first = materialize_preparation_references(
        request=value,
        input_root=tmp_path / "inputs" / value["preparation_id"],
        content_store_root=content_store,
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
    )
    corrupted = Path(first["references"][0]["materialized_path"])
    corrupted.chmod(0o640)
    corrupted.write_bytes(b"corrupt-cache-entry")

    def forbidden_fetch(*_args) -> None:
        raise AssertionError("an existing cache entry must be verified, not fetched")

    with pytest.raises(
        TaskEvaluationLaunchPreparationWorkerError,
        match="launch_preparation_materialized_target_identity_mismatch",
    ):
        materialize_preparation_references(
            request=value,
            input_root=tmp_path / "inputs" / "second-preparation",
            content_store_root=content_store,
            allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
            service_account=SERVICE_ACCOUNT,
            source_commit=value["expected_production_commit"],
            fetcher=forbidden_fetch,
        )


def test_worker_claims_queue_and_seals_terminal_no_spend_result(tmp_path) -> None:
    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    intake = stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )
    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
    )
    assert run["status"] == "processed"
    assert run["processed_count"] == 1
    assert run["provider_mutation_performed"] is False
    assert launch_preparation_status(
        preparation_id=value["preparation_id"], queue_root=queue
    ) == {
        "schema_version": "task_evaluation_launch_preparation_status.v1",
        "status": "materialized",
        "preparation_id": value["preparation_id"],
        "run_mode": "episode_evaluation",
        "run_id": value["run_id"],
        "team_namespace": value["team_namespace"],
        "expected_production_commit": value["expected_production_commit"],
        "request_digest": intake["request_digest"],
        "provider_mutation_performed_by_status_read": False,
        "worker_status": "queued_for_production_episode_compilation",
        "source_commit": value["expected_production_commit"],
        "result_digest": run["results"][0]["result_digest"],
        "reference_count": len(run["results"][0]["references"]),
        "full_byte_service_account_readback_passed": True,
        "blockers": [],
        "provider_mutation_performed_by_worker": False,
        "catalog_mutation_performed_by_worker": False,
        "paid_execution_requested": False,
        "automatic_progression_required": True,
        "configured_scene_revision_digest": run["results"][0][
            "configured_scene_revision_digest"
        ],
        "configured_scene_bundle_digest": run["results"][0][
            "configured_scene_bundle_digest"
        ],
        "episode_compilation_id": value["preparation_id"],
        "episode_compilation_queue_envelope_digest": run["results"][0][
            "episode_compilation_queue_envelope_digest"
        ],
    }
    result_files = list((queue / "results").glob("*.json"))
    assert len(result_files) == 1
    sealed = json.loads(result_files[0].read_text())
    assert sealed["result_digest"] == canonical_digest(
        sealed, digest_field="result_digest"
    )
    compilation_files = list(
        (tmp_path / "episode-compilation" / "pending").glob("*.json")
    )
    assert len(compilation_files) == 1
    compilation = json.loads(compilation_files[0].read_text())
    assert compilation["materialized_references"] == run["results"][0][
        "references"
    ]
    assert {
        row["contract_path"] for row in compilation["materialized_references"]
    }.issuperset(
        {
            "scene.configured_revision.replacement.static_qualification",
            (
                "scene.configured_revision.replacement."
                "native_import_qualification"
            ),
        }
    )
    assert compilation["production_compiler_owns_episode_packet"] is True
    assert compilation["customer_supplied_prebuilt_episode_packet"] is False


def test_worker_defers_low_disk_without_sealing_one_shot_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value, _payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    checks = 0

    def refuse(*_args, **_kwargs):
        nonlocal checks
        checks += 1
        raise ControlPlaneDiskBudgetError(
            "control_plane_disk_budget_exceeded:launch_preparation:"
            "need_bytes=6:available_bytes=0:free_bytes=8:"
            "floor_bytes=8:reserved_bytes=0"
        )

    monkeypatch.setattr(worker, "reserve_control_plane_disk", refuse)
    monkeypatch.setattr(worker.time, "sleep", lambda _seconds: None)
    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=lambda *_args: pytest.fail("fetcher must not run"),
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )

    assert run["results"][0]["status"] == "awaiting_capacity"
    assert run["results"][0]["blockers"] == [
        "control_plane_disk_budget_exceeded:launch_preparation:"
        "need_bytes=6:available_bytes=0:free_bytes=8:"
        "floor_bytes=8:reserved_bytes=0"
    ]
    assert not (tmp_path / "inputs" / value["preparation_id"]).exists()
    assert checks == worker.PREPARATION_DISK_RECHECKS + 1
    assert list((queue / "awaiting_capacity").glob("*.json"))
    assert not list((queue / "results").glob("*.json"))
    capacity_status = launch_preparation_status(
        preparation_id=value["preparation_id"], queue_root=queue
    )
    assert capacity_status["status"] == "awaiting_capacity"
    assert capacity_status["automatic_progression_required"] is True
    assert capacity_status["paid_execution_requested"] is False


def test_capacity_wait_resumes_same_preparation_after_headroom_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def refuse(*_args, **_kwargs):
        raise ControlPlaneDiskBudgetError(
            "control_plane_disk_budget_exceeded:launch_preparation:"
            "need_bytes=6:available_bytes=0:free_bytes=8:"
            "floor_bytes=8:reserved_bytes=0"
        )

    monkeypatch.setattr(worker, "reserve_control_plane_disk", refuse)
    monkeypatch.setattr(worker.time, "sleep", lambda _seconds: None)
    first = process_launch_preparation_queue(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=lambda *_args: pytest.fail("fetcher must not run"),
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )
    assert first["results"][0]["status"] == "awaiting_capacity"

    class Held:
        def release(self, **_kwargs):
            pass

    monkeypatch.setattr(worker, "reserve_control_plane_disk", lambda *_args, **_kwargs: Held())
    monkeypatch.setattr(
        "blueprint_pipeline.control_plane_disk_budget.disk_headroom",
        lambda **_kwargs: {"available_bytes": 2 * 1024**3},
    )
    second = process_launch_preparation_queue(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads), adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )
    assert second["capacity_resumes"] == [
        {"preparation_id": value["preparation_id"], "status": "capacity_recovered"}
    ]
    assert second["results"][0]["status"] == "queued_for_production_episode_compilation"
    assert not list((queue / "awaiting_capacity").glob("*.json"))


def test_capacity_wait_expires_without_provider_or_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value, _payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(value=value, queue_root=queue, submitted_by="blueprint-webapp")

    def refuse(*_args, **_kwargs):
        raise ControlPlaneDiskBudgetError(
            "control_plane_disk_budget_exceeded:launch_preparation:"
            "need_bytes=6:available_bytes=0:free_bytes=8:"
            "floor_bytes=8:reserved_bytes=0"
        )

    monkeypatch.setattr(worker, "reserve_control_plane_disk", refuse)
    monkeypatch.setattr(worker.time, "sleep", lambda _seconds: None)
    args = dict(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=lambda *_args: pytest.fail("fetcher must not run"),
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )
    first = process_launch_preparation_queue(**args)
    assert first["results"][0]["status"] == "awaiting_capacity"
    waiting = next((queue / "awaiting_capacity").glob("*.json"))
    envelope = json.loads(waiting.read_text())
    envelope["submitted_at_iso"] = (
        datetime.now(timezone.utc) - timedelta(hours=3)
    ).isoformat()
    envelope["envelope_digest"] = canonical_digest(envelope, digest_field="envelope_digest")
    waiting.chmod(0o640)
    waiting.write_text(json.dumps(envelope))
    monkeypatch.setattr(
        "blueprint_pipeline.control_plane_disk_budget.disk_headroom",
        lambda **_kwargs: {"available_bytes": 0},
    )
    second = process_launch_preparation_queue(**args)
    assert second["capacity_resumes"] == [
        {"preparation_id": value["preparation_id"], "status": "capacity_wait_expired"}
    ]
    assert not list((queue / "awaiting_capacity").glob("*.json"))
    result = json.loads(next((queue / "results").glob("*.json")).read_text())
    assert result["blockers"] == ["launch_preparation_capacity_wait_expired"]
    assert result["provider_mutation_performed"] is False


def test_preparation_reservation_measures_its_own_preparation_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blueprint_pipeline import control_plane_disk_budget as disk_budget

    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(value=value, queue_root=queue, submitted_by="blueprint-webapp")
    calls: list[dict] = []
    real = disk_budget.reserve_control_plane_disk

    def roomy(_path):
        return types.SimpleNamespace(total=100 * 1024**3, used=0, free=90 * 1024**3)

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs, disk_usage=roomy)

    monkeypatch.setattr(worker, "reserve_control_plane_disk", recording)
    run = process_launch_preparation_queue(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads), adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )

    assert run["results"][0]["status"] == "queued_for_production_episode_compilation"
    # Admission reads the shared parent; the sample measures only this job's tree.
    assert calls[0]["target_root"] == tmp_path / "inputs"
    assert calls[0]["workspace"] == tmp_path / "inputs" / value["preparation_id"]
    assert calls[0]["workload"] == "prepared_references"
    history = tmp_path / "reservations" / "history" / "launch_preparation.jsonl"
    [sample] = [json.loads(line) for line in history.read_text().splitlines()]
    assert sample["workload"] == "prepared_references" and sample["outcome"] == "completed"
    assert sample["observed_bytes"] > 0


def test_a_pass_over_an_existing_preparation_directory_records_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blueprint_pipeline import control_plane_disk_budget as disk_budget

    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(value=value, queue_root=queue, submitted_by="blueprint-webapp")
    # An earlier pass (one that paused on its SAM children, say) already wrote here.
    earlier = tmp_path / "inputs" / value["preparation_id"]
    earlier.mkdir(parents=True)
    (earlier / "earlier-pass.bin").write_bytes(b"e" * 4096)
    real = disk_budget.reserve_control_plane_disk
    monkeypatch.setattr(worker, "reserve_control_plane_disk", lambda *args, **kwargs: real(
        *args, **kwargs, disk_usage=lambda _path: types.SimpleNamespace(
            total=100 * 1024**3, used=0, free=90 * 1024**3)))
    process_launch_preparation_queue(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads), adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )
    history = tmp_path / "reservations" / "history" / "launch_preparation.jsonl"
    [sample] = [json.loads(line) for line in history.read_text().splitlines()]
    assert (sample["outcome"], sample["fresh"]) == ("resumed", False)


def test_a_preparation_that_fails_after_admission_records_a_failed_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blueprint_pipeline import control_plane_disk_budget as disk_budget

    value, _payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(value=value, queue_root=queue, submitted_by="blueprint-webapp")
    real = disk_budget.reserve_control_plane_disk

    def roomy(*args, **kwargs):
        return real(*args, **kwargs, disk_usage=lambda _path: types.SimpleNamespace(
            total=100 * 1024**3, used=0, free=90 * 1024**3))

    def unreachable(*_args):
        raise OSError("fixture object store unreachable")

    monkeypatch.setattr(worker, "reserve_control_plane_disk", roomy)
    run = process_launch_preparation_queue(
        queue_root=queue, input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=unreachable, adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
        disk_reservation_root=tmp_path / "reservations",
    )

    assert run["results"][0]["status"] == "blocked"
    history = tmp_path / "reservations" / "history" / "launch_preparation.jsonl"
    [sample] = [json.loads(line) for line in history.read_text().splitlines()]
    # A preparation that raised measured only part of its footprint.
    assert sample["outcome"] == "failed" and sample["workload"] == "prepared_references"


def test_preparation_disk_recovers_after_transient_capacity_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = 0
    waits: list[int] = []
    reservation = object()

    def reserve(*_args, **_kwargs):
        nonlocal checks
        checks += 1
        if checks < 3:
            raise ControlPlaneDiskBudgetError(
                "control_plane_disk_budget_exceeded:launch_preparation:"
                "need_bytes=6:available_bytes=0:free_bytes=8:"
                "floor_bytes=8:reserved_bytes=0"
            )
        return reservation

    monkeypatch.setattr(worker, "reserve_control_plane_disk", reserve)
    monkeypatch.setattr(worker.time, "sleep", waits.append)
    held = []
    worker._reserve_preparation_disk(
        expected_bytes=6,
        input_root=tmp_path / "inputs",
        disk_reservation_root=tmp_path / "reservations",
        disk_reservations=held,
    )
    assert checks == 3
    assert waits == [worker.PREPARATION_DISK_RECHECK_SECONDS] * 2
    assert held == [reservation]


def test_episode_evaluation_reuses_revision_built_by_older_release(tmp_path) -> None:
    value, payloads = request_with_fetchable_bytes(
        configured_scene_source_commit="b" * 40
    )
    assert value["expected_production_commit"] == "a" * 40
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=fake_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
    )

    assert run["results"][0]["status"] == (
        "queued_for_production_episode_compilation"
    )


def test_episode_evaluation_blocks_configured_scene_bundle_readback_mismatch(
    tmp_path,
) -> None:
    value, payloads = request_with_fetchable_bytes()
    revision_ref = value["scene"]["configured_revision"]
    revision = json.loads(payloads[revision_ref["uri"]])
    revision["configured_scene_bundle"]["digest"] = "sha256:" + "f" * 64
    revision["revision_digest"] = canonical_digest(
        revision, digest_field="revision_digest"
    )
    value["task"]["configured_scene_revision_digest"] = revision[
        "revision_digest"
    ]
    revision_bytes = json.dumps(revision, sort_keys=True).encode()
    payloads[revision_ref["uri"]] = revision_bytes
    revision_ref["digest"] = "sha256:" + hashlib.sha256(revision_bytes).hexdigest()
    revision_ref["size_bytes"] = len(revision_bytes)
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def forbidden_adapter(**_kwargs):
        raise AssertionError("scene revision mismatch must block before adapter")

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=forbidden_adapter,
        episode_compilation_queue_root=tmp_path / "episode-compilation",
    )

    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_reference_readback_mismatch"
    ]


def test_worker_accepts_recipe_without_prebuilt_packet_or_adapter_call(tmp_path) -> None:
    value, payloads = production_request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def forbidden_adapter(**_kwargs):
        raise AssertionError("production construction starts after preparation")

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=forbidden_adapter,
        scene_render_input_materializer=fake_scene_render_inputs,
        construction_queue_root=tmp_path / "construction-queue",
    )

    result = run["results"][0]
    assert result["status"] == "queued_for_production_scene_configuration"
    assert result["run_mode"] == "scene_configuration"
    assert result["automatic_progression_required"] is True
    queued = list((tmp_path / "construction-queue" / "pending").glob("*.json"))
    assert len(queued) == 1
    envelope = json.loads(queued[0].read_text())
    assert envelope["run_id"] == value["run_id"]
    assert envelope["recipe_digest"] == result["construction_recipe_digest"]
    from blueprint_pipeline.task_evaluation_scene_compilation_owner_contracts import PREPARATION_BASE_FIELDS
    pre_handoff = {key: result[key] for key in PREPARATION_BASE_FIELDS}
    pre_handoff["status"] = "inputs_materialized_awaiting_construction_adapter"
    assert envelope["preparation_result_digest"] == canonical_digest(
        pre_handoff, digest_field="result_digest"
    )
    assert envelope["materialized_references"] == result["references"]
    assert envelope["automatic_progression_required"] is True
    assert envelope["render_inputs_result"]["derived_frame_count"] == 8
    assert result["construction_packet_materialized"] is False
    assert result["construction_recipe_digest"].startswith("sha256:")
    assert result["construction_stage_configuration_count"] == 6
    assert result["construction_stage_configurations_readback_passed"] is True
    assert all(
        Path(row["materialized_path"]).read_bytes() == payloads[row["uri"]]
        for row in result["references"]
    )
    assert result["provider_mutation_performed"] is False
    assert result["paid_execution_requested"] is False


def test_worker_blocks_recipe_stage_configuration_outside_allowed_prefix(
    tmp_path,
) -> None:
    value, payloads = production_request_with_fetchable_bytes()
    recipe_uri = value["construction"]["recipe"]["uri"]
    recipe = json.loads(payloads[recipe_uri])
    recipe["stage_sequence"][2]["configuration"]["uri"] = (
        "s3://unapproved-team/stage-3.json"
    )
    recipe["recipe_digest"] = canonical_digest(
        recipe, digest_field="recipe_digest"
    )
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    payloads[recipe_uri] = recipe_bytes
    value["construction"]["recipe"]["digest"] = (
        "sha256:" + hashlib.sha256(recipe_bytes).hexdigest()
    )
    value["construction"]["recipe"]["size_bytes"] = len(recipe_bytes)
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=fake_adapter,
        scene_render_input_materializer=fake_scene_render_inputs,
        construction_queue_root=tmp_path / "construction-queue",
    )

    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_reference_prefix_not_allowed"
    ]


def test_worker_blocks_unapproved_storage_prefix_before_fetch(tmp_path) -> None:
    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def forbidden_fetch(*_args):
        raise AssertionError("unapproved prefix must block before fetch")

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://different-team/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=forbidden_fetch,
        adapter_materializer=fake_adapter,
    )
    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_reference_prefix_not_allowed"
    ]
    assert run["results"][0]["source_commit"] == value["expected_production_commit"]
    assert run["results"][0]["preparation_id"] == value["preparation_id"]
    assert launch_preparation_status(
        preparation_id=value["preparation_id"], queue_root=queue
    )["status"] == "blocked"


@pytest.mark.parametrize(
    "field", ["policy_run_configuration", "policy_run_setup", "policy_run_selection"]
)
def test_worker_refuses_a_policy_run_request_as_retired_before_fetch(
    tmp_path, field
) -> None:
    value, _payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )
    (pending,) = (queue / "pending").glob("*.json")
    envelope = json.loads(pending.read_text(encoding="utf-8"))
    envelope["request"][field] = {"run_kind": "qualified_evaluation"}
    envelope["envelope_digest"] = canonical_digest(
        envelope, digest_field="envelope_digest"
    )
    # The queue stores a request read-only; rewrite it and put its mode back.
    mode = pending.stat().st_mode
    pending.chmod(0o640)
    pending.write_text(json.dumps(envelope), encoding="utf-8")
    pending.chmod(mode)

    def forbidden_fetch(*_args):
        raise AssertionError("a retired policy run must be refused before fetch")

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=forbidden_fetch,
        adapter_materializer=fake_adapter,
    )
    result = run["results"][0]
    assert result["status"] == "blocked"
    assert result["blockers"] == ["launch_preparation_policy_runs_retired_2026_11_14"]
    assert result["paid_execution_requested"] is False
    assert result["provider_mutation_performed"] is False
    assert "policy_run_plan" not in result
    assert not (tmp_path / "inputs" / value["preparation_id"]).exists()
    assert launch_preparation_status(
        preparation_id=value["preparation_id"], queue_root=queue
    )["status"] == "blocked"


def test_worker_cli_fails_closed_without_production_configuration(capsys) -> None:
    assert main([]) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "blocked"
    assert receipt["blockers"] == [
        "launch_preparation_worker_configuration_invalid"
    ]
    assert receipt["provider_mutation_performed"] is False


@pytest.mark.parametrize(
    "prefix",
    [
        "s3://blueprint-production-inputs",
        "s3://user@example.test/team/",
        "file:///var/lib/blueprint/",
        "https://example.test/team/?token=secret",
    ],
)
def test_operator_storage_prefixes_fail_closed_at_directory_boundaries(
    prefix: str,
) -> None:
    with pytest.raises(
        TaskEvaluationLaunchPreparationWorkerError,
        match="launch_preparation_allowed_uri_prefix_invalid",
    ):
        validate_allowed_uri_prefixes([prefix])


def test_s3_fetch_uses_canonical_private_secret_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = {
        "BLUEPRINT_WAM_OBJECT_STORE_ACCESS_KEY_ID_FILE": "access",
        "BLUEPRINT_WAM_OBJECT_STORE_SECRET_ACCESS_KEY_FILE": "secret",
        "BLUEPRINT_WAM_OBJECT_STORE_BUCKET_FILE": "blueprint-production-inputs",
        "BLUEPRINT_WAM_OBJECT_STORE_ENDPOINT_URL_FILE": "https://objects.example.test",
        "BLUEPRINT_WAM_OBJECT_STORE_REGION_FILE": "region-1",
    }
    for environment_name, value in values.items():
        path = tmp_path / environment_name.lower()
        path.write_text(value + "\n", encoding="utf-8")
        path.chmod(0o640)
        monkeypatch.setenv(environment_name, str(path))

    observed: dict[str, object] = {}

    class Body:
        def __init__(self) -> None:
            self.payload = bytearray(b"payload")

        def read(self, count: int) -> bytes:
            chunk = bytes(self.payload[:count])
            del self.payload[:count]
            return chunk

    class Client:
        def get_object(self, **kwargs):
            observed["request"] = kwargs
            return {"ContentLength": 7, "Body": Body()}

    def client(name: str, **kwargs):
        observed["name"] = name
        observed["kwargs"] = kwargs
        return Client()

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=client))
    destination = tmp_path / "download"
    default_reference_fetcher(
        "s3://blueprint-production-inputs/object.bin", destination, 7
    )

    assert destination.read_bytes() == b"payload"
    assert observed == {
        "name": "s3",
        "kwargs": {
            "aws_access_key_id": "access",
            "aws_secret_access_key": "secret",
            "endpoint_url": "https://objects.example.test",
            "region_name": "region-1",
        },
        "request": {
            "Bucket": "blueprint-production-inputs",
            "Key": "object.bin",
        },
    }


def test_s3_fetch_routes_private_artifact_bucket_to_its_exact_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = {
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_ACCESS_KEY_ID_FILE": "b2-access",
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_SECRET_ACCESS_KEY_FILE": "b2-secret",
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_BUCKET_FILE": (
            "blueprint-task-evaluation-artifacts-prod"
        ),
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_ENDPOINT_URL_FILE": (
            "https://s3.us-west-004.backblazeb2.com"
        ),
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_REGION_FILE": "us-west-004",
    }
    for environment_name, value in values.items():
        path = tmp_path / environment_name.lower()
        path.write_text(value + "\n", encoding="utf-8")
        path.chmod(0o640)
        monkeypatch.setenv(environment_name, str(path))
    monkeypatch.setenv(
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_EXPECTED_BUCKET",
        "blueprint-task-evaluation-artifacts-prod",
    )

    observed: dict[str, object] = {}

    class Body:
        def read(self, _count: int) -> bytes:
            if observed.get("read"):
                return b""
            observed["read"] = True
            return b"payload"

    class Client:
        def get_object(self, **kwargs):
            observed["request"] = kwargs
            return {"ContentLength": 7, "Body": Body()}

    def client(name: str, **kwargs):
        observed["name"] = name
        observed["kwargs"] = kwargs
        return Client()

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=client))
    destination = tmp_path / "artifact-download"
    default_reference_fetcher(
        "s3://blueprint-task-evaluation-artifacts-prod/blueprint/arm-decision-proof-v1/"
        "configured-scenes/artifacts/native-runtime/sha256/abc/runtime.zip",
        destination,
        7,
    )

    assert destination.read_bytes() == b"payload"
    assert observed["kwargs"] == {
        "aws_access_key_id": "b2-access",
        "aws_secret_access_key": "b2-secret",
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "region_name": "us-west-004",
    }
    assert observed["request"] == {
        "Bucket": "blueprint-task-evaluation-artifacts-prod",
        "Key": (
            "blueprint/arm-decision-proof-v1/configured-scenes/artifacts/"
            "native-runtime/sha256/abc/runtime.zip"
        ),
    }


def test_s3_fetch_rejects_artifact_bucket_identity_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket_file = tmp_path / "artifact-bucket"
    bucket_file.write_text("lookalike-artifacts-prod\n", encoding="utf-8")
    bucket_file.chmod(0o640)
    monkeypatch.setenv(
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_BUCKET_FILE", str(bucket_file)
    )
    monkeypatch.setenv(
        "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_EXPECTED_BUCKET",
        "blueprint-task-evaluation-artifacts-prod",
    )

    with pytest.raises(
        TaskEvaluationLaunchPreparationWorkerError,
        match="launch_preparation_artifact_store_bucket_identity_mismatch",
    ):
        default_reference_fetcher(
            "s3://blueprint-task-evaluation-artifacts-prod/blueprint/arm-decision-proof-v1/"
            "configured-scenes/artifacts/native-runtime/sha256/abc/runtime.zip",
            tmp_path / "download",
            7,
        )


@pytest.mark.parametrize("mode", [0o660, 0o644, 0o604])
def test_s3_fetch_rejects_secret_files_with_excess_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    bucket = tmp_path / "bucket"
    bucket.write_text("blueprint-production-inputs\n", encoding="utf-8")
    bucket.chmod(0o640)
    monkeypatch.setenv("BLUEPRINT_WAM_OBJECT_STORE_BUCKET_FILE", str(bucket))
    access_key = tmp_path / "access-key"
    access_key.write_text("access\n", encoding="utf-8")
    access_key.chmod(mode)
    monkeypatch.setenv(
        "BLUEPRINT_WAM_OBJECT_STORE_ACCESS_KEY_ID_FILE", str(access_key)
    )

    with pytest.raises(
        TaskEvaluationLaunchPreparationWorkerError,
        match="launch_preparation_object_store_secret_file_unsafe",
    ):
        default_reference_fetcher(
            "s3://blueprint-production-inputs/object.bin",
            tmp_path / "download",
            7,
        )


def test_s3_fetch_rejects_symlinked_or_oversized_secret_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = tmp_path / "bucket"
    bucket.write_text("blueprint-production-inputs\n", encoding="utf-8")
    bucket.chmod(0o640)
    monkeypatch.setenv("BLUEPRINT_WAM_OBJECT_STORE_BUCKET_FILE", str(bucket))
    secret = tmp_path / "secret"
    secret.write_bytes(b"x" * 4097)
    secret.chmod(0o600)
    symlink = tmp_path / "secret-link"
    symlink.symlink_to(secret)

    for candidate in (symlink, secret):
        monkeypatch.setenv(
            "BLUEPRINT_WAM_OBJECT_STORE_ACCESS_KEY_ID_FILE", str(candidate)
        )
        with pytest.raises(
            TaskEvaluationLaunchPreparationWorkerError,
            match="launch_preparation_object_store_secret_file_unsafe",
        ):
            default_reference_fetcher(
                "s3://blueprint-production-inputs/object.bin",
                tmp_path / "download",
                7,
            )


def test_existing_different_result_is_preserved_and_conflict_is_sealed(
    tmp_path: Path,
) -> None:
    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    receipt = stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )
    queue_name = Path(receipt["queue_path"]).name
    results = queue / "results"
    results.mkdir(mode=0o750)
    existing = {
        "schema_version": "task_evaluation_launch_preparation_result.v1",
        "status": "blocked",
        "preparation_id": value["preparation_id"],
        "blockers": ["prior-immutable-result"],
        "result_digest": "",
    }
    existing["result_digest"] = canonical_digest(
        existing, digest_field="result_digest"
    )
    (results / queue_name).write_text(
        json.dumps(existing, sort_keys=True) + "\n", encoding="utf-8"
    )

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=fake_adapter,
    )

    assert json.loads((results / queue_name).read_text()) == existing
    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_immutable_result_conflict"
    ]
    conflicts = list((results / "conflicts").glob("*.json"))
    assert len(conflicts) == 1
    status = launch_preparation_status(
        preparation_id=value["preparation_id"], queue_root=queue
    )
    assert status["status"] == "blocked"
    assert status["worker_status"] == "blocked"
    assert status["blockers"] == [
        "launch_preparation_immutable_result_conflict"
    ]


def test_worker_refuses_request_bound_to_a_different_deployed_commit(
    tmp_path: Path,
) -> None:
    value, payloads = request_with_fetchable_bytes()
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )

    def forbidden_fetch(*_args):
        raise AssertionError("commit mismatch must block before object fetch")

    run = process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit="b" * 40,
        fetcher=forbidden_fetch,
        adapter_materializer=fake_adapter,
    )

    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_worker_source_commit_mismatch"
    ]


def _rebind_recipe(value: dict[str, object], payloads: dict[str, bytes], recipe: dict[str, object]) -> None:
    recipe["recipe_digest"] = canonical_digest(recipe, digest_field="recipe_digest")
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    recipe_ref = value["construction"]["recipe"]
    recipe_ref["digest"] = "sha256:" + hashlib.sha256(recipe_bytes).hexdigest()
    recipe_ref["size_bytes"] = len(recipe_bytes)
    payloads[recipe_ref["uri"]] = recipe_bytes


def production_request_with_supplemental_destination() -> tuple[
    dict[str, object], dict[str, bytes]
]:
    value, payloads = production_request_with_fetchable_bytes()

    def fetchable(name: str) -> dict[str, object]:
        uri = f"s3://blueprint-production-inputs/destination/{name}"
        payload = ("payload-for-" + uri).encode()
        payloads[uri] = payload
        return {
            "uri": uri,
            "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }

    identity = {"id": "document-tray", "version": "v1"}
    asset = fetchable("tray.usdz")
    static = fetchable("tray-static.json")
    rights = fetchable("tray-rights.json")
    value["task"]["strategy"] = "pick_and_place"
    value["task"]["destination"] = {
        "schema_version": "task_evaluation_rigid_destination_asset.v1",
        "identity": identity,
        "relation": "inside",
        "visible_label": "blue document tray",
        "asset": asset,
        "rights_admission": rights,
        "static_qualification": static,
        "native_probe": {
            "schema_version": (
                "task_evaluation_rigid_destination_native_probe_configuration.v1"
            ),
            "placement_support_scene_prim_paths": ["/Root/Support"],
            "qualification_limits": {
                "maximum_penetration_m": 0.001,
                "minimum_support_contact_force_n": 0.01,
                "maximum_forbidden_contact_force_n": 0.1,
                "settle_translation_tolerance_m": 0.002,
                "settle_rotation_tolerance_rad": 0.01,
                "reset_translation_tolerance_m": 0.002,
                "reset_rotation_tolerance_rad": 0.01,
                "minimum_camera_pixels": {"external": 100, "wrist": 100, "overview": 100},
            },
            "settle_sample_count": 3,
            "settle_steps_per_sample": 60,
        },
        "pose_world": {
            "position_world_m": [3.25, -6.76, 0.82],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "provider_disclosure_allowed": True,
    }
    recipe = json.loads(payloads[value["construction"]["recipe"]["uri"]])
    recipe["supplemental_destination"] = {
        "identity": identity,
        "relation": "inside",
        "asset": dict(asset),
        "static_qualification": dict(static),
        "rights_admission": dict(rights),
        "authoring_receipt": fetchable("tray-authoring.json"),
        "simready_result": fetchable("tray-simready.json"),
    }
    _rebind_recipe(value, payloads, recipe)
    return value, payloads


def _run_production_preparation(tmp_path, value, payloads):
    queue = tmp_path / "queue"
    stage_launch_preparation_request(
        value=value, queue_root=queue, submitted_by="blueprint-webapp"
    )
    return process_launch_preparation_queue(
        queue_root=queue,
        input_root=tmp_path / "inputs",
        allowed_uri_prefixes=["s3://blueprint-production-inputs/"],
        service_account=SERVICE_ACCOUNT,
        source_commit=value["expected_production_commit"],
        fetcher=fetcher(payloads),
        adapter_materializer=fake_adapter,
        scene_render_input_materializer=fake_scene_render_inputs,
        construction_queue_root=tmp_path / "construction-queue",
    )


def test_worker_materializes_supplemental_destination_bound_to_the_request(tmp_path) -> None:
    value, payloads = production_request_with_supplemental_destination()
    run = _run_production_preparation(tmp_path, value, payloads)
    result = run["results"][0]
    assert result["status"] == "queued_for_production_scene_configuration"
    queued = list((tmp_path / "construction-queue" / "pending").glob("*.json"))
    envelope = json.loads(queued[0].read_text())
    by_path = {
        row["contract_path"]: row for row in envelope["materialized_references"]
    }
    for contract_path in (
        "task.destination.asset",
        "task.destination.static_qualification",
        "task.destination.rights_admission",
        "construction.recipe.supplemental_destination.authoring_receipt",
        "construction.recipe.supplemental_destination.simready_result",
    ):
        row = by_path[contract_path]
        assert row["full_byte_service_account_readback_passed"] is True
        assert Path(row["materialized_path"]).read_bytes() == payloads[row["uri"]]
    assert envelope["recipe"]["supplemental_destination"]["identity"] == {
        "id": "document-tray",
        "version": "v1",
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda recipe: recipe["supplemental_destination"]["identity"].update(version="v2"),
        lambda recipe: recipe["supplemental_destination"]["asset"].update(
            digest="sha256:" + "9" * 64
        ),
        lambda recipe: recipe["supplemental_destination"].update(relation="on"),
        lambda recipe: recipe.pop("supplemental_destination"),
    ],
)
def test_worker_blocks_supplemental_destination_that_drifts_from_the_request(
    tmp_path, mutate
) -> None:
    value, payloads = production_request_with_supplemental_destination()
    recipe = json.loads(payloads[value["construction"]["recipe"]["uri"]])
    mutate(recipe)
    _rebind_recipe(value, payloads, recipe)
    run = _run_production_preparation(tmp_path, value, payloads)
    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_supplemental_destination_binding_mismatch"
    ]


def test_worker_blocks_recipe_destination_the_request_never_declared(tmp_path) -> None:
    value, payloads = production_request_with_supplemental_destination()
    value["task"]["strategy"] = "planar_push"
    value["task"].pop("destination")
    run = _run_production_preparation(tmp_path, value, payloads)
    assert run["results"][0]["status"] == "blocked"
    assert run["results"][0]["blockers"] == [
        "launch_preparation_supplemental_destination_binding_mismatch"
    ]
