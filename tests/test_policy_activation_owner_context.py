"""A native activation context needs the construction-phase owner attempt."""
import json

import pytest

from blueprint_pipeline import task_evaluation_launch_activation_worker as worker
from blueprint_pipeline.task_evaluation_launch_preparation_contract import launch_preparation_request_digest
from blueprint_pipeline.task_evaluation_scene_owner_attempt_profiles import SceneOwnerAttemptProfileError
from tests.test_task_evaluation_launch_activation_contract import request as activation_request
from tests.test_task_evaluation_launch_activation_worker import _stage_verified_preparation


def test_owner_bound_native_context_requires_the_construction_owner_attempt(tmp_path):
    preparation, result, _, queue, inputs = _stage_verified_preparation(tmp_path)
    activation = activation_request(lane="native_task_arena_controls")
    activation["preparation"] = {
        "preparation_id": preparation["preparation_id"],
        "request_digest": launch_preparation_request_digest(preparation),
        "result_digest": result["result_digest"],
    }
    preparation, _, adapter, materialized = worker._load_verified_preparation(
        activation_request=activation, preparation_queue_root=queue,
        preparation_input_root=inputs,
    )
    preparation["scene_intent_digest"] = "sha256:" + "a" * 64
    activation["authorization"]["reference"] = "scene-intent:" + preparation["scene_intent_digest"]
    lineage = {}
    for name in activation["lineage"]:
        if name != "kind":
            path = tmp_path / (name + ".json")
            path.write_text(json.dumps({"kind": name}))
            lineage["lineage." + name] = path

    with pytest.raises(SceneOwnerAttemptProfileError, match="native_owner_attempt_missing"):
        worker._build_native_context(
            activation_request=activation, preparation_request=preparation,
            adapter=adapter, preparation_materialized=materialized,
            activation_materialized=lineage, activation_root=tmp_path / "activation",
            repository_root=tmp_path, destination_prefix="s3://blueprint/activation",
            profile_dir=tmp_path / "profiles", webapp_catalog=tmp_path / "catalog.json",
            standing_authorization_dir=tmp_path / "authorizations",
            service_account="blueprint", service_group="blueprint",
        )
