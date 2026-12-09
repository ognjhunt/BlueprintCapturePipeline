"""Catalog resolution, preparation links and byte digests kept from the retired controls autoprovisioner.

``setup`` and ``_configured_scene`` stay the shared real scene and preparation fixture for other tests."""
import json
from functools import partial
from pathlib import Path

import pytest

from blueprint_pipeline import task_evaluation_configured_controls_continuation_provisioning as producer
from blueprint_pipeline import task_evaluation_controls_autoprovision as worker
from blueprint_pipeline import task_evaluation_controls_byte_digests as byte_digests
from blueprint_pipeline import task_evaluation_scene_intake as intake
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from tests.test_task_evaluation_configured_controls_continuation_provisioning import (
    COMMIT, NOW, TEAM, SCENE_ID, TASK_ID, _preparation, _write,
    _embodiment_camera_template, _payload, _Publisher, _provider_zero,
)
from tests.test_task_evaluation_scene_intake import request
from tests.test_project_spend_reconciliation import _human_baseline
from blueprint_pipeline.project_spend_reconciliation import materialize_project_spend_reconciliation
from tests.stored_scene_intent_fixture import stage_stored_intent


@pytest.fixture(autouse=True)
def trusted_scene_issuer(monkeypatch):
    monkeypatch.setenv(intake.CLIENTS_ENV, "webapp")


def setup(tmp_path, *, cap=20, attempts=8, robot_binding_id="franka-droid", purpose=None):
    moment = NOW.timestamp()
    owner = request()
    owner["task"]["task_id"] = TASK_ID
    if robot_binding_id is not None:
        owner["task"]["robot_binding_id"] = robot_binding_id
    owner["execution"].update(max_total_spend_usd=cap, max_paid_attempts=attempts,
        expires_at_epoch=moment + 7200, allowed_providers=["vast", "openai"])
    if purpose is not None:
        owner['execution'].update(purpose=purpose, policy_candidates=[])
    owner["consent"]["accepted_at_epoch"] = moment - 1
    scene_root = tmp_path / "scenes"
    staged = stage_stored_intent(value=owner, queue_root=scene_root,
        authenticated_client="webapp", trusted_clients={"webapp"}, now=moment)
    result_path = _preparation(tmp_path)
    envelope_path = tmp_path / "preparations" / "materialized" / result_path.name
    envelope = json.loads(envelope_path.read_text())
    envelope["request"]["scene_intent_digest"] = staged["intent_digest"]
    digest = canonical_digest(envelope["request"])
    envelope["request_digest"] = digest
    envelope["envelope_digest"] = canonical_digest(envelope, digest_field="envelope_digest")
    name = envelope["request"]["preparation_id"] + "-" + digest.removeprefix("sha256:") + ".json"
    _write(envelope_path.parent / name, envelope)
    _write(result_path.parent / name, json.loads(result_path.read_text()))
    link = worker.build_preparation_link(intent_id=staged["intent_id"], intent_digest=staged["intent_digest"],
        preparation_id=envelope["request"]["preparation_id"], request_digest=digest,
        expected_production_commit=COMMIT, team_namespace=TEAM, scene_id=SCENE_ID,
        task_id=TASK_ID, result_filename=name)
    link_path = _write(scene_root / staged["intent_id"] / "preparation-link.json", link)
    def asset(path):
        return {"path": str(path), "digest": producer._sha256(path)}
    baseline, _ = _human_baseline(tmp_path / "baseline.json")
    spend_path = tmp_path / "spend.json"
    materialize_project_spend_reconciliation(baseline_authority_path=baseline,
        posted_reconciliation_paths=[], expected_coverage_ids=[], completeness_reference="fixture",
        authorized_by="u1", authorized_on=NOW.isoformat(), output_path=spend_path)
    runtime = _payload(tmp_path)
    binding = {"robot_asset_usd": asset(_write(tmp_path / "robot.usd", b"#usda 1.0\n")),
        "embodiment_camera_template": asset(_embodiment_camera_template(tmp_path)),
        "runtime_source_payload_dir": str(runtime), "runtime_digest": worker.payload_digest(runtime),
        "expected_production_commit": COMMIT,
        "project_spend_reconciliation": asset(spend_path),
        "project_spend_observed_at_epoch": moment,
        "openai_project_id": "proj_test", "openai_api_key_id": "key_test"}
    catalog = worker._seal({"schema_version": worker.CATALOG_SCHEMA,
        "bindings": {"franka-droid": binding}}, "catalog_digest")
    publisher = _Publisher()
    return dict(link_path=link_path, scene_root=scene_root,
        preparation_queue_root=tmp_path / "preparations", catalog=catalog,
        controls_root=tmp_path / "controls", intent_root=tmp_path / "registry",
        profile_dir=tmp_path / "profiles", expected_production_commit=COMMIT,
        trusted_clients={"webapp"}, now=moment, service_group=None,
        provisioner=partial(producer.provision_configured_controls_continuation,
            artifact_publisher=publisher.artifact, layer_publisher=publisher.layers_of,
            provider_zero_collector=_provider_zero))


def test_content_catalog_rebinds_execution_only_after_real_asset_checks(tmp_path):
    original = setup(tmp_path)["catalog"]
    row = dict(original["bindings"]["franka-droid"])
    row.pop("expected_production_commit")
    content = worker._seal({"schema_version": worker.CONTENT_CATALOG_SCHEMA,
        "bindings": {"franka-droid": row}}, "catalog_digest")
    derived = worker.resolve_robot_catalog(content, source_commit="b" * 40)
    assert derived["bindings"]["franka-droid"]["expected_production_commit"] == "b" * 40
    assert "expected_production_commit" not in content["bindings"]["franka-droid"]
    assert derived["source_content_catalog_digest"] == content["catalog_digest"]
    Path(row["robot_asset_usd"]["path"]).write_text("changed")
    with pytest.raises(ValueError):
        worker.resolve_robot_catalog(content, source_commit="c" * 40)


def test_link_rejects_path_escape(tmp_path):
    kwargs = setup(tmp_path)
    link = json.loads(kwargs["link_path"].read_text())
    link["result_filename"] = "../result.json"
    with pytest.raises(ValueError, match="filename_invalid"):
        worker.validate_preparation_link(worker._seal(link, "link_digest"))


def test_activation_filter_allows_other_scene(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_configuration_activation_automation as activation
    queue = tmp_path / "preparations"
    files = []
    for scene in (SCENE_ID, "other-scene"):
        files.append(_write(queue / "results" / (scene + ".json"), {}))
        _write(queue / "materialized" / (scene + ".json"), {"request": {
            "team_namespace": TEAM, "scene": {"identity": {"id": scene}},
            "task": {"identity": {"id": TASK_ID}}}})
    monkeypatch.setattr(activation, "_awaiting_scene_configurations", lambda root: [(queue, f) for f in files])
    observed = []
    monkeypatch.setattr(activation, "advance_scene_configuration_activation", lambda **kw:
        observed.append(kw["preparation_result_path"].stem) or {"status": "awaiting_configuration"})
    rows = activation.process_scene_configuration_activations(preparation_queue_root=queue,
        activation_queue_root=tmp_path / "activations", progression_root=tmp_path / "progression",
        intent_root=tmp_path / "intents", profile_dir=tmp_path / "profiles",
        standing_authorization_dir=tmp_path / "authorizations", blocked_scene_keys={(TEAM, SCENE_ID, TASK_ID)})
    assert observed == ["other-scene"]
    assert rows[0]["blockers"] == ["scene_configuration_owner_authority_refused"]


# --- A configured scene's preparation link, derived from queue truth (no hand-authored link) ---
#
# _configured_scene_preparation_link reads the link back from the scene's own
# sealed preparation envelope and binds it to the given release. Terminal
# adoption still reads it.


def _configured_scene(tmp_path, **kw):
    """The same real scene + preparation as ``setup`` but with NO hand-authored
    link on disk: the derivation must reconstruct it from the queue truth."""
    kwargs = setup(tmp_path, **kw)
    link_path = kwargs.pop("link_path")
    kwargs["intent_id"] = link_path.parent.name
    link_path.unlink()
    return kwargs


def _corrupt_preparation_task_id(kwargs, new_task_id):
    materialized = kwargs["preparation_queue_root"] / "materialized"
    results = kwargs["preparation_queue_root"] / "results"
    intent = json.loads((kwargs["scene_root"] / kwargs["intent_id"] / "intent.json").read_text())
    for path in list(materialized.glob("*.json")):
        envelope = json.loads(path.read_text())
        request = envelope.get("request") or {}
        if request.get("scene_intent_digest") != intent["intent_digest"]:
            continue
        result = json.loads((results / path.name).read_text())
        request["task"]["identity"]["id"] = new_task_id
        digest = canonical_digest(request)
        envelope["request_digest"] = digest
        envelope["envelope_digest"] = canonical_digest(envelope, digest_field="envelope_digest")
        name = request["preparation_id"] + "-" + digest.removeprefix("sha256:") + ".json"
        path.unlink()
        (results / path.name).unlink()
        _write(materialized / name, envelope)
        _write(results / name, result)
        return
    raise AssertionError("no matching preparation envelope for the configured scene")


def _scene_intent(kwargs):
    return json.loads((kwargs["scene_root"] / kwargs["intent_id"] / "intent.json").read_text())


def test_configured_scene_link_is_derived_at_its_release(tmp_path):
    kwargs = _configured_scene(tmp_path)
    link = worker._configured_scene_preparation_link(intent=_scene_intent(kwargs),
        preparation_queue_root=kwargs["preparation_queue_root"], expected_production_commit=COMMIT)
    assert link["expected_production_commit"] == COMMIT and link["task_id"] == TASK_ID
    assert link["intent_id"] == kwargs["intent_id"] and link["team_namespace"] == TEAM
    assert link == worker.validate_preparation_link(link)
    assert not (kwargs["scene_root"] / kwargs["intent_id"] / "preparation-link.json").exists()


def test_configured_scene_against_a_different_release_fails_closed(tmp_path):
    kwargs = _configured_scene(tmp_path)
    # The scene's preparation targets COMMIT; the deployed release is different.
    with pytest.raises(ValueError, match="configured_scene_release_mismatch"):
        worker._configured_scene_preparation_link(intent=_scene_intent(kwargs),
            preparation_queue_root=kwargs["preparation_queue_root"], expected_production_commit="d" * 40)


def test_configured_scene_waits_until_its_preparation_lands(tmp_path):
    kwargs = _configured_scene(tmp_path)
    for sub in ("materialized", "results"):
        for path in (kwargs["preparation_queue_root"] / sub).glob("*.json"):
            path.unlink()
    assert worker._configured_scene_preparation_link(intent=_scene_intent(kwargs),
        preparation_queue_root=kwargs["preparation_queue_root"], expected_production_commit=COMMIT) is None


def test_each_scene_link_is_derived_from_its_own_owned_queue(tmp_path):
    """One configuration serves every scene: no per-scene queue in the config."""
    kwargs = _configured_scene(tmp_path)
    owned = kwargs["preparation_queue_root"]
    scene_queue = owned / kwargs["intent_id"]
    scene_queue.mkdir()
    for name in ("materialized", "results"):
        (owned / name).rename(scene_queue / name)
    assert worker.scene_preparation_queue_root(owned, kwargs["intent_id"]) == scene_queue
    assert worker.scene_preparation_queue_root(owned, "scene-absent") == owned
    # The scene derives its link from that queue.
    link = worker._configured_scene_preparation_link(
        intent=json.loads((kwargs["scene_root"] / kwargs["intent_id"] / "intent.json").read_text()),
        preparation_queue_root=scene_queue, expected_production_commit=COMMIT)
    assert link is not None and link["task_id"] == TASK_ID


# --- persisted byte digests (2026-09-13 controls tick cost) ---


@pytest.mark.usefixtures("_single_threaded_verdict_persistence")
def test_payload_digest_reuses_its_persisted_verdict_until_bytes_move(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_VALIDATION_VERDICT_ROOT", str(tmp_path / "verdicts"))
    payload = tmp_path / "payload"
    (payload / "nested").mkdir(parents=True)
    big = payload / "nested" / "model.bin"
    big.write_bytes(b"x" * (1024 * 1024 + 7))  # at or above MINIMUM_BYTES: re-proven by stat identity
    (payload / "manifest.json").write_text("{}")
    first = worker.payload_digest(payload)
    real = byte_digests._consulted_sha256

    def refuse(path):
        raise AssertionError(f"re-hashed {path} although nothing moved")

    monkeypatch.setattr(byte_digests, "_consulted_sha256", refuse)
    assert worker.payload_digest(payload) == first
    monkeypatch.setattr(byte_digests, "_consulted_sha256", real)
    big.write_bytes(b"y" * (1024 * 1024 + 7))
    changed = worker.payload_digest(payload)
    assert changed != first
    (payload / "extra.txt").write_text("added")
    assert worker.payload_digest(payload) not in {first, changed}


@pytest.mark.usefixtures("_single_threaded_verdict_persistence")
def test_byte_digest_verdicts_depend_only_on_the_code_that_hashes(tmp_path, monkeypatch):
    """A change elsewhere in the package must not make a deploy hash the runtime again.

    Stored against the provisioning worker, these verdicts depended on 1,236 modules:
    the controls step of a deploy took 291-324 s when one had changed, 9.4 s otherwise.
    """
    root = tmp_path / "verdicts"
    monkeypatch.setenv("BLUEPRINT_VALIDATION_VERDICT_ROOT", str(root))
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "model.bin").write_bytes(b"x" * (1024 * 1024 + 7))
    (payload / "manifest.json").write_text("{}")
    asset = tmp_path / "robot.usd"
    asset.write_text("#usda 1.0\n")

    worker.payload_digest(payload)
    worker._asset({"path": str(asset), "digest": producer._sha256(asset)})

    code = {entry["name"]: {row["module"] for row in entry["code"]}
            for entry in (json.loads(path.read_text()) for path in root.glob("*.json"))}
    hashing = {
        "blueprint_pipeline.task_evaluation_controls_byte_digests",
        "blueprint_pipeline.validation_code_dependencies",
        "blueprint_pipeline.validation_file_digests",
        "blueprint_pipeline.validation_verdict_store",
    }
    assert code == {
        byte_digests.ASSET_DIGEST_VERDICT: hashing,
        byte_digests.PAYLOAD_DIGEST_VERDICT: hashing | {"blueprint_pipeline.decision_evidence_contracts"},
    }


def test_asset_digest_verdict_fails_closed_when_bytes_change(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_VALIDATION_VERDICT_ROOT", str(tmp_path / "verdicts"))
    asset = tmp_path / "robot.usd"
    asset.write_bytes(b"#usda 1.0\n" + b"0" * (1024 * 1024))
    row = {"path": str(asset), "digest": producer._sha256(asset)}
    assert worker._asset(row) == asset
    assert worker._asset(row) == asset
    asset.write_bytes(b"#usda 1.0\nchanged\n" + b"0" * (1024 * 1024))
    with pytest.raises(ValueError, match="asset_invalid"):
        worker._asset(row)


def test_catalog_with_an_unusable_binding_is_refused(tmp_path):
    good = dict(setup(tmp_path)["catalog"]["bindings"]["franka-droid"])
    good.pop("expected_production_commit")
    cleared = {**good, "robot_asset_usd": {"path": str(tmp_path / "gone.usd"),
                                           "digest": good["robot_asset_usd"]["digest"]}}
    content = worker._seal({"schema_version": worker.CONTENT_CATALOG_SCHEMA,
        "bindings": {"a": good, "b": cleared}}, "catalog_digest")
    with pytest.raises(ValueError, match="asset_invalid"):
        worker.resolve_robot_catalog(content, source_commit="b" * 40)
