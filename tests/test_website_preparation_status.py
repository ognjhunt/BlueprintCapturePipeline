# Covers (for impacted-test selection):
#   src/blueprint_pipeline/website_preparation_status.py
#   src/blueprint_pipeline/website_preparation_status_http.py
#   src/blueprint_pipeline/live_pipeline_intake_service.py
#   src/blueprint_pipeline/pubsub_handoff_listener.py
#   src/blueprint_pipeline/website_task_context.py
"""The v9 preparation status: what a job reads as, and that nothing but a verified job reads at all."""
import json
import types

import pytest
from fastapi.testclient import TestClient

from blueprint_pipeline import capture_original_owner_observer as observer
from blueprint_pipeline import live_pipeline_intake_service as service
from blueprint_pipeline import pubsub_handoff_listener as listener
from blueprint_pipeline import task_evaluation_scene_retirement_generations as generations
from blueprint_pipeline import website_preparation_status as status_reader
from blueprint_pipeline import website_task_context as context_reader
from blueprint_pipeline.common import write_json
from blueprint_pipeline.website_simulation_request import record_request
from tests.test_live_pipeline_intake_service import _signed_intake_headers
from tests.test_pubsub_handoff_listener import (
    BUCKET, CAPTURE, CONTEXT, PAYLOAD, PRODUCER_KEY, SCENE, _capture_root, seams,  # noqa: F401
    _local_disk_reservation_root,  # noqa: F401
)

def test_signed_status_refuses_unconfigured_server_root(tmp_path, monkeypatch):
    monkeypatch.setenv(service.INTAKE_CLIENT_SECRETS_ENV, json.dumps({"blueprint-webapp": "synthetic-secret"}))
    monkeypatch.setenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, "false")
    monkeypatch.setenv(service.INTAKE_NONCE_STORE_DIR_ENV, str(tmp_path / "nonces"))
    monkeypatch.setenv("BLUEPRINT_LIVE_PIPELINE_INTAKE_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_OUTPUT_PATH", str(tmp_path / "absent.json"))
    monkeypatch.delenv(service.INTAKE_CLIENT_ROOTS_ENV, raising=False)
    # An empty listener tree too: no host directory can answer for this capture.
    monkeypatch.setenv("BLUEPRINT_PUBSUB_HANDOFF_STORAGE_ROOT", str(tmp_path / "empty-handoffs"))
    body = json.dumps({"request_id": "synthetic-status", "scene_id": "site-synthetic-status",
                       "capture_id": "walkthrough-synthetic-status", "completion_marker_generation": "19",
                       "producer_delivery_key": "sha256:" + "a" * 64,
                       "source_payload_sha256": "b" * 64, "task_context_digest": "sha256:" + "c" * 64})
    response = TestClient(service.create_app()).post(
        "/api/live-pipeline/website-preparation-status", content=body,
        headers=_signed_intake_headers("synthetic-secret", body, nonce="status-root", client_id="blueprint-webapp"))
    assert response.status_code == 503
    assert response.json()["detail"] == "website_preparation_status_unavailable"


PAYLOAD_SHA = listener.payload_sha256(PAYLOAD)
SELECTORS = {"request_id": "1", "scene_id": SCENE, "capture_id": CAPTURE, "completion_marker_generation": "7",
             "producer_delivery_key": PRODUCER_KEY, "source_payload_sha256": PAYLOAD_SHA,
             "task_context_digest": CONTEXT["context_digest"]}


@pytest.fixture
def job(tmp_path, monkeypatch, seams):  # noqa: F811
    """A website job the intake finished: waiting for a company to ask for its simulation."""
    result = listener.process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker")
    assert result["status"] == "processed"
    root = _capture_root(tmp_path)
    delivery = root / "birth_delivery.json"
    write_json(delivery, {"source_finalize": PAYLOAD["source_finalize"],
                          "producer_delivery": {"delivery_key": PRODUCER_KEY}})
    birth = {"request_id": "1", "scene_id": SCENE, "capture_id": CAPTURE, "delivery_key": PRODUCER_KEY,
             "birth_delivery_raw_ref": {"path": str(delivery)}, "capture_observation_purpose": "scene_preparation",
             "capture_owner_user_id": "owner-1", "raw_video": {"generation": "1", "object_name": "raw/v.mp4"}}
    owner = {"capture_owner": {"user_id": "owner-1"}, "producer_delivery": {
        "delivery_key": PRODUCER_KEY, "raw_video": {"generation": "1", "object_name": "raw/v.mp4"}}}
    monkeypatch.setattr(generations, "capture_birth_source_projection", lambda *a, **k: dict(birth))
    monkeypatch.setattr(observer, "load_original_owner_observation", lambda **k: dict(owner))
    # the delivery record must equal the owner's producer delivery
    write_json(delivery, {"source_finalize": PAYLOAD["source_finalize"], "producer_delivery": owner["producer_delivery"]})
    monkeypatch.setattr(context_reader, "validate_website_task_context", lambda value, **k: dict(value))
    monkeypatch.setattr(context_reader, "load_current_website_task_context", lambda **k: dict(CONTEXT))
    selectors = {**SELECTORS}
    ledger = json.loads((root / "pipeline_job_ledger.json").read_text())
    selectors["source_payload_sha256"] = ledger["source_payload_sha256"]
    return types.SimpleNamespace(root=root, selectors=selectors, storage=tmp_path)


def test_a_job_that_waits_reads_awaiting_inputs_with_every_v9_key(job):
    status = status_reader.read_preparation_status(capture_root=job.root, selectors=job.selectors)

    assert status["schema_version"] == "website_preparation_status.v9"
    assert (status["state"], status["code"]) == ("awaiting_inputs", "preparation_inputs_pending")
    assert status["outcome"]["reason"] == "awaiting_simulation_request"
    assert status["outcome"]["category"] == "held"
    for key in ("question", "robot_fit", "robot_fit_precheck", "packet_facts", "terminal_reason"):
        assert status[key] is None
    assert status["status_digest"].startswith("sha256:")
    assert status["correlation_id"].startswith("sha256:") or status["correlation_id"]


def test_a_recorded_request_reads_preparing(job):
    body = {"request_id": "1", "scene_id": SCENE, "request_digest": "sha256:" + "f" * 64,
            "source": "company", "requested_at_epoch": 1}
    assert record_request(capture_id=CAPTURE, body=body, storage_root=job.storage) == "recorded"
    status = status_reader.read_preparation_status(capture_root=job.root, selectors=job.selectors)
    assert (status["state"], status["outcome"]) == ("preparing", None)


def test_a_changed_task_context_is_unavailable(job, monkeypatch):
    monkeypatch.setattr(context_reader, "load_current_website_task_context",
                        lambda **k: {**CONTEXT, "context_digest": "sha256:" + "9" * 64})
    with pytest.raises(status_reader.PreparationStatusUnavailable):
        status_reader.read_preparation_status(capture_root=job.root, selectors=job.selectors)


def test_revoked_consent_is_unavailable(job, monkeypatch):
    import blueprint_pipeline.consent_takedown as takedown
    monkeypatch.setattr(takedown, "read_consent_state", lambda root: {"state": "revoked"})
    with pytest.raises(status_reader.PreparationStatusUnavailable):
        status_reader.read_preparation_status(capture_root=job.root, selectors=job.selectors)


def test_selectors_naming_another_delivery_are_unavailable(job):
    other = {**job.selectors, "producer_delivery_key": "sha256:" + "0" * 64}
    with pytest.raises(status_reader.PreparationStatusUnavailable):
        status_reader.read_preparation_status(capture_root=job.root, selectors=other)


def test_a_failed_attempt_reads_failed_retryable(job):
    path = job.root / "pipeline_job_ledger.json"
    ledger = json.loads(path.read_text())
    write_json(path, {**ledger, "status": "failed_retryable"})
    # the ledger's output commit is only required for a completed job
    status = status_reader.read_preparation_status(capture_root=job.root, selectors=job.selectors)
    assert status["state"] == "failed_retryable" and status["code"] == "preparation_retryable_failure"


def test_selectors_must_be_exact():
    assert status_reader.validate_selectors(dict(SELECTORS)) == SELECTORS
    for bad in ({**SELECTORS, "extra": "x"}, {**SELECTORS, "scene_id": "site-2"},
                {**SELECTORS, "completion_marker_generation": "0"},
                {**SELECTORS, "source_payload_sha256": "short"},
                {key: value for key, value in SELECTORS.items() if key != "request_id"}, []):
        with pytest.raises(status_reader.PreparationStatusUnavailable):
            status_reader.validate_selectors(bad)


def test_only_version_9_is_served():
    assert status_reader.requested_status_version("9") == status_reader.STATUS_VERSION
    for value in (None, "8", "10", ""):
        with pytest.raises(status_reader.PreparationStatusUnavailable) as caught:
            status_reader.requested_status_version(value)
        assert caught.value.reason == "website_preparation_status_version_unsupported"


def test_an_acceptance_must_echo_the_selectors_and_the_digest():
    digest = "sha256:" + "a" * 64
    good = {**SELECTORS, "schema_version": status_reader.ACCEPTANCE_VERSION, "accepted": True,
            "status_digest": digest, "state": "awaiting_inputs", "native_execution_complete": False,
            "correlation_id": "bp-prep-" + "a" * 16}
    assert status_reader.validate_acceptance(good, SELECTORS)["accepted"] is True
    for bad in ({**good, "accepted": False}, {**good, "native_execution_complete": True},
                {**good, "correlation_id": "bp-prep-x"}, {**good, "state": "unknown"},
                {**good, "request_id": "2"}):
        with pytest.raises(status_reader.PreparationStatusUnavailable):
            status_reader.validate_acceptance(bad, SELECTORS)


def test_a_finished_job_retains_one_wakeup_naming_selectors_only(job):
    status_reader.retain_preparation_wakeup(job.root)
    delivery = json.loads((job.root / status_reader.DELIVERY_FILE).read_text())
    assert delivery["state"] == "pending" and delivery["selectors"] == job.selectors
    assert delivery["simulation_requested"] is False
    status_reader.retain_preparation_wakeup(job.root)  # unchanged job: the same record stands
    assert json.loads((job.root / status_reader.DELIVERY_FILE).read_text()) == delivery
