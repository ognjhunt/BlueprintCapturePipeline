"""Original owner reads never turn a delivered marker into local birth authority."""

import json
import time
from pathlib import Path

import pytest

from blueprint_pipeline.decision_evidence_contracts import cross_runtime_canonical_digest


def observation():
    request_id = "req-1"
    prefix = "scenes/site-req-1/captures/walkthrough-req-1"
    value = {
        "schema_version": "website_capture_owner_observation.v1",
        "request_id": request_id,
        "scene_id": "site-req-1",
        "capture_id": "walkthrough-req-1",
        "bucket": "capture-bucket",
        "raw_prefix_uri": f"gs://capture-bucket/{prefix}/raw",
        "capture_owner": {"user_id": "owner-1", "basis": "inboundRequests.account_owner_uid"},
        "source_document": {"collection": "inboundRequests", "document_id": request_id,
                            "update_time": {"seconds": 1700000000, "nanoseconds": 1}},
        "ownership_record": {"claimed_at_iso": None},
        "consent_attestation": {"granted": True, "statement_version": "2026-09-18.v1",
                                "recorded_at_iso": "2026-09-28T00:00:00Z"},
        "capture_rights": {"derived_scene_generation_allowed": True,
                           "data_licensing_allowed": False,
                           "capture_contributor_payout_eligible": False,
                           "consent_status": "granted", "consent_revoked": False,
                           "consent_scope": ["derived_scene_generation", "robot_evaluation"],
                           "statement_version": "2026-09-18.v1",
                           "recorded_at_iso": "2026-09-28T00:00:00Z"},
        "completion_marker": {"object_name": f"{prefix}/raw/capture_upload_complete.json",
                              "generation": "17000000000000000001", "size_bytes": 30,
                              "sha256": "sha256:" + "a" * 64},
        "producer_delivery": {"kind": "website_browser_capture_delivery",
                              "delivery_key": "sha256:" + "b" * 64,
                              "server_record": {"object_name": f"{prefix}/upload/producer_deliveries/browser-video-17000000000000000000.json",
                                                "generation": "17000000000000000002", "size_bytes": 500,
                                                "sha256": "sha256:" + "c" * 64},
                              "raw_video": {"object_name": f"{prefix}/raw/walkthrough.mov",
                                            "generation": "17000000000000000000", "size_bytes": 9,
                                            "crc32c": "AAAAAA=="}},
        "observed_at_epoch": int(time.time()),
        "valid_until_epoch": int(time.time()) + 60,
    }
    value["source_projection_digest"] = cross_runtime_canonical_digest({
        key: value[key] for key in ("request_id", "scene_id", "capture_id", "bucket",
                                    "raw_prefix_uri", "capture_owner", "ownership_record",
                                    "consent_attestation", "capture_rights", "completion_marker",
                                    "producer_delivery")})
    value["observation_digest"] = cross_runtime_canonical_digest(value)
    return value


def test_observer_refuses_wrong_generation_and_rights():
    from blueprint_pipeline.capture_original_owner_observer import validate_observation

    value = observation()
    assert validate_observation(value, bucket="capture-bucket", scene_id="site-req-1",
                                capture_id="walkthrough-req-1",
                                marker_generation="17000000000000000001") == value
    with pytest.raises(ValueError):
        validate_observation(value, bucket="capture-bucket", scene_id="site-req-1",
                             capture_id="walkthrough-req-1", marker_generation="17000000000000000002")
    value["capture_rights"]["consent_revoked"] = True
    value["observation_digest"] = cross_runtime_canonical_digest(value, digest_field="observation_digest")
    with pytest.raises(ValueError):
        validate_observation(value, bucket="capture-bucket", scene_id="site-req-1",
                             capture_id="walkthrough-req-1", marker_generation="17000000000000000001")


_SAME = object()


def attested_under(attested, rights=_SAME):
    """The fixture, resealed as if the site attested `attested` (rights recorded under `rights`)."""
    from blueprint_pipeline.capture_original_owner_observer import _SOURCE_KEYS

    value = observation()
    value["consent_attestation"]["statement_version"] = attested
    value["capture_rights"]["statement_version"] = attested if rights is _SAME else rights
    value["source_projection_digest"] = cross_runtime_canonical_digest({key: value[key] for key in _SOURCE_KEYS})
    value["observation_digest"] = cross_runtime_canonical_digest(value, digest_field="observation_digest")
    return value


def validate_original(value):
    from blueprint_pipeline.capture_original_owner_observer import validate_observation

    return validate_observation(value, bucket="capture-bucket", scene_id="site-req-1",
                                capture_id="walkthrough-req-1", marker_generation="17000000000000000001")


def test_recording_rights_statement_versions_are_a_closed_set():
    from blueprint_pipeline.capture_original_owner_observer import RECORDING_RIGHTS_STATEMENT_VERSIONS

    # WebApp `client/src/lib/recordingRightsStatement.ts` names the first three; v4 (2026-11-12) is the statement that
    # shares a job with approved deployment companies, accepted here before the website records it. An internal
    # test job's grant is accepted only with its marker (tests/test_internal_test_jobs.py).
    assert RECORDING_RIGHTS_STATEMENT_VERSIONS == frozenset({"2026-09-18.v1", "2026-11-02.v2", "2026-11-11.v3",
                                                             "2026-11-12.v4", "2026-11-23.v6", "2026-11-30.v8",
                                                             "internal_test.v1"})


def test_every_sharing_statement_version_is_an_accepted_recording_statement():
    # One list: a new sharing version is added in `sharing_statement` and accepted here from there.
    from blueprint_pipeline.capture_original_owner_observer import RECORDING_RIGHTS_STATEMENT_VERSIONS
    from blueprint_pipeline.sharing_statement import SHARING_STATEMENT_VERSIONS

    assert SHARING_STATEMENT_VERSIONS and set(SHARING_STATEMENT_VERSIONS) <= RECORDING_RIGHTS_STATEMENT_VERSIONS
    for version in SHARING_STATEMENT_VERSIONS:
        value = attested_under(version)
        assert validate_original(value) == value


@pytest.mark.parametrize("version", ["2026-09-18.v1", "2026-11-02.v2", "2026-11-11.v3", "2026-11-12.v4",
                                     "2026-11-23.v6", "2026-11-30.v8"])
def test_owner_observation_admits_each_recording_statement_a_site_can_attest(version):
    # v1 and v2 records stay valid; v3 is the short sentence on the start form.
    value = attested_under(version)
    assert validate_original(value) == value


@pytest.mark.parametrize("version", [
    "2026-11-02.v3", "2026-11-11.v4", "2026-11-11.V3", "2026-11-12.V4", "2026-11-12.v5", "2026-11-23.v5", "2026-11-23.V6",
    "2026-11-12.v6", "2026-11-23.v7", "2026-09-18.v2", "2026-11-02.V2", " 2026-11-02.v2",
    "2026-11-02.v2 ", "",
    None, 2, ["2026-11-02.v2"], {"version": "2026-11-02.v2"},
])
def test_owner_observation_refuses_a_recording_statement_outside_the_closed_set(version):
    from blueprint_pipeline.capture_original_owner_observer import CaptureOwnerObservationError

    with pytest.raises(CaptureOwnerObservationError, match="^capture_owner_attestation_invalid$"):
        validate_original(attested_under(version))


@pytest.mark.parametrize("attested,rights", [
    ("2026-09-18.v1", "2026-11-02.v2"), ("2026-11-02.v2", "2026-09-18.v1"), ("2026-11-02.v2", None),
    ("2026-11-11.v3", "2026-11-02.v2"), ("2026-11-11.v3", None), ("2026-11-12.v4", "2026-11-11.v3"),
    ("2026-11-23.v6", "2026-11-12.v4"), ("2026-11-12.v4", "2026-11-23.v6"),
])
def test_owner_observation_refuses_rights_recorded_under_another_statement(attested, rights):
    from blueprint_pipeline.capture_original_owner_observer import CaptureOwnerObservationError

    with pytest.raises(CaptureOwnerObservationError, match="^capture_owner_rights_not_admitted$"):
        validate_original(attested_under(attested, rights))


def test_signed_owner_read_admits_a_v2_attestation(monkeypatch):
    from types import SimpleNamespace
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    body = json.dumps(attested_under("2026-11-02.v2")).encode()
    monkeypatch.setattr(observer, "safe_request", lambda *_args, **_kwargs: SimpleNamespace(status=200, body=body))
    got = observer.load_original_owner_observation(
        bucket="capture-bucket", scene_id="site-req-1", capture_id="walkthrough-req-1",
        marker_generation="17000000000000000001")
    assert got["consent_attestation"]["statement_version"] == "2026-11-02.v2"
    assert got["capture_rights"]["statement_version"] == "2026-11-02.v2"


@pytest.mark.parametrize("purpose", [None, "scene_preparation"])
@pytest.mark.parametrize("error_kind", ["typed", "generic", "unsafe_typed"])
def test_selected_delivery_refuses_before_lease_when_owner_api_missing(tmp_path: Path, monkeypatch, purpose, error_kind):
    from blueprint_pipeline import pubsub_handoff_listener as listener
    from blueprint_pipeline import capture_original_owner_observer as observer

    calls = []

    def unavailable(**_kwargs):
        calls.append(_kwargs)
        if error_kind == "typed":
            raise observer.CaptureOwnerObservationError("capture_owner_purpose_mismatch")
        if error_kind == "unsafe_typed":
            raise observer.CaptureOwnerObservationError("private response token=secret")
        raise ValueError("private response token=secret")

    monkeypatch.setattr(observer, "load_original_owner_observation", unavailable)
    payload = {"bucket": "capture-bucket", "scene_id": "site-req-1",
               "capture_id": "walkthrough-req-1",
               "raw_prefix_uri": "gs://capture-bucket/scenes/site-req-1/captures/walkthrough-req-1/raw",
               "source_finalize": {"bucket": "capture-bucket",
                                   "object_name": "scenes/site-req-1/captures/walkthrough-req-1/raw/capture_upload_complete.json",
                                   "generation": "17000000000000000001", "event_id": "evt-1",
                                   "event_source": "storage"}}
    result = listener.process_handoff_payload(payload, storage_root=tmp_path, provider="openai",
                                               run_e2e=lambda **_: pytest.fail("ran"),
                                               expected_preparation_purpose=purpose)
    assert result["queue_disposition"] == "retryable"
    assert result["owner_observation_reason"] == ("capture_owner_purpose_mismatch" if error_kind == "typed"
                                                   else "capture_owner_response_unavailable")
    assert "secret" not in json.dumps(result)
    if error_kind == "typed":
        # A typed refusal is its own cause.
        assert "owner_observation_error" not in result and "private" not in json.dumps(result)
    else:
        # The generic code keeps the failure's type and a redacted, trimmed message.
        assert result["owner_observation_error"] == {
            "type": ("blueprint_pipeline.capture_original_owner_observer.CaptureOwnerObservationError"
                     if error_kind == "unsafe_typed" else "builtins.ValueError"),
            "message": "private response token=<redacted>"}
    assert calls[0].get("expected_purpose") == purpose
    assert not (tmp_path / "capture-bucket" / "scenes" / "site-req-1" / "captures" /
                "walkthrough-req-1").exists()


@pytest.mark.parametrize("purpose", [None, "scene_preparation"])
def test_native_signed_owner_read_admits_unclaimed_capture_only_in_preparation_scope(tmp_path, monkeypatch, purpose):
    from types import SimpleNamespace
    from blueprint_pipeline import pubsub_handoff_listener as listener
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    calls = []

    def respond(_url, **kwargs):
        command = json.loads(kwargs["data"])
        calls.append(command)
        value = observation()
        value["capture_owner"] = None
        if command.get("purpose"):
            value["purpose"] = command["purpose"]
        value["source_projection_digest"] = cross_runtime_canonical_digest({
            key: value[key] for key in (*observer._SOURCE_KEYS, *(("purpose",) if "purpose" in value else ()))})
        value["observation_digest"] = cross_runtime_canonical_digest(value, digest_field="observation_digest")
        return SimpleNamespace(status=200, body=json.dumps(value).encode())

    monkeypatch.setattr(observer, "safe_request", respond)
    payload = {"bucket": "capture-bucket", "scene_id": "site-req-1", "capture_id": "walkthrough-req-1",
               "raw_prefix_uri": "gs://capture-bucket/scenes/site-req-1/captures/walkthrough-req-1/raw",
               "source_finalize": {"bucket": "capture-bucket",
                                   "object_name": "scenes/site-req-1/captures/walkthrough-req-1/raw/capture_upload_complete.json",
                                   "generation": "17000000000000000001", "event_id": "evt-1", "event_source": "storage"}}
    result = listener.process_handoff_payload(payload, storage_root=tmp_path, provider="openai",
        expected_preparation_purpose=purpose, run_e2e=lambda **_: pytest.fail("ran"))
    assert calls[0].get("purpose") == purpose
    # The plain read refuses an unclaimed owner; the listener then reads in preparation scope.
    assert [call.get("purpose") for call in calls[1:2]] == (["scene_preparation"] if purpose is None else [])
    assert result["status"] == "capture_original_birth_unavailable_retryable"
    assert not (tmp_path / "capture-bucket").exists()


def test_native_owner_read_never_moves_a_claimed_capture_into_preparation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from blueprint_pipeline import pubsub_handoff_listener as listener
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    calls = []

    def respond(_url, **kwargs):
        command = json.loads(kwargs["data"])
        calls.append(command)
        if not command.get("purpose"):
            return SimpleNamespace(status=503, body=b"{}")
        value = observation()  # claimed owner-1
        value["purpose"] = command["purpose"]
        value["source_projection_digest"] = cross_runtime_canonical_digest({
            key: value[key] for key in (*observer._SOURCE_KEYS, "purpose")})
        value["observation_digest"] = cross_runtime_canonical_digest(value, digest_field="observation_digest")
        return SimpleNamespace(status=200, body=json.dumps(value).encode())

    monkeypatch.setattr(observer, "safe_request", respond)
    payload = {"bucket": "capture-bucket", "scene_id": "site-req-1", "capture_id": "walkthrough-req-1",
               "raw_prefix_uri": "gs://capture-bucket/scenes/site-req-1/captures/walkthrough-req-1/raw",
               "source_finalize": {"bucket": "capture-bucket",
                                   "object_name": "scenes/site-req-1/captures/walkthrough-req-1/raw/capture_upload_complete.json",
                                   "generation": "17000000000000000001", "event_id": "evt-1", "event_source": "storage"}}
    result = listener.process_handoff_payload(payload, storage_root=tmp_path, provider="openai",
                                              run_e2e=lambda **_: pytest.fail("ran"))
    assert [call.get("purpose") for call in calls] == [None, "scene_preparation"]
    assert result["status"] == "capture_owner_observation_unavailable_retryable"
    assert result["owner_observation_reason"] == "capture_owner_response_unavailable"
    assert not (tmp_path / "capture-bucket").exists()


@pytest.mark.parametrize("status,reason,error", [
    (429, "capture_owner_response_rate_limited", None),
    (503, "capture_owner_response_unavailable",
     {"type": "urllib.error.HTTPError", "message": "HTTP Error 503: Service Unavailable"}),
])
def test_owner_read_names_the_shared_rate_limit_and_keeps_an_outage_cause(tmp_path, monkeypatch, caplog,
                                                                          status, reason, error):
    import io
    from urllib.error import HTTPError
    from blueprint_pipeline import pubsub_handoff_listener as listener
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")

    def respond(url, **_kwargs):
        # The WebApp's shared Pipeline sync limiter answers 429 with a typed body.
        raise HTTPError(url + "?token=fixture-secret", status,
                        "Too Many Requests" if status == 429 else "Service Unavailable", {},
                        io.BytesIO(b'{"code":"pipeline_sync_rate_limited"}'))

    monkeypatch.setattr(observer, "safe_request", respond)
    with pytest.raises(observer.CaptureOwnerObservationError) as refused:
        observer.load_original_owner_observation(bucket="capture-bucket", scene_id="site-req-1",
                                                 capture_id="walkthrough-req-1",
                                                 marker_generation="17000000000000000001")
    assert str(refused.value) == reason and isinstance(refused.value.__cause__, HTTPError)
    payload = {"bucket": "capture-bucket", "scene_id": "site-req-1", "capture_id": "walkthrough-req-1",
               "raw_prefix_uri": "gs://capture-bucket/scenes/site-req-1/captures/walkthrough-req-1/raw",
               "source_finalize": {"bucket": "capture-bucket",
                                   "object_name": "scenes/site-req-1/captures/walkthrough-req-1/raw/capture_upload_complete.json",
                                   "generation": "17000000000000000001", "event_id": "evt-1", "event_source": "storage"}}
    with caplog.at_level("WARNING"):
        result = listener.process_handoff_payload(payload, storage_root=tmp_path, provider="openai",
                                                  expected_preparation_purpose="scene_preparation",
                                                  run_e2e=lambda **_: pytest.fail("ran"))
    assert result["status"] == "capture_owner_observation_unavailable_retryable"
    assert result["blockers"] == ["capture_owner_observation_unavailable"]
    assert result["owner_observation_reason"] == reason
    assert result.get("owner_observation_error") == error
    assert "fixture-secret" not in json.dumps(result)
    [record] = [row for row in caplog.records
                if row.getMessage() == "pubsub_handoff.capture_owner_observation_unavailable"]
    assert record.owner_observation_reason == reason
    assert getattr(record, "owner_observation_error", None) == error
    # A 429 the response itself reports (not raised) is named the same way.
    from types import SimpleNamespace
    monkeypatch.setattr(observer, "safe_request", lambda *_a, **_k: SimpleNamespace(status=429, body=b"{}"))
    with pytest.raises(observer.CaptureOwnerObservationError, match="^capture_owner_response_rate_limited$"):
        observer.load_original_owner_observation(bucket="capture-bucket", scene_id="site-req-1",
                                                 capture_id="walkthrough-req-1",
                                                 marker_generation="17000000000000000001")


def test_signed_read_keeps_exact_generation_and_response_bound(monkeypatch):
    from types import SimpleNamespace
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    calls = []

    def respond(url, **kwargs):
        calls.append((url, kwargs))
        body = json.loads(kwargs["data"])
        assert body == {"request_id": "req-1", "scene_id": "site-req-1",
                        "completion_marker_generation": "17000000000000000001",
                        "remaining_timeout_ms": 4321}
        assert kwargs["headers"]["X-Blueprint-Pipeline-Signature"].startswith("sha256=")
        return SimpleNamespace(status=200, body=json.dumps(observation()).encode())

    monkeypatch.setattr(observer, "safe_request", respond)
    got = observer.load_original_owner_observation(
        bucket="capture-bucket", scene_id="site-req-1", capture_id="walkthrough-req-1",
        marker_generation="17000000000000000001", remaining_timeout_ms=4321)
    assert got["capture_owner"]["user_id"] == "owner-1"
    assert calls[0][0].endswith("/creator-captures/walkthrough-req-1/capture-owner")
    assert calls[0][1]["max_response_bytes"] == 65536
    assert calls[0][1]["timeout_seconds"] == 4.321
    observed, size = observer.load_original_owner_observation(
        bucket="capture-bucket", scene_id="site-req-1", capture_id="walkthrough-req-1",
        marker_generation="17000000000000000001", remaining_timeout_ms=4321,
        include_response_bytes=True)
    assert observed == got and size == len(json.dumps(observation()).encode())

    monkeypatch.setattr(observer, "safe_request", lambda *_args, **_kwargs: SimpleNamespace(
        status=200, body=b"{" + b" " * 65536 + b"}"))
    with pytest.raises(observer.CaptureOwnerObservationError):
        observer.load_original_owner_observation(
            bucket="capture-bucket", scene_id="site-req-1", capture_id="walkthrough-req-1",
            marker_generation="17000000000000000001")


def test_signed_read_rejects_duplicate_keys_even_when_outer_digest_is_valid(monkeypatch):
    from types import SimpleNamespace
    from blueprint_pipeline import capture_original_owner_observer as observer

    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    raw = json.dumps(observation()).encode().replace(
        b'"capture_owner":', b'"capture_owner":{"user_id":"forged"},"capture_owner":', 1)
    monkeypatch.setattr(observer, "safe_request", lambda *_args, **_kwargs: SimpleNamespace(status=200, body=raw))
    with pytest.raises(observer.CaptureOwnerObservationError, match="capture_owner_response_duplicate_key"):
        observer.load_original_owner_observation(
            bucket="capture-bucket", scene_id="site-req-1", capture_id="walkthrough-req-1",
            marker_generation="17000000000000000001")


def test_valid_observation_still_cannot_enter_legacy_birth_or_direct_stage(tmp_path, monkeypatch):
    from blueprint_pipeline import pubsub_handoff_listener as listener
    from blueprint_pipeline import capture_original_owner_observer as observer
    from blueprint_pipeline.common import PipelineError

    monkeypatch.setattr(observer, "load_original_owner_observation", lambda **_: observation())
    payload = {"bucket": "capture-bucket", "scene_id": "site-req-1",
               "capture_id": "walkthrough-req-1",
               "raw_prefix_uri": "gs://capture-bucket/scenes/site-req-1/captures/walkthrough-req-1/raw",
               "source_finalize": {"bucket": "capture-bucket",
                                   "object_name": "scenes/site-req-1/captures/walkthrough-req-1/raw/capture_upload_complete.json",
                                   "generation": "17000000000000000001", "event_id": "evt-1",
                                   "event_source": "storage"}}
    result = listener.process_handoff_payload(payload, storage_root=tmp_path, provider="openai",
                                               run_e2e=lambda **_: pytest.fail("ran"))
    assert result["status"] == "capture_original_birth_unavailable_retryable"
    handoff = listener.parse_handoff_payload(payload)
    with pytest.raises(PipelineError, match="capture_original_birth_unavailable"):
        listener.stage_handoff_capture(handoff, storage_root=tmp_path)
    assert not (tmp_path / "capture-bucket" / "scenes" / "site-req-1" / "captures" /
                "walkthrough-req-1").exists()


def supplemental_observation():
    value = observation()
    original = value["capture_id"]
    child_id = "supplement-" + "d" * 40
    # Every produced object moves together; no original artifact is overwritten.
    def replace(item):
        if isinstance(item, str):
            return item.replace(original, child_id)
        if isinstance(item, dict):
            return {key: replace(child) for key, child in item.items()}
        return item
    value = replace(value)
    value["capture_owner"]["basis"] = "inboundRequests.capture_owner_uid"
    def source(capture, digest):
        return {"capture_id": capture, "raw_bundle_digest": digest,
                "raw_manifest_uri": f"gs://capture-bucket/scenes/site-req-1/captures/{capture}/raw/manifest.json",
                "upload_completion_digest": value["completion_marker"]["sha256"],
                "verification_status": "pending_pipeline_storage_readback",
                "completion_generation": value["completion_marker"]["generation"],
                "completion_record_generation": value["producer_delivery"]["server_record"]["generation"],
                "manifest_generation": "17000000000000000003"}
    child = source(child_id, value["producer_delivery"]["delivery_key"])
    parent = source(original, "sha256:" + "e" * 64)
    value["capture_binding"] = {"schema_version": "website_capture_continuation.v1",
        "original_capture_id": original, "capture_id": child_id, "coordinate_frames_independent": True,
        "lineage": [{"child": child, "parent": parent, "supplement": {
            "parent_capture_id": original, "parent_bundle_digest": parent["raw_bundle_digest"],
            "parent_manifest_uri": parent["raw_manifest_uri"], "coverage_digest": "f" * 64}}]}
    return seal_supplemental_observation(value)


def seal_supplemental_observation(value):
    from blueprint_pipeline.capture_original_owner_observer import _SOURCE_KEYS
    value["source_projection_digest"] = cross_runtime_canonical_digest({key: value[key] for key in
        (*_SOURCE_KEYS, "capture_binding")})
    value["observation_digest"] = cross_runtime_canonical_digest(value, digest_field="observation_digest")
    return value


def test_supplemental_owner_observation_retains_same_job_lineage_and_new_source():
    from blueprint_pipeline.capture_original_owner_observer import validate_observation
    value = supplemental_observation()
    assert validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
        capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"]) == value


@pytest.mark.parametrize("fault", ["missing", "cross_job", "wrong_marker", "wrong_source", "changed_parent", "cycle"])
def test_supplemental_owner_observer_refuses_unbound_lineage_even_with_resealed_envelope(fault):
    from blueprint_pipeline.capture_original_owner_observer import validate_observation
    value = supplemental_observation()
    row = value["capture_binding"]["lineage"][0]
    if fault == "cross_job":
        row["parent"]["capture_id"] = "walkthrough-other"
    if fault == "wrong_marker":
        row["child"]["upload_completion_digest"] = "sha256:" + "0" * 64
    if fault == "wrong_source":
        row["child"]["raw_bundle_digest"] = "sha256:" + "0" * 64
    if fault == "changed_parent":
        row["parent"]["raw_bundle_digest"] = "sha256:" + "0" * 64
    if fault == "cycle":
        row["parent"] = dict(row["child"])
    seal_supplemental_observation(value)
    if fault == "missing":
        value.pop("capture_binding")
    with pytest.raises(ValueError):
        validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
            capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"])


def test_supplement_owner_read_derives_request_from_scene_and_requires_signed_binding(monkeypatch):
    from types import SimpleNamespace
    from blueprint_pipeline import capture_original_owner_observer as observer
    value = supplemental_observation()
    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "fixture-secret")
    calls = []
    def respond(url, **kwargs):
        calls.append(json.loads(kwargs["data"]))
        return SimpleNamespace(status=200, body=json.dumps(value).encode())
    monkeypatch.setattr(observer, "safe_request", respond)
    assert observer.load_original_owner_observation(bucket="capture-bucket", scene_id=value["scene_id"],
        capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"]) == value
    assert calls[0]["request_id"] == "req-1"


def test_repair_keeps_unprocessed_original_as_history_without_inventing_completion():
    from blueprint_pipeline.capture_original_owner_observer import validate_observation
    value = supplemental_observation()
    parent = value["capture_binding"]["lineage"][0]["parent"]
    parent.update(source_state="retained_unprocessed", upload_completion_digest=None,
                  completion_generation=None, completion_record_generation=None, manifest_generation=None)
    seal_supplemental_observation(value)
    assert validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
        capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"]) == value
    # The current source must still have completed producer/marker proof.
    value["capture_binding"]["lineage"][0]["child"].update(source_state="retained_unprocessed", completion_generation=None)
    seal_supplemental_observation(value)
    with pytest.raises(ValueError):
        validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
            capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"])


def test_supplement_chain_cannot_stitch_different_intermediate_source_revisions():
    from copy import deepcopy
    from blueprint_pipeline.capture_original_owner_observer import validate_observation
    value = supplemental_observation()
    first = value["capture_binding"]["lineage"][0]
    original_parent = deepcopy(first["parent"])
    intermediate_id = "supplement-" + "1" * 40
    intermediate = deepcopy(original_parent)
    intermediate.update(capture_id=intermediate_id,
        raw_manifest_uri=f"gs://capture-bucket/scenes/site-req-1/captures/{intermediate_id}/raw/manifest.json")
    first["parent"] = intermediate
    first["supplement"].update(parent_capture_id=intermediate_id,
        parent_manifest_uri=intermediate["raw_manifest_uri"])
    second = {"child": deepcopy(intermediate), "parent": original_parent,
              "supplement": {"parent_capture_id": original_parent["capture_id"],
                "parent_bundle_digest": original_parent["raw_bundle_digest"],
                "parent_manifest_uri": original_parent["raw_manifest_uri"], "coverage_digest": "2" * 64}}
    value["capture_binding"]["lineage"].append(second)
    seal_supplemental_observation(value)
    assert validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
        capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"]) == value
    second["child"]["manifest_generation"] = "999"
    seal_supplemental_observation(value)
    with pytest.raises(ValueError):
        validate_observation(value, bucket="capture-bucket", scene_id=value["scene_id"],
            capture_id=value["capture_id"], marker_generation=value["completion_marker"]["generation"])
