"""Current owner task binding; no network, credentials, or model inference."""
import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from blueprint_pipeline import website_task_context as module
from blueprint_pipeline.decision_evidence_contracts import canonical_digest


def context(confirmed=True):
    value = {"schema_version": "website_site_task_context.v1", "request_id": "req1",
             "scene_id": "site-req1", "capture_id": "walkthrough-req1",
             "description": "Move the carton onto the pallet", "confirmed": confirmed,
             "confirmed_at": "2026-09-19T01:00:00Z" if confirmed else None,
             "operator_answers": {}, "unresolved": []}
    value["context_digest"] = canonical_digest(value, digest_field="context_digest")
    return value


def validate(value):
    return module.validate_website_task_context(value, request_id="req1",
                                                scene_id="site-req1", capture_id="walkthrough-req1")


def test_task_is_bound_to_exact_capture_and_confirmed_content():
    assert validate(context())["confirmed"] is True
    with pytest.raises(ValueError, match="not_confirmed"):
        validate(context(False))
    with pytest.raises(ValueError, match="identity_mismatch"):
        validate({**context(), "capture_id": "walkthrough-other"})
    with pytest.raises(ValueError, match="digest_mismatch"):
        validate({**context(), "description": "Move the unrelated chair"})


def test_task_family_is_open_and_bound_to_the_context_digest():
    value = {**context(), "task_family": "laundry_folding"}
    value["context_digest"] = canonical_digest(value, digest_field="context_digest")
    assert validate(value)["task_family"] == "laundry_folding"
    with pytest.raises(ValueError, match="digest_mismatch"):
        validate({**value, "task_family": "rigid_pick_place"})


@pytest.mark.parametrize("family", [None, "", "  ", [], 4])
def test_supplied_family_requires_text_without_restricting_its_kind(family):
    value = {**context(), "task_family": family}
    value["context_digest"] = canonical_digest(value, digest_field="context_digest")
    with pytest.raises(ValueError, match="family_invalid"):
        validate(value)






def test_consumes_actual_web_supplementary_context_and_keeps_independent_frames(monkeypatch):
    vector = json.loads((Path(__file__).parent / "fixtures/website-continuation-vector.json").read_text())
    value = vector["context"]
    calls = []
    monkeypatch.setattr(module, "website_webapp_request", lambda **kwargs: calls.append(kwargs) or value)
    loaded = module.load_current_website_task_context(request_id="req1", scene_id="site-req1", capture_id=value["capture_id"])
    assert loaded == value
    assert loaded["capture_binding"]["coordinate_frames_independent"] is True
    assert calls[0]["capture_id"] == value["capture_id"]


@pytest.mark.parametrize("fault", ["missing", "malformed_child", "changed_parent"])
def test_supplementary_context_requires_well_typed_authoritative_continuation(fault):
    value = deepcopy(json.loads((Path(__file__).parent / "fixtures/website-continuation-vector.json").read_text())["context"])
    if fault == "missing":
        value.pop("capture_binding")
    elif fault == "malformed_child":
        value["capture_binding"]["lineage"][0]["child"] = "unbound"
    else:
        value["capture_binding"]["lineage"][0]["parent"]["capture_id"] = "walkthrough-other"
    value["context_digest"] = canonical_digest(value, digest_field="context_digest")
    with pytest.raises(ValueError, match="continuation_invalid"):
        module.validate_website_task_context(value, request_id="req1", scene_id="site-req1", capture_id=value["capture_id"])


def test_refresh_reads_current_confirmation_with_signed_bounded_request(monkeypatch):
    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setattr(module, "load_pipeline_sync_token", lambda: "test-secret")
    calls = []

    def fetch(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(body=json.dumps(context()).encode())

    monkeypatch.setattr(module, "safe_request", fetch)
    value = module.load_current_website_task_context(request_id="req1", scene_id="site-req1", capture_id="walkthrough-req1")
    assert value["confirmed"] is True
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url.endswith("/api/internal/pipeline/creator-captures/walkthrough-req1/task-context")
    assert kwargs["headers"]["X-Blueprint-Pipeline-Signature"].startswith("sha256=")
    assert json.loads(kwargs["data"]) == {"request_id": "req1", "scene_id": "site-req1"}
    assert kwargs["timeout_seconds"] == 10


def test_missing_endpoint_cannot_reuse_stale_manifest_confirmation(monkeypatch):
    monkeypatch.delenv("PIPELINE_SYNC_WEBAPP_URL", raising=False)
    with pytest.raises(ValueError, match="webapp_url_missing"):
        module.load_current_website_task_context(request_id="req1", scene_id="site-req1", capture_id="walkthrough-req1")


@pytest.mark.parametrize("body,reason", [
    (b'{"code":"website_scene_preparation_budget_exhausted"}', "website_scene_preparation_budget_exhausted"),
    (b'{"code":"private token: secret"}', "unclassified"),
    (b'private token: secret', "unclassified"),
])
def test_control_refusals_are_typed_without_leaking_provider_bodies(monkeypatch, body, reason):
    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    monkeypatch.setattr(module, "load_pipeline_sync_token", lambda: "test-secret")
    calls = []
    def refuse(*args, **kwargs):
        calls.append(kwargs)
        raise HTTPError(args[0], 409, "request refused", {}, BytesIO(body))
    monkeypatch.setattr(module, "safe_request", refuse)
    with pytest.raises(ValueError) as error:
        module.website_webapp_request(capture_id="walkthrough-req1", operation="preparation-spend", payload={})
    assert str(error.value) == f"website_control_preparation-spend_http_409:{reason}"
    assert len(calls) == 1 and "secret" not in str(error.value)


def sponsorship():
    value = {"schema_version": "website_scene_sponsorship.v1", "sponsor": "blueprint",
        "request_id": "req1", "scene_id": "site-req1", "capture_id": "walkthrough-req1",
        "task_context_digest": context()["context_digest"],
        "preparation_max_total_spend_usd": 25, "upstream_max_spend_usd": 5,
        "max_total_spend_usd": 20, "expires_at_epoch": 2000,
        "consent": {"accepted_at_epoch": 1000}}
    value["authority_digest"] = canonical_digest(value, digest_field="authority_digest")
    return value












def test_a_marble_reservation_is_refused_before_any_request(monkeypatch):
    # Owner decision 2026-10-22: website captures never buy a Marble world.
    with pytest.raises(ValueError, match="control_operation_invalid"):
        module.website_webapp_request(capture_id="c", operation="visual-scene", payload={})
    monkeypatch.setattr(module, "website_webapp_request", lambda **_: pytest.fail("requested a reservation"))
    with pytest.raises(ValueError, match="provider_resource_mismatch"):
        module.reserve_website_preparation_spend(
            task_context=context(), binding_digest="sha256:" + "a" * 64, maximum_cost_usd=2.48,
            request_count=1, provider="world_labs", resource_class="provider_reconstruction_api")










@pytest.mark.parametrize("fault", [
    {"status": "already_reserved"}, {"status": "blocked"}, {"blockers": ["rights_missing"]},
    {"schema_version": "invalid"}, {"allocation_binding_digest": "sha256:" + "0" * 64},
    {"external_disclosure_allowed": False}, {"expires_at_epoch": 0},
])
def test_invalid_remote_admission_cannot_be_retained_as_restart_authority(monkeypatch, fault):
    task = context()
    command = dict(task_context_digest=task["context_digest"], allocation_binding_digest="sha256:" + "a" * 64,
                   maximum_cost_usd=.15, request_count=1, provider="world_labs_atlas",
                   resource_class="provider_reconstruction_api")
    value = {**command, "schema_version": "paid_lane_admission.v1", "status": "admitted", "blockers": [],
             "external_disclosure_allowed": True, "expires_at_epoch": 9_999_999_999, **fault}
    monkeypatch.setattr(module, "website_webapp_request", lambda **_: value)
    retained = []
    with pytest.raises((ValueError, RuntimeError)):
        module.reserve_website_preparation_spend(
            task_context=task, binding_digest=command["allocation_binding_digest"], maximum_cost_usd=.15,
            request_count=1, provider=command["provider"], resource_class=command["resource_class"],
            retain_admission=retained.append)
    assert retained == []




def test_the_signed_webapp_request_is_refused_without_its_url_or_token(monkeypatch, tmp_path):
    """Fail closed: nothing is sent, and nothing stands in for a missing endpoint or token."""
    from blueprint_pipeline.webapp_sync import PipelineSyncTokenError
    monkeypatch.setattr(module, "safe_request", lambda *a, **k: pytest.fail("sent a request without its credentials"))
    for name in ("PIPELINE_SYNC_TOKEN", "PIPELINE_SYNC_TOKEN_FILE", "PIPELINE_SYNC_WEBAPP_URL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="webapp_url_missing"):
        module.website_webapp_request(capture_id="walkthrough-req1", operation="task-context", payload={})
    monkeypatch.setenv("PIPELINE_SYNC_WEBAPP_URL", "https://tryblueprint.io/api/internal/pipeline/sync")
    with pytest.raises(PipelineSyncTokenError):
        module.website_webapp_request(capture_id="walkthrough-req1", operation="task-context", payload={})
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN_FILE", str(tmp_path / "absent"))
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_unavailable"):
        module.website_webapp_request(capture_id="walkthrough-req1", operation="task-context", payload={})
