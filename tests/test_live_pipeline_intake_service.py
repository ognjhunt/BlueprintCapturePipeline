from __future__ import annotations

import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from blueprint_pipeline import live_pipeline_intake_service as service
from blueprint_pipeline.live_pipeline_intake_service import (
    CONTROL_PLANE_OUTPUT_PATH_ENV,
    INTAKE_TOKEN_ENV,
    create_app,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@pytest.fixture(autouse=True)
def _allow_legacy_bearer_for_existing_intake_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "BLUEPRINT_CAPTURE_SUPERVISOR_AGENT_MODEL",
        "BLUEPRINT_CAPTURE_SUPERVISOR_ALLOW_LIVE_AGENTS_SDK",
        "BLUEPRINT_CAPTURE_SUPERVISOR_INFERENCE_BUDGET_USD",
        "BLUEPRINT_ALLOW_LIVE_AGENTS_SDK_OPERATORS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, "true")
    monkeypatch.setenv(
        service.INTAKE_NONCE_STORE_DIR_ENV,
        str(tmp_path / "shared-nonce-store"),
    )
    service._INTAKE_NONCE_CACHE.clear()


ROUTE = "/api/live-pipeline/website-company-clips/walkthrough-req1/recheck?request_id=req1"


def _signed_intake_headers(
    token: str,
    body: str,
    *,
    timestamp: str | None = None,
    nonce: str = "nonce-valid-1",
    client_id: str = "test-client",
) -> dict[str, str]:
    resolved_timestamp = timestamp or datetime.now(timezone.utc).isoformat()
    signature = hmac.new(
        token.encode("utf-8"),
        f"{resolved_timestamp}.{client_id}.{nonce}.{body}".encode("utf-8"),
        "sha256",
    ).hexdigest()
    return {
        "content-type": "application/json",
        "x-blueprint-pipeline-timestamp": resolved_timestamp,
        "x-blueprint-pipeline-nonce": nonce,
        "x-blueprint-pipeline-client-id": client_id,
        "x-blueprint-pipeline-signature": f"sha256={signature}",
    }


def test_nonce_store_reuses_peer_owned_exact_directory_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "shared-nonce-store"
    root.mkdir(mode=0o700)
    monkeypatch.setenv(service.INTAKE_NONCE_STORE_DIR_ENV, str(root))
    chmod_calls: list[Path] = []
    original_chmod = Path.chmod

    def refuse_root_chmod(path: Path, mode: int, *args, **kwargs) -> None:
        if path.resolve() == root.resolve():
            chmod_calls.append(path)
            raise PermissionError("peer-owned exact directory must not be mutated")
        original_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "chmod", refuse_root_chmod)

    assert service._nonce_store_dir() == root.resolve()
    assert chmod_calls == []


def test_nonce_store_refuses_when_secure_mode_cannot_be_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "shared-nonce-store"
    root.mkdir(mode=0o755)
    root.chmod(0o755)  # A restrictive runner umask must not skip this refusal path.
    monkeypatch.setenv(service.INTAKE_NONCE_STORE_DIR_ENV, str(root))
    monkeypatch.setattr(
        Path,
        "chmod",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("denied")),
    )

    with pytest.raises(RuntimeError, match="^intake_nonce_store_permission_install_failed$"):
        service._nonce_store_dir()


@pytest.mark.parametrize("route", ["/website-capture-withdrawals", "/api/live-pipeline/website-capture-withdrawals"])
def test_signed_website_withdrawal_uses_server_scope_and_never_deletes(tmp_path, monkeypatch, route):
    from blueprint_pipeline.consent_takedown import read_consent_state
    root = tmp_path / "scenes/site-req1/captures/walkthrough-req1"
    _write_json(root / "raw/manifest.json", {"site_submission_id": "req1", "scene_id": "site-req1",
        "capture_id": "walkthrough-req1", "consent_status": "granted"})
    (root / "raw/video.mp4").write_bytes(b"synthetic-media")
    monkeypatch.setenv(service.INTAKE_TOKEN_ENV, "synthetic-token")
    monkeypatch.setenv("BLUEPRINT_LIVE_PIPELINE_INTAKE_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("BLUEPRINT_LIVE_PIPELINE_CLIENT_ROOTS_JSON", json.dumps({"test-client": {"req1": str(root)}}))
    monkeypatch.setenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, "false")
    client = TestClient(create_app())
    vector = json.loads((Path(__file__).parent / "fixtures/website-withdrawal-vector.json").read_text())
    payload = vector["command"]
    assert vector["expected_path"] == "/api/live-pipeline/website-capture-withdrawals"
    def post(value, nonce, actor="test-client"):
        body = json.dumps(value)
        return client.post(route, content=body,
            headers=_signed_intake_headers("synthetic-token", body, nonce=nonce, client_id=actor))
    assert client.post(route, json=payload).status_code == 401
    assert post(payload, "foreign-actor", "other-client").status_code == 403
    assert post({**payload, "request_id": "other"}, "foreign-site").status_code == 403
    assert post({**payload, "capture_root": str(tmp_path)}, "caller-root").status_code == 409
    accepted = post(payload, "ack-first")
    assert accepted.status_code == 200
    assert accepted.json()["command_digest"] == vector["command_digest"]
    assert accepted.json()["deletion_confirmed"] is False
    assert post(payload, "ack-replay").json() == accepted.json()
    assert read_consent_state(root)["state"] == "revoked"
    assert (root / "raw/video.mp4").read_bytes() == b"synthetic-media"


def _listener_tree_withdrawal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, buckets=("bucket",)):
    """A website capture that lives only in the listener's tree: no client map, no manifest root."""
    vector = json.loads((Path(__file__).parent / "fixtures/website-withdrawal-vector.json").read_text())
    command = vector["command"]
    request_id = command["request_id"]
    handoffs = tmp_path / "pubsub-handoffs"
    roots = []
    for bucket in buckets:
        root = handoffs / bucket / "scenes" / f"site-{request_id}" / "captures" / f"walkthrough-{request_id}"
        _write_json(root / "raw/manifest.json", {"site_submission_id": request_id, "scene_id": f"site-{request_id}",
            "capture_id": f"walkthrough-{request_id}", "consent_status": "granted"})
        (root / "raw/video.mp4").write_bytes(b"synthetic-media")
        roots.append(root)
    monkeypatch.setenv(service.INTAKE_TOKEN_ENV, "synthetic-token")
    monkeypatch.setenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, "false")
    monkeypatch.setenv("BLUEPRINT_LIVE_PIPELINE_INTAKE_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(tmp_path / "no-manifest.json"))
    monkeypatch.delenv("BLUEPRINT_LIVE_PIPELINE_CLIENT_ROOTS_JSON", raising=False)
    monkeypatch.setenv("BLUEPRINT_PUBSUB_HANDOFF_STORAGE_ROOT", str(handoffs))
    client = TestClient(create_app())

    def post(value, nonce, actor="blueprint-webapp"):
        body = json.dumps(value)
        return client.post("/api/live-pipeline/website-capture-withdrawals", content=body,
                           headers=_signed_intake_headers("synthetic-token", body, nonce=nonce, client_id=actor))
    return vector, roots, post


def test_website_withdrawal_reaches_a_capture_only_the_listener_tree_holds(tmp_path, monkeypatch):
    """Privacy: the withdrawal finds the capture where the preparation status route finds it.

    On the host the control-plane manifest names no capture and no client map is installed,
    so before this the route answered 503 website_withdrawal_server_root_unavailable for every
    website capture and the tombstone the automatic deletion needs was never written.
    """
    from blueprint_pipeline.consent_takedown import read_consent_state
    from blueprint_pipeline.website_preparation_status_http import website_capture_root
    vector, (root,), post = _listener_tree_withdrawal(tmp_path, monkeypatch)
    command = vector["command"]
    assert website_capture_root({"scene_id": command["scene_id"], "capture_id": command["capture_id"]}) == root
    accepted = post(command, "listener-ack")
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["command_digest"] == vector["command_digest"]
    assert accepted.json()["deletion_confirmed"] is False
    assert (root.parent.parent / "website_withdrawal/tombstone.json").is_file()
    assert read_consent_state(root)["state"] == "revoked"
    assert (root / "raw/video.mp4").read_bytes() == b"synthetic-media"
    assert post(command, "listener-replay").json() == accepted.json()


def test_website_withdrawal_fallback_admits_only_the_signed_webapp_and_exact_names(tmp_path, monkeypatch):
    from blueprint_pipeline.consent_takedown import read_consent_state
    vector, (root,), post = _listener_tree_withdrawal(tmp_path, monkeypatch)
    command = vector["command"]
    # Another signed client gets no listener-tree lookup, as on the status route.
    refused = post(command, "other-client", actor="other-client")
    assert (refused.status_code, refused.json()["detail"]) == (503, "website_withdrawal_server_root_unavailable")
    # Names the status route would refuse never reach the glob.
    for nonce, changed in (("path", {"request_id": "../req1"}), ("scene", {"scene_id": "site-*"}),
                           ("capture", {"capture_id": "walkthrough-*"}), ("supplement", {"capture_id": "supplement-req1-1"})):
        answer = post({**command, **changed}, f"bad-{nonce}")
        assert (answer.status_code, answer.json()["detail"]) == (503, "website_withdrawal_server_root_unavailable")
    assert read_consent_state(root)["state"] != "revoked"
    assert not (root.parent.parent / "website_withdrawal").exists()


def test_website_withdrawal_fallback_refuses_a_capture_two_buckets_hold(tmp_path, monkeypatch):
    vector, roots, post = _listener_tree_withdrawal(tmp_path, monkeypatch, buckets=("bucket-a", "bucket-b"))
    answer = post(vector["command"], "ambiguous")
    assert (answer.status_code, answer.json()["detail"]) == (503, "website_withdrawal_server_root_unavailable")
    assert not any((root.parent.parent / "website_withdrawal").exists() for root in roots)


def test_website_withdrawal_mapped_root_for_another_capture_falls_back_to_the_listener_tree(tmp_path, monkeypatch):
    """A manifest naming one other capture no longer turns every other withdrawal into a 409."""
    from blueprint_pipeline.consent_takedown import read_consent_state
    vector, (root,), post = _listener_tree_withdrawal(tmp_path, monkeypatch)
    other = tmp_path / "pubsub-handoffs/bucket/scenes/site-other/captures/walkthrough-other"
    other.mkdir(parents=True)
    _write_json(tmp_path / "manifest.json", {"capture_root": str(other)})
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(tmp_path / "manifest.json"))
    accepted = post(vector["command"], "manifest-other")
    assert accepted.status_code == 200, accepted.text
    assert read_consent_state(root)["state"] == "revoked"
    assert not (other.parent.parent / "website_withdrawal").exists()












def test_deployment_identity_fails_closed_without_exact_source_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(create_app())
    monkeypatch.setattr(service, "media_tool_blockers", lambda: [])

    # "No identity" now has to be arranged rather than assumed: the endpoint has
    # two sources, and a CI checkout is detached at a real commit, which the
    # service is right to report.
    monkeypatch.setattr(service, "running_source_commit", lambda *_a, **_k: "")
    monkeypatch.delenv(service.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    missing = client.get("/api/live-pipeline/version")
    assert missing.status_code == 503
    assert missing.json() == {
        "schema_version": service.DEPLOYMENT_IDENTITY_SCHEMA_VERSION,
        "service_schema_version": service.INTAKE_SCHEMA_VERSION,
        "commit_proven": False,
        "source_commit": None,
        # The payload now says where the answer came from, and a development
        # checkout on a branch is not a release worktree to read a commit from.
        "source_commit_source": "none",
        "blockers": ["deployment_identity_source_commit_unavailable"],
        "claim_ceiling": "deployed_service_identity_only",
        "disk_headroom": {
            "schema_version": "control_plane_disk_headroom.v1",
            "status": "unconfigured",
            "refused_roles": [],
        },
    }

    monkeypatch.setenv(service.PIPELINE_SOURCE_COMMIT_ENV, "not-a-commit")
    assert client.get("/api/live-pipeline/version").status_code == 503

    source_commit = "a" * 40
    monkeypatch.setenv(service.PIPELINE_SOURCE_COMMIT_ENV, source_commit)
    proven = client.get("/api/live-pipeline/version")
    assert proven.status_code == 200
    assert proven.json()["commit_proven"] is True
    assert proven.json()["source_commit"] == source_commit


def test_configured_disk_headroom_passes_role_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "default"
    scratch = tmp_path / "scratch"
    monkeypatch.setenv(service.CONTROL_PLANE_DISK_TARGET_ROOT_ENV, str(target))
    monkeypatch.setenv(service.CONTROL_PLANE_DISK_RESERVATION_ROOT_ENV, str(tmp_path / "ledger"))
    monkeypatch.setenv(
        "BLUEPRINT_CONTROL_PLANE_DISK_ROLE_TARGETS",
        f"handoff_staging={scratch},launch_dispatch={scratch}",
    )
    seen: dict[str, object] = {}

    def fake_headroom(**kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {"status": "ok", "refused_roles": []}

    monkeypatch.setattr(service, "disk_headroom", fake_headroom)
    assert service._configured_disk_headroom()["status"] == "ok"
    assert seen["role_targets"] == {
        "handoff_staging": scratch,
        "launch_dispatch": scratch,
    }
    assert seen["lock_nonblocking"] is True




def test_configured_disk_headroom_fails_closed_for_invalid_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(service.CONTROL_PLANE_DISK_TARGET_ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(service.CONTROL_PLANE_DISK_RESERVATION_ROOT_ENV, str(tmp_path / "ledger"))
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_DISK_ROLE_TARGETS", "launch_dispatch=relative")
    result = service._configured_disk_headroom()
    assert result["status"] == "unknown_fail_closed"
    assert "launch_dispatch" in result["refused_roles"]
    assert "policy_canary_dispatch" not in result["refused_roles"]  # C-12: retired, not a chain role


def test_live_pipeline_intake_service_error_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app())
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "token")
    missing_manifest = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(missing_manifest))
    headers = {"x-blueprint-intake-token": "token"}

    health = client.get("/health").json()
    assert health["control_plane_ready"] is False
    assert health["authentication_configured"] is True
    assert health["token_configured"] is True
    assert "manifest_path" not in health
    assert "endpoints" not in health
    assert (
        client.post(
            ROUTE, json={}, headers={"x-blueprint-intake-token": "bad"}
        ).status_code
        == 401
    )

    assert client.post(ROUTE, json={}, headers=headers).status_code == 403
    assert client.post(ROUTE, json=[], headers=headers).status_code == 403










def test_live_pipeline_intake_service_requires_token(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(tmp_path / "missing-manifest.json"))
    monkeypatch.delenv(INTAKE_TOKEN_ENV, raising=False)
    client = TestClient(create_app())

    response = client.post(ROUTE, json={})

    assert response.status_code == 503


def test_live_pipeline_intake_service_rejects_legacy_bearer_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    monkeypatch.delenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, raising=False)
    client = TestClient(create_app())

    response = client.post(
        ROUTE,
        json={},
        headers={"authorization": "Bearer test-intake-token"},
    )

    assert response.status_code == 401
    assert "HMAC signature" in response.text


def test_live_pipeline_intake_service_accepts_signed_request_and_rejects_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    monkeypatch.delenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, raising=False)
    client = TestClient(create_app())
    body = "{}"
    headers = _signed_intake_headers("test-intake-token", body, nonce="nonce-valid-2")

    first = client.post(ROUTE, data=body, headers=headers)
    replay = client.post(ROUTE, data=body, headers=headers)

    assert first.status_code == 403  # signed and fresh, but not the WebApp issuer
    assert replay.status_code == 401
    assert "replayed intake signature nonce" in replay.text






def test_signed_nonce_replay_is_rejected_across_app_instances_and_cache_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    monkeypatch.delenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, raising=False)
    body = "{}"
    headers = _signed_intake_headers("test-intake-token", body, nonce="nonce-cross-process-1")

    first = TestClient(create_app()).post(
        ROUTE, data=body, headers=headers
    )
    service._INTAKE_NONCE_CACHE.clear()
    replay_after_restart = TestClient(create_app()).post(
        ROUTE, data=body, headers=headers
    )

    assert first.status_code == 403  # signed and fresh, but not the WebApp issuer
    assert replay_after_restart.status_code == 401
    assert "replayed intake signature nonce" in replay_after_restart.text
    nonce_claims = list(Path(os.environ[service.INTAKE_NONCE_STORE_DIR_ENV]).glob("*.json"))
    assert len(nonce_claims) == 1




















def test_intake_admission_enforces_body_rate_concurrency_and_storage_quotas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    headers = {"authorization": "Bearer test-intake-token"}
    client = TestClient(create_app())

    monkeypatch.setenv(service.INTAKE_MAX_BODY_BYTES_ENV, "8")
    oversized = client.post(
        ROUTE,
        data='{"payload":"too-large"}',
        headers={**headers, "content-type": "application/json"},
    )
    assert oversized.status_code == 413

    monkeypatch.setenv(service.INTAKE_MAX_BODY_BYTES_ENV, "4096")
    monkeypatch.setenv(service.INTAKE_RATE_LIMIT_PER_MINUTE_ENV, "1")
    first = client.post(ROUTE, json={}, headers=headers)
    limited = client.post(ROUTE, json={}, headers=headers)
    assert first.status_code == 403  # signed and fresh, but not the WebApp issuer
    assert limited.status_code == 429

    state_path, _lock_path = service._admission_state_paths()
    state_path.unlink(missing_ok=True)
    monkeypatch.setenv(service.INTAKE_RATE_LIMIT_PER_MINUTE_ENV, "100")
    monkeypatch.setenv(service.INTAKE_MAX_CONCURRENT_ENV, "1")
    lease_id = service._claim_intake_admission("manual-client")
    try:
        concurrent = client.post(ROUTE, json={}, headers=headers)
    finally:
        service._release_intake_admission(lease_id)
    assert concurrent.status_code == 503
    assert "concurrency quota" in concurrent.text


def test_live_pipeline_intake_service_rejects_stale_signed_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    monkeypatch.delenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, raising=False)
    client = TestClient(create_app())
    body = "{}"

    response = client.post(
        ROUTE,
        data=body,
        headers=_signed_intake_headers(
            "test-intake-token",
            body,
            timestamp="2000-01-01T00:00:00+00:00",
            nonce="nonce-valid-3",
        ),
    )

    assert response.status_code == 401
    assert "replay window" in response.text


def test_live_pipeline_intake_service_rejects_tampered_signed_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setenv(CONTROL_PLANE_OUTPUT_PATH_ENV, str(manifest_path))
    monkeypatch.setenv(INTAKE_TOKEN_ENV, "test-intake-token")
    monkeypatch.delenv(service.INTAKE_ALLOW_LEGACY_BEARER_ENV, raising=False)
    client = TestClient(create_app())
    signed_body = "{}"

    response = client.post(
        ROUTE,
        data='{"tampered":true}',
        headers=_signed_intake_headers(
            "test-intake-token",
            signed_body,
            nonce="nonce-valid-4",
        ),
    )

    assert response.status_code == 401
    assert "invalid intake signature" in response.text


def _release_worktree(tmp_path, commit: str):
    """A release worktree exactly as the activation script leaves it: a `.git`
    file pointing at a gitdir whose HEAD holds the detached commit."""

    gitdir = tmp_path / "gitdir"
    gitdir.mkdir()
    (gitdir / "HEAD").write_text(commit + "\n", encoding="utf-8")
    checkout = tmp_path / "release"
    (checkout / "src" / "blueprint_pipeline").mkdir(parents=True)
    (checkout / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    return checkout / "src" / "blueprint_pipeline" / "live_pipeline_intake_service.py"


def test_deployment_identity_reads_the_commit_the_code_came_from(tmp_path, monkeypatch):
    """Asking the running checkout what it is, instead of asking a variable
    what someone last declared it to be."""

    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.delenv(intake.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    monkeypatch.setattr(intake, "media_tool_blockers", lambda: [])
    module = _release_worktree(tmp_path, "a" * 40)

    payload = intake.deployment_identity_payload(module)

    assert payload["commit_proven"] is True
    assert payload["source_commit"] == "a" * 40
    assert payload["source_commit_source"] == "running_checkout"
    assert payload["blockers"] == []


def test_a_declared_commit_that_contradicts_the_running_code_proves_nothing(
    tmp_path, monkeypatch
):
    """Activate release B without updating the variable and the endpoint used
    to report A while the service ran B."""

    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.setenv(intake.PIPELINE_SOURCE_COMMIT_ENV, "b" * 40)
    monkeypatch.setattr(intake, "media_tool_blockers", lambda: [])
    module = _release_worktree(tmp_path, "a" * 40)

    payload = intake.deployment_identity_payload(module)

    assert payload["commit_proven"] is False
    assert payload["source_commit"] is None
    assert payload["source_commit_source"] == "conflicting"
    assert payload["blockers"] == [
        "deployment_identity_declared_commit_conflicts_with_running_checkout"
    ]


def test_the_environment_still_answers_where_there_is_no_checkout(tmp_path, monkeypatch):
    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.setenv(intake.PIPELINE_SOURCE_COMMIT_ENV, "c" * 40)
    detached = tmp_path / "no-checkout" / "module.py"
    detached.parent.mkdir(parents=True)

    payload = intake.deployment_identity_payload(detached)

    assert payload["commit_proven"] is True
    assert payload["source_commit"] == "c" * 40
    assert payload["source_commit_source"] == "environment"


def test_neither_source_available_fails_closed(tmp_path, monkeypatch):
    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.delenv(intake.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    monkeypatch.setattr(intake, "media_tool_blockers", lambda: [])
    detached = tmp_path / "no-checkout" / "module.py"
    detached.parent.mkdir(parents=True)

    payload = intake.deployment_identity_payload(detached)

    assert payload["commit_proven"] is False
    assert payload["blockers"] == ["deployment_identity_source_commit_unavailable"]


def test_a_host_without_ffmpeg_names_it_and_ffprobe_alone_is_not_a_blocker(tmp_path, monkeypatch):
    """Sound removal fails closed per capture without ffmpeg; the deployed identity
    names the gap without refusing the commit proof. Without ffprobe removal still
    succeeds on the exact command, so that is not a blocker."""

    from blueprint_pipeline import capture_audio_minimization as audio
    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.delenv(intake.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    module = _release_worktree(tmp_path, "a" * 40)

    monkeypatch.setattr(audio.shutil, "which", lambda tool: "/usr/bin/ffprobe" if tool == "ffprobe" else None)
    payload = intake.deployment_identity_payload(module)
    assert payload["commit_proven"] is True
    assert payload["blockers"] == ["capture_audio_removal_tool_missing:ffmpeg"]

    monkeypatch.setattr(audio.shutil, "which", lambda tool: "/usr/bin/ffmpeg" if tool == "ffmpeg" else None)
    assert intake.deployment_identity_payload(module)["blockers"] == []


def test_a_branch_checkout_is_not_answered_for(tmp_path, monkeypatch):
    """A HEAD holding a symbolic ref is a development checkout that can move
    under the running process; a release worktree is detached at its commit."""

    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.delenv(intake.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    gitdir = tmp_path / "repo" / ".git"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    module = tmp_path / "repo" / "src" / "module.py"
    module.parent.mkdir(parents=True)

    assert intake.running_source_commit(module) == ""
    assert intake.deployment_identity_payload(module)["commit_proven"] is False


def test_the_endpoint_reports_a_detached_checkout_without_any_variable(
    tmp_path, monkeypatch
):
    """A release worktree knows its own commit, so no deploy-time env edit is
    needed for the endpoint to answer."""

    from blueprint_pipeline import live_pipeline_intake_service as intake

    monkeypatch.delenv(intake.PIPELINE_SOURCE_COMMIT_ENV, raising=False)
    monkeypatch.setattr(intake, "running_source_commit", lambda *_a, **_k: "d" * 40)
    client = TestClient(create_app())

    response = client.get("/api/live-pipeline/version")

    assert response.status_code == 200
    assert response.json()["source_commit"] == "d" * 40
    assert response.json()["source_commit_source"] == "running_checkout"


def test_the_service_serves_only_the_routes_the_website_pipeline_needs():
    routes = {(method, route.path) for route in create_app().routes
              for method in (getattr(route, "methods", None) or ()) if method not in {"HEAD"}
              and not route.path.startswith(("/docs", "/redoc", "/openapi"))}
    assert routes == {
        ("GET", "/api/live-pipeline/health"), ("GET", "/health"), ("GET", "/api/live-pipeline/version"),
        ("POST", "/api/live-pipeline/website-capture-withdrawals"), ("POST", "/website-capture-withdrawals"),
        ("POST", "/api/live-pipeline/website-preparation-status"),
        ("POST", "/api/live-pipeline/website-simulation-requests/{capture_id}"),
        ("GET", "/api/live-pipeline/website-company-clips/{capture_id}/clip.mp4"),
        ("POST", "/api/live-pipeline/website-company-clips/{capture_id}/recheck"),
        ("GET", "/api/live-pipeline/website-company-simulations/{capture_id}/simulation.zip"),
        ("GET", "/api/live-pipeline/website-company-simulations/{capture_id}/scene.glb"),
    }
