from __future__ import annotations

import io
from pathlib import Path
from types import MethodType

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from blueprint_pipeline import (
    privacy_runner_service,
    pubsub_handoff_listener as phl,
    video_to_world_runner_service,
)
from blueprint_pipeline.common import PipelineError
from blueprint_pipeline.core import security_controls as security
from blueprint_pipeline.runtime_service_app import (
    create_runtime_app,
    validate_runtime_service_exposure,
)


def _site_world_payload(site_world_id: str = "siteworld-1") -> dict[str, object]:
    return {
        "spec": {
            "scene_id": "scene-1",
            "capture_id": "capture-1",
            "runtime_eligibility": {"default_backend": "native_world_model"},
        },
        "registration": {
            "site_world_id": site_world_id,
            "scene_id": "scene-1",
            "capture_id": "capture-1",
        },
        "health": {"site_world_id": site_world_id, "launchable": True, "blockers": []},
    }


class _InMemoryRuntimeBackend:
    """Smallest runtime backend that lets the service app's auth and tenant gates run."""

    base_url = "http://runtime.test"
    ws_base_url = "ws://runtime.test"

    def __init__(self) -> None:
        self.site_worlds: dict[str, dict[str, object]] = {}
        self.sessions: dict[str, dict[str, object]] = {}

    def runtime_info(self, *, service_version: str) -> dict[str, object]:
        return {"service": "test-runtime", "service_version": service_version}

    def register_site_world_package(
        self,
        *,
        spec: dict[str, object],
        registration: dict[str, object],
        health: dict[str, object],
    ) -> dict[str, object]:
        site_world_id = str(registration["site_world_id"])
        self.site_worlds[site_world_id] = {
            "spec": dict(spec),
            "registration": dict(registration),
            "health": dict(health),
        }
        return dict(registration)

    def load_site_world(self, site_world_id: str) -> dict[str, object]:
        if site_world_id not in self.site_worlds:
            raise FileNotFoundError(site_world_id)
        registration = self.site_worlds[site_world_id]["registration"]
        return {"site_world_id": site_world_id, "tenant_id": registration.get("tenant_id")}

    def load_site_world_health(self, site_world_id: str) -> dict[str, object]:
        self.load_site_world(site_world_id)
        return dict(self.site_worlds[site_world_id]["health"])

    def create_session(
        self,
        site_world_id: str,
        *,
        session_id: str | None = None,
        tenant_id: str | None = None,
        **_kwargs: object,
    ) -> dict[str, object]:
        self.load_site_world(site_world_id)
        session_id = session_id or f"session-{len(self.sessions) + 1}"
        if session_id in self.sessions:
            raise FileExistsError(session_id)
        self.sessions[session_id] = {
            "session_id": session_id,
            "site_world_id": site_world_id,
            "tenant_id": tenant_id,
        }
        return dict(self.sessions[session_id])

    def session_state(self, session_id: str) -> dict[str, object]:
        if session_id not in self.sessions:
            raise FileNotFoundError(session_id)
        return dict(self.sessions[session_id])

    def drain_media_events(self, _session_id: str) -> list[dict[str, object]]:
        return []


def test_strict_identifier_honors_explicit_length_limit() -> None:
    long_identifier = "policy-canary-" + "a" * 140

    assert security.strict_identifier(
        long_identifier,
        field="intake_id",
        max_length=192,
    ) == long_identifier
    with pytest.raises(security.SecurityValidationError):
        security.strict_identifier(long_identifier, field="intake_id")
    with pytest.raises(security.SecurityValidationError):
        security.strict_identifier(
            "policy/canary",
            field="intake_id",
            max_length=192,
        )


def test_runtime_api_requires_auth_enforces_tenants_and_rejects_unsafe_flags() -> None:
    app = create_runtime_app(
        backend=_InMemoryRuntimeBackend(),
        title="secure-runtime",
        auth_tokens={"token-a": "tenant-a", "token-b": "tenant-b"},
        require_auth=True,
    )
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/runtime").status_code == 401
        assert client.post("/v1/site-worlds", json=_site_world_payload()).status_code == 401

        tenant_a = {"Authorization": "Bearer token-a"}
        tenant_b = {"Authorization": "Bearer token-b"}
        registration = client.post(
            "/v1/site-worlds",
            json=_site_world_payload(),
            headers=tenant_a,
        )
        assert registration.status_code == 200
        assert client.get("/v1/site-worlds/siteworld-1", headers=tenant_b).status_code == 403
        overwrite = client.post(
            "/v1/site-worlds",
            json=_site_world_payload(),
            headers=tenant_b,
        )
        assert overwrite.status_code == 403
        assert client.get("/v1/site-worlds/siteworld-1", headers=tenant_a).status_code == 200

        unsafe = client.post(
            "/v1/site-worlds/siteworld-1/sessions",
            json={
                "robot_profile_id": "robot-1",
                "task_id": "task-1",
                "scenario_id": "scenario-1",
                "start_state_id": "start-1",
                "unsafe_allow_blocked_site_world": True,
            },
            headers=tenant_a,
        )
        assert unsafe.status_code == 422

        session = client.post(
            "/v1/site-worlds/siteworld-1/sessions",
            json={
                "session_id": "session-1",
                "robot_profile_id": "robot-1",
                "task_id": "task-1",
                "scenario_id": "scenario-1",
                "start_state_id": "start-1",
            },
            headers=tenant_a,
        )
        assert session.status_code == 200
        duplicate = client.post(
            "/v1/site-worlds/siteworld-1/sessions",
            json={
                "session_id": "session-1",
                "robot_profile_id": "robot-1",
                "task_id": "task-1",
                "scenario_id": "scenario-1",
                "start_state_id": "start-1",
            },
            headers=tenant_a,
        )
        assert duplicate.status_code == 409
        assert client.get("/v1/sessions/session-1/state", headers=tenant_b).status_code == 403
        assert client.get("/v1/sessions/session-1/state", headers=tenant_a).status_code == 200
        with pytest.raises(WebSocketDisconnect) as anonymous_ws:
            with client.websocket_connect("/v1/sessions/session-1/stream"):
                pass
        assert anonymous_ws.value.code == 4401
        with pytest.raises(WebSocketDisconnect) as cross_tenant_ws:
            with client.websocket_connect(
                "/v1/sessions/session-1/stream",
                headers=tenant_b,
            ):
                pass
        assert cross_tenant_ws.value.code == 4403
        with client.websocket_connect(
            "/v1/sessions/session-1/stream",
            headers=tenant_a,
        ) as websocket:
            assert websocket.receive_json()["type"] == "state"


def test_runtime_service_rejects_exposed_blank_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BLUEPRINT_RUNTIME_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("BLUEPRINT_RUNTIME_AUTH_TOKENS_JSON", raising=False)
    monkeypatch.delenv("SITE_WORLD_RUNTIME_SERVICE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="requires BLUEPRINT_RUNTIME_AUTH_TOKEN"):
        validate_runtime_service_exposure(host="0.0.0.0")

    app = create_runtime_app(
        backend=_InMemoryRuntimeBackend(),
        title="missing-auth-runtime",
        auth_tokens={},
        require_auth=True,
    )
    with pytest.raises(RuntimeError, match="authentication is required"):
        with TestClient(app):
            pass


class _Blob:
    def __init__(self, name: str, payload: bytes = b"x") -> None:
        self.name = name
        self.payload = payload

    def download_to_filename(self, filename: str) -> None:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.payload)


class _StorageClient:
    def __init__(self, blobs: list[_Blob]) -> None:
        self.blobs = blobs

    def list_blobs(self, _bucket: str, *, prefix: str):
        return [blob for blob in self.blobs if blob.name.startswith(prefix)]


def _handoff() -> phl.HandoffMessage:
    return phl.HandoffMessage(
        bucket="capture-bucket",
        scene_id="scene-1",
        capture_id="capture-1",
        raw_prefix_uri="gs://capture-bucket/scenes/scene-1/captures/capture-1/raw",
        pipeline_handoff_uri=None,
    )


def test_pubsub_staging_rejects_identity_blob_and_request_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="Invalid Pub/Sub handoff identity"):
        phl.parse_handoff_payload(
            {
                "bucket": "capture-bucket",
                "scene_id": "../escape",
                "capture_id": "capture-1",
                "raw_prefix_uri": "gs://capture-bucket/scenes/../escape/captures/capture-1/raw",
            }
        )

    prefix = _handoff().capture_prefix
    client = _StorageClient([_Blob(f"{prefix}/../../outside.txt")])
    with pytest.raises(PipelineError, match="unsafe path"):
        phl.stage_handoff_capture(
            _handoff(),
            storage_root=tmp_path,
            storage_client=client,  # type: ignore[arg-type]
        )
    assert not (tmp_path / "capture-bucket" / "scenes" / "outside.txt").exists()

    capture_root = tmp_path / "capture-bucket" / prefix
    capture_root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(PipelineError, match="may not be absolute"):
        phl._resolve_staged_handoff_path(
            str(outside),
            handoff=_handoff(),
            capture_root=capture_root,
            storage_root=tmp_path,
            expect_directory=False,
        )
    with pytest.raises((PipelineError, security.SecurityValidationError), match="escapes"):
        phl._resolve_staged_handoff_path(
            "../../outside.json",
            handoff=_handoff(),
            capture_root=capture_root,
            storage_root=tmp_path,
            expect_directory=False,
        )
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "request.json").write_text("{}", encoding="utf-8")
    (capture_root / "linked").symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises((PipelineError, security.SecurityValidationError), match="escapes"):
        phl._resolve_staged_handoff_path(
            "linked/request.json",
            handoff=_handoff(),
            capture_root=capture_root,
            storage_root=tmp_path,
            expect_directory=False,
        )


class _FakePeerSocket:
    def __init__(self, peer_ip: str = "93.184.216.34") -> None:
        self.peer_ip = peer_ip
        self.timeouts: list[float] = []

    def getpeername(self) -> tuple[str, int]:
        return self.peer_ip, 443

    def settimeout(self, timeout: float) -> None:
        self.timeouts.append(timeout)


class _FakePinnedResponse:
    reason = "OK"

    def __init__(
        self,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes | Exception] | None = None,
    ) -> None:
        self.status = status
        self.headers = _Headers(headers or {"Content-Type": "application/json"})
        self._chunks = iter(chunks or [b"{}", b""])
        self.closed = False

    def read(self, _size: int = -1) -> bytes:
        item = next(self._chunks, b"")
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class _FakePinnedConnection:
    def __init__(
        self,
        response: _FakePinnedResponse,
        *,
        peer_ip: str = "93.184.216.34",
    ) -> None:
        self.response = response
        self.sock = _FakePeerSocket(peer_ip)
        self.requests: list[dict[str, object]] = []
        self.closed = False

    def connect(self) -> None:
        return None

    def request(
        self,
        method: str,
        target: str,
        *,
        body: bytes | None,
        headers: dict[str, str],
        encode_chunked: bool,
    ) -> None:
        self.requests.append(
            {
                "method": method,
                "target": target,
                "body": body,
                "headers": dict(headers),
                "encode_chunked": encode_chunked,
            }
        )

    def getresponse(self) -> _FakePinnedResponse:
        return self.response

    def close(self) -> None:
        self.closed = True


def _install_fake_connections(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[_FakePinnedResponse],
) -> list[_FakePinnedConnection]:
    pending = iter(responses)
    connections: list[_FakePinnedConnection] = []

    def open_connection(**_kwargs: object) -> _FakePinnedConnection:
        connection = _FakePinnedConnection(next(pending))
        connections.append(connection)
        return connection

    monkeypatch.setattr(security, "_open_pinned_connection", open_connection)
    return connections


def test_dns_rebinding_public_private_public_never_connects_or_requests_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(
        [
            ("93.184.216.34",),
            ("10.0.0.7",),
            ("93.184.216.34",),
        ]
    )
    resolver_calls: list[tuple[str, int]] = []

    def resolving(
        host: str,
        port: int,
        *,
        timeout_seconds: float | None = None,
    ) -> tuple[str, ...]:
        assert timeout_seconds is not None and timeout_seconds > 0
        resolver_calls.append((host, port))
        return next(answers)

    connections: list[tuple[str, _FakePinnedConnection]] = []

    def connection_for_ip(
        *,
        validated: security.ValidatedRemoteUrl,
        scheme: str,
        connect_ip: str,
        timeout: float,
    ) -> _FakePinnedConnection:
        assert validated.host == "policy.example"
        assert scheme == "https"
        assert timeout > 0
        connection = _FakePinnedConnection(
            _FakePinnedResponse(
                headers={"Content-Type": "application/json", "Content-Length": "2"}
            ),
            peer_ip=connect_ip,
        )
        connections.append((connect_ip, connection))
        return connection

    monkeypatch.setattr(security, "resolve_public_ips", resolving)
    monkeypatch.setattr(security, "_connection_for_ip", connection_for_ip)

    response = security.fetch_bounded_https(
        "https://policy.example:8443/run?attempt=1",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        max_bytes=100,
        allowed_origins=("https://policy.example:8443",),
        allowed_content_types=("application/json",),
    )

    assert response.body == b"{}"
    # Only the public answer captured during validation is used. The hostile
    # private answer that a second hostname resolution would return is never
    # consumed, connected to, or sent a request.
    assert resolver_calls == [("policy.example", 8443)]
    assert [connect_ip for connect_ip, _connection in connections] == [
        "93.184.216.34"
    ]
    assert connections[0][1].requests == [
        {
            "method": "POST",
            "target": "/run?attempt=1",
            "body": b"{}",
            "headers": {
                "Content-Type": "application/json",
                "Host": "policy.example:8443",
            },
            "encode_chunked": False,
        }
    ]


def test_pinned_https_uses_numeric_transport_and_original_hostname_for_sni(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RawSocket:
        closed = False

        def close(self) -> None:
            self.closed = True

    class WrappedSocket(_FakePeerSocket):
        def close(self) -> None:
            return None

    raw_socket = RawSocket()
    numeric_calls: list[tuple[str, int, float]] = []
    sni_calls: list[tuple[object, str]] = []

    def numeric_socket(connect_ip: str, port: int, timeout: float) -> RawSocket:
        numeric_calls.append((connect_ip, port, timeout))
        return raw_socket

    class Context:
        minimum_version = security.ssl.TLSVersion.TLSv1

        def wrap_socket(self, sock: object, *, server_hostname: str) -> WrappedSocket:
            sni_calls.append((sock, server_hostname))
            return WrappedSocket()

    monkeypatch.setattr(security, "_numeric_socket", numeric_socket)
    connection = security._PinnedHTTPSConnection(
        "policy.example",
        port=8443,
        connect_ip="93.184.216.34",
        timeout=5.0,
        context=Context(),  # type: ignore[arg-type]
    )

    connection.connect()

    assert numeric_calls == [("93.184.216.34", 8443, 5.0)]
    assert sni_calls == [(raw_socket, "policy.example")]
    assert connection._tls_context.minimum_version == security.ssl.TLSVersion.TLSv1_2


def test_pinned_connection_rejects_unexpected_private_peer_before_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted = _FakePinnedConnection(
        _FakePinnedResponse(),
        peer_ip="10.0.0.7",
    )

    monkeypatch.setattr(
        security,
        "_connection_for_ip",
        lambda **_kwargs: attempted,
    )
    validated = security.ValidatedRemoteUrl(
        url="https://policy.example/run",
        origin="https://policy.example",
        host="policy.example",
        port=443,
        resolved_ips=("93.184.216.34",),
    )

    with pytest.raises(security.SecurityValidationError, match="pinned IP"):
        security._open_pinned_connection(
            validated=validated,
            scheme="https",
            deadline=security.time.monotonic() + 5,
        )

    assert attempted.requests == []
    assert attempted.closed is True


def test_bounded_dns_resolution_fails_closed_without_live_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = security.threading.Event()
    release = security.threading.Event()
    finished = security.threading.Event()

    def blocked_resolver(*_args: object, **_kwargs: object) -> list[object]:
        started.set()
        release.wait(timeout=1)
        finished.set()
        return []

    monkeypatch.setattr(security.socket, "getaddrinfo", blocked_resolver)
    try:
        with pytest.raises(
            security.SecurityValidationError,
            match="DNS resolution exceeded total time limit",
        ):
            security._bounded_getaddrinfo(
                "policy.example",
                443,
                timeout_seconds=0.05,
            )
        assert started.is_set()
    finally:
        release.set()
    assert finished.wait(timeout=1)


def test_bounded_service_url_allows_only_loopback_plain_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_connections(
        monkeypatch,
        [
            _FakePinnedResponse(
                headers={"Content-Type": "application/json", "Content-Length": "2"}
            )
        ],
    )
    response = security.fetch_bounded_service_url(
        "http://127.0.0.1:8765/health",
        max_bytes=100,
        allowed_origins=(),
        allowed_content_types=("application/json",),
    )
    assert response.body == b"{}"

    for unsafe_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.2/private",
        "file:///etc/passwd",
        "gopher://example.com/data",
    ):
        with pytest.raises(security.SecurityValidationError):
            security.fetch_bounded_service_url(
                unsafe_url,
                max_bytes=100,
                allowed_origins=(),
            )


class _Headers(dict[str, str]):
    def get(self, key: str, default: str | None = None) -> str | None:
        return super().get(key, default)


def _runner_handler(handler_cls, *, token: str, length: int):
    handler = object.__new__(handler_cls)
    handler.path = "/run"
    handler.headers = _Headers(
        {"Authorization": f"Bearer {token}", "Content-Length": str(length)}
    )
    handler.rfile = io.BytesIO(b"{}")
    handler.wfile = io.BytesIO()
    response: dict[str, object] = {}

    def send_response(self, status: int) -> None:  # type: ignore[no-untyped-def]
        response["status"] = status

    handler.send_response = MethodType(send_response, handler)
    handler.send_header = MethodType(lambda *_args: None, handler)
    handler.end_headers = MethodType(lambda *_args: None, handler)
    return handler, response


@pytest.mark.parametrize(
    ("service", "token_env", "handler_cls"),
    [
        (privacy_runner_service, "PRIVACY_RUNNER_TOKEN", privacy_runner_service._Handler),
        (
            video_to_world_runner_service,
            "VIDEO_TO_WORLD_RUNNER_TOKEN",
            video_to_world_runner_service._Handler,
        ),
    ],
)
def test_runner_services_fail_closed_without_token_and_bound_requests(
    service,
    token_env: str,
    handler_cls,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(token_env, raising=False)
    monkeypatch.delenv("PRIVACY_RUNNER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="TOKEN must be nonempty"):
        service.main()

    monkeypatch.setenv(token_env, "secret")
    handler, response = _runner_handler(handler_cls, token="secret", length=65 * 1024 * 1024)
    handler.do_POST()
    assert response["status"] == 413
