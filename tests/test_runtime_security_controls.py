from __future__ import annotations

from pathlib import Path

import pytest

from blueprint_pipeline import pubsub_handoff_listener as phl
from blueprint_pipeline.common import PipelineError
from blueprint_pipeline.core import security_controls as security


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


def test_pubsub_handoff_rejects_identity_and_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="Invalid Pub/Sub handoff identity"):
        phl.parse_handoff_payload(
            {
                "bucket": "capture-bucket",
                "scene_id": "../escape",
                "capture_id": "capture-1",
                "raw_prefix_uri": "gs://capture-bucket/scenes/../escape/captures/capture-1/raw",
            }
        )
    handoff = phl.HandoffMessage(
        bucket="capture-bucket",
        scene_id="scene-1",
        capture_id="capture-1",
        raw_prefix_uri="gs://capture-bucket/scenes/scene-1/captures/capture-1/raw",
        pipeline_handoff_uri=None,
    )
    root = phl._handoff_capture_root(handoff, storage_root=tmp_path)
    assert root.resolve().is_relative_to(tmp_path.resolve())
    for bad in ("../../../x", "../../../../etc"):
        hostile = phl.HandoffMessage(
            bucket="capture-bucket",
            scene_id=bad,
            capture_id="capture-1",
            raw_prefix_uri="gs://capture-bucket/x",
            pipeline_handoff_uri=None,
        )
        with pytest.raises((PipelineError, security.SecurityValidationError)):
            phl._handoff_capture_root(hostile, storage_root=tmp_path)
    (tmp_path / "capture-bucket").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises((PipelineError, security.SecurityValidationError)):
        phl._handoff_capture_root(handoff, storage_root=tmp_path)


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
