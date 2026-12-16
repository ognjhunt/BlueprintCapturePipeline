from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests

from blueprint_pipeline import spaitial_client as sc
from blueprint_pipeline.spaitial_client import SpaitialClient, SpaitialError

API = "https://api.spaitial.ai/v1"
SIGNED = "https://storage.example.invalid/signed?X-Sig=secret"
KEY = "spt_live_TESTKEY"


class FakeResponse:
    def __init__(
        self,
        status: int = 200,
        body: Any = None,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self._chunks = chunks or []
        self.closed = False

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def iter_content(self, chunk_size: int = 1) -> Any:
        yield from self._chunks

    def close(self) -> None:
        self.closed = True


class FakeSession:
    """Routes ``(method, url-prefix)`` to a response or a callable."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def add(self, method: str, url: str, response: Any) -> None:
        self.routes.append((method, url, response))

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append({"method": method, "url": url, **kwargs})
        for m, prefix, response in self.routes:
            if m == method and url.startswith(prefix):
                if isinstance(response, list):
                    item = response.pop(0)
                else:
                    item = response
                if callable(item):
                    item = item(kwargs)
                if isinstance(item, Exception):
                    raise item
                return item
        raise AssertionError(f"unrouted {method} {url}")


def make(session: FakeSession) -> SpaitialClient:
    return SpaitialClient(KEY, session=session)


def err(status: int, code: str, **extra: Any) -> FakeResponse:
    return FakeResponse(
        status, {"error": {"code": code, "message": "m", "request_id": "x", "details": {}}}, **extra
    )


# -- key ------------------------------------------------------------------


def test_load_api_key_from_file_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = tmp_path / "k"
    key.write_text(" spt_live_abc\n")
    monkeypatch.setenv("SPAITIAL_API_KEY_FILE", str(key))
    assert sc.load_api_key() == "spt_live_abc"


def test_load_api_key_from_secrets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPAITIAL_API_KEY_FILE", raising=False)
    monkeypatch.setenv("BLUEPRINT_GPU_PROVIDER_SECRETS_DIR", str(tmp_path))
    (tmp_path / "spaitial_api_key").write_text("spt_live_dir")
    assert sc.load_api_key() == "spt_live_dir"


def test_load_api_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPAITIAL_API_KEY_FILE", raising=False)
    monkeypatch.setenv("BLUEPRINT_GPU_PROVIDER_SECRETS_DIR", str(tmp_path))
    with pytest.raises(SpaitialError) as e:
        sc.load_api_key()
    assert e.value.code == "spaitial_api_key_missing"


# -- upload ---------------------------------------------------------------


def test_upload_zip_chunks_and_handles_308(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = 256 * 1024
    monkeypatch.setattr(sc, "UPLOAD_CHUNK_BYTES", chunk)
    data = bytes(range(256)) * (chunk * 2 // 256) + b"tail"  # 2 chunks + 4 bytes
    zip_path = tmp_path / "c.zip"
    zip_path.write_bytes(data)
    total = len(data)

    session = FakeSession()
    session.add(
        "POST", f"{API}/files/upload-url",
        FakeResponse(201, {"file_id": "file_abc", "upload_url": SIGNED,
                           "max_size_bytes": 8 * 2**30}),
    )
    session.add(
        "PUT", SIGNED,
        [
            FakeResponse(308, headers={"Range": f"bytes=0-{chunk - 1}"}),
            FakeResponse(308, headers={"Range": f"bytes=0-{2 * chunk - 1}"}),
            FakeResponse(200),
        ],
    )
    assert make(session).upload_zip(zip_path, frame_count=12) == "file_abc"

    grant = session.calls[0]
    assert grant["json"] == {
        "content_type": "application/zip", "file_size": total, "frame_count": 12,
        "model": "proxima-1",
    }
    puts = [c for c in session.calls if c["method"] == "PUT"]
    assert [c["headers"]["Content-Range"] for c in puts] == [
        f"bytes 0-{chunk - 1}/{total}",
        f"bytes {chunk}-{2 * chunk - 1}/{total}",
        f"bytes {2 * chunk}-{total - 1}/{total}",
    ]
    assert b"".join(c["data"] for c in puts) == data
    # The signed host never sees the API key.
    assert all("Authorization" not in c["headers"] for c in puts)


def test_upload_chunk_size_is_gcs_legal() -> None:
    assert sc.UPLOAD_CHUNK_BYTES == 8 * 1024 * 1024
    assert sc.UPLOAD_CHUNK_BYTES % (256 * 1024) == 0


def test_upload_failure_is_retryable_and_cleans_up(tmp_path: Path) -> None:
    zip_path = tmp_path / "c.zip"
    zip_path.write_bytes(b"x" * 10)
    session = FakeSession()
    session.add("POST", f"{API}/files/upload-url",
                FakeResponse(201, {"file_id": "file_abc", "upload_url": SIGNED}))
    session.add("PUT", SIGNED, FakeResponse(503))
    session.add("DELETE", f"{API}/files/file_abc", FakeResponse(204))
    with pytest.raises(SpaitialError) as e:
        make(session).upload_zip(zip_path, frame_count=1)
    assert e.value.code == "spaitial_upload_failed" and e.value.retryable
    assert SIGNED not in str(e.value)
    assert session.calls[-1]["method"] == "DELETE"


# -- create ---------------------------------------------------------------


def test_create_world_requires_admission() -> None:
    session = FakeSession()
    client = make(session)
    for bad in (None, {}, [], "yes"):
        with pytest.raises(SpaitialError) as e:
            client.create_world(file_id="file_abc", title="t", idempotency_key="k", admission=bad)  # type: ignore[arg-type]
        assert e.value.code == "spaitial_paid_call_without_admission"
    assert session.calls == []


def test_create_world_with_admission() -> None:
    session = FakeSession()
    session.add("POST", f"{API}/worlds", FakeResponse(202, {"request_id": "req_123"}))
    rid = make(session).create_world(
        file_id="file_abc", title="Kitchen", idempotency_key="cap-1-attempt-1",
        admission={"admission_id": "adm_1"},
    )
    assert rid == "req_123"
    call = session.calls[0]
    assert call["headers"]["Idempotency-Key"] == "cap-1-attempt-1"
    assert call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert call["headers"]["User-Agent"] == "blueprint-pipeline/1.0"
    assert call["json"] == {
        "model": "proxima-1", "title": "Kitchen",
        "input": {"type": "capture_bundle", "zip": {"type": "file_id", "file_id": "file_abc"}},
    }


def test_create_world_validates_ids() -> None:
    client = make(FakeSession())
    with pytest.raises(SpaitialError) as e:
        client.create_world(file_id="../x", title="t", idempotency_key="k", admission={"a": 1})
    assert e.value.code == "spaitial_invalid_id"


# -- downloads ------------------------------------------------------------


def _download_session(chunks: list[bytes], headers: dict[str, str] | None = None) -> FakeSession:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/exports/mujoco",
                FakeResponse(302, headers={"Location": SIGNED}))
    session.add("GET", SIGNED, FakeResponse(200, headers=headers or {}, chunks=chunks))
    return session


def test_download_export_follows_302_without_auth(tmp_path: Path) -> None:
    session = _download_session([b"abc", b"def"])
    dest = tmp_path / "out" / "mujoco.zip"
    assert make(session).download_export("req_1", "mujoco", dest, max_bytes=100) == dest
    assert dest.read_bytes() == b"abcdef"
    api_call, signed_call = session.calls
    assert api_call["params"] == {"download": "1"}
    assert api_call["allow_redirects"] is False
    assert api_call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert signed_call["url"] == SIGNED
    assert "Authorization" not in signed_call["headers"]
    assert [p.name for p in dest.parent.iterdir()] == ["mujoco.zip"]  # no temp file left


@pytest.mark.parametrize("location", ["http://storage.example.invalid/x", "ftp://x/y", "//storage.example.invalid/x", "/relative"])
def test_download_refuses_a_redirect_that_is_not_https(tmp_path: Path, location: str) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/exports/mujoco",
                FakeResponse(302, headers={"Location": location}))
    with pytest.raises(SpaitialError) as e:
        make(session).download_export("req_1", "mujoco", tmp_path / "m.zip", max_bytes=100)
    assert e.value.code == "spaitial_insecure_redirect"
    assert len(session.calls) == 1  # nothing was fetched from the unsafe location


def test_download_stops_past_max_bytes(tmp_path: Path) -> None:
    session = _download_session([b"x" * 60, b"x" * 60])
    dest = tmp_path / "m.zip"
    with pytest.raises(SpaitialError) as e:
        make(session).download_export("req_1", "mujoco", dest, max_bytes=100)
    assert e.value.code == "spaitial_download_too_large"
    assert not dest.exists() and list(tmp_path.iterdir()) == []


def test_download_refuses_on_declared_length(tmp_path: Path) -> None:
    session = _download_session([b"x"], headers={"Content-Length": "5000"})
    with pytest.raises(SpaitialError) as e:
        make(session).download_export("req_1", "mujoco", tmp_path / "m.zip", max_bytes=100)
    assert e.value.code == "spaitial_download_too_large"


def test_download_artifact_and_validation(tmp_path: Path) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/simulation/scene",
                FakeResponse(302, headers={"Location": SIGNED}))
    session.add("GET", SIGNED, FakeResponse(200, chunks=[b"glb"]))
    client = make(session)
    dest = client.download_simulation_artifact("req_1", "scene", tmp_path / "s.glb", max_bytes=10)
    assert dest.read_bytes() == b"glb"
    with pytest.raises(SpaitialError):
        client.download_simulation_artifact("req_1", "nope", tmp_path / "x", max_bytes=10)
    with pytest.raises(SpaitialError):
        client.download_export("req_1", "obj", tmp_path / "x", max_bytes=10)
    with pytest.raises(SpaitialError):
        client.download_export("bad id", "mujoco", tmp_path / "x", max_bytes=10)


def test_download_not_ready_is_retryable(tmp_path: Path) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/exports/urdf", err(409, "RESOURCE_NOT_READY"))
    with pytest.raises(SpaitialError) as e:
        make(session).download_export("req_1", "urdf", tmp_path / "u.zip", max_bytes=10)
    assert e.value.code == "RESOURCE_NOT_READY" and e.value.retryable


def test_signed_error_does_not_leak_url(tmp_path: Path) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/exports/urdf",
                FakeResponse(302, headers={"Location": SIGNED}))
    session.add("GET", SIGNED, requests.ConnectionError(f"boom {SIGNED}"))
    with pytest.raises(SpaitialError) as e:
        make(session).download_export("req_1", "urdf", tmp_path / "u.zip", max_bytes=10)
    assert e.value.retryable and "secret" not in str(e.value) and "secret" not in repr(e.value.__dict__)


# -- errors ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "code", "retryable", "retry_after"),
    [
        (err(400, "INVALID_INPUT"), "INVALID_INPUT", False, None),
        (err(402, "INSUFFICIENT_CREDITS"), "INSUFFICIENT_CREDITS", False, None),
        (err(429, "RATE_LIMIT_EXCEEDED", headers={"Retry-After": "7"}),
         "RATE_LIMIT_EXCEEDED", True, 7.0),
        (err(409, "RESOURCE_NOT_READY"), "RESOURCE_NOT_READY", True, None),
        (err(409, "IDEMPOTENCY_KEY_REUSED"), "IDEMPOTENCY_KEY_REUSED", False, None),
        (err(503, "MODEL_UNAVAILABLE"), "MODEL_UNAVAILABLE", True, None),
        (FakeResponse(502, None), "http_502", True, None),
        (FakeResponse(404, {"error": {"code": "REQUEST_NOT_FOUND"}}), "REQUEST_NOT_FOUND", False, None),
    ],
)
def test_error_envelope(response: FakeResponse, code: str, retryable: bool,
                        retry_after: float | None) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1/status", response)
    with pytest.raises(SpaitialError) as e:
        make(session).status("req_1")
    assert (e.value.code, e.value.retryable, e.value.retry_after) == (code, retryable, retry_after)
    assert e.value.http_status == response.status_code


def test_error_details_kept() -> None:
    session = FakeSession()
    body = {"error": {"code": "INSUFFICIENT_CREDITS", "message": "m",
                      "details": {"required_credits": 6000, "available_credits": 10}}}
    session.add("POST", f"{API}/worlds", FakeResponse(402, body))
    with pytest.raises(SpaitialError) as e:
        make(session).create_world(file_id="file_a", title="t", idempotency_key="k",
                                   admission={"a": 1})
    assert e.value.details["required_credits"] == 6000


@pytest.mark.parametrize(
    ("exc", "code"),
    [(requests.Timeout("t"), "spaitial_timeout"),
     (requests.ConnectionError("c"), "spaitial_connection_error")],
)
def test_transport_errors_are_retryable(exc: Exception, code: str) -> None:
    session = FakeSession()
    session.add("GET", f"{API}/worlds/requests/req_1", exc)
    with pytest.raises(SpaitialError) as e:
        make(session).result("req_1")
    assert e.value.code == code and e.value.retryable and e.value.http_status is None


# -- the rest -------------------------------------------------------------


def test_quote_status_result() -> None:
    session = FakeSession()
    session.add("GET", f"{API}/captures/process-quote", FakeResponse(200, {"required_credits": 5012}))
    session.add("GET", f"{API}/worlds/requests/req_1/status", FakeResponse(200, {"status": "PENDING"}))
    session.add("GET", f"{API}/worlds/requests/req_1", FakeResponse(200, {"world": {}}))
    client = make(session)
    assert client.quote(12) == {"required_credits": 5012}
    assert session.calls[0]["params"] == {"model": "proxima-1", "frame_count": 12}
    assert client.status("req_1")["status"] == "PENDING"
    assert client.result("req_1") == {"world": {}}
    with pytest.raises(SpaitialError):
        client.quote(0)


def test_request_export_ready_or_building() -> None:
    session = FakeSession()
    session.add("POST", f"{API}/worlds/requests/req_1/exports/mujoco", FakeResponse(200, {}))
    session.add("POST", f"{API}/worlds/requests/req_1/exports/urdf", FakeResponse(202, {}))
    client = make(session)
    assert client.request_export("req_1", "mujoco") == "ready"
    assert client.request_export("req_1", "urdf") == "building"


def test_cancel() -> None:
    session = FakeSession()
    session.add("POST", f"{API}/worlds/requests/req_1/cancel", FakeResponse(200, {}))
    session.add("POST", f"{API}/worlds/requests/req_2/cancel", err(409, "REQUEST_NOT_CANCELLABLE"))
    client = make(session)
    assert client.cancel("req_1") is True
    assert client.cancel("req_2") is False


def test_delete_semantics() -> None:
    session = FakeSession()
    session.add("DELETE", f"{API}/worlds/requests/req_1", FakeResponse(204))
    session.add("DELETE", f"{API}/worlds/requests/req_gone", err(404, "REQUEST_NOT_FOUND"))
    session.add("DELETE", f"{API}/worlds/requests/req_busy", err(409, "RESOURCE_NOT_DELETABLE"))
    session.add("DELETE", f"{API}/worlds/requests/req_down", err(500, "INTERNAL_ERROR"))
    session.add("DELETE", f"{API}/files/file_gone", err(404, "FILE_NOT_FOUND"))
    session.add("DELETE", f"{API}/files/file_used", err(409, "RESOURCE_NOT_DELETABLE"))
    client = make(session)
    assert client.delete_world("req_1") is True
    assert client.delete_world("req_gone") is True
    assert client.delete_world("req_busy") is False
    assert client.delete_file("file_gone") is True
    assert client.delete_file("file_used") is False
    with pytest.raises(SpaitialError) as e:
        client.delete_world("req_down")
    assert e.value.retryable


def test_repr_hides_key() -> None:
    assert KEY not in repr(make(FakeSession()))
