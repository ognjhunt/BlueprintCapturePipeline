"""Small typed client for the SpAItial Proxima-1 API (https://api.spaitial.ai/v1).

``create_world`` is the only paid call (5,000 credits + 1 per frame, 1 credit =
USD 0.01); it refuses to run without the caller's paid admission record.
Everything else is free.

The client never sleeps and never retries: every failure raises a
``SpaitialError`` that says whether trying again later can help (``retryable``,
``retry_after``), and the caller, a timer tick, decides. Signed URLs (upload and
download) are never logged, stored or put in an error message, and the API key
is never sent to a signed host.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

DEFAULT_BASE_URL = "https://api.spaitial.ai/v1"
MODEL = "proxima-1"
API_KEY_FILE_ENV = "SPAITIAL_API_KEY_FILE"
PROVIDER_SECRETS_DIR_ENV = "BLUEPRINT_GPU_PROVIDER_SECRETS_DIR"
API_KEY_FILE_NAME = "spaitial_api_key"

UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # a multiple of 256 KiB, as GCS requires
_GCS_QUANTUM = 256 * 1024

EXPORT_TYPES = frozenset({"mujoco", "isaac-usd", "urdf", "segmented-glb"})
SIMULATION_ARTIFACTS = frozenset(
    {
        "bundle",
        "instances",
        "properties",
        "curation",
        "report",
        "scene",
        "background",
        "objects",
    }
)

_REQUEST_ID_RE = re.compile(r"^req_[A-Za-z0-9_-]{1,128}$")
_FILE_ID_RE = re.compile(r"^file_[A-Za-z0-9_-]{1,128}$")
_IDEMPOTENCY_RE = re.compile(r"^[\x21-\x7e]{1,255}$")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class SpaitialError(Exception):
    """One error for every SpAItial failure, documented or not."""

    def __init__(
        self,
        code: str,
        *,
        http_status: int | None = None,
        message: str = "",
        retryable: bool = False,
        retry_after: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.http_status = http_status
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.details: dict[str, Any] = dict(details or {})


def load_api_key() -> str:
    """Read the API key from ``SPAITIAL_API_KEY_FILE`` or the provider secrets dir."""
    explicit = str(os.getenv(API_KEY_FILE_ENV) or "").strip()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    else:
        secrets_dir = str(os.getenv(PROVIDER_SECRETS_DIR_ENV) or "").strip()
        if secrets_dir:
            candidates.append(Path(secrets_dir) / API_KEY_FILE_NAME)
    for candidate in candidates:
        try:
            if candidate.is_file():
                key = candidate.read_text().strip()
                if key:
                    return key
        except OSError:
            continue
    raise SpaitialError("spaitial_api_key_missing")


def _require_id(value: str, pattern: re.Pattern[str], what: str) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise SpaitialError("spaitial_invalid_id", message=f"bad {what}")
    return value


def _request_id(value: str) -> str:
    return _require_id(value, _REQUEST_ID_RE, "request id")


def _file_id(value: str) -> str:
    return _require_id(value, _FILE_ID_RE, "file id")


def _export_type(value: str) -> str:
    if value not in EXPORT_TYPES:
        raise SpaitialError("spaitial_invalid_export_type", message=str(value)[:40])
    return value


def _artifact(value: str) -> str:
    if value not in SIMULATION_ARTIFACTS:
        raise SpaitialError("spaitial_invalid_artifact", message=str(value)[:40])
    return value


def _frame_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SpaitialError("spaitial_invalid_frame_count")
    return value


def _retry_after(response: Any) -> float | None:
    raw = response.headers.get("Retry-After") if response.headers else None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _json(response: Any) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _error_from_response(response: Any) -> SpaitialError:
    status = int(response.status_code)
    body = _json(response)
    envelope = body.get("error") if isinstance(body, dict) else None
    code = ""
    message = ""
    details: Mapping[str, Any] | None = None
    if isinstance(envelope, dict):
        code = str(envelope.get("code") or "")
        message = str(envelope.get("message") or "")
        raw_details = envelope.get("details")
        if isinstance(raw_details, dict):
            details = raw_details
    if not code:
        code = f"http_{status}"
    retry_after = _retry_after(response) if status == 429 else None
    retryable = status >= 500 or status == 429 or code == "RESOURCE_NOT_READY"
    return SpaitialError(
        code,
        http_status=status,
        message=message[:500],
        retryable=retryable,
        retry_after=retry_after,
        details=details,
    )


class SpaitialClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        session: Any | None = None,
        timeout: float = 60,
        user_agent: str = "blueprint-pipeline/1.0",
    ) -> None:
        if not api_key:
            raise SpaitialError("spaitial_api_key_missing")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout
        self._user_agent = user_agent

    def __repr__(self) -> str:  # never show the key
        return f"SpaitialClient(base_url={self._base_url!r})"

    # -- plumbing ---------------------------------------------------------

    def _auth_headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        if extra:
            headers.update(extra)
        return headers

    def _send(self, method: str, url: str, **kwargs: Any) -> Any:
        """One HTTP call; transport failures become retryable SpaitialErrors.

        The exception text is dropped on purpose: requests puts the URL (which
        may be signed) in it.
        """
        kwargs.setdefault("timeout", self._timeout)
        try:
            return self._session.request(method, url, **kwargs)
        except requests.Timeout:
            raise SpaitialError("spaitial_timeout", retryable=True) from None
        except requests.RequestException as exc:
            raise SpaitialError(
                "spaitial_connection_error",
                message=type(exc).__name__,
                retryable=True,
            ) from None

    def _api(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_redirects: bool = True,
        stream: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "headers": self._auth_headers(headers),
            "allow_redirects": allow_redirects,
        }
        if json_body is not None:
            kwargs["json"] = json_body
        if params:
            kwargs["params"] = dict(params)
        if stream:
            kwargs["stream"] = True
        return self._send(method, f"{self._base_url}{path}", **kwargs)

    def _ok_json(self, response: Any, *, ok: tuple[int, ...] = (200, 201, 202)) -> dict[str, Any]:
        if response.status_code not in ok:
            raise _error_from_response(response)
        body = _json(response)
        if not isinstance(body, dict):
            raise SpaitialError(
                "spaitial_bad_response",
                http_status=int(response.status_code),
                retryable=False,
            )
        return body

    # -- reads ------------------------------------------------------------

    def quote(self, frame_count: int) -> dict[str, Any]:
        frames = _frame_count(frame_count)
        response = self._api(
            "GET",
            "/captures/process-quote",
            params={"model": MODEL, "frame_count": frames},
        )
        return self._ok_json(response, ok=(200,))

    def status(self, request_id: str) -> dict[str, Any]:
        rid = _request_id(request_id)
        return self._ok_json(self._api("GET", f"/worlds/requests/{rid}/status"), ok=(200,))

    def result(self, request_id: str) -> dict[str, Any]:
        rid = _request_id(request_id)
        return self._ok_json(self._api("GET", f"/worlds/requests/{rid}"), ok=(200,))

    # -- upload -----------------------------------------------------------

    def upload_zip(self, path: Path, *, frame_count: int) -> str:
        """Upload a capture ZIP; return its ``file_id``."""
        frames = _frame_count(frame_count)
        path = Path(path)
        try:
            total = path.stat().st_size
        except OSError:
            raise SpaitialError("spaitial_zip_unreadable") from None
        if total < 1:
            raise SpaitialError("spaitial_zip_unreadable", message="empty file")
        grant = self._ok_json(
            self._api(
                "POST",
                "/files/upload-url",
                json_body={
                    "content_type": "application/zip",
                    "file_size": total,
                    "frame_count": frames,
                    "model": MODEL,
                },
            ),
            ok=(200, 201),
        )
        file_id = _file_id(str(grant.get("file_id") or ""))
        upload_url = grant.get("upload_url")
        if not isinstance(upload_url, str) or not upload_url:
            raise SpaitialError("spaitial_bad_response", message="no upload url")
        max_size = grant.get("max_size_bytes")
        if isinstance(max_size, int) and total > max_size:
            raise SpaitialError("spaitial_zip_too_large", message=f"{total} > {max_size}")
        try:
            self._put_resumable(upload_url, path, total)
        except SpaitialError:
            # The grant is a free, unused upload; drop it so open uploads (16
            # at most) are not left behind. Best effort only.
            try:
                self.delete_file(file_id)
            except SpaitialError:
                pass
            raise
        return file_id

    def _put_resumable(self, upload_url: str, path: Path, total: int) -> None:
        assert UPLOAD_CHUNK_BYTES % _GCS_QUANTUM == 0
        offset = 0
        # A server that keeps answering 308 without moving on must not loop us.
        remaining_rounds = total // _GCS_QUANTUM + 16
        try:
            handle = path.open("rb")
        except OSError:
            raise SpaitialError("spaitial_zip_unreadable") from None
        with handle:
            while True:
                remaining_rounds -= 1
                if remaining_rounds < 0:
                    raise SpaitialError("spaitial_upload_incomplete", retryable=True)
                handle.seek(offset)
                chunk = handle.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    raise SpaitialError("spaitial_upload_incomplete")
                end = offset + len(chunk) - 1
                response = self._send(
                    "PUT",
                    upload_url,
                    data=chunk,
                    headers={
                        "Content-Range": f"bytes {offset}-{end}/{total}",
                        "Content-Type": "application/zip",
                        "User-Agent": self._user_agent,
                    },
                )
                status = int(response.status_code)
                if status in (200, 201):
                    if end + 1 != total:
                        raise SpaitialError("spaitial_upload_incomplete", http_status=status)
                    return
                if status == 308:
                    offset = _next_offset(response)
                    if offset >= total:
                        raise SpaitialError("spaitial_upload_incomplete", http_status=status)
                    continue
                # Do not parse the body: it is the storage host's, not ours.
                raise SpaitialError(
                    "spaitial_upload_failed",
                    http_status=status,
                    retryable=status >= 500 or status in (408, 429),
                    retry_after=_retry_after(response) if status == 429 else None,
                )

    # -- paid call --------------------------------------------------------

    def create_world(
        self,
        *,
        file_id: str,
        title: str,
        idempotency_key: str,
        admission: Mapping[str, Any],
    ) -> str:
        """Create a world (the only paid call); return its ``request_id``.

        ``admission`` is the caller's paid admission record and must be a
        non-empty mapping; the client does not read it, it only makes the guard
        visible at the call site.
        """
        if not isinstance(admission, Mapping) or not admission:
            raise SpaitialError("spaitial_paid_call_without_admission")
        fid = _file_id(file_id)
        if not isinstance(idempotency_key, str) or not _IDEMPOTENCY_RE.match(idempotency_key):
            raise SpaitialError("spaitial_invalid_idempotency_key")
        response = self._api(
            "POST",
            "/worlds",
            json_body={
                "model": MODEL,
                "title": str(title)[:200],
                "input": {
                    "type": "capture_bundle",
                    "zip": {"type": "file_id", "file_id": fid},
                },
            },
            headers={"Idempotency-Key": idempotency_key},
        )
        body = self._ok_json(response, ok=(200, 202))
        return _request_id(str(body.get("request_id") or ""))

    # -- exports and artifacts -------------------------------------------

    def request_export(self, request_id: str, export_type: str) -> str:
        """Ask for an export; return ``"ready"`` (200) or ``"building"`` (202)."""
        rid = _request_id(request_id)
        kind = _export_type(export_type)
        response = self._api("POST", f"/worlds/requests/{rid}/exports/{kind}")
        if response.status_code == 200:
            return "ready"
        if response.status_code == 202:
            return "building"
        raise _error_from_response(response)

    def download_export(
        self, request_id: str, export_type: str, dest: Path, *, max_bytes: int
    ) -> Path:
        rid = _request_id(request_id)
        kind = _export_type(export_type)
        return self._download(
            f"/worlds/requests/{rid}/exports/{kind}", {"download": "1"}, Path(dest), max_bytes
        )

    def download_simulation_artifact(
        self, request_id: str, artifact: str, dest: Path, *, max_bytes: int
    ) -> Path:
        rid = _request_id(request_id)
        name = _artifact(artifact)
        return self._download(f"/worlds/requests/{rid}/simulation/{name}", None, Path(dest), max_bytes)

    def _download(
        self, path: str, params: Mapping[str, Any] | None, dest: Path, max_bytes: int
    ) -> Path:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise SpaitialError("spaitial_invalid_max_bytes")
        first = self._api("GET", path, params=params, allow_redirects=False)
        status = int(first.status_code)
        if status not in _REDIRECT_STATUSES:
            raise _error_from_response(first)
        signed = first.headers.get("Location") if first.headers else None
        if not signed:
            raise SpaitialError("spaitial_bad_response", http_status=status)
        # Never follow a redirect off TLS: the signed URL carries the access.
        if not isinstance(signed, str) or urlsplit(signed).scheme.lower() != "https":
            raise SpaitialError("spaitial_insecure_redirect", http_status=status)
        # Signed host: no Authorization header, and the URL is used once.
        response = self._send(
            "GET",
            signed,
            headers={"User-Agent": self._user_agent},
            stream=True,
            allow_redirects=False,
        )
        try:
            code = int(response.status_code)
            if code != 200:
                raise SpaitialError(
                    "spaitial_download_failed",
                    http_status=code,
                    retryable=code >= 500 or code in (403, 408, 429),
                    retry_after=_retry_after(response) if code == 429 else None,
                )
            declared = response.headers.get("Content-Length") if response.headers else None
            if declared is not None:
                try:
                    if int(declared) > max_bytes:
                        raise SpaitialError("spaitial_download_too_large")
                except ValueError:
                    pass
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
            tmp = Path(tmp_name)
            try:
                written = 0
                with os.fdopen(fd, "wb") as out:
                    try:
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            if not block:
                                continue
                            written += len(block)
                            if written > max_bytes:
                                raise SpaitialError("spaitial_download_too_large")
                            out.write(block)
                    except requests.RequestException as exc:
                        raise SpaitialError(
                            "spaitial_connection_error",
                            message=type(exc).__name__,
                            retryable=True,
                        ) from None
                tmp.replace(dest)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        finally:
            response.close()
        return dest

    # -- cancel and delete ------------------------------------------------

    def cancel(self, request_id: str) -> bool:
        """True when cancelled; False when it can no longer be (or is gone)."""
        rid = _request_id(request_id)
        response = self._api("POST", f"/worlds/requests/{rid}/cancel")
        if 200 <= response.status_code < 300:
            return True
        error = _error_from_response(response)
        if error.code == "REQUEST_NOT_CANCELLABLE" or response.status_code == 404:
            return False
        raise error

    def delete_world(self, request_id: str) -> bool:
        rid = _request_id(request_id)
        return self._delete(f"/worlds/requests/{rid}")

    def delete_file(self, file_id: str) -> bool:
        fid = _file_id(file_id)
        return self._delete(f"/files/{fid}")

    def _delete(self, path: str) -> bool:
        response = self._api("DELETE", path)
        if 200 <= response.status_code < 300 or response.status_code == 404:
            return True
        error = _error_from_response(response)
        if error.code == "RESOURCE_NOT_DELETABLE":
            return False
        raise error


def _next_offset(response: Any) -> int:
    """Where to resume after a 308: one past the last byte GCS says it holds."""
    raw = response.headers.get("Range") if response.headers else None
    if not raw:
        return 0
    match = re.match(r"^bytes=0-(\d+)$", str(raw).strip())
    if not match:
        raise SpaitialError("spaitial_upload_failed", http_status=308)
    return int(match.group(1)) + 1
