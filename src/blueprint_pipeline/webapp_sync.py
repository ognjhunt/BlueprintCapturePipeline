"""The signed transport to the WebApp: endpoint check, sync token, request signature.

Every Pipeline-to-WebApp push signs its body with the token this module loads
(``website_task_context.website_webapp_request`` is the one sender).
"""

from __future__ import annotations

import hmac
import os
import stat
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

PIPELINE_SYNC_TOKEN_FILE_ENV = "PIPELINE_SYNC_TOKEN_FILE"


class WebappSyncError(RuntimeError):
    """Raised when pipeline-to-webapp sync is configured as required and fails."""


def validated_https_sync_url(value: str) -> str:
    """Return an operator-configured HTTPS endpoint after fail-closed URL checks."""

    text = str(value or "").strip()
    parsed = urlsplit(text)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError("webapp_sync_endpoint_must_be_credential_free_https_url")
    return text


def _string_env(name: str) -> str:
    value = os.getenv(name)
    return value.strip() if isinstance(value, str) else ""


def _int_env(name: str, default: int) -> int:
    raw = _string_env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class PipelineSyncTokenError(RuntimeError):
    """The canonical file-backed WebApp synchronization token is unavailable."""


def load_pipeline_sync_token(
    *,
    token: str | None = None,
    token_file_path: str | Path | None = None,
    require_file: bool = False,
) -> str:
    """Resolve a sync token without exposing its bytes in errors or receipts."""

    if token is not None:
        resolved = str(token).strip()
        if not resolved:
            raise PipelineSyncTokenError("pipeline_sync_token_missing")
        if require_file:
            raise PipelineSyncTokenError("pipeline_sync_token_file_required")
        return resolved
    raw_path = str(
        token_file_path or os.getenv(PIPELINE_SYNC_TOKEN_FILE_ENV) or ""
    ).strip()
    if raw_path:
        path = Path(raw_path).expanduser()
        descriptor = -1
        try:
            if path.is_symlink():
                raise PipelineSyncTokenError("pipeline_sync_token_file_unsafe")
            descriptor = os.open(
                path,
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
            metadata = os.fstat(descriptor)
            mode = stat.S_IMODE(metadata.st_mode)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or mode & ~0o640
                or not mode & 0o440
            ):
                raise PipelineSyncTokenError("pipeline_sync_token_file_unsafe")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                payload = stream.read(4097)
        except PipelineSyncTokenError:
            raise
        except OSError as exc:
            raise PipelineSyncTokenError(
                "pipeline_sync_token_file_unavailable"
            ) from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        if len(payload) > 4096:
            raise PipelineSyncTokenError("pipeline_sync_token_file_unsafe")
        try:
            resolved = payload.decode("utf-8").strip()
        except UnicodeError as exc:
            raise PipelineSyncTokenError(
                "pipeline_sync_token_file_unavailable"
            ) from exc
        if not resolved:
            raise PipelineSyncTokenError("pipeline_sync_token_missing")
        return resolved
    if require_file:
        raise PipelineSyncTokenError("pipeline_sync_token_file_required")
    resolved = str(os.getenv("PIPELINE_SYNC_TOKEN") or "").strip()
    if not resolved:
        raise PipelineSyncTokenError("pipeline_sync_token_missing")
    return resolved


def _pipeline_sync_headers(sync_token: str, body: bytes) -> dict[str, str]:
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    signature = hmac.new(
        sync_token.encode("utf-8"),
        f"{timestamp}.".encode() + body,
        sha256,
    ).hexdigest()
    return {
        "Content-Type": "application/json",
        "X-Blueprint-Pipeline-Timestamp": timestamp,
        "X-Blueprint-Pipeline-Signature": f"sha256={signature}",
    }
