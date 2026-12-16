"""Authenticated HTTP facade for Blueprint WebApp-to-Pipeline control traffic.

It accepts the WebApp's signed requests about a website job: the withdrawal of a capture, the
company's request for the job's simulation, the clip and simulation downloads, and the
preparation status. Every route is signed and WebApp-only; nothing here runs a paid provider.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import re
import stat

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .common import ensure_dir, read_json_any
from .live_pipeline_intake_runtime_controls import (
    CONTROL_PLANE_OUTPUT_PATH_ENV,
    DEFAULT_INTAKE_MAX_BODY_BYTES as DEFAULT_INTAKE_MAX_BODY_BYTES,
    DEFAULT_INTAKE_MAX_CONCURRENT as DEFAULT_INTAKE_MAX_CONCURRENT,
    DEFAULT_INTAKE_MAX_JSON_DEPTH as DEFAULT_INTAKE_MAX_JSON_DEPTH,
    DEFAULT_INTAKE_MAX_JSON_ITEMS as DEFAULT_INTAKE_MAX_JSON_ITEMS,
    DEFAULT_INTAKE_MAX_QUEUE_FILES as DEFAULT_INTAKE_MAX_QUEUE_FILES,
    DEFAULT_INTAKE_MAX_STORAGE_BYTES as DEFAULT_INTAKE_MAX_STORAGE_BYTES,
    DEFAULT_INTAKE_RATE_LIMIT_PER_MINUTE as DEFAULT_INTAKE_RATE_LIMIT_PER_MINUTE,
    DEFAULT_MANIFEST_PATH,
    INTAKE_MAX_BODY_BYTES_ENV as INTAKE_MAX_BODY_BYTES_ENV,
    INTAKE_MAX_CONCURRENT_ENV as INTAKE_MAX_CONCURRENT_ENV,
    INTAKE_MAX_JSON_DEPTH_ENV as INTAKE_MAX_JSON_DEPTH_ENV,
    INTAKE_MAX_JSON_ITEMS_ENV as INTAKE_MAX_JSON_ITEMS_ENV,
    INTAKE_MAX_QUEUE_FILES_ENV as INTAKE_MAX_QUEUE_FILES_ENV,
    INTAKE_MAX_STORAGE_BYTES_ENV as INTAKE_MAX_STORAGE_BYTES_ENV,
    INTAKE_RATE_LIMIT_PER_MINUTE_ENV as INTAKE_RATE_LIMIT_PER_MINUTE_ENV,
    _admission_state_paths as _admission_state_paths,
    _claim_intake_admission as _claim_intake_admission,
    _release_intake_admission as _release_intake_admission,
    _string as _string,
    build_require_admission,
)
from .capture_audio_minimization import media_tool_blockers
from .core.security_controls import strict_identifier
from .control_plane_disk_budget import (
    ControlPlaneDiskBudgetError,
    disk_headroom,
    parse_role_targets,
)
from .control_plane_capacity_evidence import CHAIN_ROLES


# This constant names an environment variable; it is not a credential value.
INTAKE_TOKEN_ENV = "BLUEPRINT_LIVE_PIPELINE_INTAKE_TOKEN"  # nosec B105
INTAKE_ALLOW_LEGACY_BEARER_ENV = "BLUEPRINT_LIVE_PIPELINE_INTAKE_ALLOW_LEGACY_BEARER"
INTAKE_MAX_CLOCK_SKEW_SECONDS_ENV = "BLUEPRINT_LIVE_PIPELINE_INTAKE_MAX_CLOCK_SKEW_SECONDS"
INTAKE_CAPTURE_ROOT_BY_SITE_ENV = "BLUEPRINT_LIVE_PIPELINE_CAPTURE_ROOT_BY_SITE_JSON"
INTAKE_CLIENT_SECRETS_ENV = "BLUEPRINT_LIVE_PIPELINE_CLIENT_SECRETS_JSON"
INTAKE_CLIENT_ROOTS_ENV = "BLUEPRINT_LIVE_PIPELINE_CLIENT_ROOTS_JSON"
INTAKE_NONCE_STORE_DIR_ENV = "BLUEPRINT_LIVE_PIPELINE_NONCE_STORE_DIR"
CONTROL_PLANE_DISK_RESERVATION_ROOT_ENV = (
    "BLUEPRINT_CONTROL_PLANE_DISK_RESERVATION_ROOT"
)
CONTROL_PLANE_DISK_TARGET_ROOT_ENV = "BLUEPRINT_CONTROL_PLANE_DISK_TARGET_ROOT"
INTAKE_SCHEMA_VERSION = "blueprint_live_pipeline_intake_service.v1"
PIPELINE_SOURCE_COMMIT_ENV = "BLUEPRINT_SOURCE_COMMIT"
DEPLOYMENT_IDENTITY_SCHEMA_VERSION = "blueprint_pipeline_deployment_identity.v1"
DEFAULT_INTAKE_MAX_CLOCK_SKEW_SECONDS = 5 * 60
# Retained as an inert compatibility surface for older tests/importers. Replay
# authority is the shared filesystem store below, never this process-local map.
_INTAKE_NONCE_CACHE: Dict[str, float] = {}


def _truthy(value: Any) -> bool:
    return _string(value).lower() in {"1", "true", "yes", "on"}


def _mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _manifest_path() -> Path:
    return Path(os.getenv(CONTROL_PLANE_OUTPUT_PATH_ENV) or DEFAULT_MANIFEST_PATH).expanduser()


def _read_mapping_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    payload = read_json_any(path)
    return dict(payload) if isinstance(payload, Mapping) else {}


def _parse_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _string(value)
    if not text:
        return None
    normalized = text.removesuffix("Z") + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _intake_max_clock_skew_seconds() -> float:
    configured = _string(os.getenv(INTAKE_MAX_CLOCK_SKEW_SECONDS_ENV))
    if not configured:
        return float(DEFAULT_INTAKE_MAX_CLOCK_SKEW_SECONDS)
    try:
        parsed = float(configured)
    except ValueError:
        return float(DEFAULT_INTAKE_MAX_CLOCK_SKEW_SECONDS)
    return parsed if parsed > 0 else float(DEFAULT_INTAKE_MAX_CLOCK_SKEW_SECONDS)


def _strip_sha256_prefix(value: str) -> str:
    return re.sub(r"^sha256=", "", _string(value), flags=re.IGNORECASE)


def _valid_intake_nonce(value: str) -> bool:
    nonce = _string(value)
    return bool(8 <= len(nonce) <= 160 and re.fullmatch(r"[A-Za-z0-9_.:-]+", nonce))


def _client_secrets() -> Dict[str, str]:
    raw = _string(os.getenv(INTAKE_CLIENT_SECRETS_ENV))
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    return {
        strict_identifier(key, field="client_id", max_length=80): _string(value)
        for key, value in payload.items()
        if _string(value)
    }


def _nonce_store_dir() -> Path:
    configured = _string(os.getenv(INTAKE_NONCE_STORE_DIR_ENV))
    root = (
        Path(configured).expanduser().resolve()
        if configured
        else _manifest_path().expanduser().resolve().parent / "intake_nonce_store"
    )
    ensure_dir(root)
    try:
        if stat.S_IMODE(root.stat().st_mode) != 0o700:
            root.chmod(0o700)
        installed_mode = stat.S_IMODE(root.stat().st_mode)
    except OSError as exc:
        raise RuntimeError("intake_nonce_store_permission_install_failed") from exc
    if not root.is_dir() or installed_mode != 0o700:
        raise RuntimeError("intake_nonce_store_permission_install_failed")
    return root


def _claim_intake_nonce(*, client_id: str, nonce: str, now: float, max_age_seconds: float) -> bool:
    """Atomic replay protection and report-only bounded retention observations."""
    from .intake_nonce_retention import NonceStoreError, REPORT_FILE, claim, sweep
    try:
        root = _nonce_store_dir()
        accepted = claim(root, client_id=client_id, nonce=nonce, now=now, max_age_seconds=max_age_seconds)
        report = root / REPORT_FILE
        if not report.exists() or now - report.stat().st_mtime >= 60:
            sweep(root, now=now, limit=64,
                  apply=_truthy(os.getenv("BLUEPRINT_INTAKE_NONCE_CLEANUP_ENABLED")))
        return accepted
    except (NonceStoreError, OSError) as exc:
        # A disk/clock/unknown-state failure must never make a nonce replayable.
        raise HTTPException(status_code=503, detail=(str(exc) if isinstance(exc, NonceStoreError)
                             else "intake_nonce_store_unavailable")) from exc


def _nonce_retention_health() -> dict[str, Any]:
    """Expose bounded counts only; health reads create no security state."""
    from .intake_nonce_retention import REPORT_FILE
    configured = _string(os.getenv(INTAKE_NONCE_STORE_DIR_ENV))
    root = (Path(configured).expanduser() if configured
            else _manifest_path().expanduser().resolve().parent / "intake_nonce_store")
    path = root / REPORT_FILE
    if path.is_symlink():
        return {"status": "unavailable"}
    value = _read_mapping_file(path)
    if value.get("schema_version") != "blueprint_intake_nonce_retention_report.v1":
        return {"status": "not_observed", "default_mode": "report_only"}
    return {"status": "observed", **{key: value.get(key) for key in (
        "observed_at_epoch", "mode", "inspection_limit", "canonical_filenames_discovered",
        "record_inspection_truncated", "free_bytes", "free_inodes", "observation_scope",
        "inspected", "expired", "fresh", "unproven", "reclaimed", "inspected_bytes", "expired_bytes",
        "discovery_entries_examined", "discovery_entry_limit", "discovery_time_budget_seconds",
        "discovery_elapsed_seconds", "discovery_time_budget_reached", "discovery_continuation_scope",
        "directory_pass_completed", "inventory_complete")}}


def _build_intake_signature(
    *, secret: str, timestamp: str, client_id: str, nonce: str, body: bytes
) -> str:
    canonical = f"{timestamp}.{client_id}.{nonce}.".encode("utf-8") + body
    return hmac.new(secret.encode("utf-8"), canonical, "sha256").hexdigest()


def _verify_intake_signature(
    *,
    secret: str,
    timestamp: str,
    client_id: str,
    nonce: str,
    signature: str,
    body: bytes,
    now: float | None = None,
) -> None:
    parsed_timestamp = _parse_timestamp(timestamp)
    if parsed_timestamp is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid intake signature timestamp",
        )
    max_skew = _intake_max_clock_skew_seconds()
    current = time.time() if now is None else now
    if abs(current - parsed_timestamp) > max_skew:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="intake signature timestamp outside replay window",
        )
    if not _valid_intake_nonce(nonce):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid intake signature nonce",
        )
    expected = _build_intake_signature(
        secret=secret,
        timestamp=_string(timestamp),
        client_id=client_id,
        nonce=_string(nonce),
        body=body,
    )
    provided = _strip_sha256_prefix(signature)
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid intake signature",
        )
    if not _claim_intake_nonce(
        client_id=client_id,
        nonce=_string(nonce),
        now=current,
        max_age_seconds=max_skew,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="replayed intake signature nonce",
        )


def _capture_root_map() -> Dict[str, Path]:
    raw = _string(os.getenv(INTAKE_CAPTURE_ROOT_BY_SITE_ENV))
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    roots: Dict[str, Path] = {}
    for key, value in payload.items():
        text_key = _string(key)
        text_value = _string(value)
        if text_key and text_value:
            roots[text_key] = Path(text_value).expanduser().resolve()
    return roots


def _client_root_map() -> Dict[str, Dict[str, Path]]:
    """Return authenticated-client -> server-owned site/root mappings."""

    raw = _string(os.getenv(INTAKE_CLIENT_ROOTS_ENV))
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    result: Dict[str, Dict[str, Path]] = {}
    for raw_client_id, raw_roots in payload.items():
        try:
            client_id = strict_identifier(
                raw_client_id,
                field="client_id",
                max_length=80,
            )
        except ValueError:
            continue
        if isinstance(raw_roots, str) and _string(raw_roots):
            result[client_id] = {"default": Path(raw_roots).expanduser().resolve()}
            continue
        if not isinstance(raw_roots, Mapping):
            continue
        roots: Dict[str, Path] = {}
        for key, value in raw_roots.items():
            root = _string(value)
            if _string(key) and root:
                roots[_string(key)] = Path(root).expanduser().resolve()
        if roots:
            result[client_id] = roots
    return result


def _request_scope_keys(payload: Mapping[str, Any]) -> list[str]:
    site_package = _mapping(payload.get("site_package") or payload.get("sitePackage"))
    source = _mapping(payload.get("source"))
    selection = _mapping(source.get("selection_state") or source.get("selectionState"))
    values = [
        site_package.get("site_slug") or site_package.get("siteSlug"),
        site_package.get("site_submission_id") or site_package.get("siteSubmissionId"),
        site_package.get("capture_job_id") or site_package.get("captureJobId"),
        site_package.get("capture_id") or site_package.get("captureId"),
        payload.get("site_slug") or payload.get("siteSlug"),
        payload.get("site_submission_id") or payload.get("siteSubmissionId"),
        payload.get("capture_job_id") or payload.get("captureJobId"),
        payload.get("capture_id") or payload.get("captureId"),
        selection.get("site_slug") or selection.get("siteSlug"),
    ]
    return [text for value in values if (text := _string(value))]


def _server_capture_root_for_client(
    *,
    payload: Mapping[str, Any],
    client_id: str,
    manifest_capture_root: Path | None,
) -> Path | None:
    client_roots = _client_root_map()
    if client_roots:
        scoped = client_roots.get(client_id)
        if not scoped:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="authenticated client has no capture-root scope",
            )
        for key in _request_scope_keys(payload):
            if key in scoped:
                return scoped[key]
        if "default" in scoped:
            return scoped["default"]
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="request site is outside authenticated client scope",
        )
    return manifest_capture_root


async def _require_token(
    request: Request,
    authorization: str | None = Header(default=None),
    x_blueprint_intake_token: str | None = Header(default=None),
    x_blueprint_pipeline_timestamp: str | None = Header(default=None),
    x_blueprint_pipeline_signature: str | None = Header(default=None),
    x_blueprint_pipeline_nonce: str | None = Header(default=None),
    x_blueprint_pipeline_client_id: str | None = Header(default=None),
) -> str:
    shared_secret = _string(os.getenv(INTAKE_TOKEN_ENV))
    client_secrets = _client_secrets()
    if not shared_secret and not client_secrets:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="intake client secrets are not configured",
        )
    timestamp_header = _string(x_blueprint_pipeline_timestamp)
    signature_header = _string(x_blueprint_pipeline_signature)
    nonce_header = _string(x_blueprint_pipeline_nonce)
    if timestamp_header or signature_header or nonce_header:
        if not (timestamp_header and signature_header and nonce_header):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="intake signature requires timestamp, signature, and nonce headers",
            )
        try:
            client_id = strict_identifier(
                x_blueprint_pipeline_client_id,
                field="client_id",
                max_length=80,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="signed intake requires a valid client identity",
            ) from exc
        if client_secrets and client_id not in client_secrets:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="unknown intake client identity",
            )
        expected = client_secrets.get(client_id) or shared_secret
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="intake client has no configured signing secret",
            )
        _verify_intake_signature(
            secret=expected,
            timestamp=timestamp_header,
            client_id=client_id,
            nonce=nonce_header,
            signature=signature_header,
            body=await request.body(),
        )
        request.state.intake_client_id = client_id
        return client_id

    if not _truthy(os.getenv(INTAKE_ALLOW_LEGACY_BEARER_ENV)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="intake requires HMAC signature and nonce headers",
        )

    provided = _string(x_blueprint_intake_token)
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = _string(token)
    if not provided or not shared_secret or not hmac.compare_digest(provided, shared_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid intake token",
        )
    request.state.intake_client_id = "legacy-bearer"
    return "legacy-bearer"


_require_admission = build_require_admission(_require_token)


def running_source_commit(module_path: str | Path | None = None) -> str:
    """The commit of the checkout this process is importing code from.

    A deployment is activated by pointing a symlink at a detached worktree
    named for its commit, and that worktree's ``HEAD`` is the commit. Reading it
    asks the running code what it is instead of asking an environment variable
    what someone last declared it to be.

    Deliberately no ``git`` subprocess: the control-plane units run hardened,
    and a release worktree's HEAD is a plain file holding the SHA. A HEAD
    holding a symbolic ref is not a release worktree and is not answered for.
    """

    start = Path(module_path or __file__).resolve()
    for candidate in (start, *start.parents):
        marker = candidate / ".git"
        if not marker.exists():
            continue
        if marker.is_dir():
            head_path = marker / "HEAD"
        else:
            try:
                pointer = marker.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
            if not pointer.startswith("gitdir:"):
                return ""
            head_path = Path(pointer.split(":", 1)[1].strip()) / "HEAD"
        try:
            head = head_path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            return ""
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else ""
    return ""


def _configured_disk_headroom() -> Dict[str, Any]:
    reservation_root = _string(os.getenv(CONTROL_PLANE_DISK_RESERVATION_ROOT_ENV))
    target_root = _string(os.getenv(CONTROL_PLANE_DISK_TARGET_ROOT_ENV))
    if not reservation_root or not target_root:
        return {
            "schema_version": "control_plane_disk_headroom.v1",
            "status": "unconfigured",
            "refused_roles": [],
        }
    try:
        return disk_headroom(
            target_root=target_root,
            reservation_root=reservation_root,
            # Diagnostics must not occupy every intake worker waiting for an
            # admission publisher. Busy headroom remains unknown/fail-closed.
            lock_nonblocking=True,
            role_targets=parse_role_targets(
                os.getenv("BLUEPRINT_CONTROL_PLANE_DISK_ROLE_TARGETS")
            ),
        )
    except (ControlPlaneDiskBudgetError, OSError) as exc:
        return {
            "schema_version": "control_plane_disk_headroom.v1",
            "status": "unknown_fail_closed",
            "error_code": "control_plane_disk_budget_lock_busy" if isinstance(exc, ControlPlaneDiskBudgetError)
            and str(exc) == "control_plane_disk_budget_lock_busy" else "control_plane_disk_headroom_unavailable",
            "refused_roles": list(CHAIN_ROLES),
        }


def deployment_identity_payload(module_path: str | Path | None = None) -> Dict[str, Any]:
    """Report which commit is running, and refuse to report a contradicted one.

    The environment variable had been the only source, which made it a claim
    nobody checked: activate release B without updating it and the endpoint
    reports A while the service runs B. It also had to be hand-edited on every
    deploy -- a step a host restored from an image never performs, leaving a
    confident and wrong answer behind.

    The running checkout is authoritative. The variable is still honoured where
    there is no checkout to read, and a variable that disagrees with the code it
    describes proves nothing at all.
    """

    declared = _string(os.getenv(PIPELINE_SOURCE_COMMIT_ENV)).lower()
    declared_valid = re.fullmatch(r"[0-9a-f]{40}", declared) is not None
    observed = running_source_commit(module_path)
    headroom = _configured_disk_headroom()
    # Beta capture privacy: sound removal needs ffmpeg on this host.
    media_blockers = media_tool_blockers()
    if observed and declared_valid and observed != declared:
        return {
            "schema_version": DEPLOYMENT_IDENTITY_SCHEMA_VERSION,
            "service_schema_version": INTAKE_SCHEMA_VERSION,
            "commit_proven": False,
            "source_commit": None,
            "source_commit_source": "conflicting",
            "blockers": ["deployment_identity_declared_commit_conflicts_with_running_checkout", *media_blockers],
            "claim_ceiling": "deployed_service_identity_only",
            "disk_headroom": headroom,
        }
    if observed:
        source_commit, source, proven = observed, "running_checkout", True
    elif declared_valid:
        source_commit, source, proven = declared, "environment", True
    else:
        source_commit, source, proven = "", "none", False
    return {
        "schema_version": DEPLOYMENT_IDENTITY_SCHEMA_VERSION,
        "service_schema_version": INTAKE_SCHEMA_VERSION,
        "commit_proven": proven,
        "source_commit": source_commit or None,
        "source_commit_source": source,
        "blockers": ([] if proven else ["deployment_identity_source_commit_unavailable"]) + media_blockers,
        "claim_ceiling": "deployed_service_identity_only",
        "disk_headroom": headroom,
    }


DEPLOYMENT_DIAGNOSTIC_TIMEOUT_SECONDS = 2.0


def create_app() -> FastAPI:
    app = FastAPI(title="Blueprint Live Pipeline Intake", version=INTAKE_SCHEMA_VERSION)

    # Sync intake handlers share AnyIO's finite worker pool. A busy handler
    # must not queue release identity behind that work (including shutdown
    # diagnostics). Keep at most one independent probe in flight; a timeout
    # does not cancel it and polling cannot create an unbounded thread queue.
    identity_probe: asyncio.Task | None = None

    @app.get("/api/live-pipeline/version")
    async def deployment_identity() -> JSONResponse:
        nonlocal identity_probe
        if identity_probe is None or identity_probe.done():
            identity_probe = asyncio.create_task(asyncio.to_thread(deployment_identity_payload))
        try:
            payload = await asyncio.wait_for(asyncio.shield(identity_probe),
                                             DEPLOYMENT_DIAGNOSTIC_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            payload = {
                "schema_version": DEPLOYMENT_IDENTITY_SCHEMA_VERSION,
                "service_schema_version": INTAKE_SCHEMA_VERSION,
                "commit_proven": False, "source_commit": None,
                "source_commit_source": "unavailable",
                "blockers": ["deployment_identity_probe_timeout"],
                "claim_ceiling": "deployed_service_identity_only",
                "disk_headroom": {"schema_version": "control_plane_disk_headroom.v1",
                                  "status": "unknown_fail_closed", "refused_roles": list(CHAIN_ROLES),
                                  "error_code": "deployment_identity_probe_timeout"},
            }
        return JSONResponse(status_code=200 if payload["commit_proven"] else 503, content=payload)

    @app.get("/api/live-pipeline/health")
    @app.get("/health")
    def health() -> Dict[str, Any]:
        manifest_path = _manifest_path()
        authentication_configured = bool(_string(os.getenv(INTAKE_TOKEN_ENV)) or _client_secrets())
        return {
            "ok": True,
            "schema_version": INTAKE_SCHEMA_VERSION,
            "control_plane_ready": manifest_path.is_file(),
            "authentication_configured": authentication_configured,
            "token_configured": authentication_configured,
            "signed_intake_required": not _truthy(os.getenv(INTAKE_ALLOW_LEGACY_BEARER_ENV)),
            "legacy_bearer_enabled": _truthy(os.getenv(INTAKE_ALLOW_LEGACY_BEARER_ENV)),
            "shared_nonce_store_enabled": True,
            "nonce_retention": _nonce_retention_health(),
            "server_capture_root_mapping_enforced": True,
            "bounded_admission_enabled": True,
        }

    from .website_capture_withdrawal_http import register_server_website_withdrawal_routes
    register_server_website_withdrawal_routes(app, require_admission=_require_admission,
        manifest_path_provider=_manifest_path, resolve_client_root=_server_capture_root_for_client)
    from .website_preparation_status_http import register_website_preparation_status_routes
    register_website_preparation_status_routes(app, require_admission=_require_admission)
    from .website_company_clip_http import register_website_company_clip_routes
    register_website_company_clip_routes(app, require_admission=_require_admission)
    from .website_simulation_http import register_website_simulation_routes
    register_website_simulation_routes(app, require_admission=_require_admission)

    return app


app = create_app()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the live Pipeline intake HTTP service.")
    parser.add_argument(
        "--host", default=os.getenv("BLUEPRINT_LIVE_PIPELINE_INTAKE_HOST", "127.0.0.1")
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")))
    args = parser.parse_args(argv)
    import uvicorn

    uvicorn.run(
        "blueprint_pipeline.live_pipeline_intake_service:app", host=args.host, port=args.port
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
