"""The private artifact store (Backblaze B2 through the S3 API): client, exact-bytes publication, readback.

The company clip and the simulation package are archived here by digest under a name for the capture, so
withdrawal deletion finds every version by that name (``website_capture_withdrawal_deletion``). Credentials
are files named by environment variables the host sets; nothing here reads a secret value into a record.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from blueprint_pipeline.s3_compatible_transport import s3_compatible_client

DEFAULT_KEY_PREFIX = "blueprint/arm-decision-proof-v1/configured-scenes"
LARGE_ARTIFACT_KEY_PREFIX = f"{DEFAULT_KEY_PREFIX}/artifacts"
_RANGE_READBACK_THRESHOLD_BYTES = 32 * 1024 * 1024
_RANGE_READBACK_CHUNK_BYTES = 8 * 1024 * 1024
_RANGE_READBACK_CONCURRENCY = 4
_SAFE_KEY_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,191}")

_ARTIFACT_STORE_FILE_ENV = {
    "access_key": "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_ACCESS_KEY_ID_FILE",
    "secret_key": "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_SECRET_ACCESS_KEY_FILE",
    "bucket": "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_BUCKET_FILE",
    "endpoint": "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_ENDPOINT_URL_FILE",
    "region": "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_REGION_FILE",
}
_LEGACY_OBJECT_STORE_FILE_ENV = {
    "access_key": "BLUEPRINT_WAM_OBJECT_STORE_ACCESS_KEY_ID_FILE",
    "secret_key": "BLUEPRINT_WAM_OBJECT_STORE_SECRET_ACCESS_KEY_FILE",
    "bucket": "BLUEPRINT_WAM_OBJECT_STORE_BUCKET_FILE",
    "endpoint": "BLUEPRINT_WAM_OBJECT_STORE_ENDPOINT_URL_FILE",
    "region": "BLUEPRINT_WAM_OBJECT_STORE_REGION_FILE",
}
_EXPECTED_ARTIFACT_BUCKET_ENV = (
    "BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_EXPECTED_BUCKET"
)


class ArtifactObjectStoreError(RuntimeError):
    """A configured-scene object could not be published and read back."""


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return "sha256:" + digest.hexdigest(), size


def _private_file_value(environment_name: str, *, required: bool,
                        environ: Mapping[str, str] | None = None) -> str:
    raw_path = str((os.environ if environ is None else environ).get(environment_name) or "").strip()
    if not raw_path:
        if required:
            raise ArtifactObjectStoreError(
                f"configured_scene_object_store_configuration_missing:{environment_name}"
            )
        return ""
    path = Path(raw_path).expanduser()
    descriptor = -1
    try:
        if path.is_symlink():
            raise ArtifactObjectStoreError(
                "configured_scene_object_store_secret_file_unsafe"
            )
        descriptor = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        mode = stat.S_IMODE(metadata.st_mode)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or mode & ~0o640
            or not mode & 0o440
        ):
            raise ArtifactObjectStoreError(
                "configured_scene_object_store_secret_file_unsafe"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = stream.read(4097)
    except ArtifactObjectStoreError:
        raise
    except OSError as exc:
        raise ArtifactObjectStoreError(
            "configured_scene_object_store_secret_file_unavailable"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(payload) > 4096:
        raise ArtifactObjectStoreError(
            "configured_scene_object_store_secret_file_unsafe"
        )
    try:
        value = payload.decode("utf-8").strip()
    except UnicodeError as exc:
        raise ArtifactObjectStoreError(
            "configured_scene_object_store_secret_file_unavailable"
        ) from exc
    if required and not value:
        raise ArtifactObjectStoreError(
            f"configured_scene_object_store_configuration_missing:{environment_name}"
        )
    return value


def _file_environment_values(
    names: Mapping[str, str], *, require_endpoint_and_region: bool,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The five values a client is built from, each read by ``_private_file_value``."""

    return {
        key: _private_file_value(
            names[key],
            required=key in {"access_key", "secret_key", "bucket"} or require_endpoint_and_region,
            environ=environ,
        )
        for key in ("access_key", "secret_key", "bucket", "endpoint", "region")
    }


def _require_expected_artifact_bucket(bucket: str, *, environ: Mapping[str, str] | None = None) -> None:
    """Refuse a dedicated bucket other than the one ``..._EXPECTED_BUCKET`` names, when it names one."""

    expected = str(
        (os.environ if environ is None else environ).get(_EXPECTED_ARTIFACT_BUCKET_ENV) or ""
    ).strip()
    if expected and bucket != expected:
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_store_bucket_identity_mismatch"
        )


def verify_dedicated_artifact_store(environ: Mapping[str, str] | None = None) -> None:
    """Refuse, as the artifact client would, a dedicated B2 binding it cannot use.

    Everything ``_artifact_object_store_client`` does with a dedicated binding
    before its first request (promotion, ingestion and the member view all read
    B2 through it), and no request: every one of the five
    ``_ARTIFACT_STORE_FILE_ENV`` settings names a file ``_private_file_value``
    accepts -- a regular, non-symlink file of mode within 0640 holding at most
    4 KiB of non-empty UTF-8 -- the client builds from them exactly as there
    (botocore refuses a malformed endpoint or region only then), and the bucket
    is ``BLUEPRINT_TASK_EVALUATION_ARTIFACT_STORE_EXPECTED_BUCKET`` when that is
    set. Raises ``ArtifactObjectStoreError``.
    """

    try:
        _client, bucket = _client_from_file_environment(
            _ARTIFACT_STORE_FILE_ENV, require_endpoint_and_region=True, environ=environ
        )
    except ArtifactObjectStoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever stops the build stops promotion after the paid run
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_store_client_invalid"
        ) from exc
    _require_expected_artifact_bucket(bucket, environ=environ)


def _client_from_file_environment(
    names: Mapping[str, str], *, require_endpoint_and_region: bool = False,
    checksums_when_required: bool = False, path_style: bool = False,
    environ: Mapping[str, str] | None = None,
) -> tuple[Any, str]:
    try:
        import boto3  # type: ignore[import-not-found]
        from botocore.client import Config  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise ArtifactObjectStoreError(
            "configured_scene_object_store_client_unavailable"
        ) from exc
    values = _file_environment_values(
        names, require_endpoint_and_region=require_endpoint_and_region, environ=environ
    )
    access_key, secret_key, bucket = values["access_key"], values["secret_key"], values["bucket"]
    endpoint, region = values["endpoint"], values["region"]
    # B2 rejects botocore's default flexible checksums on presigned PUTs;
    # remote-CPU clients send and validate them only when an API requires it.
    checksums = (
        {"request_checksum_calculation": "when_required",
         "response_checksum_validation": "when_required"}
        if checksums_when_required else {}
    )
    # A remote-CPU worker pins ``https://<B2 host>/<bucket>/<key prefix>/``,
    # so its URLs are path style whatever botocore's default becomes.
    addressing = {"s3": {"addressing_style": "path"}} if path_style else {}
    kwargs: dict[str, Any] = {
        "aws_access_key_id": access_key,
        "aws_secret_access_key": secret_key,
        "region_name": region or "us-east-1",
        "config": Config(signature_version="s3v4", **addressing, **checksums),
    }
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    return s3_compatible_client(boto3, **kwargs), bucket


def _object_store_client() -> tuple[Any, str]:
    """Return the existing configured-scene/Spaces client unchanged."""

    return _client_from_file_environment(_LEGACY_OBJECT_STORE_FILE_ENV)


def _artifact_object_store_client() -> tuple[Any, str]:
    """Return the dedicated large-artifact client, or the legacy fallback."""

    # If any dedicated binding is present, require all five dedicated values;
    # never borrow a missing value from the legacy store. This allows durable
    # bundle/output bytes to move to B2 without rerouting configured-scene
    # publication or transient WAM objects away from Spaces.
    dedicated = any(
        str(os.getenv(name) or "").strip()
        for name in _ARTIFACT_STORE_FILE_ENV.values()
    )
    names = _ARTIFACT_STORE_FILE_ENV if dedicated else _LEGACY_OBJECT_STORE_FILE_ENV
    # Endpoint and region are part of the exact B2 account identity; unlike
    # the legacy AWS-compatible fallback, both are mandatory here.
    client, bucket = _client_from_file_environment(
        names, require_endpoint_and_region=dedicated
    )
    _require_expected_artifact_bucket(bucket)
    return client, bucket


def _safe_object_name(value: str) -> PurePosixPath:
    path = PurePosixPath(str(value or ""))
    if (
        path.is_absolute()
        or not path.parts
        or any(_SAFE_KEY_COMPONENT.fullmatch(part) is None for part in path.parts)
    ):
        raise ArtifactObjectStoreError(
            "configured_scene_object_store_object_name_invalid"
        )
    return path


def _object_missing(exc: Exception) -> bool:
    response = getattr(exc, "response", {})
    response = response if isinstance(response, dict) else {}
    metadata = response.get("ResponseMetadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    error = response.get("Error", {})
    error = error if isinstance(error, dict) else {}
    return (
        int(metadata.get("HTTPStatusCode") or 0) == 404
        or str(error.get("Code") or "").lower()
        in {"404", "nosuchkey", "notfound"}
        or isinstance(exc, KeyError)
    )


def _streaming_readback(
    *, client: Any, bucket: str, key: str, maximum_size_bytes: int
) -> tuple[str, int]:
    try:
        response = client.get_object(Bucket=bucket, Key=key)
        body = response["Body"]
        digest = hashlib.sha256()
        size = 0
        try:
            while True:
                chunk = body.read(min(1024 * 1024, maximum_size_bytes + 1 - size))
                if not chunk:
                    break
                size += len(chunk)
                if size > maximum_size_bytes:
                    raise ArtifactObjectStoreError(
                        "configured_scene_artifact_readback_exceeds_limit"
                    )
                digest.update(chunk)
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
    except ArtifactObjectStoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - S3-compatible clients vary
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_readback_failed"
        ) from exc
    return "sha256:" + digest.hexdigest(), size


def _ranged_readback(
    *, client: Any, bucket: str, key: str, size: int, etag: str
) -> tuple[str, int]:
    """Hash every byte in order using bounded, object-pinned range requests.

    Some S3-compatible stores stall a single multipart-object GET even when
    ranges are fast. At most four 8-MiB responses are retained at once. A
    changed object, ignored range, short body, or oversized body fails closed.
    """
    if not etag or size <= 0:
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_range_identity_missing"
        )

    def read_range_once(start: int) -> bytes:
        end = min(start + _RANGE_READBACK_CHUNK_BYTES, size) - 1
        response = client.get_object(
            Bucket=bucket, Key=key, Range=f"bytes={start}-{end}", IfMatch=etag
        )
        body = response["Body"]
        try:
            expected_size = end - start + 1
            if (
                response.get("ETag") != etag
                or response.get("ContentRange") != f"bytes {start}-{end}/{size}"
                or response.get("ContentLength") != expected_size
                or response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 206
            ):
                raise ArtifactObjectStoreError(
                    "configured_scene_artifact_range_identity_mismatch"
                )
            payload = bytearray()
            # A stream read may return fewer bytes without reaching EOF.
            # Read one extra byte so an oversized response still fails closed.
            while len(payload) <= expected_size:
                chunk = body.read(expected_size + 1 - len(payload))
                if not chunk:
                    break
                payload.extend(chunk)
            if len(payload) != expected_size:
                raise ArtifactObjectStoreError(
                    "configured_scene_artifact_range_size_mismatch"
                )
            return bytes(payload)
        finally:
            body.close()

    def read_range(start: int) -> bytes:
        for attempt in range(3):
            try:
                return read_range_once(start)
            except ArtifactObjectStoreError:
                raise  # Identity, size and content refusals must not become transient success.
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.25 * (attempt + 1))
        raise AssertionError("unreachable range retry state")

    digest = hashlib.sha256()
    read_size = 0
    batch_bytes = _RANGE_READBACK_CHUNK_BYTES * _RANGE_READBACK_CONCURRENCY
    try:
        with ThreadPoolExecutor(max_workers=_RANGE_READBACK_CONCURRENCY) as executor:
            for batch_start in range(0, size, batch_bytes):
                starts = range(
                    batch_start, min(batch_start + batch_bytes, size),
                    _RANGE_READBACK_CHUNK_BYTES,
                )
                # map preserves byte order; batching bounds completed responses
                # even if the first request in a batch finishes last.
                for payload in executor.map(read_range, starts):
                    digest.update(payload)
                    read_size += len(payload)
    except ArtifactObjectStoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - S3-compatible clients vary
        raise ArtifactObjectStoreError(
            f"configured_scene_artifact_readback_failed:{type(exc).__name__}"
        ) from exc
    return "sha256:" + digest.hexdigest(), read_size


def publish_configured_scene_artifact(
    *,
    path: str | Path,
    artifact_kind: str,
    client: Any | None = None,
    bucket: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Publish a large immutable artifact once and prove exact remote bytes.

    The key is independent of the run and source path, so identical provider
    bundles, provider outputs, and diagnostic checkpoint archives are reused.
    An existing object is never overwritten: its size and digest metadata must
    agree before a full streaming readback is accepted. ``filename`` replaces the
    source's name in the key, for an owner who must find its objects by name.
    """

    unresolved = Path(path)
    if unresolved.is_symlink():
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_source_invalid"
        )
    source = unresolved.expanduser().resolve()
    if not source.is_file():
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_source_invalid"
        )
    if filename is not None and _SAFE_KEY_COMPONENT.fullmatch(filename) is None:
        raise ArtifactObjectStoreError("configured_scene_artifact_filename_invalid")
    digest, size = _sha256_and_size(source)
    def upload(resolved_client, resolved_bucket, key, metadata):
        resolved_client.upload_file(str(source), resolved_bucket, key, ExtraArgs=metadata)
    return _publish_configured_scene_data(digest=digest, size=size, filename=filename or source.name,
        artifact_kind=artifact_kind, upload=upload, client=client, bucket=bucket)


def _publish_configured_scene_data(*, digest, size, filename, artifact_kind, upload, client, bucket):
    kind = _safe_object_name(artifact_kind)
    if len(kind.parts) != 1:
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_kind_invalid"
        )
    digest_hex = digest.removeprefix("sha256:")
    key = str(
        PurePosixPath(LARGE_ARTIFACT_KEY_PREFIX)
        / kind
        / "sha256"
        / digest_hex
        / filename
    )
    resolved_client, resolved_bucket = (
        _artifact_object_store_client()
        if client is None or bucket is None
        else (client, bucket)
    )
    cache_hit = False
    upload_performed = False
    try:
        try:
            head = resolved_client.head_object(Bucket=resolved_bucket, Key=key)
            cache_hit = True
        except Exception as exc:  # noqa: BLE001 - provider exception shapes vary
            if not _object_missing(exc):
                raise
            upload(resolved_client, resolved_bucket, key, {
                "Metadata": {"sha256": digest_hex},
                "ContentType": "application/octet-stream",
            })
            upload_performed = True
            head = resolved_client.head_object(Bucket=resolved_bucket, Key=key)
        metadata = head.get("Metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        if (
            int(head.get("ContentLength") or -1) != size
            or metadata.get("sha256") != digest_hex
        ):
            raise ArtifactObjectStoreError(
                "configured_scene_artifact_existing_identity_mismatch"
            )
        if size >= _RANGE_READBACK_THRESHOLD_BYTES:
            readback_digest, readback_size = _ranged_readback(
                client=resolved_client, bucket=resolved_bucket, key=key,
                size=size, etag=str(head.get("ETag") or ""),
            )
        else:
            readback_digest, readback_size = _streaming_readback(
                client=resolved_client,
                bucket=resolved_bucket,
                key=key,
                maximum_size_bytes=size,
            )
    except ArtifactObjectStoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - S3-compatible clients vary
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_publication_failed"
        ) from exc
    if readback_digest != digest or readback_size != size:
        raise ArtifactObjectStoreError(
            "configured_scene_artifact_readback_mismatch"
        )
    remote_verified_at = datetime.now(UTC)
    last_modified = head.get("LastModified")
    if isinstance(last_modified, datetime) and last_modified.tzinfo is not None:
        remote_verified_at = last_modified.astimezone(UTC)
    return {
        "schema_version": "task_evaluation_scene_artifact_reference.v1",
        "status": "remote_verified",
        "artifact_kind": str(kind),
        "uri": f"s3://{resolved_bucket}/{key}",
        "digest": digest,
        "size_bytes": size,
        "cache_hit": cache_hit,
        "upload_performed": upload_performed,
        "content_addressed_key": True,
        "remote_identity_verified": True,
        "full_byte_service_account_readback_passed": True,
        "remote_verified_at": remote_verified_at.isoformat().replace("+00:00", "Z"),
        "readback_digest": readback_digest,
        "readback_size_bytes": readback_size,
        "raw_secret_values_recorded": False,
    }
