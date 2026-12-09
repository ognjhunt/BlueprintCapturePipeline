from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

from blueprint_pipeline import wam_provider_object_store as object_store


def test_runtime_dependency_layer_uploads_once_then_hits_digest_cache(
    tmp_path: Path, monkeypatch
) -> None:
    dependency = tmp_path / "runtime.zip"
    dependency.write_bytes(b"immutable-runtime-layer")
    digest = hashlib.sha256(dependency.read_bytes()).hexdigest()
    for name, value in (
        ("access", "access"),
        ("secret", "secret"),
        ("endpoint", "https://nyc3.digitaloceanspaces.com"),
        ("bucket", "blueprint-wam"),
        ("region", "nyc3"),
    ):
        path = tmp_path / name
        path.write_text(value, encoding="utf-8")
        path.chmod(0o600)
        env = {
            "access": "BLUEPRINT_WAM_OBJECT_STORE_ACCESS_KEY_ID_FILE",
            "secret": "BLUEPRINT_WAM_OBJECT_STORE_SECRET_ACCESS_KEY_FILE",
            "endpoint": "BLUEPRINT_WAM_OBJECT_STORE_ENDPOINT_URL_FILE",
            "bucket": "BLUEPRINT_WAM_OBJECT_STORE_BUCKET_FILE",
            "region": "BLUEPRINT_WAM_OBJECT_STORE_REGION_FILE",
        }[name]
        monkeypatch.setenv(env, str(path))

    class FakeConfig:
        def __init__(self, **_kwargs):
            pass

    class FakeClient:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], dict] = {}
            self.upload_count = 0

        def head_object(self, *, Bucket: str, Key: str):
            if (Bucket, Key) not in self.objects:
                error = RuntimeError("not found")
                error.response = {  # type: ignore[attr-defined]
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                    "Error": {"Code": "NoSuchKey"},
                }
                raise error
            return self.objects[(Bucket, Key)]

        def upload_file(self, source, bucket, key, ExtraArgs=None):
            self.upload_count += 1
            self.objects[(bucket, key)] = {
                "ContentLength": Path(source).stat().st_size,
                "Metadata": dict((ExtraArgs or {}).get("Metadata") or {}),
            }

        def generate_presigned_url(self, operation, *, Params, ExpiresIn, HttpMethod):
            return (
                f"https://nyc3.digitaloceanspaces.com/{Params['Bucket']}/"
                f"{Params['Key']}?signature=secret&expires={ExpiresIn}"
            )

    client = FakeClient()
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda *_args, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig)
    )

    first = object_store.stage_cached_runtime_dependency_object_store(
        job_dir=tmp_path / "run1",
        dependency_path=dependency,
        expected_sha256="sha256:" + digest,
        key_prefix="blueprint/arena",
        expiration_seconds=600,
    )
    second = object_store.stage_cached_runtime_dependency_object_store(
        job_dir=tmp_path / "run2",
        dependency_path=dependency,
        expected_sha256="sha256:" + digest,
        key_prefix="blueprint/arena",
        expiration_seconds=600,
    )
    checkpoint = object_store.stage_cached_runtime_dependency_object_store(
        job_dir=tmp_path / "g1-checkpoint",
        dependency_path=dependency,
        expected_sha256="sha256:" + digest,
        key_prefix="blueprint/arena",
        expiration_seconds=600,
        artifact_kind="g1_checkpoint",
    )

    assert first["status"] == second["status"] == "completed"
    assert checkpoint["status"] == "completed"
    assert checkpoint["artifact_kind"] == "g1_checkpoint"
    assert first["upload_performed"] is True
    assert second["cache_hit"] is True
    assert client.upload_count == 2
    assert any(key.endswith(f"/g1-checkpoints/sha256/{digest}.bin")
               for _bucket, key in client.objects)
    closeout = object_store.close_cached_runtime_dependency_staging(
        tmp_path / "run2"
    )
    assert closeout["signed_url_file_removed"] is True
    assert closeout["content_addressed_cache_object_retained"] is True


def test_presigned_url_expiry_metadata_uses_generated_at() -> None:
    meta = object_store._presigned_url_expiry_metadata(
        "2026-06-29T12:00:00Z",
        600,
    )

    assert meta["expires_at"] == "2026-06-29T12:10:00Z"
    assert meta["expiry_warning"] is True
    assert meta["raw_url_values_recorded"] is False


def test_staging_binding_reservation_is_exclusive_and_preserves_first_writer(
    tmp_path: Path,
) -> None:
    binding_path = tmp_path / object_store.STAGING_BINDING_FILENAME
    first = {"staging_binding_sha256": "a" * 64}
    second = {"staging_binding_sha256": "b" * 64}

    object_store._write_staging_binding_exclusive(binding_path, first)
    first_bytes = binding_path.read_bytes()
    try:
        object_store._write_staging_binding_exclusive(binding_path, second)
    except FileExistsError:
        pass
    else:  # pragma: no cover - contract failure made explicit
        raise AssertionError("second staging writer replaced the first binding")

    assert binding_path.read_bytes() == first_bytes
    assert json.loads(first_bytes)["staging_binding_sha256"] == "a" * 64
    assert oct(binding_path.stat().st_mode & 0o777) == "0o600"


def test_wam_provider_object_store_blocks_without_file_based_credentials(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    bundle = tmp_path / "provider_bundle.zip"
    bundle.write_bytes(b"bundle")

    manifest = object_store.stage_wam_provider_bundle_object_store(
        job_dir=tmp_path / "job",
        bundle_path=bundle,
        generated_at="now",
    )

    assert manifest["status"] == "blocked"
    assert "missing_object_store_access_key_id_file" in manifest["blockers"]
    assert "missing_object_store_secret_access_key_file" in manifest["blockers"]
    assert "missing_object_store_bucket_or_network_volume_id_file" in manifest["blockers"]
    access_candidates = manifest["object_store"]["access_key_id"]["candidate_files"]
    assert access_candidates
    assert all(row["path_redacted"] is True for row in access_candidates)
    assert all("path" not in row for row in access_candidates)
    assert manifest["secret_artifact_policy"]["local_secret_file_paths_recorded"] is False
    assert manifest["bundle_key"] is None
    assert manifest["output_key"] is None
    assert manifest["bundle_key_content_addressed"] is False
    assert manifest["output_key_run_unique"] is False
    assert not (tmp_path / "job" / object_store.STAGING_BINDING_FILENAME).exists()
    assert object_store._existing_staging_initialization(tmp_path / "job")["initialized"] is False
    persisted = (tmp_path / "job" / "wam_provider_object_store_staging_manifest.json").read_text(
        encoding="utf-8"
    )
    assert ".blueprint-secrets" not in persisted
    assert (
        "raw_secret" not in persisted.lower() or '"raw_secret_values_recorded": false' in persisted
    )


def test_scene_bundle_uses_verified_cas_and_cleanup_retains_it(
    tmp_path: Path, monkeypatch
) -> None:
    bundle = tmp_path / "provider-bundle.zip"
    bundle.write_bytes(b"immutable scene bundle")
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")
    cas_key = (
        "blueprint/arm-decision-proof-v1/configured-scenes/artifacts/"
        f"provider-bundle/sha256/{digest}/{bundle.name}"
    )

    class FakeConfig:
        def __init__(self, **_kwargs):
            pass

    class FakeNotFound(RuntimeError):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 404},
            "Error": {"Code": "NoSuchKey"},
        }

    class FakeClient:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def head_object(self, *, Bucket: str, Key: str):
            del Bucket
            if Key in self.deleted or "runpod_provider_runtime_output_" in Key:
                raise FakeNotFound("absent")
            raise AssertionError(f"unexpected head:{Key}")

        def delete_object(self, *, Bucket: str, Key: str):
            assert Bucket == "scene-artifacts"
            self.deleted.append(Key)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def generate_presigned_url(
            self, operation: str, *, Params, ExpiresIn, HttpMethod
        ):
            del ExpiresIn, HttpMethod
            return (
                f"https://s3.us-west-004.backblazeb2.com/{Params['Bucket']}/"
                f"{Params['Key']}?signature={operation}"
            )

    client = FakeClient()
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig)
    )
    monkeypatch.setattr(
        object_store,
        "_signed_output_round_trip_preflight",
        lambda *_args, **_kwargs: {
            "schema_version": object_store.SIGNED_OUTPUT_ROUND_TRIP_SCHEMA_VERSION,
            "status": "passed",
            "blockers": [],
            "raw_signed_urls_recorded": False,
            "raw_secret_values_recorded": False,
        },
    )
    publications: list[tuple[Path, str]] = []

    def publish(*, path: Path, artifact_kind: str):
        publications.append((path, artifact_kind))
        return {
            "schema_version": "task_evaluation_scene_artifact_reference.v1",
            "status": "remote_verified",
            "artifact_kind": artifact_kind,
            "uri": f"s3://scene-artifacts/{cas_key}",
            "digest": "sha256:" + digest,
            "size_bytes": bundle.stat().st_size,
            "cache_hit": True,
            "upload_performed": False,
            "content_addressed_key": True,
            "remote_identity_verified": True,
            "full_byte_service_account_readback_passed": True,
            "raw_secret_values_recorded": False,
        }

    monkeypatch.setattr(object_store, "publish_configured_scene_artifact", publish)
    monkeypatch.setattr(
        object_store,
        "presign_configured_scene_artifact",
        lambda **_kwargs: (
            "https://s3.us-west-004.backblazeb2.com/scene-artifacts/"
            f"{cas_key}?signature=get_object"
        ),
    )
    job = tmp_path / "job"
    manifest = object_store.stage_wam_provider_bundle_object_store(
        job_dir=job,
        bundle_path=bundle,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://s3.us-west-004.backblazeb2.com",
        bucket="scene-artifacts",
        key_prefix="blueprint/arm-decision-proof-v1/scene-configuration",
        retain_content_addressed_bundle=True,
        generated_at="2026-08-28T20:00:00Z",
    )

    assert manifest["status"] == "completed", manifest["blockers"]
    assert manifest["bundle_key"] == cas_key
    assert manifest["bundle_object_retained_for_reuse"] is True
    assert manifest["provider_bundle_remote_reference"]["digest"] == (
        "sha256:" + digest
    )
    assert publications == [(bundle.resolve(), "provider-bundle")]

    cleanup = object_store.cleanup_staged_wam_provider_objects(
        job,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://s3.us-west-004.backblazeb2.com",
        bucket="scene-artifacts",
    )

    assert cleanup["status"] == "completed", cleanup["blockers"]
    assert cleanup["content_addressed_bundle_retained_for_reuse"] is True
    assert cleanup["all_ephemeral_objects_absent"] is True
    assert len(client.deleted) == 1
    assert "runpod_provider_runtime_output_" in client.deleted[0]
    assert cas_key not in client.deleted


def test_refresh_existing_output_get_url_preserves_object_and_extends_access(
    tmp_path: Path, monkeypatch
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    output_key = "blueprint/wam-test/job/checkpoint.part-001"
    (job / "wam_provider_object_store_staging_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "completed",
                "output_key": output_key,
            }
        ),
        encoding="utf-8",
    )
    (job / "provider_output_put_url.txt").write_text(
        f"https://nyc3.digitaloceanspaces.com/blueprint-wam/{output_key}?X-Amz-Signature=old-put\n",
        encoding="utf-8",
    )
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    bucket_file = tmp_path / "bucket"
    access.write_text("access-value\n", encoding="utf-8")
    secret.write_text("secret-value\n", encoding="utf-8")
    bucket_file.write_text("blueprint-wam\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def head_object(self, *, Bucket: str, Key: str):
            assert Bucket == "blueprint-wam"
            assert Key == output_key
            return {"ContentLength": 123}

        def generate_presigned_url(self, operation: str, *, Params, ExpiresIn, HttpMethod):
            assert operation == "get_object"
            assert Params == {"Bucket": "blueprint-wam", "Key": output_key}
            assert ExpiresIn == 600
            assert HttpMethod == "GET"
            return (
                "https://nyc3.digitaloceanspaces.com/blueprint-wam/"
                f"{output_key}?X-Amz-Signature=refreshed"
            )

    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda *_args, **_kwargs: FakeClient()),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    result = object_store.refresh_wam_provider_output_get_url(
        job_dir=job,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://nyc3.digitaloceanspaces.com",
        bucket_file=bucket_file,
        region="nyc3",
        expiration_seconds=600,
        generated_at="2026-07-18T12:00:00Z",
    )

    assert result["status"] == "completed"
    assert result["object_size_bytes"] == 123
    assert result["output_object_mutated"] is False
    assert result["presigned_url_expiry"]["expires_at"] == "2026-07-18T12:10:00Z"
    get_url = job / "provider_output_get_url.txt"
    assert oct(get_url.stat().st_mode & 0o777) == "0o600"
    assert "X-Amz-Signature=refreshed" in get_url.read_text(encoding="utf-8")
    persisted = (job / "wam_provider_object_store_staging_manifest.json").read_text(
        encoding="utf-8"
    )
    refresh = (job / "wam_provider_object_store_get_refresh.json").read_text(encoding="utf-8")
    assert "X-Amz-Signature" not in persisted
    assert "X-Amz-Signature" not in refresh


def test_wam_provider_object_store_writes_0600_signed_url_files_without_leaking_query(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bundle = tmp_path / "provider_bundle.zip"
    bundle.write_bytes(b"bundle")
    access = tmp_path / "spaces-access-key"
    secret = tmp_path / "spaces-secret-key"
    bucket_file = tmp_path / "spaces-bucket"
    access.write_text("access-value-should-not-leak\n", encoding="utf-8")
    secret.write_text("secret-value-should-not-leak\n", encoding="utf-8")
    bucket_file.write_text("blueprint-wam\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def __init__(self) -> None:
            self.uploads: list[tuple[str, str, str]] = []
            self.deletes: list[tuple[str, str]] = []
            self.objects: dict[tuple[str, str], bytes] = {}
            self.presign_params: list[tuple[str, dict[str, str]]] = []

        def delete_object(self, *, Bucket: str, Key: str):
            self.deletes.append((Bucket, Key))
            self.objects.pop((Bucket, Key), None)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            if (Bucket, Key) in self.objects:
                return {"ResponseMetadata": {"HTTPStatusCode": 200}}
            error = RuntimeError("not found")
            error.response = {  # type: ignore[attr-defined]
                "ResponseMetadata": {"HTTPStatusCode": 404},
                "Error": {"Code": "NoSuchKey"},
            }
            raise error

        def upload_file(self, source: str, bucket: str, key: str) -> None:
            self.uploads.append((source, bucket, key))

        def generate_presigned_url(self, operation: str, *, Params, ExpiresIn, HttpMethod):
            self.presign_params.append((operation, dict(Params)))
            key = Params["Key"]
            return (
                f"https://nyc3.digitaloceanspaces.com/{Params['Bucket']}/{key}"
                f"?X-Amz-Signature=fake-signature-{operation}&Expires={ExpiresIn}&Method={HttpMethod}"
            )

    fake_client = FakeClient()

    def fake_boto3_client(service: str, **kwargs):
        assert service == "s3"
        assert kwargs["endpoint_url"] == "https://nyc3.digitaloceanspaces.com"
        assert kwargs["aws_access_key_id"] == "access-value-should-not-leak"
        assert kwargs["aws_secret_access_key"] == "secret-value-should-not-leak"
        return fake_client

    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=fake_boto3_client))
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    def fake_safe_http_request(url: str, *, method: str, data=None, **_kwargs):
        parsed = urlparse(url)
        path_parts = parsed.path.lstrip("/").split("/", 1)
        request_bucket, key = path_parts
        assert request_bucket == "blueprint-wam"
        if method == "PUT":
            fake_client.objects[(request_bucket, key)] = bytes(data)
            return SimpleNamespace(status=200, body=b"")
        assert method == "GET"
        return SimpleNamespace(
            status=200,
            body=fake_client.objects[(request_bucket, key)],
        )

    monkeypatch.setattr(object_store, "safe_http_request", fake_safe_http_request)

    manifest = object_store.stage_wam_provider_bundle_object_store(
        job_dir=tmp_path / "job",
        bundle_path=bundle,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://nyc3.digitaloceanspaces.com",
        bucket_file=bucket_file,
        region="nyc3",
        key_prefix="blueprint/wam-test",
        output_content_type="application/json",
        expiration_seconds=600,
        generated_at="now",
    )

    assert manifest["status"] == "completed"
    assert manifest["presigned_url_expiry"]["expiration_seconds"] == 600
    assert manifest["presigned_url_expiry"]["expiry_warning"] is True
    assert manifest["object_store"]["expires_at"]
    assert manifest["provider_bundle_url_file"]["mode_is_0600"] is True
    assert manifest["provider_output_put_url_file"]["mode_is_0600"] is True
    bundle_sha256 = hashlib.sha256(b"bundle").hexdigest()
    expected_bundle_key = (
        f"blueprint/wam-test/{object_store._job_key_component((tmp_path / 'job').resolve())}/"
        f"bundles/sha256/{bundle_sha256}.zip"
    )
    bundle_get_params = [
        params
        for operation, params in fake_client.presign_params
        if operation == "get_object" and params.get("ResponseCacheControl")
    ]
    assert bundle_get_params == [
        {
            "Bucket": "blueprint-wam",
            "Key": expected_bundle_key,
            "ResponseCacheControl": "no-store, max-age=0",
        }
    ]
    uploaded_keys = [row[2] for row in fake_client.uploads]
    assert uploaded_keys == [expected_bundle_key]
    assert manifest["bundle_sha256"] == bundle_sha256
    assert manifest["bundle_key"] == expected_bundle_key
    assert manifest["bundle_key_content_addressed"] is True
    assert manifest["staging_binding_file"]["mode_is_0600"] is True
    binding = json.loads(
        (tmp_path / "job" / object_store.STAGING_BINDING_FILENAME).read_text(encoding="utf-8")
    )
    assert binding["bundle_sha256"] == bundle_sha256
    assert binding["bundle_key"] == expected_bundle_key
    assert binding["staging_binding_sha256"] == manifest["staging_binding_sha256"]
    assert re.fullmatch(
        f"blueprint/wam-test/{object_store._job_key_component((tmp_path / 'job').resolve())}"
        r"/runpod_provider_runtime_output_[0-9a-f]{32}\.json",
        manifest["output_key"],
    )
    actual_output_put_params = [
        params
        for operation, params in fake_client.presign_params
        if operation == "put_object" and params.get("Key") == manifest["output_key"]
    ]
    assert actual_output_put_params == [
        {
            "Bucket": "blueprint-wam",
            "Key": manifest["output_key"],
            "ContentType": "application/json",
        }
    ]
    assert manifest["object_store"]["output_content_type"] == "application/json"
    round_trip = manifest["signed_output_round_trip"]
    assert round_trip["status"] == "passed"
    assert round_trip["put"]["status"] == "passed"
    assert round_trip["get"]["exact_bytes_and_sha256"] is True
    assert round_trip["cleanup"]["absence_confirmed"] is True
    assert round_trip["actual_output_key_was_not_used"] is True
    assert manifest["fresh_output_key_absence"]["absence_confirmed"] is True
    assert manifest["output_key_run_unique"] is True
    assert len(manifest["output_url_object_binding_sha256"]) == 64
    assert all(key != manifest["output_key"] for _, key in fake_client.deletes)
    assert ("blueprint-wam", manifest["output_key"]) not in fake_client.objects
    assert manifest["provider_bundle_url_redacted"].endswith("?REDACTED_QUERY")
    persisted = (tmp_path / "job" / "wam_provider_object_store_staging_manifest.json").read_text(
        encoding="utf-8"
    )
    assert "access-value-should-not-leak" not in persisted
    assert "secret-value-should-not-leak" not in persisted
    assert "fake-signature" not in persisted
    assert "fake-signature" in (tmp_path / "job" / "provider_bundle_url.txt").read_text(
        encoding="utf-8"
    )

    canonical_manifest_path = tmp_path / "job" / object_store.STAGING_MANIFEST_FILENAME
    canonical_manifest_before = canonical_manifest_path.read_bytes()
    signed_urls_before = {
        name: (tmp_path / "job" / name).read_bytes() for name in object_store.SIGNED_URL_FILENAMES
    }
    mutation_counts_before = (
        len(fake_client.uploads),
        len(fake_client.presign_params),
        len(fake_client.deletes),
    )
    replacement_bytes = b"different bundle"
    bundle.write_bytes(replacement_bytes)

    rejected = object_store.stage_wam_provider_bundle_object_store(
        job_dir=tmp_path / "job",
        bundle_path=bundle,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://nyc3.digitaloceanspaces.com",
        bucket_file=bucket_file,
        region="nyc3",
        key_prefix="blueprint/wam-test",
        expiration_seconds=600,
        generated_at="later",
    )

    assert rejected["status"] == "blocked"
    assert rejected["blockers"] == ["wam_provider_staging_job_dir_already_initialized"]
    assert rejected["requested_bundle_sha256"] == hashlib.sha256(replacement_bytes).hexdigest()
    assert rejected["provider_mutations_performed"] is False
    assert rejected["canonical_staging_manifest_preserved"] is True
    assert rejected["signed_url_files_preserved"] is True
    assert mutation_counts_before == (
        len(fake_client.uploads),
        len(fake_client.presign_params),
        len(fake_client.deletes),
    )
    assert canonical_manifest_path.read_bytes() == canonical_manifest_before
    assert {
        name: (tmp_path / "job" / name).read_bytes() for name in object_store.SIGNED_URL_FILENAMES
    } == signed_urls_before
    rejection_files = list(
        (tmp_path / "job").glob("wam_provider_object_store_staging_reuse_rejection_*.json")
    )
    assert len(rejection_files) == 1
    assert json.loads(rejection_files[0].read_text(encoding="utf-8")) == rejected


def test_signed_output_round_trip_blocks_mismatch_but_still_proves_cleanup(
    monkeypatch,
) -> None:
    sentinel_key = "blueprint/preflight/sentinel.bin"

    class FakeNotFound(RuntimeError):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 404},
            "Error": {"Code": "NoSuchKey"},
        }

    class Client:
        def __init__(self) -> None:
            self.deleted = False

        def generate_presigned_url(self, operation: str, *, Params, **_kwargs):
            assert Params["Key"] == sentinel_key
            return (
                f"https://objects.example/bucket/{sentinel_key}"
                f"?X-Amz-Signature=must-not-leak-{operation}"
            )

        def delete_object(self, *, Bucket: str, Key: str):
            assert (Bucket, Key) == ("bucket", sentinel_key)
            self.deleted = True
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            assert self.deleted is True
            raise FakeNotFound("deleted")

    def fake_request(_url: str, *, method: str, **_kwargs):
        return SimpleNamespace(
            status=200,
            body=b"" if method == "PUT" else b"wrong-sentinel",
        )

    monkeypatch.setattr(object_store, "safe_http_request", fake_request)
    result = object_store._signed_output_round_trip_preflight(
        Client(),
        bucket="bucket",
        sentinel_key=sentinel_key,
        expiration_seconds=600,
    )

    assert result["status"] == "blocked"
    assert "signed_output_sentinel_get_mismatch" in result["blockers"]
    assert result["cleanup"]["status"] == "passed"
    assert result["cleanup"]["absence_confirmed"] is True
    persisted = json.dumps(result, sort_keys=True)
    assert "must-not-leak" not in persisted
    assert "https://" not in persisted


def test_signed_output_round_trip_blocks_when_cleanup_cannot_be_confirmed(
    monkeypatch,
) -> None:
    payload: dict[str, bytes] = {}

    class Client:
        def generate_presigned_url(self, operation: str, *, Params, **_kwargs):
            return (
                f"https://objects.example/bucket/{Params['Key']}?X-Amz-Signature=secret-{operation}"
            )

        def delete_object(self, **_kwargs):
            raise urllib.error.HTTPError(
                "https://objects.example/?X-Amz-Signature=must-not-leak",
                403,
                "forbidden",
                {},
                None,
            )

    def fake_request(_url: str, *, method: str, data=None, **_kwargs):
        if method == "PUT":
            payload["value"] = bytes(data)
            return SimpleNamespace(status=200, body=b"")
        return SimpleNamespace(status=200, body=payload["value"])

    monkeypatch.setattr(object_store, "safe_http_request", fake_request)
    result = object_store._signed_output_round_trip_preflight(
        Client(),
        bucket="bucket",
        sentinel_key="prefix/preflight/sentinel.bin",
        expiration_seconds=600,
    )

    assert result["status"] == "blocked"
    assert "signed_output_sentinel_cleanup_unverified" in result["blockers"]
    assert result["cleanup"]["http_status_code"] == 403
    assert "must-not-leak" not in json.dumps(result, sort_keys=True)


def test_warm_inbox_compatibility_entrypoint_requires_durable_broker(
    tmp_path: Path,
    monkeypatch,
) -> None:
    base_url_file = tmp_path / "broker-base-url"
    token_file = tmp_path / "broker-token"
    base_url_file.write_text("https://warm-broker.example", encoding="utf-8")
    token_file.write_text("s" * 64, encoding="utf-8")
    token_file.chmod(0o600)
    monkeypatch.setenv(
        "BLUEPRINT_WARM_RENDER_BROKER_BASE_URL_FILE",
        str(base_url_file),
    )
    monkeypatch.setenv(
        "BLUEPRINT_WARM_RENDER_BROKER_TOKEN_FILE",
        str(token_file),
    )

    manifest = object_store.presign_warm_inbox_channel(
        tmp_path / "job",
        key_prefix="blueprint/test",
        expiration_seconds=600,
    )

    assert manifest["status"] == "completed"
    assert manifest["transport"] == "durable_warm_render_broker"
    assert manifest["single_object_transport_enabled"] is False
    assert manifest["server_canonical_job_ids_required"] is True
    assert manifest["server_idempotency_required"] is True
    assert manifest["inbox_key"] is None
    assert manifest["warm_inbox_get_url_file"] is None
    assert manifest["warm_inbox_put_url_file"] is None
    assert "s" * 64 not in json.dumps(manifest)
    assert (tmp_path / "job" / "warm_broker_token.txt").stat().st_mode & 0o777 == 0o600


def test_wam_provider_object_store_bucket_cli_and_main_edges(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    bundle = tmp_path / "provider_bundle.zip"
    bundle.write_bytes(b"bundle")
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {}

        def upload_file(self, _source: str, _bucket: str, _key: str) -> None:
            return None

        def delete_object(self, *, Bucket: str, Key: str):
            self.objects.pop((Bucket, Key), None)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            if (Bucket, Key) in self.objects:
                return {"ResponseMetadata": {"HTTPStatusCode": 200}}
            error = RuntimeError("not found")
            error.response = {  # type: ignore[attr-defined]
                "ResponseMetadata": {"HTTPStatusCode": 404},
                "Error": {"Code": "NoSuchKey"},
            }
            raise error

        def generate_presigned_url(self, operation: str, *, Params, ExpiresIn, HttpMethod):
            del ExpiresIn, HttpMethod
            return f"https://object.example/{Params['Bucket']}/{Params['Key']}?sig={operation}"

    fake_client = FakeClient()
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: fake_client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    def fake_request(url: str, *, method: str, data=None, **_kwargs):
        bucket, key = urlparse(url).path.lstrip("/").split("/", 1)
        if method == "PUT":
            fake_client.objects[(bucket, key)] = bytes(data)
            return SimpleNamespace(status=200, body=b"")
        return SimpleNamespace(status=200, body=fake_client.objects[(bucket, key)])

    monkeypatch.setattr(object_store, "safe_http_request", fake_request)

    manifest = object_store.stage_wam_provider_bundle_object_store(
        job_dir=tmp_path / "cli-bucket",
        bundle_path=bundle,
        access_key_id_file=access,
        secret_access_key_file=secret,
        endpoint_url="https://object.example",
        bucket="cli-bucket",
        generated_at="now",
    )

    assert manifest["status"] == "completed"
    assert manifest["object_store"]["bucket"]["source"] == "cli_argument"
    assert "--provider-output-get-url-file" in manifest["runpod_create_command_template"]
    assert "--provider-bundle-url-file" in manifest["vast_create_command_template"]
    assert "--provider-output-put-url-file" in manifest["vast_create_command_template"]
    assert "--provider-output-get-url-file" in manifest["vast_create_command_template"]

    monkeypatch.setattr(
        object_store,
        "stage_wam_provider_bundle_object_store",
        lambda **_kwargs: {"status": "completed"},
    )
    assert (
        object_store.main(
            [
                "--job-dir",
                str(tmp_path / "main"),
                "--bundle-path",
                str(bundle),
                "--bucket",
                "cli-bucket",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    monkeypatch.setattr(
        object_store,
        "stage_wam_provider_bundle_object_store",
        lambda **_kwargs: {"status": "blocked"},
    )
    assert (
        object_store.main(
            [
                "--job-dir",
                str(tmp_path / "main-blocked"),
                "--bundle-path",
                str(bundle),
            ]
        )
        == 1
    )


def test_cleanup_staged_objects_is_exact_and_absence_proven(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    keys = ["blueprint/task/job/bundle.zip", "blueprint/task/job/output.zip"]
    (job / "wam_provider_object_store_staging_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "completed",
                "object_store": {"key_prefix": "blueprint/task"},
                "bundle_key": keys[0],
                "output_key": keys[1],
            }
        ),
        encoding="utf-8",
    )
    for name in (
        "provider_bundle_url.txt",
        "provider_output_put_url.txt",
        "provider_output_get_url.txt",
    ):
        (job / name).write_text("https://signed.example/?secret\n", encoding="utf-8")
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeNotFound(RuntimeError):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 404},
            "Error": {"Code": "NoSuchKey"},
        }

    class FakeClient:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def delete_object(self, *, Bucket: str, Key: str):
            assert Bucket == "bucket"
            self.deleted.append(Key)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            assert Bucket == "bucket"
            assert Key in self.deleted
            raise FakeNotFound("absent")

    client = FakeClient()
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    result = object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com",
        access_key_id_file=access,
        secret_access_key_file=secret,
        bucket="bucket",
    )

    assert result["status"] == "completed"
    assert client.deleted == keys
    assert result["all_objects_absent"] is True
    assert result["signed_url_files_removed"] is True
    persisted = (job / "wam_provider_object_store_cleanup.json").read_text(encoding="utf-8")
    assert "signed.example" not in persisted
    assert keys[0] not in persisted


def test_cleanup_absence_proves_objects_from_a_bound_blocked_staging_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    """A post-upload preflight refusal must not strand its exact staged keys."""

    job = tmp_path / "job"
    job.mkdir()
    bundle_sha256 = "a" * 64
    keys = ["blueprint/task/job/bundle.zip", "blueprint/task/job/output.zip"]
    binding_sha256 = object_store._staging_binding_sha256(
        bundle_sha256=bundle_sha256,
        bundle_key=keys[0],
        output_key=keys[1],
    )
    (job / object_store.STAGING_BINDING_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": object_store.STAGING_BINDING_SCHEMA_VERSION,
                "job_dir": str(job.resolve()),
                "bundle_sha256": bundle_sha256,
                "bundle_key": keys[0],
                "output_key": keys[1],
                "staging_binding_sha256": binding_sha256,
                "raw_secret_values_recorded": False,
            }
        ),
        encoding="utf-8",
    )
    (job / object_store.STAGING_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "blocked",
                "bundle_sha256": bundle_sha256,
                "staging_binding_sha256": binding_sha256,
                "object_store": {"key_prefix": "blueprint/task"},
                "bundle_key": keys[0],
                "output_key": keys[1],
            }
        ),
        encoding="utf-8",
    )
    for name in object_store.SIGNED_URL_FILENAMES:
        (job / name).write_text("https://signed.example/?secret\n", encoding="utf-8")
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeNotFound(RuntimeError):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 404},
            "Error": {"Code": "NoSuchKey"},
        }

    class FakeClient:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def delete_object(self, *, Bucket: str, Key: str):
            assert Bucket == "bucket"
            self.deleted.append(Key)

        def head_object(self, *, Bucket: str, Key: str):
            assert Bucket == "bucket"
            assert Key in self.deleted
            raise FakeNotFound("absent")

    client = FakeClient()
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig)
    )

    result = object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com",
        access_key_id_file=access,
        secret_access_key_file=secret,
        bucket="bucket",
    )

    assert result["status"] == "completed"
    assert result["all_objects_absent"] is True
    assert result["signed_url_files_removed"] is True
    assert client.deleted == keys


def test_cleanup_refuses_tampered_blocked_staging_binding(
    tmp_path: Path, monkeypatch
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    bundle_sha256 = "a" * 64
    bound_keys = ["blueprint/task/job/bundle.zip", "blueprint/task/job/output.zip"]
    binding_sha256 = object_store._staging_binding_sha256(
        bundle_sha256=bundle_sha256,
        bundle_key=bound_keys[0],
        output_key=bound_keys[1],
    )
    (job / object_store.STAGING_BINDING_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": object_store.STAGING_BINDING_SCHEMA_VERSION,
                "job_dir": str(job.resolve()),
                "bundle_sha256": bundle_sha256,
                "bundle_key": bound_keys[0],
                "output_key": bound_keys[1],
                "staging_binding_sha256": binding_sha256,
                "raw_secret_values_recorded": False,
            }
        ),
        encoding="utf-8",
    )
    (job / object_store.STAGING_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "blocked",
                "bundle_sha256": bundle_sha256,
                "staging_binding_sha256": binding_sha256,
                "object_store": {"key_prefix": "blueprint/task"},
                "bundle_key": bound_keys[0],
                "output_key": "blueprint/task/another-tenant/output.zip",
            }
        ),
        encoding="utf-8",
    )
    for name in object_store.SIGNED_URL_FILENAMES:
        (job / name).write_text("https://signed.example/?secret\n", encoding="utf-8")
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FailIfCalled:
        def __call__(self, *_args, **_kwargs):
            raise AssertionError("tampered binding must not reach object deletion")

    monkeypatch.setitem(
        sys.modules, "boto3", SimpleNamespace(client=FailIfCalled())
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "botocore.client",
        SimpleNamespace(Config=lambda **_kwargs: object()),
    )

    result = object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com",
        access_key_id_file=access,
        secret_access_key_file=secret,
        bucket="bucket",
    )

    assert result["status"] == "blocked"
    assert "blocked_staging_binding_invalid" in result["blockers"]
    assert result["all_objects_absent"] is False
    assert result["signed_url_files_removed"] is True


def test_cleanup_retries_transient_transport_failure_then_proves_absence(
    tmp_path: Path, monkeypatch
) -> None:
    """A one-off SSLError must not strand staged objects and live signed URLs.

    A live run lost cleanup to exactly this and left two staged objects plus
    three signed-URL files behind, which had to be swept by hand.  Delete and
    absence-proof are idempotent, so the transient case is retried.
    """

    job = tmp_path / "job"
    job.mkdir()
    keys = ["blueprint/task/job/bundle.zip", "blueprint/task/job/output.zip"]
    (job / "wam_provider_object_store_staging_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "completed",
                "object_store": {"key_prefix": "blueprint/task"},
                "bundle_key": keys[0],
                "output_key": keys[1],
            }
        ),
        encoding="utf-8",
    )
    for name in object_store.SIGNED_URL_FILENAMES:
        (job / name).write_text("https://signed.example/?secret\n", encoding="utf-8")
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class SSLError(RuntimeError):
        """Mimics botocore's transient transport error by name."""

    class FakeNotFound(RuntimeError):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 404},
            "Error": {"Code": "NoSuchKey"},
        }

    class FakeClient:
        def __init__(self) -> None:
            self.deleted: list[str] = []
            self.attempts = 0

        def delete_object(self, *, Bucket: str, Key: str):
            if Key == keys[0]:
                self.attempts += 1
                if self.attempts == 1:
                    raise SSLError("transient tls failure")
            self.deleted.append(Key)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            assert Key in self.deleted
            raise FakeNotFound("absent")

    client = FakeClient()
    monkeypatch.setattr(object_store, "CLEANUP_TRANSIENT_RETRY_SLEEP_SECONDS", 0.0)
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    result = object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com",
        access_key_id_file=access,
        secret_access_key_file=secret,
        bucket="bucket",
    )

    assert result["status"] == "completed"
    assert result["all_objects_absent"] is True
    assert result["signed_url_files_removed"] is True
    assert result["cleanup_attempts"] == 2
    assert sorted(client.deleted) == sorted(keys)
    assert not [name for name in object_store.SIGNED_URL_FILENAMES if (job / name).exists()]


def test_cleanup_does_not_retry_a_non_transient_failure(tmp_path: Path, monkeypatch) -> None:
    """A permission or configuration error must fail closed on the first attempt."""

    job = tmp_path / "job"
    job.mkdir()
    keys = ["blueprint/task/job/bundle.zip", "blueprint/task/job/output.zip"]
    (job / "wam_provider_object_store_staging_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": object_store.SCHEMA_VERSION,
                "status": "completed",
                "object_store": {"key_prefix": "blueprint/task"},
                "bundle_key": keys[0],
                "output_key": keys[1],
            }
        ),
        encoding="utf-8",
    )
    access = tmp_path / "access"
    secret = tmp_path / "secret"
    access.write_text("access\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class AccessDenied(RuntimeError):
        pass

    class FakeClient:
        def __init__(self) -> None:
            self.attempts = 0

        def delete_object(self, *, Bucket: str, Key: str):
            self.attempts += 1
            raise AccessDenied("nope")

    client = FakeClient()
    monkeypatch.setattr(object_store, "CLEANUP_TRANSIENT_RETRY_SLEEP_SECONDS", 0.0)
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _service, **_kwargs: client),
    )
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    result = object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com",
        access_key_id_file=access,
        secret_access_key_file=secret,
        bucket="bucket",
    )

    assert result["status"] == "blocked"
    assert result["cleanup_attempts"] == 1
    assert client.attempts == 1
    assert any("AccessDenied" in blocker for blocker in result["blockers"])


def _staging_fakes(monkeypatch, tmp_path: Path):
    """A fake boto3 for staging: presigns deterministic URLs, stores sentinel PUTs."""

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}
            self.presigned: list[tuple[str, dict]] = []

        def delete_object(self, *, Bucket: str, Key: str):
            self.objects.pop(Key, None)
            return {"ResponseMetadata": {"HTTPStatusCode": 204}}

        def head_object(self, *, Bucket: str, Key: str):
            if Key in self.objects:
                return {"ContentLength": len(self.objects[Key]), "ETag": '"etag"'}
            error = RuntimeError("not found")
            error.response = {  # type: ignore[attr-defined]
                "ResponseMetadata": {"HTTPStatusCode": 404}, "Error": {"Code": "NoSuchKey"}}
            raise error

        def upload_file(self, source: str, bucket: str, key: str) -> None:
            self.objects[key] = Path(source).read_bytes()

        def generate_presigned_url(self, operation: str, *, Params, ExpiresIn, HttpMethod):
            self.presigned.append((operation, dict(Params)))
            return (f"https://spaces.example.invalid/{Params['Bucket']}/{Params['Key']}"
                    f"?X-Amz-Signature=SECRET_DO_NOT_RECORD&Method={HttpMethod}&Expires={ExpiresIn}")

    client = FakeClient()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda _service, **_kwargs: client))
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=FakeConfig))

    def fake_request(url: str, *, method: str, data=None, **_kwargs):
        key = urlparse(url).path.split("/", 2)[2]
        if method == "PUT":
            client.objects[key] = bytes(data)
            return SimpleNamespace(status=200, body=b"")
        return SimpleNamespace(status=200, body=client.objects[key])

    monkeypatch.setattr(object_store, "safe_http_request", fake_request)
    monkeypatch.setattr(object_store.secrets, "token_hex", lambda _size: "0" * 32)
    monkeypatch.setattr(object_store.secrets, "token_bytes", lambda size: b"s" * size)
    for name, value in (("ACCESS_KEY_ID", "access"), ("SECRET_ACCESS_KEY", "secret"), ("BUCKET", "bucket")):
        path = tmp_path / f"spaces-{name.lower()}"
        path.write_text(value + "\n", encoding="utf-8")
        monkeypatch.setenv(f"BLUEPRINT_WAM_OBJECT_STORE_{name}_FILE", str(path))
    # Values, so no default secret file on the machine running the test is read.
    monkeypatch.setenv("BLUEPRINT_WAM_OBJECT_STORE_ENDPOINT_URL", "https://spaces.example.invalid")
    monkeypatch.setenv("BLUEPRINT_WAM_OBJECT_STORE_REGION", "nyc3")
    return client


def _stage(tmp_path: Path, name: str, **options) -> tuple[Path, dict]:
    bundle = tmp_path / "provider_bundle.zip"
    if not bundle.exists():
        bundle.write_bytes(b"bundle")
    # The same last three path components, so the job key (and every key) is identical.
    job = tmp_path / name / "attempts" / "runs" / "job"
    manifest = object_store.stage_wam_provider_bundle_object_store(
        job_dir=job, bundle_path=bundle, key_prefix="blueprint/wam-test",
        expiration_seconds=600, generated_at="2026-09-28T00:00:00Z", **options)
    return job, manifest


def test_ungated_staging_and_cleanup_are_byte_identical(tmp_path: Path, monkeypatch) -> None:
    client = _staging_fakes(monkeypatch, tmp_path)
    # Equal-length names: the binding file records the job path, so its size follows it.
    default_job, default = _stage(tmp_path, "run_a")
    explicit_job, explicit = _stage(tmp_path, "run_b", output_promotion_required=False)
    gated_job, gated = _stage(tmp_path, "run_c", output_promotion_required=True)
    assert default["status"] == explicit["status"] == gated["status"] == "completed"

    def normalized(job: Path) -> dict:
        text = (job / object_store.STAGING_MANIFEST_FILENAME).read_text(encoding="utf-8")
        value = json.loads(text.replace(str(job.resolve()), "<job>"))
        for field in ("staging_binding_file", "provider_bundle_url_file", "provider_output_put_url_file",
                      "provider_output_get_url_file"):
            value[field].pop("mtime_ns")
        return value

    assert "output_promotion_required" not in default and "output_promotion_required" not in explicit
    assert normalized(explicit_job) == normalized(default_job)
    assert gated["output_promotion_required"] is True
    assert {k: v for k, v in normalized(gated_job).items() if k != "output_promotion_required"} == normalized(default_job)

    # An ungated manifest keeps today's cleanup: delete then absence-prove, no HEAD first.
    calls: list[tuple[str, str]] = []
    real_delete, real_head = client.delete_object, client.head_object
    client.delete_object = lambda **kw: calls.append(("delete", kw["Key"])) or real_delete(**kw)
    client.head_object = lambda **kw: calls.append(("head", kw["Key"])) or real_head(**kw)
    result = object_store.cleanup_staged_wam_provider_objects(default_job, endpoint_url="https://nyc3.digitaloceanspaces.com")
    keys = [default["bundle_key"], default["output_key"]]
    assert calls == [("delete", keys[0]), ("head", keys[0]), ("delete", keys[1]), ("head", keys[1])]
    assert set(result) == {
        "schema_version", "generated_at", "status", "staging_manifest_sha256", "exact_object_count",
        "objects", "cleanup_attempts", "all_objects_absent", "all_ephemeral_objects_absent",
        "content_addressed_bundle_retained_for_reuse", "retained_bundle_key_sha256",
        "signed_url_files_removed", "blockers", "raw_secret_values_recorded"}
    assert all(set(row) == {"key_sha256", "absence"} for row in result["objects"])
    assert result["status"] == "completed" and result["all_objects_absent"] is True


def test_presign_staged_object_get_never_rewrites_the_manifest(tmp_path: Path, monkeypatch) -> None:
    from blueprint_pipeline.native_task_arena_paired_witness_staging import SUFFIX

    client = _staging_fakes(monkeypatch, tmp_path)
    job, manifest = _stage(tmp_path, "presign", output_promotion_required=True)
    path = job / object_store.STAGING_MANIFEST_FILENAME
    # A staged witness slot, as paired canaries record it.
    value = json.loads(path.read_text(encoding="utf-8"))
    value["paired_witness"] = {"status": "ready", "witness_key": value["output_key"] + SUFFIX}
    path.write_text(json.dumps(value), encoding="utf-8")
    before_bytes, before_stat = path.read_bytes(), path.stat()
    before_files = sorted(item.name for item in job.iterdir())

    output_url = object_store.presign_staged_object_get(job, object_role="output")
    witness_url = object_store.presign_staged_object_get(job, object_role="paired_witness",
                                                         expiration_seconds=900)

    assert urlparse(output_url).path.endswith("/" + value["output_key"])
    assert urlparse(witness_url).path.endswith("/" + value["output_key"] + SUFFIX)
    assert client.presigned[-2:] == [
        ("get_object", {"Bucket": "bucket", "Key": value["output_key"]}),
        ("get_object", {"Bucket": "bucket", "Key": value["output_key"] + SUFFIX})]
    assert "Expires=7200" in output_url and "Expires=900" in witness_url
    assert path.read_bytes() == before_bytes and path.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert sorted(item.name for item in job.iterdir()) == before_files  # no URL file is written
    for role, code in (("bundle", "staged_object_presign_role_invalid"),
                       ("paired_witness", "staged_object_presign_manifest_invalid")):
        if role == "paired_witness":
            value["paired_witness"] = {"status": "ready", "witness_key": "elsewhere/other.zip"}
            path.write_text(json.dumps(value), encoding="utf-8")
        try:
            object_store.presign_staged_object_get(job, object_role=role)
        except ValueError as exc:
            assert str(exc) == code
        else:
            raise AssertionError(f"{role} must be refused")
    for expiration in (59, 7 * 24 * 60 * 60 + 1):
        try:
            object_store.presign_staged_object_get(job, object_role="output", expiration_seconds=expiration)
        except ValueError as exc:
            assert str(exc) == "staged_object_presign_expiration_invalid"
        else:
            raise AssertionError("expiration must be bounded")


class _GatedSpaces:
    """HEAD and DELETE for a staging bucket's exact keys; key -> (size, etag)."""

    def __init__(self, objects: dict[str, tuple[int, str]]) -> None:
        self.objects = dict(objects)
        self.calls: list[tuple[str, str]] = []
        self.version_ids: dict[str, str] = {}  # a versioned bucket reports these on HEAD
        self.delete_arguments: list[tuple[str, dict]] = []

    def head_object(self, *, Bucket: str, Key: str):
        self.calls.append(("head", Key))
        if Key not in self.objects:
            error = RuntimeError("not found")
            error.response = {  # type: ignore[attr-defined]
                "ResponseMetadata": {"HTTPStatusCode": 404}, "Error": {"Code": "NoSuchKey"}}
            raise error
        size, etag = self.objects[Key]
        head = {"ContentLength": size, "ETag": etag, "ResponseMetadata": {"HTTPStatusCode": 200}}
        if Key in self.version_ids:
            head["VersionId"] = self.version_ids[Key]
        return head

    def delete_object(self, *, Bucket: str, Key: str, **extra):
        self.calls.append(("delete", Key))
        self.delete_arguments.append((Key, extra))
        self.objects.pop(Key, None)
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}


def _gated_job(tmp_path: Path, monkeypatch, objects, *, witness: bool = False):
    from blueprint_pipeline.native_task_arena_paired_witness_staging import SUFFIX

    job = tmp_path / "job"
    job.mkdir()
    keys = {"bundle": "blueprint/task/job/bundle.zip", "output": "blueprint/task/job/output.zip"}
    manifest = {"schema_version": object_store.SCHEMA_VERSION, "status": "completed",
                "object_store": {"key_prefix": "blueprint/task"}, "bundle_key": keys["bundle"],
                "output_key": keys["output"], "output_promotion_required": True}
    if witness:
        keys["paired_witness"] = keys["output"] + SUFFIX
        manifest["paired_witness"] = {"status": "ready", "witness_key": keys["paired_witness"]}
    (job / object_store.STAGING_MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
    for name in object_store.SIGNED_URL_FILENAMES:
        (job / name).write_text("https://signed.example/?secret\n", encoding="utf-8")
    client = _GatedSpaces({keys[role]: identity for role, identity in objects.items()})
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda _service, **_kwargs: client))
    monkeypatch.setitem(sys.modules, "botocore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "botocore.client", SimpleNamespace(Config=lambda **_kwargs: object()))
    for name in ("access", "secret"):
        (tmp_path / name).write_text(name + "\n", encoding="utf-8")
    return job, keys, client


def _receipt(job: Path, keys: dict, *, manifest_sha256: str | None = None, **sections):
    """A sealed promotion receipt: role -> (state, [(size, etag), ...])."""
    from blueprint_pipeline import provider_output_promotion_records as records

    return records.write_promotion_receipt(job, {
        "schema_version": records.RECEIPT_SCHEMA, "status": "promoted",
        "staging_manifest_sha256": manifest_sha256 or records.staging_manifest_sha256(job),
        "staged_objects": {role: {"key_sha256": records.key_sha256(keys[role]), "state": state,
                                  "versions": [{"size_bytes": size, "etag": etag} for size, etag in versions]}
                           for role, (state, versions) in sections.items()},
        "blockers": [], "private_url_recorded": False})


def _gated_cleanup(tmp_path: Path, job: Path):
    return object_store.cleanup_staged_wam_provider_objects(job, endpoint_url="https://nyc3.digitaloceanspaces.com", access_key_id_file=tmp_path / "access", secret_access_key_file=tmp_path / "secret",
        bucket="bucket")


@pytest.mark.parametrize('remote_state', ['absent', 'present', 'unknown', 'witness_present'])
def test_startup_failure_cleans_inputs_only_after_all_remote_outputs_are_absent(tmp_path, monkeypatch, remote_state):
    objects = {'bundle': (6, '"b"')}
    if remote_state == 'present':
        objects['output'] = (100, '"output"')
    if remote_state == 'witness_present':
        objects['paired_witness'] = (100, '"witness"')
    job, keys, client = _gated_job(tmp_path, monkeypatch, objects, witness=True)
    # Older staging manifests have no promotion gate, as in the retained
    # startup failure. The opt-in absence guard must still protect their data.
    manifest_path = job / object_store.STAGING_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest.pop('output_promotion_required')
    manifest_path.write_text(json.dumps(manifest))
    if remote_state == 'unknown':
        def denied(**_kwargs):
            raise PermissionError('HEAD denied')
        client.head_object = denied
    result = object_store.cleanup_staged_wam_provider_objects(job,
        endpoint_url='https://nyc3.digitaloceanspaces.com', bucket='bucket',
        access_key_id_file=tmp_path / 'access', secret_access_key_file=tmp_path / 'secret',
        require_outputs_absent=True)
    if remote_state == 'absent':
        assert result['status'] == 'completed' and result['all_objects_absent'] is True
        assert result['signed_url_files_removed'] is True
        assert all(row['absence']['absence_confirmed'] for row in result['output_absence_precheck'])
        first_delete = next(i for i, call in enumerate(client.calls) if call[0] == 'delete')
        assert ('head', keys['output']) in client.calls[:first_delete]
        assert ('head', keys['paired_witness']) in client.calls[:first_delete]
    else:
        assert result['status'] == 'blocked' and result['all_objects_absent'] is False
        assert not client.delete_arguments and client.objects == {keys[k]: v for k, v in objects.items()}
        assert all((job / name).is_file() for name in object_store.SIGNED_URL_FILENAMES)
        assert result['remote_objects_retained_for_recovery'] is True
    assert 'signed.example' not in json.dumps(result)


def test_gated_cleanup_never_deletes_a_present_output_without_a_receipt(tmp_path: Path, monkeypatch) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {"bundle": (6, '"b"'), "output": (100, '"e1"')})

    result = _gated_cleanup(tmp_path, job)

    assert ("delete", keys["output"]) not in client.calls and keys["output"] in client.objects
    assert ("delete", keys["bundle"]) in client.calls  # the bundle is cleaned as today
    assert result["status"] == "blocked" and result["all_objects_absent"] is False
    assert result["blockers"] == ["staged_output_promotion_receipt_missing"]
    deferred = [row for row in result["objects"] if row.get("promotion_gate", {}).get("decision") == "deferred"]
    assert deferred == [{"key_sha256": hashlib.sha256(keys["output"].encode()).hexdigest(),
                         "absence": {"status": "deferred", "absence_confirmed": False,
                                     "object_still_present": True, "raw_secret_values_recorded": False},
                         "promotion_gate": {"decision": "deferred",
                                            "reason": "staged_output_promotion_receipt_missing"}}]
    assert result["output_promotion_gate"] == {"required": True, "receipt_digest": None, "receipt_status": None}
    assert result["signed_url_files_removed"] is True

    # A receipt that is not durable for the output, or is bound to another
    # manifest, allows nothing either: a late upload after absence was confirmed.
    for sections in ({"output": ("absent_confirmed", [])},
                     {"output": ("promoted", [(100, '"e1"')]), "manifest_sha256": "0" * 64}):
        _receipt(job, keys, **sections)
        result = _gated_cleanup(tmp_path, job)
        assert keys["output"] in client.objects
        assert result["blockers"] == ["staged_output_promotion_receipt_missing"]


def test_gated_cleanup_deletes_after_a_bound_receipt_and_reports_all_absent(tmp_path: Path, monkeypatch) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {"bundle": (6, '"b"'), "output": (100, '"e1"')})
    receipt = _receipt(job, keys, output=("promoted", [(100, '"e1"')]))

    result = _gated_cleanup(tmp_path, job)

    assert result["status"] == "completed" and result["blockers"] == []
    assert result["all_objects_absent"] is True and client.objects == {}
    assert client.calls == [("delete", keys["bundle"]), ("head", keys["bundle"]),
                            ("head", keys["output"]), ("delete", keys["output"]), ("head", keys["output"])]
    output_row = next(row for row in result["objects"] if "promotion_gate" in row)
    assert output_row["promotion_gate"] == {"decision": "deleted_after_promotion_receipt"}
    assert output_row["absence"]["absence_confirmed"] is True
    assert result["output_promotion_gate"] == {"required": True, "receipt_digest": receipt["receipt_digest"],
                                               "receipt_status": "promoted"}


def test_gated_cleanup_needs_no_receipt_for_an_absent_output(tmp_path: Path, monkeypatch) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {"bundle": (6, '"b"')})

    result = _gated_cleanup(tmp_path, job)

    assert result["status"] == "completed" and result["all_objects_absent"] is True
    assert ("delete", keys["output"]) not in client.calls
    output_row = next(row for row in result["objects"] if "promotion_gate" in row)
    assert output_row == {"key_sha256": hashlib.sha256(keys["output"].encode()).hexdigest(),
                          "absence": {"status": "passed", "absence_confirmed": True, "http_status_code": 404,
                                      "raw_secret_values_recorded": False},
                          "promotion_gate": {"decision": "absent_no_receipt_required"}}


@pytest.mark.parametrize("state, recorded, deleted, reason", [
    ("redundant_with_promoted_output", (50, '"w1"'), True, None),
    ("promoted", (50, '"w1"'), True, None),
    ("deferred", None, False, "staged_output_promotion_receipt_missing"),
    ("absent_confirmed", None, False, "staged_output_promotion_receipt_missing"),
    ("redundant_with_promoted_output", (50, '"w0"'), False, "staged_output_promotion_identity_mismatch"),
])
def test_witness_deletion_follows_the_receipt_disposition(
    tmp_path: Path, monkeypatch, state, recorded, deleted, reason
) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {
        "bundle": (6, '"b"'), "output": (100, '"e1"'), "paired_witness": (50, '"w1"')}, witness=True)
    _receipt(job, keys, output=("promoted", [(100, '"e1"')]),
             paired_witness=(state, [recorded] if recorded else []))

    result = _gated_cleanup(tmp_path, job)

    assert (keys["paired_witness"] not in client.objects) is deleted
    assert keys["output"] not in client.objects
    assert result["all_objects_absent"] is deleted
    assert result["blockers"] == ([] if deleted else [reason])


def test_gated_cleanup_defers_a_present_object_whose_identity_differs_from_the_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {"bundle": (6, '"b"'), "output": (101, '"e2"')})
    _receipt(job, keys, output=("promoted", [(100, '"e1"')]))

    for current in ((101, '"e2"'), (100, '"e2"'), (101, '"e1"')):
        client.objects[keys["output"]] = current
        result = _gated_cleanup(tmp_path, job)
        assert keys["output"] in client.objects, current
        assert result["blockers"] == ["staged_output_promotion_identity_mismatch"]

    # The receipt's identity, however the store quotes its ETag, is deletable.
    client.objects[keys["output"]] = (100, "e1")
    assert _gated_cleanup(tmp_path, job)["all_objects_absent"] is True
    assert keys["output"] not in client.objects


def test_gated_cleanup_deletes_the_exact_version_it_headed(tmp_path: Path, monkeypatch) -> None:
    job, keys, client = _gated_job(tmp_path, monkeypatch, {"bundle": (6, '"b"'), "output": (100, '"e1"')},
                                   witness=True)
    client.objects[keys["paired_witness"]] = (50, '"w1"')
    client.version_ids = {keys["output"]: "3HL4kqtJlcpXroDTDmJ+rmSpXd3dIbrHY"}
    _receipt(job, keys, output=("promoted", [(100, '"e1"')]),
             paired_witness=("redundant_with_promoted_output", [(50, '"w1"')]))

    result = _gated_cleanup(tmp_path, job)

    assert result["all_objects_absent"] is True
    # The versioned object is deleted by the version the gate matched, so a
    # re-upload landing between the HEAD and the delete is never removed.
    assert dict(client.delete_arguments) == {
        keys["bundle"]: {}, keys["output"]: {"VersionId": "3HL4kqtJlcpXroDTDmJ+rmSpXd3dIbrHY"},
        keys["paired_witness"]: {}}
    output_row = next(row for row in result["objects"]
                      if row["key_sha256"] == hashlib.sha256(keys["output"].encode()).hexdigest())
    assert output_row["promotion_gate"] == {"decision": "deleted_after_promotion_receipt",
                                            "version_pinned": True}


# The kept refusal of reserved checkpoint-cache paths (is_registered_checkpoint_path).
def _reserved_alias(tmp_path, root, family, name, alias):
    if alias == "dotdot":
        (root / "ordinary").mkdir()
        return root / "ordinary" / ".." / family / name
    if alias == "symlink_parent":
        (root / "shortcut").symlink_to(root / family, target_is_directory=True)
        return root / "shortcut" / name
    link = tmp_path / "outside-shortcut"
    link.symlink_to(root / family / name, target_is_directory=True)
    return link


@pytest.mark.parametrize("alias", ["dotdot", "symlink_parent", "symlink_outside"])
def test_actual_wam_hash_refuses_unadmitted_reserved_cache_alias(tmp_path, monkeypatch, alias):
    from blueprint_pipeline import wam_provider_object_store as wam

    root = tmp_path / "lanes"
    target = root / "g1-checkpoint" / "registered-cache"
    target.mkdir(parents=True)
    (target / "payload").write_bytes(b"tiny genuine cache payload")
    monkeypatch.setattr(wam, "_registered_roots", lambda: frozenset((root,)))
    path = _reserved_alias(tmp_path, root, "g1-checkpoint", "registered-cache", alias) / "payload"
    assert os.path.samefile(path, target / "payload")
    with pytest.raises(wam.NeededCheckpointCacheError, match="needed_cache_path_unsafe"):
        wam._sha256_file(path)


@pytest.mark.parametrize("entrypoint", ["wam_hash", "wam_stage"])
def test_missing_authority_in_reserved_namespace_never_falls_back(
        tmp_path, monkeypatch, entrypoint):
    from blueprint_pipeline import wam_provider_object_store as wam

    reserved = Path("/mnt/blueprint-work/lanes/g1-checkpoint/unregistered")
    monkeypatch.setattr(wam, "_read_first_file", lambda **kw: pytest.fail("credentials before authority"))
    if entrypoint == "wam_hash":
        with pytest.raises(wam.NeededCheckpointCacheError, match="needed_cache_use_required"):
            wam._sha256_file(reserved / "payload.bin")
    else:
        with pytest.raises(wam.NeededCheckpointCacheError, match="needed_cache_use_required"):
            wam.stage_cached_runtime_dependency_object_store(job_dir=tmp_path / "job",
                dependency_path=reserved / "payload.bin", expected_sha256="sha256:" + "a" * 64,
                key_prefix="fixture", expiration_seconds=60)
        assert not (tmp_path / "job").exists()
    assert wam.is_registered_checkpoint_path(reserved)
