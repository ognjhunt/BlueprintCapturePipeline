"""The signed transport to the WebApp: endpoint check, sync token, request signature."""

from __future__ import annotations

import hashlib
import hmac

import pytest

from blueprint_pipeline.webapp_sync import (
    PipelineSyncTokenError,
    _int_env,
    _pipeline_sync_headers,
    load_pipeline_sync_token,
    validated_https_sync_url,
)


@pytest.mark.parametrize("url", [
    "http://webapp.example/api", "ftp://webapp.example", "https://", "https://user:pw@webapp.example/api",
    "https://user@webapp.example/api", "https://webapp.example/api#fragment", "", "   ", "webapp.example/api",
])
def test_an_endpoint_that_is_not_a_credential_free_https_url_is_refused(url):
    with pytest.raises(ValueError, match="webapp_sync_endpoint_must_be_credential_free_https_url"):
        validated_https_sync_url(url)


def test_a_plain_https_endpoint_is_accepted_as_written():
    assert validated_https_sync_url("  https://webapp.example/api/internal  ") == "https://webapp.example/api/internal"


def test_int_env_falls_back_for_unset_blank_and_invalid_values(monkeypatch):
    monkeypatch.delenv("SYNC_TEST_INT", raising=False)
    assert _int_env("SYNC_TEST_INT", 7) == 7
    monkeypatch.setenv("SYNC_TEST_INT", "  ")
    assert _int_env("SYNC_TEST_INT", 7) == 7
    monkeypatch.setenv("SYNC_TEST_INT", "nope")
    assert _int_env("SYNC_TEST_INT", 7) == 7
    monkeypatch.setenv("SYNC_TEST_INT", " 12 ")
    assert _int_env("SYNC_TEST_INT", 7) == 12


def test_a_token_is_read_from_its_file_and_its_bytes_never_reach_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPELINE_SYNC_TOKEN", raising=False)
    path = tmp_path / "token"
    path.write_text("secret-token-value\n")
    path.chmod(0o600)
    assert load_pipeline_sync_token(token_file_path=path) == "secret-token-value"
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN_FILE", str(path))
    assert load_pipeline_sync_token(require_file=True) == "secret-token-value"
    path.chmod(0o666)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_unsafe") as unsafe:
        load_pipeline_sync_token()
    assert "secret-token-value" not in str(unsafe.value)


def test_a_linked_empty_oversized_or_missing_token_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPELINE_SYNC_TOKEN", raising=False)
    real = tmp_path / "real"
    real.write_text("t")
    real.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_unsafe"):
        load_pipeline_sync_token(token_file_path=link)
    empty = tmp_path / "empty"
    empty.write_text("  \n")
    empty.chmod(0o600)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_missing"):
        load_pipeline_sync_token(token_file_path=empty)
    big = tmp_path / "big"
    big.write_text("x" * 5000)
    big.chmod(0o600)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_unsafe"):
        load_pipeline_sync_token(token_file_path=big)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_unavailable"):
        load_pipeline_sync_token(token_file_path=tmp_path / "absent")


def test_a_token_from_the_environment_or_the_caller_is_refused_when_a_file_is_required(monkeypatch):
    monkeypatch.setenv("PIPELINE_SYNC_TOKEN", "env-token")
    monkeypatch.delenv("PIPELINE_SYNC_TOKEN_FILE", raising=False)
    assert load_pipeline_sync_token() == "env-token"
    assert load_pipeline_sync_token(token=" given ") == "given"
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_required"):
        load_pipeline_sync_token(require_file=True)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_file_required"):
        load_pipeline_sync_token(token="given", require_file=True)
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_missing"):
        load_pipeline_sync_token(token="  ")
    monkeypatch.delenv("PIPELINE_SYNC_TOKEN")
    with pytest.raises(PipelineSyncTokenError, match="pipeline_sync_token_missing"):
        load_pipeline_sync_token()


def test_the_signature_covers_the_timestamp_and_the_exact_body():
    body = b'{"a": 1}'
    headers = _pipeline_sync_headers("token", body)
    timestamp = headers["X-Blueprint-Pipeline-Timestamp"]
    expected = hmac.new(b"token", f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
    assert headers["X-Blueprint-Pipeline-Signature"] == f"sha256={expected}"
    assert headers["Content-Type"] == "application/json" and timestamp.endswith("Z")
    other = _pipeline_sync_headers("token", body + b" ")
    assert other["X-Blueprint-Pipeline-Signature"] != headers["X-Blueprint-Pipeline-Signature"]
