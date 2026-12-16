"""Delete one capture-derived copy at the provider that holds it: Gemini files, Meta files and World Labs assets.

Used by withdrawal deletion (``website_capture_withdrawal_provider_copies``) for the copies older jobs left at
those providers. Each deleter takes the id the job recorded, makes one DELETE call through the audited outbound
boundary (``safe_outbound_http``: https only, pinned to the provider's host, no redirects) and raises
``ProviderAnswer`` with the provider's HTTP status on a refusal (404 means the copy is already gone).
Nothing here uploads anything. The keys are read from the same places the deleted lanes read them.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import safe_outbound_http as boundary

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
META_API = "https://api.meta.ai/v1"
WORLD_LABS_API_ROOT = "/api/v2"
_GEMINI_KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "GOOGLE_AI_API_KEY")
_GEMINI_KEY_FILE_ENVS = ("GEMINI_API_KEY_FILE", "GOOGLE_GENAI_API_KEY_FILE", "GOOGLE_AI_API_KEY_FILE")
_GEMINI_SECRET_FILES = ("gemini_api_key", "google_genai_api_key", "google_ai_api_key")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_GEMINI_FILE_NAME = re.compile(r"files/[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_MAX_RESPONSE = 100_000


class ProviderAnswer(Exception):
    """A provider's refusal with its HTTP status (404 means the copy is already gone)."""

    def __init__(self, status: int | None, code: str):
        super().__init__(code)
        self.status = status


def _secret_dir() -> Path:
    return Path.home() / ".blueprint-secrets"


def _gemini_key() -> str:
    for name in _GEMINI_KEY_ENVS:
        value = os.getenv(name, "").strip()
        if value:
            return value
    for name in _GEMINI_KEY_FILE_ENVS:
        path = os.getenv(name, "").strip()
        if path and Path(path).expanduser().is_file():
            text = Path(path).expanduser().read_text(encoding="utf-8").strip()
            if text:
                return text
    for name in _GEMINI_SECRET_FILES:
        candidate = _secret_dir() / name
        if candidate.is_file() and candidate.read_text(encoding="utf-8").strip():
            return candidate.read_text(encoding="utf-8").strip()
    raise ValueError("gemini_api_key_missing")


def _meta_key() -> str:
    value = os.getenv("META_MODEL_API_KEY", "").strip()
    if not value:
        from .provider_credentials import _read_secret
        value = (_read_secret("meta_model_api_key") or "").strip()
    if not value or any(character.isspace() for character in value):
        raise ValueError("meta_model_api_key_missing_or_invalid")
    return value


def _world_labs_config() -> tuple[str, str]:
    """The documented ``$WLT_API_BASE_URL`` (ending ``/api/v2``) and project key; neither is defaulted."""
    raw = (os.environ.get("WORLDLABS_ATLAS_API_BASE_URL") or os.environ.get("WLT_API_BASE_URL") or "").strip()
    if not raw:
        raise ValueError("website_atlas_api_base_url_missing")
    base = raw.rstrip("/")
    parts = urlsplit(base)
    host = (parts.hostname or "").lower()
    try:
        port = parts.port
    except ValueError:
        port = -1
    if (parts.scheme != "https" or parts.path != WORLD_LABS_API_ROOT or parts.query or parts.fragment
            or parts.username or parts.password or port not in (None, 443)
            or not (host == "worldlabs.ai" or host.endswith(".worldlabs.ai"))):
        raise ValueError("website_atlas_api_base_url_invalid")
    key = (os.environ.get("WORLDLABS_ATLAS_API_KEY") or os.environ.get("WLT_API_KEY") or "").strip()
    key_file = os.environ.get("WORLDLABS_ATLAS_API_KEY_FILE", "").strip()
    if not key and key_file:
        path = Path(key_file)
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
            raise ValueError("website_atlas_api_key_file_unsafe")
        key = path.read_text().strip()
    if not key:
        raise ValueError("website_atlas_api_key_missing")
    if any(character.isspace() or not character.isprintable() for character in key):
        raise ValueError("website_atlas_api_key_invalid")
    return base, key


def _delete(url: str, headers: dict[str, str], refused: str) -> dict[str, Any]:
    policy = boundary.pinned_api_policy(url, max_response_bytes=_MAX_RESPONSE)
    try:
        response = boundary.request(url, method="DELETE", headers=headers, timeout_seconds=30, policy=policy)
    except urllib.error.HTTPError as error:
        raise ProviderAnswer(error.code, refused) from None
    body = getattr(response, "body", b"") or b""
    try:
        value = json.loads(body) if body else {}
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


def delete_gemini_file(name: str) -> dict[str, Any]:
    if not _GEMINI_FILE_NAME.fullmatch(name):
        raise ProviderAnswer(None, "gemini_file_name_invalid")
    _delete(f"{GEMINI_API}/{name}", {"x-goog-api-key": _gemini_key()}, "gemini_files_delete_refused")
    return {"deleted": True}


def delete_meta_file(file_id: str) -> dict[str, Any]:
    if not _SAFE_ID.fullmatch(file_id):
        raise ProviderAnswer(None, "meta_file_id_invalid")
    value = _delete(f"{META_API}/files/{file_id}", {"Authorization": "Bearer " + _meta_key()},
                    "meta_files_delete_refused")
    if value.get("deleted") is not True:
        raise ProviderAnswer(None, "meta_files_delete_not_confirmed")
    return {"deleted": True}


def delete_world_labs_asset(asset_id: str) -> dict[str, Any]:
    if not _SAFE_ID.fullmatch(asset_id):
        raise ProviderAnswer(None, "world_labs_asset_id_invalid")
    base, key = _world_labs_config()
    _delete(f"{base}/assets/{asset_id}", {"WLT-Api-Key": key, "Accept": "application/json"},
            "world_labs_asset_delete_refused")
    return {"deleted": True}


_SPAITIAL_ID = re.compile(r"(req|file)_[A-Za-z0-9_-]{1,128}")


def delete_spaitial(copy_id: str) -> dict[str, Any]:
    """A SpAItial world (``req_...``, cancelled first if it still runs) or uploaded file (``file_...``).

    A 404 is the provider saying it is gone (the ledger records ``absent_at_provider``). A world that still runs
    answers 409 ``RESOURCE_NOT_DELETABLE``: that is a failed delete, retried by the next run, never a done one.
    """
    from .spaitial_client import DEFAULT_BASE_URL, SpaitialClient, SpaitialError, load_api_key
    match = _SPAITIAL_ID.fullmatch(copy_id)
    if match is None:
        raise ProviderAnswer(None, "spaitial_id_invalid")
    try:
        key = load_api_key()
    except SpaitialError:
        raise ProviderAnswer(None, "spaitial_api_key_missing") from None
    if match.group(1) == "req":
        with contextlib.suppress(Exception):  # best effort: a finished or unknown world answers no; the delete decides
            SpaitialClient(key).cancel(copy_id)
        path = f"/worlds/requests/{copy_id}"
    else:
        path = f"/files/{copy_id}"
    _delete(DEFAULT_BASE_URL + path, {"Authorization": "Bearer " + key}, "spaitial_delete_refused")
    return {"deleted": True}



def production_deleters() -> dict[str, Callable[[str], Any]]:
    return {"gemini": delete_gemini_file, "meta": delete_meta_file, "world_labs": delete_world_labs_asset,
            "spaitial": delete_spaitial}
