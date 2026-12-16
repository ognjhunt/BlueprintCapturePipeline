"""Serve an archived simulation package to the WebApp, which streams it on to an approved company.

The package builder is not here (``website_simulation_package`` makes the package and
``website_simulation`` publishes it); this module only reads what was archived. Callers name a capture and a
digest, never a path or an object key. It fails closed, like the company clip it is read beside.
"""
from __future__ import annotations

import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import company_share_permission as permission
from . import website_company_clip as clip
from .website_capture_store import capture_name_matches_request

#: The manifest the publisher keeps under the capture's workspace, and the archive's name in the artifact store.
MANIFEST_SCHEMA = "website_company_simulation_manifest.v1"
DIRECTORY = ("pipeline", "company_simulation")
MANIFEST_FILE = "company_simulation.json"
PACKAGE_FILE = "simulation.zip"
#: Withdrawal deletion holds this lock, so no pass publishes between its listing and deletion.
LOCK_FILE = "company_simulation.lock"
ARTIFACT_KIND = "website-company-simulation"
CONTENT_TYPE = "application/zip"
#: The 3D view's file (``scene.glb``) is its own object, under its own kind and name, so withdrawal finds it by name too.
VIEWER_ARTIFACT_KIND = "website-company-simulation-viewer"
VIEWER_FILE = "scene.glb"
VIEWER_CONTENT_TYPE = "model/gltf-binary"
#: The most the 3D view may be (the whole file is read by the viewer); the WebApp checks the same number.
MAX_VIEWER_BYTES = 256 * 1024 * 1024
#: The most a package may be (the zip the company downloads); the WebApp checks the same number.
MAX_PACKAGE_BYTES = 512 * 1024 * 1024
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class CompanySimulationUnavailable(ValueError):
    """No archived package this caller may read; never says why."""


def package_filename(capture_id: str, request_id: str) -> str:
    """The archive name: the walkthrough's own, or a continuation scoped to its job."""
    if not capture_name_matches_request(request_id, capture_id):
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    return f"{capture_id}.zip" if capture_id.startswith("walkthrough-") else f"{request_id}-{capture_id}.zip"


def viewer_filename(capture_id: str, request_id: str) -> str:
    """The viewer's archive name, beside the package's: ``package_filename`` with ``.glb``."""
    return package_filename(capture_id, request_id).removesuffix(".zip") + ".glb"


def _read(path: Path) -> dict[str, Any]:
    return permission.read_json(Path(path))


#: The route's clock; a test can set it.
def _wall_clock() -> float:
    return time.time()


def open_company_simulation(*, request_id: str, capture_id: str, digest: str, storage_root: Path | None,
                            range_header: str | None = None, client: Any = None, bucket: str | None = None,
                            now: float | None = None) -> tuple[Any, int, tuple[int, int] | None]:
    """The archived package body, its full size and the range served, for a read the WebApp authorized.

    It fails closed: with no storage root, a withdrawn site (found without the workspace), no capture
    workspace, a closed takedown gate, a manifest that does not name this digest as archived and not taken back,
    or a basis that no longer holds at ``now`` (the last live grant is younger than the bound and nothing has
    said no since), nothing is served.
    """
    if (storage_root is None or not capture_name_matches_request(request_id, capture_id)
            or not _DIGEST.fullmatch(str(digest)) or permission.site_withdrawn(storage_root, request_id)):
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    roots = [root for root in Path(storage_root).glob(f"*/scenes/site-{request_id}/captures/{capture_id}")
             if root.is_dir() and not root.is_symlink()]
    if len(roots) != 1:
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    manifest = _read(roots[0].joinpath(*DIRECTORY) / MANIFEST_FILE)
    # The package out now, or one the website may still read while a newer one is delivered (``SUPERSEDED``).
    stored = next((record for record in (manifest.get("archive"), *(manifest.get(permission.SUPERSEDED) or []))
                   if isinstance(record, Mapping) and record.get("digest") == digest), None) or {}
    moment = _wall_clock() if now is None else now
    if (not permission.delivery_gate_allows(roots[0], surface="website_company_simulation")
            or manifest.get("schema_version") != MANIFEST_SCHEMA or stored.get("digest") != digest
            or permission.hidden(stored)
            or not permission.basis_still_holds(roots[0], capture_id, manifest, moment)):
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    from .artifact_object_store import LARGE_ARTIFACT_KEY_PREFIX, _artifact_object_store_client, _object_missing
    if client is None or bucket is None:
        client, bucket = _artifact_object_store_client()
    key = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/{digest[7:]}/{package_filename(capture_id, request_id)}"
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except Exception as error:  # noqa: BLE001 - provider exception shapes vary
        if _object_missing(error):
            raise CompanySimulationUnavailable("website_company_simulation_unavailable") from None
        raise
    size = int(head["ContentLength"])
    if (head.get("Metadata") or {}).get("sha256") != digest[7:] or not 0 < size <= MAX_PACKAGE_BYTES:
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    served = clip.parse_range(range_header, size)
    extra = {"Range": f"bytes={served[0]}-{served[1]}"} if served else {}
    return client.get_object(Bucket=bucket, Key=key, **extra)["Body"], size, served


def open_company_simulation_viewer(*, request_id: str, capture_id: str, digest: str, storage_root: Path | None,
                                   client: Any = None, bucket: str | None = None,
                                   now: float | None = None) -> tuple[Any, int]:
    """The archived 3D view (``scene.glb``) body and its size, for a read the WebApp authorized.

    The same refusals as ``open_company_simulation``, for the viewer's own digest as the manifest names it
    (``viewer_archive``); it is read whole, never by range. A package with no viewer serves nothing.
    """
    if (storage_root is None or not capture_name_matches_request(request_id, capture_id)
            or not _DIGEST.fullmatch(str(digest)) or permission.site_withdrawn(storage_root, request_id)):
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    roots = [root for root in Path(storage_root).glob(f"*/scenes/site-{request_id}/captures/{capture_id}")
             if root.is_dir() and not root.is_symlink()]
    if len(roots) != 1:
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    manifest = _read(roots[0].joinpath(*DIRECTORY) / MANIFEST_FILE)
    stored = manifest.get("viewer_archive") if isinstance(manifest.get("viewer_archive"), Mapping) else {}
    moment = _wall_clock() if now is None else now
    if (not permission.delivery_gate_allows(roots[0], surface="website_company_simulation")
            or manifest.get("schema_version") != MANIFEST_SCHEMA or stored.get("digest") != digest
            or permission.hidden(stored)
            or not permission.basis_still_holds(roots[0], capture_id, manifest, moment)):
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    from .artifact_object_store import LARGE_ARTIFACT_KEY_PREFIX, _artifact_object_store_client, _object_missing
    if client is None or bucket is None:
        client, bucket = _artifact_object_store_client()
    key = (f"{LARGE_ARTIFACT_KEY_PREFIX}/{VIEWER_ARTIFACT_KIND}/sha256/{digest[7:]}/"
           f"{viewer_filename(capture_id, request_id)}")
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except Exception as error:  # noqa: BLE001 - provider exception shapes vary
        if _object_missing(error):
            raise CompanySimulationUnavailable("website_company_simulation_unavailable") from None
        raise
    size = int(head["ContentLength"])
    if (head.get("Metadata") or {}).get("sha256") != digest[7:] or not 0 < size <= MAX_VIEWER_BYTES:
        raise CompanySimulationUnavailable("website_company_simulation_unavailable")
    return client.get_object(Bucket=bucket, Key=key)["Body"], size
