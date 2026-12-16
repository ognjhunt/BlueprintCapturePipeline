"""A withdrawn site's copies held by outside providers: what can be deleted there, and the provider's answer.

Beta journey step: site withdrawal. What a website job leaves at each provider, from the code:

- Google Gemini Files API: review images uploaded for a large completed-background review
  (``website_image_completion._review_contents``). Each upload's ``name`` is recorded at
  creation in ``review-media-<digest>.json`` (``website_review_media.v1``), with whether the
  job's own cleanup deleted it. The SDK client offers ``files.delete``: called here.
- Meta (the hosted SAM 3.1 API): the walkthrough video uploaded for segmentation
  (the Meta video upload of older jobs). Its ``file_id`` is recorded in ``uploaded-video.json``, and
  the job's cleanup in ``video-cleanup.json``. ``DELETE /v1/files/<id>`` exists: called here.
  An upload with an intent but no recorded id (``video-upload-intent.json`` alone) is unknown.
- SpAItial (Proxima-1, the simulation of a site a company asked for): every world (``req_...``) and uploaded
  bundle (``file_...``) the capture's ``pipeline/simulation/state.json`` names in ``provider_ids``. A world
  is cancelled, then ``DELETE /v1/worlds/requests/<id>``; a bundle ``DELETE /v1/files/<id>``. A 404 is
  "gone"; a 409 ``RESOURCE_NOT_DELETABLE`` (the world still runs) is a failed delete, retried. A create call
  started without a recorded world id (a crash between the call and the record) is unknown.
- World Labs (older Atlas previews): the job's assets, named by ``atlas_asset_ids``
  in its retained records; the job deletes them itself (``provider_cleanup``) and
  ``DELETE /assets/<id>`` is called here for any it did not. Operation records stay at
  World Labs 30 days with no delete endpoint.
- OpenAI: requests go through the Agents SDK with ``store=False`` (no stored response) and
  image edits return bytes; no object is left that an endpoint deletes. Not deleted at provider.
- Gemini ``generate_content``: no stored object, no delete endpoint. Not deleted at provider.
- Vast: rented instances end at teardown, which each run proves; disk erasure on the host is
  not observable and there is no delete. Not deleted at provider.
- Object storage (B2, the source bucket): deleted by the main plan, not here.

Every recorded id is copied into the site's withdrawal journal
(``website_withdrawal/provider_copies.json``) when planned, so the ids survive the local
deletion of the records that held them and a failed delete is retried by the next run.
A delete is recorded only from the provider's answer: ``deleted_at_provider``,
``absent_at_provider`` (a 404), or ``delete_failed`` with the error. Nothing is claimed
deleted otherwise.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core.common import write_json
from .provider_copy_deleters import ProviderAnswer, production_deleters

LEDGER_SCHEMA = "website_withdrawal_provider_copies.v1"
LEDGER_FILENAME = "provider_copies.json"
DONE = frozenset({"deleted_by_job", "deleted_at_provider", "absent_at_provider"})
ID_NOT_RECORDED = "id_not_recorded"
# Not a deletion: the owner recorded the provider's own answer about a copy whose id was never recorded.
OWNER_RESOLVED = "owner_resolved"
SETTLED = DONE | {OWNER_RESOLVED}
# Providers whose API offers a delete for the copies a website job leaves there.
#: The World Labs preview job's own record, in the capture's ``pipeline/atlas/`` folder (older jobs only).
ATLAS_JOB_FILE = "preview_job.json"
DELETABLE_PROVIDERS = frozenset({"gemini", "meta", "spaitial", "world_labs"})
NOT_DELETED_AT_PROVIDER = (
    {"provider": "openai", "reason": "requests are sent with store=False and image edits return bytes; OpenAI "
     "offers no endpoint to delete request data it retains under its own terms"},
    {"provider": "gemini", "kind": "generate_content", "reason": "a generate_content request leaves no stored "
     "object and the API has no delete for request data"},
    {"provider": "world_labs", "kind": "operations", "reason": "operation records stay at World Labs for 30 days; "
     "the API has no delete for them"},
    {"provider": "vast", "reason": "instances end at teardown, proven per run; erasure of the host's disk is not "
     "observable and there is no delete"},
)
#: Named for a site once any of its jobs is admitted to send frames or task evidence to Anthropic.
#: The data goes inline in Messages API requests: Blueprint creates no stored object there (no file,
#: batch or session), so there is nothing to delete; what Anthropic keeps of a request is kept under
#: its own retention terms, and its API has no delete for it.
ANTHROPIC_NOT_DELETED = {"provider": "anthropic", "reason": "frames and task evidence are sent inline in Messages "
                         "API requests and Blueprint creates no stored object; Anthropic offers no endpoint to "
                         "delete request data it retains under its own terms"}


def record_provider_admission(site: Path, provider: str) -> None:
    """Name ``provider`` in the site's own withdrawal ledger, before any step can send it data.

    Written on the control plane when a job for this site is admitted for the provider, so it
    never depends on a file coming back from a remote machine.
    """
    if provider != "anthropic":
        raise ValueError("website_withdrawal_provider_admission_unknown")
    from .website_capture_withdrawal import _lock

    # Under the withdrawal lock, as the planner writes the ledger: neither can save over the other.
    # The lock creates the journal at 0o700 and fsyncs it and the site folder.
    with _lock(site) as journal:
        ledger_path = journal / LEDGER_FILENAME
        ledger = _read(ledger_path) or {"schema_version": LEDGER_SCHEMA, "copies": {}}
        if provider not in ledger.get("providers_used", []):
            ledger["providers_used"] = sorted({*ledger.get("providers_used", []), provider})
            write_json(ledger_path, ledger)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def atlas_asset_ids(job_dir: Path) -> list[str]:
    """Every World Labs asset a job uploaded or received, from its own retained records."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "asset_id" and isinstance(item, str):
                    found.add(item)
                elif key == "created_assets" and isinstance(item, list):
                    found.update(row for row in item if isinstance(row, str))
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    # A resubmitted pose sets its failed attempt aside, uploads and all, under atlas_pose_attempts/.
    for path in sorted({*job_dir.rglob("atlas_pose/submission.json"), *job_dir.rglob("result.json"),
                        *job_dir.rglob("atlas_pose_attempts/*/submission.json"),
                        *job_dir.rglob("atlas_posed_rgbd_result.json")}):
        if not path.is_symlink():
            walk(json.loads(path.read_text()))
    return sorted(found)


def _discover(site: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Every provider copy the site's own records name, and copies whose id was never recorded."""

    copies: dict[str, dict[str, Any]] = {}
    unknown: list[dict[str, Any]] = []
    journal = site / "website_withdrawal"
    for path in sorted(site.rglob("review-media-*.json")):
        if journal in path.parents:
            continue
        receipt = _read(path)
        if not receipt or receipt.get("schema_version") != "website_review_media.v1":
            continue
        failed = {row.get("name") for row in receipt.get("cleanup_errors") or [] if isinstance(row, dict)}
        for image in receipt.get("images") or []:
            name = image.get("name") if isinstance(image, dict) else None
            if isinstance(name, str) and name:
                # The job's cleanup tried every upload ("deleted", or "incomplete" naming each that failed);
                # media kept after an uncertain request, or a run killed before cleanup, are not done.
                done = receipt.get("cleanup_status") in {"deleted", "incomplete"} and name not in failed
                copies[f"gemini:{name}"] = {"provider": "gemini", "kind": "file", "id": name, "source": str(path),
                                            "status": "deleted_by_job" if done else "pending"}
    for path in sorted(site.rglob("uploaded-video.json")):
        if journal in path.parents:
            continue
        receipt = _read(path) or {}
        file_id = receipt.get("file_id")
        if isinstance(file_id, str) and file_id:
            cleanup = _read(path.parent / "video-cleanup.json") or {}
            done = cleanup.get("file_id") == file_id and cleanup.get("deleted") is True
            copies[f"meta:{file_id}"] = {"provider": "meta", "kind": "file", "id": file_id, "source": str(path),
                                         "status": "deleted_by_job" if done else "pending"}
    for path in sorted(site.rglob("video-upload-intent.json")):
        if journal not in path.parents and not (path.parent / "uploaded-video.json").exists():
            unknown.append({"provider": "meta", "kind": "file", "source": str(path),
                            "reason": "an upload was started but no file id was recorded, so it cannot be deleted"})
    for job_path in sorted(site.glob(f"captures/*/pipeline/atlas/{ATLAS_JOB_FILE}")):
        job = _read(job_path) or {}
        deleted = set((job.get("provider_cleanup") or {}).get("deleted") or [])
        for asset in atlas_asset_ids(job_path.parent):
            copies[f"world_labs:{asset}"] = {"provider": "world_labs", "kind": "asset", "id": asset,
                                             "source": str(job_path),
                                             "status": "deleted_by_job" if asset in deleted else "pending"}
    for state_path in sorted(site.glob("captures/*/pipeline/simulation/state.json")):
        state = _read(state_path) or {}
        deleted = set(state.get("deleted_ids") or [])
        for provider_id in state.get("provider_ids") or []:
            if isinstance(provider_id, str) and provider_id:
                copies[f"spaitial:{provider_id}"] = {
                    "provider": "spaitial", "kind": "world" if provider_id.startswith("req_") else "file",
                    "id": provider_id, "source": str(state_path),
                    "status": "deleted_by_job" if provider_id in deleted else "pending"}
        if state.get("create_intent") and not state.get("world_request_id"):
            unknown.append({"provider": "spaitial", "kind": "world", "source": str(state_path),
                            "reason": "a world was requested but its id was never recorded, so it cannot be deleted"})
    return copies, unknown


def plan_providers(site: Path) -> dict[str, Any]:
    """The site's provider copies: discovered now, merged into the journal's ledger (which never forgets an id)."""

    from .website_capture_withdrawal import _lock

    # Read without the lock; the ledger is saved only under it (``record_provider_admission``'s lock), from
    # a fresh read there, so a plan never saves an older view over an entry written meanwhile.
    plan = _plan_providers_once(site, save=False)
    if plan is not None:
        return plan
    with _lock(site):
        return _plan_providers_once(site, save=True)


def _plan_providers_once(site: Path, *, save: bool) -> dict[str, Any] | None:
    ledger_path = site / "website_withdrawal" / LEDGER_FILENAME
    ledger = _read(ledger_path) or {"schema_version": LEDGER_SCHEMA, "copies": {}}
    discovered, unknown = _discover(site)
    # A copy with no recorded id is kept in the journal too, before any local file goes, so a later run
    # still reports it after the record that showed it is deleted. Only an owner resolution clears it.
    for row in unknown:
        relative = str(Path(row["source"]).relative_to(site)) if Path(row["source"]).is_relative_to(site) \
            else row["source"]
        discovered[f"unknown:{row['provider']}:{relative}"] = {**row, "id": None, "status": ID_NOT_RECORDED}
    changed = False
    for key, copy in discovered.items():
        known = ledger["copies"].get(key)
        if known is None:
            ledger["copies"][key], changed = copy, True
        elif copy["status"] == "deleted_by_job" and known["status"] not in DONE:
            known["status"], changed = "deleted_by_job", True
    if changed and not save:
        return None
    if changed:
        write_json(ledger_path, ledger)
    rows = [dict(ledger["copies"][key], key=key) for key in sorted(ledger["copies"])]
    return {"ledger": str(ledger_path), "copies": [row for row in rows if row["status"] != ID_NOT_RECORDED],
            "unknown": [row for row in rows if row["status"] == ID_NOT_RECORDED],
            "not_deleted_at_provider": [dict(row) for row in NOT_DELETED_AT_PROVIDER]
            + ([dict(ANTHROPIC_NOT_DELETED)] if "anthropic" in ledger.get("providers_used", []) else [])}


def resolve_unknown_copy(site: Path, key: str, *, answer: str, by: str) -> dict[str, Any]:
    """The owner's step for a copy whose id was never recorded: record what the provider said about it.

    The owner asks the provider (for Meta, the account's file list) and records the answer here. The copy
    then reads ``owner_resolved`` with that answer and who gave it, never ``deleted``.
    """

    from .website_capture_withdrawal import _lock

    if not answer.strip() or not by.strip():
        raise ValueError("website_withdrawal_provider_copy_resolution_incomplete")
    with _lock(Path(site)) as journal:  # read, change and save under the one ledger lock
        ledger_path = journal / LEDGER_FILENAME
        ledger = _read(ledger_path)
        copy = (ledger or {}).get("copies", {}).get(key)
        if copy is None or copy["status"] != ID_NOT_RECORDED:
            raise ValueError("website_withdrawal_provider_copy_not_unresolved")
        copy.update(status=OWNER_RESOLVED, owner_answer=answer.strip()[:1000], resolved_by=by.strip()[:200],
                    resolved_at=datetime.now(timezone.utc).isoformat())
        write_json(ledger_path, ledger)
    return dict(copy, key=key)


def _save_row(ledger_path: Path, key: str, row: Mapping[str, Any]) -> None:
    """Save one copy's row: under the lock, into the ledger as it is NOW (other rows and providers kept)."""
    from .website_capture_withdrawal import _lock

    with _lock(ledger_path.parent.parent) as journal:
        current = journal / LEDGER_FILENAME
        ledger = _read(current) or {"schema_version": LEDGER_SCHEMA, "copies": {}}
        ledger["copies"][key] = dict(row)
        write_json(current, ledger)


def apply_providers(section: Mapping[str, Any], deleters: Mapping[str, Callable[[str], Any]] | None) -> list[dict]:
    """Delete every pending or failed copy at its provider and record each answer in the ledger."""

    ledger_path = Path(section["ledger"])
    # A snapshot to work from; no lock is held across a provider's delete call. Each answer is saved
    # by ``_save_row``, which re-reads the ledger under the lock and changes only that copy's row.
    ledger = _read(ledger_path) or {"schema_version": LEDGER_SCHEMA, "copies": {}}
    results = []
    for key, copy in sorted(ledger["copies"].items()):
        if copy["status"] in SETTLED or copy["status"] == ID_NOT_RECORDED:
            continue
        stamp = datetime.now(timezone.utc).isoformat()
        deleter = (deleters or {}).get(copy["provider"])
        copy["attempts"] = int(copy.get("attempts") or 0) + 1
        if deleter is None:
            copy.update(status="delete_failed", last_error="provider_client_unavailable", answered_at=stamp)
        else:
            try:
                answer = deleter(copy["id"])
            except ProviderAnswer as error:
                gone = error.status == 404
                copy.update(status="absent_at_provider" if gone else "delete_failed",
                            last_error=None if gone else f"{error}:{error.status}", answered_at=stamp)
            except Exception as error:  # noqa: BLE001 - recorded and retried next run; the text may echo URLs
                copy.update(status="delete_failed", last_error=type(error).__name__, answered_at=stamp)
            else:
                copy.update(status="deleted_at_provider", last_error=None, answered_at=stamp,
                            answer=json.loads(json.dumps(answer, default=str)) if answer is not None else None)
        _save_row(ledger_path, key, copy)
        results.append(dict(copy, key=key))
    return results


def blocking(section: Mapping[str, Any], applied: list[dict] | None = None) -> list[dict[str, Any]]:
    """Provider copies that keep the deletion incomplete: not yet deleted, failed, or with no recorded id."""

    latest = {row["key"]: row for row in applied or []}
    rows = []
    pending = [latest.get(copy["key"], copy) for copy in section.get("copies") or []]
    failed = [copy for copy in pending if copy["status"] not in SETTLED]
    if failed:
        rows.append({"holder": "provider_copies_not_deleted", "copies": [
            {key: copy.get(key) for key in ("provider", "kind", "id", "status", "last_error", "attempts")}
            for copy in failed], "reason": "these provider copies are not yet deleted; the next run retries them"})
    missing = [row for row in section.get("unknown") or [] if row.get("provider") in DELETABLE_PROVIDERS]
    if missing:
        rows.append({"holder": "provider_copy_id_not_recorded", "copies": missing,
                     "reason": "these providers offer a delete, but no id was recorded for these copies, so they "
                               "cannot be deleted and whether they exist is unknown"})
    return rows


def retention_remains(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copies that stay at a provider under its own retention: no delete endpoint exists for them."""

    rows = [dict(row) for row in section.get("not_deleted_at_provider") or []]
    rows.extend({**row, "reason": row.get("reason", "") + "; this provider offers no delete"}
                for row in section.get("unknown") or [] if row.get("provider") not in DELETABLE_PROVIDERS)
    return rows


__all__ = ["DELETABLE_PROVIDERS", "DONE", "ID_NOT_RECORDED", "OWNER_RESOLVED", "resolve_unknown_copy", "retention_remains", "LEDGER_FILENAME", "NOT_DELETED_AT_PROVIDER", "ProviderAnswer", "apply_providers", "blocking",
           "plan_providers", "production_deleters"]


def main(argv: Any = None) -> int:
    """``resolve``: the owner records the provider's answer for a copy whose id was never recorded."""

    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("operation", choices=("resolve",))
    parser.add_argument("--site", type=Path, required=True, help="the site directory, scenes/site-<id>")
    parser.add_argument("--key", required=True, help="the copy's key in website_withdrawal/provider_copies.json")
    parser.add_argument("--answer", required=True, help="what the provider said about the copy")
    parser.add_argument("--by", required=True, help="who asked the provider")
    args = parser.parse_args(argv)
    print(json.dumps(resolve_unknown_copy(args.site, args.key, answer=args.answer, by=args.by), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - an owner step on the host
    raise SystemExit(main())
