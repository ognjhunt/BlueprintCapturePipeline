"""A website job's simulation is built when an approved deployment company asks for it on that job.

Owner decision, 2026-11-28: the simulation of the site is built only on request. Until a request for the job
exists, the intake keeps everything that is free and needed to share the job: the hand-off, consent, rights and
withdrawal as they are, the staged raw video (the company clip is made from it), and the task context. It then
ends as a completed stage that waits (``WAITING_STATUS``) and nothing is reserved, admitted or spent.
The company clip is a separate pass (``website_company_clip``) and publishes as promptly as before.

**The request.** The website's signed push (``POST /api/live-pipeline/website-simulation-requests/{capture_id}``,
``website_simulation_http``) writes one small record, ``pipeline/simulation_request/request.json``
(``record_request``): written atomically without following links, only for a capture the hand-off kept and
that is not withdrawn, once. The first request is the job's: a later one, from the same row or another company,
is ``already_recorded`` and changes nothing, since one simulation serves every company. No company name, no
person, no free text.

**The start.** The simulation tick reads ``request.json`` directly (``read_request``); nothing replays the
hand-off. A failure after that retries as any step does (``job_retry_policy``). The wait itself is a completed
stage, so nothing retries, pages or ends it.

A leaf apart from the sealing helper and the stores it reads.
"""
from __future__ import annotations

import json
import os
import re
import stat
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .decision_evidence_contracts import canonical_digest

SCHEMA = "website_simulation_request.v1"
DIRECTORY = ("pipeline", "simulation_request")
MARK_FILE = "request.json"
#: The waiting handoff's status, and the reason the status reports to a website that lists it.
WAITING_STATUS = "awaiting_simulation_request"
SOURCES = frozenset({"company", "internal_test"})
BODY_FIELDS = frozenset({"request_id", "scene_id", "request_digest", "source", "requested_at_epoch"})
_RECORD_FIELDS = BODY_FIELDS | {"schema_version", "capture_id", "received_at_epoch", "digest"}
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_MAX_BYTES = 4096
HANDOFF = ("pipeline", "website_scene_preparation", "handoff.json")
#: What ``record_request`` answers: the route turns each into its response.
RECORDED, ALREADY_RECORDED = "recorded", "already_recorded"
CAPTURE_UNKNOWN, CAPTURE_WITHDRAWN, INVALID = "capture_unknown", "capture_withdrawn", "invalid"


def request_path(capture_root: Path) -> Path:
    return Path(capture_root).joinpath(*DIRECTORY) / MARK_FILE


def _plain_json(path: Path, limit: int) -> Any:
    """A small file read without following a link at it or at its folder; None when absent or unreadable."""
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def valid_body(body: Any, *, capture_id: str) -> bool:
    """The route's body, exactly: the job, its scene, the website's digest of its request row, who asked, when."""
    from .website_capture_store import capture_name_matches_request

    return (isinstance(body, Mapping) and set(body) == BODY_FIELDS
            and isinstance(body["request_id"], str) and _REQUEST_ID.fullmatch(body["request_id"]) is not None
            and body["scene_id"] == f"site-{body['request_id']}"
            and capture_name_matches_request(body["request_id"], capture_id)
            and isinstance(body["request_digest"], str) and _DIGEST.fullmatch(body["request_digest"]) is not None
            and body["source"] in SOURCES
            and type(body["requested_at_epoch"]) is int and body["requested_at_epoch"] >= 0)


def read_request(capture_root: Path) -> dict[str, Any] | None:
    """The capture's recorded request, sealed and its own; None while there is none (or none that reads)."""
    root = Path(capture_root)
    value = _plain_json(request_path(root), _MAX_BYTES)
    if (not isinstance(value, dict) or set(value) != _RECORD_FIELDS or value.get("schema_version") != SCHEMA
            or value.get("digest") != canonical_digest(value, digest_field="digest")
            or value.get("capture_id") != root.name or value.get("scene_id") != root.parent.parent.name
            or not valid_body({key: value[key] for key in BODY_FIELDS}, capture_id=root.name)):
        return None
    return value


def _write_once(folder: Path, value: Mapping[str, Any]) -> bool:
    """Write the record unless one is there: a partial file, then a hard link that fails if the name exists.
    A record that is there but does not read is replaced. True when this call wrote it."""
    partial = folder / f".{MARK_FILE}.{os.getpid()}.{time.monotonic_ns()}.partial"
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o640)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(value), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        target = folder / MARK_FILE
        try:
            os.link(partial, target, follow_symlinks=False)
            return True
        except FileExistsError:
            if target.is_symlink():
                raise OSError("website_simulation_request_record_is_a_link") from None
            if read_request(folder.parent.parent) is not None:
                return False
            os.replace(partial, target)  # an unreadable record names no request: this one replaces it
            return True
    finally:
        partial.unlink(missing_ok=True)


def record_request(*, capture_id: str, body: Any, storage_root: Path | None, now: float | None = None) -> str:
    """The website asks for this job's simulation: keep the request once. Never raises.

    ``"recorded"`` on the first write; ``"already_recorded"`` when the capture already has a request (the
    same digest, or another one: the first stands); ``"capture_unknown"`` when no capture the hand-off kept
    has this name for this job, or nothing can be checked; ``"capture_withdrawn"`` when the site withdrew;
    ``"invalid"`` for a body that is not the contract's. Nothing else happens here: the tick starts the build.
    """
    from .website_capture_store import capture_withdrawn

    try:
        if not isinstance(capture_id, str) or not valid_body(body, capture_id=capture_id):
            return INVALID
        if storage_root is None:
            return CAPTURE_UNKNOWN
        request_id = body["request_id"]
        roots = [root for root in Path(storage_root).glob(f"*/scenes/site-{request_id}/captures/{capture_id}")
                 if root.is_dir() and not root.is_symlink()]
        if len(roots) != 1:
            return CAPTURE_UNKNOWN
        root = roots[0]
        pipeline = root / DIRECTORY[0]
        if pipeline.is_symlink() or not pipeline.is_dir():
            return CAPTURE_UNKNOWN  # not handed off yet: the website asks again
        if capture_withdrawn(root):
            return CAPTURE_WITHDRAWN
        if read_request(root) is not None:
            return ALREADY_RECORDED
        folder = root.joinpath(*DIRECTORY)
        if folder.is_symlink():
            return CAPTURE_UNKNOWN
        folder.mkdir(mode=0o750, exist_ok=True)
        if not stat.S_ISDIR(os.lstat(folder).st_mode):
            return CAPTURE_UNKNOWN
        value = {"schema_version": SCHEMA, **{key: body[key] for key in sorted(BODY_FIELDS)},
                 "capture_id": capture_id, "received_at_epoch": int(time.time() if now is None else now)}
        value["digest"] = canonical_digest(value, digest_field="digest")
        return RECORDED if _write_once(folder, value) else ALREADY_RECORDED
    except Exception:  # noqa: BLE001 - the website asks again until it hears 202
        return CAPTURE_UNKNOWN


def retain_awaiting_simulation_request(*, capture_root: Path, task_context: Mapping[str, Any]) -> dict[str, Any]:
    """Seal the waiting handoff and return the completed stage's row. Writes nothing else."""
    from .core.handoff_lease import guarded_handoff_write_json

    handoff = {"schema_version": "website_scene_handoff.v1", "scene_id": task_context["scene_id"],
               "capture_id": task_context["capture_id"], "status": WAITING_STATUS, "blockers": [],
               "task_context_digest": task_context["context_digest"], "simulator_ready": False,
               "visual_reconstruction_ready": False, "provider_mutation_performed": False,
               "claim_ceiling": "development_only"}
    handoff["digest"] = canonical_digest(handoff, digest_field="digest")
    guarded_handoff_write_json(Path(capture_root).joinpath(*HANDOFF), handoff)
    return {"status": "completed", "lane": "qualification", "website_scene_preparation": handoff,
            "native_execution_complete": False}


def _waiting_shape(handoff: Any) -> bool:
    return (isinstance(handoff, Mapping) and handoff.get("schema_version") == "website_scene_handoff.v1"
            and handoff.get("status") == WAITING_STATUS and handoff.get("blockers") == []
            and handoff.get("simulator_ready") is False and handoff.get("provider_mutation_performed") is False
            and isinstance(handoff.get("digest"), str)
            and handoff["digest"] == canonical_digest(handoff, digest_field="digest")
            and not any(key in handoff for key in ("website_intake_outbox", "navigation_intake", "runtime_inputs",
                                                   "source_registration", "base_scene_path")))


def retains_awaiting_simulation_request(handoff: Mapping[str, Any], task_context: Mapping[str, Any]) -> bool:
    """A completed preparation stage that waits for a request for the job's simulation, under this context."""
    return (_waiting_shape(handoff) and isinstance(task_context, Mapping)
            and all(handoff.get(key) == task_context.get(key) for key in ("scene_id", "capture_id"))
            and handoff.get("task_context_digest") == task_context.get("context_digest"))


def awaiting(capture_root: Path) -> bool:
    """The capture's retained handoff is the waiting one (request recorded or not). Never raises."""
    root = Path(capture_root)
    handoff = _plain_json(root.joinpath(*HANDOFF), 1_000_000)
    return (_waiting_shape(handoff) and handoff.get("capture_id") == root.name
            and handoff.get("scene_id") == root.parent.parent.name)


__all__ = ["ALREADY_RECORDED", "CAPTURE_UNKNOWN", "CAPTURE_WITHDRAWN", "INVALID", "MARK_FILE", "RECORDED",
           "SCHEMA", "SOURCES", "WAITING_STATUS", "awaiting", "read_request", "record_request", "request_path",
           "retain_awaiting_simulation_request", "retains_awaiting_simulation_request", "valid_body"]
