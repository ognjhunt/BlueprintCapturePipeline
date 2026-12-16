"""Privileged requests and the spool that carries them to the root runner.

The door process cannot deploy or control units: it only validates a request
and writes it to ``pending/``. A root oneshot, started by a ``.path`` unit,
revalidates each file with the same function before acting, so a file placed
in the spool by anything else still has to pass these schemas.

Spool layout under ``<state_root>/requests``::

    pending/<id>.json       written by the door (group-writable by the door only)
    processing/<id>.json    claimed by the runner   (root-owned from here on)
    completed/<id>.json     after the runner acted or refused
    results/<id>.json       the runner's result
    results/<id>.outcome.json, results/<id>.log   written by transient scripts

Only commits already on ``origin/main`` can be deployed: a ``deploy`` token lets
its holder get merged code running as root, and nothing more. Arbitrary pushed
branches (canary deploys) and candidate-code stage replays are deliberately not
offered, because either would run unreviewed code as root. ``purge-experiment-folder`` (``operate``) runs the door's own ``experiment_purge`` for
one owner-approved old experiment folder: a plan, or with ``apply`` its contents deleted
for good once no process, mount or recent write touches it.
Kinds of lanes that no longer exist (scene workspaces, lane scratch, owner census,
selected handoff, provider output resume, parked-delivery retirement, internal test jobs
and company) are not admitted; their ids stay readable.
"""

from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
from pathlib import Path
from typing import Any

from .config import DoorConfig
from .admitted_controls import DISPATCHER_HOLD_ONLY
from .experiment_purge import FOLDERS as PURGE_FOLDERS
from .hostinfo import UNIT_NAME
from .secrets_guard import redact_lines

SCHEMA = "blueprint_operator_door_request.v1"
MAX_SPOOL_FILE = 64 * 1024
STATES = ("pending", "processing", "completed")
#: Every request kind and the token scope it needs. ``validate_request`` has one explicit
#: branch per kind, the runner one launch per non-unit kind, and ids name exactly these kinds.
_SCOPES = {
    "deploy": "deploy",
    "unit": "operate",
    "hold": "operate",
    "release-hold": "operate",
    "door-upgrade": "deploy",
    # Plans, or with apply empties, one owner-approved old experiment folder named in
    # experiment_purge.FOLDERS. It runs the door's own module; nothing can be restored.
    "purge-experiment-folder": "operate",
}
if DISPATCHER_HOLD_ONLY:
    # The restricted profile admits the same kinds as the full door, less nothing: every
    # kind left is a deploy, a unit or hold request, a door upgrade or the folder purge.
    pass
_COMMIT = re.compile(r"[0-9a-f]{40}")
_LEASE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
# A short logged reason to deploy past a live activation; the same pattern as
# activation_hold.OVERRIDE_REASON. "fixes_live_activation" is the usual one.
ACTIVATION_HOLD_OVERRIDE = re.compile(r"[a-z0-9][a-z0-9_:.-]{0,63}")
#: Kinds the door no longer admits. Their ids stay readable so ``requests`` and ``show``
#: still list and read the outcomes those requests already wrote; nothing admits them.
_RETIRED_KINDS = ("confirm-owner-success-contract", "extend-scene-execution-window",
                  "retire-scene-workspace", "restore-scene-workspace", "lane-scratch", "owner-census-decision", "retire-scene", "restore-scene", "legacy-owner-census", "provider-output-resume", "selected-handoff", "retire-parked-delivery", "test-job", "test-job-retry-now", "test-company")
_REQUEST_ID = re.compile(
    r"[0-9]{8}T[0-9]{6}Z-("
    + "|".join(re.escape(kind) for kind in sorted({*_SCOPES, *_RETIRED_KINDS}))
    + r")-[0-9a-f]{8}"
)
_UNIT_ACTIONS = ("start", "reset-failed", "stop", "restart")
_TRIGGER_ONLY_ACTIONS = ("stop", "restart")
_HOLD_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,63}\Z")
# Timers that protect money or cleanup are never paused through the door.
_SAFETY_CRITICAL = re.compile(
    r"spend-guard|watchdog|teardown|reaper|provider-zero|"
    r"terminal-resource-release|storage-gc|capacity|replay-cache-gc|preflight"
)
_BASELINE_TRIGGER_SAFETY = re.compile(r"spend-guard|watchdog|teardown|reaper|provider-zero")
# Triggers this repository no longer ships that a host may still have installed
# and enabled. Removing a unit file from the repository does not stop the unit,
# and only root can remove it from the host. Until then the door may hold
# exactly these, also under the dispatcher-only profile, and their hold may
# require an explicit release, so a retired unit stays off past the deadline
# and across a reboot. No unit request starts or restarts one.
# None protects money or cleanup; each kept its hold guard while it was shipped.
RETIRED_HOLD_UNITS = (
    "blueprint-pipeline-control-plane.timer",
    "blueprint-capture-reconstruction-dispatcher.timer",
    "blueprint-capture-reconstruction-dispatcher.path",
    "blueprint-task-evaluation-policy-canary-dispatcher.path",
    "blueprint-existing-policy-canary-continuation.timer",
    "blueprint-task-evaluation-launch-supervisor.timer",
    "blueprint-scene-object-discovery.path",
    "blueprint-embodiment-preparation.path",
    "blueprint-embodiment-preparation.timer",
    "blueprint-task-evaluation-sam31-preparation-execution.path",
    "blueprint-task-evaluation-sam31-preparation-execution.timer",
    "blueprint-team-evaluation-runner.path",
    "blueprint-task-evaluation-configured-controls-progression.path",
    "blueprint-task-evaluation-configured-controls-progression.timer",
    "blueprint-beta-policy-screening.timer",
    "blueprint-agent-run-dispatcher.timer",
    "blueprint-agent-stage-replay.timer",
    "blueprint-agent-stage-replay.path",
    "blueprint-task-evaluation-episode-compilation.path",
    "blueprint-task-evaluation-episode-compilation.timer",
    "blueprint-task-evaluation-episode-compilation-remote.path",
    "blueprint-task-evaluation-episode-compilation-remote.timer",
    "blueprint-task-evaluation-launch-dispatcher.path",
    "blueprint-task-evaluation-launch-preparation.path",
    "blueprint-task-evaluation-launch-preparation.timer",
    "blueprint-task-evaluation-launch-activation.path",
    "blueprint-task-evaluation-launch-activation.timer",
    "blueprint-task-evaluation-launch-reconciler.timer",
    "blueprint-task-evaluation-scene-progression.timer",
    "blueprint-task-evaluation-terminal-resource-release.path",
    "blueprint-rigid-robot-free-probe-runner.path",
    "blueprint-rigid-robot-free-probe-runner.timer",
    "blueprint-team-scene-packet.path",
    "blueprint-team-scene-packet-remote.path",
    "blueprint-team-scene-packet-remote.timer",
    "blueprint-scene-stage-maintenance.timer",
    "blueprint-website-atlas-preview.timer",
    "blueprint-website-atlas-provider-poll.timer",
    "blueprint-website-atlas-provider-poll.path",
    "blueprint-completed-replay-cache-gc.timer",
    "blueprint-off-host-reaper-heartbeat.timer",
)
EXPLICIT_RELEASE_UNITS = RETIRED_HOLD_UNITS
# No unit request starts a retired trigger, the founder-stopped agent-run dispatcher's service,
# or the retired agent worker (a release stops and disables it).
_NEVER_STARTED_UNITS = frozenset({*RETIRED_HOLD_UNITS, "blueprint-agent-run-dispatcher.service",
                                  "blueprint-agent-execution.service"})
_LOG_TAIL_LINES = 200


class RequestRefused(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def required_scope(kind: str) -> str:
    if not isinstance(kind, str) or kind not in _SCOPES:
        raise RequestRefused("kind_unknown")
    return _SCOPES[kind]


def _only(body: dict[str, Any], allowed: tuple[str, ...]) -> None:
    for key in body:
        if key not in allowed:
            raise RequestRefused(f"request_key_unknown:{key}")


def _commit(body: dict[str, Any]) -> str:
    commit = body.get("commit")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise RequestRefused("commit_invalid")
    return commit



def _release_provenance(body: dict[str, Any], commit: str) -> dict[str, str]:
    """Carry exact official bytes, never a caller-controlled host path.

    This repeats the installer's source/shape admission, not issuer authentication.
    The authenticated deploy caller must obtain the official workflow artifact.
    The installer revalidates these bytes before a canonical installation.
    """
    fields = ("release_provenance_json", "release_provenance_sha256")
    if not any(field in body for field in fields):
        return {}
    text, digest = (body.get(field) for field in fields)
    if not isinstance(text, str) or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise RequestRefused("release_provenance_invalid")
    try:
        payload = text.encode("utf-8")
    except UnicodeError as error:
        raise RequestRefused("release_provenance_invalid") from error
    if not 1 <= len(payload) <= 16 * 1024:
        raise RequestRefused("release_provenance_invalid")
    if hashlib.sha256(payload).hexdigest() != digest:
        raise RequestRefused("release_provenance_hash_mismatch")
    try:
        value = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise RequestRefused("release_provenance_invalid") from error
    collection = value.get("collection") if isinstance(value, dict) else None
    claim = value.get("claim_boundary") if isinstance(value, dict) else None
    if not (isinstance(value, dict)
            and value.get("schema_version") == "blueprint.deploy_release_provenance.v1"
            and value.get("status") == "verified" and value.get("git_sha") == commit
            and value.get("workflow_name") == "Full Test Lane"
            and value.get("workflow_path") == ".github/workflows/full-test-lane.yml"
            and value.get("job_name") == "Full pytest lane on CPU runner"
            and type(value.get("run_id")) is int and value["run_id"] > 0
            and isinstance(collection, dict) and type(collection.get("test_count")) is int
            and collection["test_count"] > 0 and isinstance(claim, dict)
            and claim.get("canonical_full_lane_verified") is True):
        raise RequestRefused("release_provenance_mismatch")
    return dict(zip(fields, (text, digest)))


def _hold_unit(unit: Any) -> str:
    if not isinstance(unit, str) or not UNIT_NAME.fullmatch(unit) or not unit.endswith((".timer", ".path")):
        raise RequestRefused("hold_unit_invalid")
    if unit.startswith("blueprint-operator-door"):
        raise RequestRefused("unit_is_door")
    # A retired unit protects nothing any more, whatever its name once said it guarded.
    if unit not in RETIRED_HOLD_UNITS and _SAFETY_CRITICAL.search(unit):
        raise RequestRefused("unit_safety_critical")
    if DISPATCHER_HOLD_ONLY and unit not in RETIRED_HOLD_UNITS:
        raise RequestRefused("hold_unit_profile_refused")
    return unit


def validate_request(body: dict[str, Any]) -> dict[str, Any]:
    """Return the normalized request or raise ``RequestRefused``."""

    if not isinstance(body, dict):
        raise RequestRefused("request_not_object")
    kind = body.get("kind")
    required_scope(kind)
    if kind == "deploy":
        _only(body, ("kind", "commit", "wait_for_idle", "activation_hold_override",
                     "release_provenance_json", "release_provenance_sha256"))
        wait = body.get("wait_for_idle", True)
        if not isinstance(wait, bool):
            raise RequestRefused("wait_for_idle_invalid")
        commit = _commit(body)
        # Deploy now even while a scene-configuration activation is live, saying why
        # (for example fixes_live_activation, money, privacy, rights) so the log shows it.
        override = body.get("activation_hold_override")
        if override is not None and (not isinstance(override, str)
                                     or ACTIVATION_HOLD_OVERRIDE.fullmatch(override) is None):
            raise RequestRefused("activation_hold_override_invalid")
        return {"kind": kind, "commit": commit, "wait_for_idle": wait,
                **({"activation_hold_override": override} if override else {}),
                **_release_provenance(body, commit)}
    if kind == "unit":
        if body.get("action") == "repair-notifier-binding":
            _only(body, ("kind", "unit", "action", "expected_postcheck_sha256", "expected_source_commit"))
            digest, commit = body.get("expected_postcheck_sha256"), body.get("expected_source_commit")
            if (body.get("unit") != "blueprint-pipeline-control-plane.service"
                    or not isinstance(digest, str) or not _LEASE_DIGEST.fullmatch(digest)
                    or not isinstance(commit, str) or not _COMMIT.fullmatch(commit)):
                raise RequestRefused("notifier_repair_identity_invalid")
            return {"kind": kind, "unit": body["unit"], "action": body["action"],
                    "expected_postcheck_sha256": digest, "expected_source_commit": commit}
        _only(body, ("kind", "unit", "action"))
        unit, action = body.get("unit"), body.get("action")
        if not isinstance(unit, str) or not UNIT_NAME.fullmatch(unit):
            raise RequestRefused("unit_name_invalid")
        if unit.startswith("blueprint-operator-door"):
            raise RequestRefused("unit_is_door")
        if action not in _UNIT_ACTIONS:
            raise RequestRefused("unit_action_invalid")
        if action in ("start", "restart") and unit in _NEVER_STARTED_UNITS:
            raise RequestRefused("unit_retired")
        if action in _TRIGGER_ONLY_ACTIONS:
            # Pausing a trigger never kills a running job; stopping a service could.
            if not unit.endswith((".timer", ".path")):
                raise RequestRefused("unit_action_not_allowed")
            safety = _BASELINE_TRIGGER_SAFETY if DISPATCHER_HOLD_ONLY else _SAFETY_CRITICAL
            if safety.search(unit):
                raise RequestRefused("unit_safety_critical")
            if action == "stop" and (
                not DISPATCHER_HOLD_ONLY or unit == "blueprint-agent-run-dispatcher.timer"
            ):
                raise RequestRefused("unit_stop_requires_hold")
        return {"kind": kind, "unit": unit, "action": action}
    if kind == "hold":
        _only(body, ("kind", "unit", "owner", "reason", "expires_in_seconds", "require_explicit_release"))
        unit = _hold_unit(body.get("unit"))
        owner, reason, duration = body.get("owner"), body.get("reason"), body.get("expires_in_seconds")
        if not isinstance(owner, str) or not _HOLD_OWNER.fullmatch(owner):
            raise RequestRefused("hold_owner_invalid")
        if not isinstance(reason, str) or not 1 <= len(reason) <= 200 or not reason.isprintable():
            raise RequestRefused("hold_reason_invalid")
        if type(duration) is not int or not 60 <= duration <= 86400:
            raise RequestRefused("hold_expiry_invalid")
        explicit = body.get("require_explicit_release", False)
        if type(explicit) is not bool:
            raise RequestRefused("hold_release_policy_invalid")
        if explicit and unit not in EXPLICIT_RELEASE_UNITS:
            raise RequestRefused("hold_explicit_release_unit_refused")
        return {"kind": kind, "unit": unit, "owner": owner, "reason": reason,
                "expires_in_seconds": duration, **({"require_explicit_release": True} if explicit else {})}
    if kind == "release-hold":
        _only(body, ("kind", "unit"))
        return {"kind": kind, "unit": _hold_unit(body.get("unit"))}
    if kind == "door-upgrade":
        _only(body, ("kind", "commit"))
        return {"kind": kind, "commit": _commit(body)}
    if kind == "purge-experiment-folder":
        _only(body, ("kind", "folder", "apply"))
        folder = body.get("folder")
        if not isinstance(folder, str) or folder not in PURGE_FOLDERS:
            raise RequestRefused("purge_folder_not_approved")
        apply = body.get("apply", False)
        if not isinstance(apply, bool):
            raise RequestRefused("apply_invalid")
        return {"kind": kind, "folder": folder, "apply": apply}
    # Anything else, however it is shaped, is not a request the door knows.
    raise RequestRefused("kind_unknown")


def new_request_id(kind: str, now: _dt.datetime | None = None) -> str:
    moment = (now or _dt.datetime.now(_dt.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{moment}-{kind}-{secrets.token_hex(4)}"


def validate_request_id(request_id: str) -> str:
    if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
        raise RequestRefused("request_id_invalid")
    return request_id


def _enqueue(config: DoorConfig, request: dict[str, Any], *, requested_by: str, request_id: str | None = None) -> str:
    normalized = validate_request(request)
    request_id = request_id or new_request_id(normalized["kind"])
    document = {
        "schema": SCHEMA,
        "id": request_id,
        "request": normalized,
        "requested_by": requested_by,
        "requested_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    pending = Path(config.spool_root) / "pending"
    handle, temporary = tempfile.mkstemp(dir=pending, prefix=f".{request_id}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, pending / f"{request_id}.json")
        _sync_directory(pending)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return request_id


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def enqueue(config: DoorConfig, request: dict[str, Any], *, requested_by: str,
            operation_key: str | None = None) -> str:
    """Retain operation identity beyond spool retention; retry cannot relaunch it."""
    normalized = validate_request(request)
    if operation_key is None:
        return _enqueue(config, normalized, requested_by=requested_by)
    if not isinstance(operation_key, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{16,128}", operation_key):
        raise RequestRefused("operation_key_invalid")
    root = Path(config.spool_root) / "pending" / ".operations"
    root.mkdir(mode=0o750, exist_ok=True)
    if root.is_symlink():
        raise RequestRefused("operation_store_unsafe")
    identity = hashlib.sha256((requested_by + "\0" + operation_key).encode()).hexdigest()
    path = root / f"{identity}.json"
    lock = os.open(root / f"{identity}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o640)
    try:
        if not stat.S_ISREG(os.fstat(lock).st_mode):
            raise RequestRefused("operation_store_unsafe")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            operation = load_request_file(path)
            if operation.get("requested_by") != requested_by or operation.get("request") != normalized:
                raise RequestRefused("operation_key_conflict")
            if operation.get("published"):
                return validate_request_id(operation["id"])
        else:
            operation = {"id": new_request_id(normalized["kind"]), "request": normalized,
                         "requested_by": requested_by, "published": False}
            _write_operation(path, operation)
        request_id = validate_request_id(operation["id"])
        # A crash after publication but before the marker is repaired with the
        # same id. The runner also refuses an already-completed id.
        if not any((Path(config.spool_root) / state / f"{request_id}.json").exists() for state in STATES):
            _enqueue(config, normalized, requested_by=requested_by, request_id=request_id)
        _write_operation(path, {**operation, "published": True})
        return request_id
    finally:
        os.close(lock)


def _write_operation(path: Path, value: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".operation-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        _sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def _open_regular(path: Path) -> tuple[int, os.stat_result]:
    """Open without following symlinks or blocking on FIFOs; regular files only."""

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        raise RequestRefused("spool_file_unsafe") from error
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        os.close(fd)
        raise RequestRefused("spool_file_unsafe")
    return fd, info


def load_request_file(path: Path) -> dict[str, Any]:
    """Read a spool file defensively: no symlinks, regular files, bounded size."""

    fd, info = _open_regular(path)
    try:
        if info.st_size > MAX_SPOOL_FILE:
            raise RequestRefused("spool_file_too_large")
        data = os.read(fd, MAX_SPOOL_FILE + 1)
    finally:
        os.close(fd)
    try:
        document = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise RequestRefused("spool_file_not_json") from error
    if not isinstance(document, dict):
        raise RequestRefused("spool_file_not_object")
    return document


def _json_or_none(path: Path) -> Any:
    try:
        return load_request_file(path)
    except RequestRefused:
        return None


def _tail(path: Path) -> str | None:
    try:
        fd, info = _open_regular(path)
    except RequestRefused:
        return None
    try:
        start = max(0, info.st_size - 256 * 1024)
        os.lseek(fd, start, os.SEEK_SET)
        text = os.read(fd, 256 * 1024 + 1).decode("utf-8", "replace")
    finally:
        os.close(fd)
    return redact_lines("\n".join(text.splitlines()[-_LOG_TAIL_LINES:]) + "\n")


def request_state(config: DoorConfig, request_id: str) -> dict[str, Any]:
    validate_request_id(request_id)
    spool = Path(config.spool_root)
    state, document = "unknown", None
    for candidate in ("completed", "processing", "pending"):
        path = spool / candidate / f"{request_id}.json"
        if path.exists():
            state, document = candidate, _json_or_none(path)
            break
    results = spool / "results"
    return {
        "id": request_id,
        "state": state,
        "request": (document or {}).get("request"),
        "requested_by": (document or {}).get("requested_by"),
        "requested_at": (document or {}).get("requested_at"),
        "result": _json_or_none(results / f"{request_id}.json"),
        "outcome": _json_or_none(results / f"{request_id}.outcome.json"),
        "log_tail": _tail(results / f"{request_id}.log"),
    }


def observed_unit_outcome(state: dict[str, Any]) -> dict[str, str] | None:
    """Observe only the recorded invocation. A later restart proves nothing
    about this operation, and historical acceptance is never promoted."""
    result = state.get("result") or {}
    bound = result.get("unit_observation") or {}
    invocation = bound.get("InvocationID")
    units = state.get("unit_state") or []
    if not invocation or len(units) != 1:
        return None
    unit = units[0]
    if result.get("unit") and unit.get("Id") != result["unit"]:
        return {"status": "unknown", "reason": "unit_identity_changed"}
    if unit.get("InvocationID") != invocation:
        return {"status": "unknown", "reason": "unit_invocation_changed"}
    if unit.get("ActiveState") == "failed":
        return {"status": "observed_failed", "invocation_id": invocation}
    if unit.get("ActiveState") == "inactive" and unit.get("Result") == "success" and unit.get("ExecMainStatus") == "0":
        return {"status": "observed_completed", "invocation_id": invocation}
    return None


def list_requests(config: DoorConfig, limit: int = 20) -> list[dict[str, Any]]:
    spool = Path(config.spool_root)
    found: list[tuple[float, str, str]] = []
    for state in STATES:
        for path in (spool / state).glob("*.json"):
            if not _REQUEST_ID.fullmatch(path.stem):
                continue
            try:
                found.append((path.stat().st_mtime, path.stem, state))
            except FileNotFoundError:
                continue  # moved by the runner between listing and stat
    found.sort(reverse=True)
    return [{"id": request_id, "state": state, "kind": request_id.split("-", 1)[1].rsplit("-", 1)[0]}
            for _, request_id, state in found[:limit]]
