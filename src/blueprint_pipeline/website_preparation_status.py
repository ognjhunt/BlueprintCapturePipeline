"""The job's current preparation status, and the wake-up that tells the WebApp to read it.

The WebApp reads the status over the signed route (``website_preparation_status_http``) and sends one
receipt version, v9 (header ``x-blueprint-preparation-status-version``). Every key v9 requires is present;
the ones this Pipeline has nothing to say about yet (``question``, ``robot_fit``, ``robot_fit_precheck``,
``packet_facts``) are ``null``. The read verifies the job's ledger, its birth and owner, consent and the
current task context before it answers, and creates, renews or spends nothing.

A wake-up is never failure authority: it carries selectors only, and the WebApp re-reads the status.

States this Pipeline reports now: a job that waits for a company to ask for the simulation reads
``awaiting_inputs`` with the outcome reason ``awaiting_simulation_request``; once the request is
recorded it reads ``preparing``. ``preparation_state`` is the one function that decides this, and the
place to add the simulation runner's states (failed_retryable, failed_terminal, capacity_delayed,
handed_off).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import write_json
from .decision_evidence_contracts import cross_runtime_canonical_digest

SELECTORS = frozenset({"request_id", "scene_id", "capture_id", "completion_marker_generation",
                      "producer_delivery_key", "source_payload_sha256", "task_context_digest"})
DELIVERY_FILE = "website_preparation_status_delivery.json"
DELIVERY_SCHEMA = "website_preparation_status_delivery.v1"
_UNAVAILABLE = "website_preparation_status_unavailable"
STATUS_VERSION = "website_preparation_status.v9"
ACCEPTANCE_VERSION = "website_preparation_status_acceptance.v9"
#: The WebApp names the receipt version it reads in this header; v9 is the only one it sends.
VERSION_HEADER = "x-blueprint-preparation-status-version"
SUPPORTED_HEADER_VALUE = "9"
STATES = frozenset({"preparing", "awaiting_inputs", "failed_retryable", "authority_ended", "handed_off",
                    "capacity_delayed", "failed_terminal"})
_CODES = {"preparing": "preparation_in_progress", "awaiting_inputs": "preparation_inputs_pending",
          "capacity_delayed": "preparation_capacity_delayed", "failed_retryable": "preparation_retryable_failure",
          "failed_terminal": "preparation_failed_terminal", "authority_ended": "preparation_authority_ended",
          "handed_off": "preparation_handed_off"}
_LEDGER_STATES = {"processing": "preparing", "failed_retryable": "failed_retryable",
                  "retryable_blocked": "awaiting_inputs", "terminal_authority_ended": "authority_ended"}
#: Supplement ids are WebApp-minted digests; the supplement's own birth and owner records still bind it to this request.
_SUPPLEMENT_CAPTURE = re.compile(r"supplement-[0-9a-f]{40}")


def requested_status_version(value: Any) -> str:
    """The receipt schema for the version the reader asked for; only v9 is served."""
    if type(value) is str and value.strip() == SUPPORTED_HEADER_VALUE:
        return STATUS_VERSION
    raise PreparationStatusUnavailable(_UNAVAILABLE, reason="website_preparation_status_version_unsupported")


class PreparationStatusUnavailable(ValueError):
    """Fixed public refusal; internal paths and errors never cross this boundary."""

    def __init__(self, message: str = _UNAVAILABLE, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


def _require(condition: bool, reason: str | None = None) -> None:
    if not condition:
        raise PreparationStatusUnavailable(_UNAVAILABLE, reason=reason)


def validate_selectors(value: Any) -> dict[str, str]:
    _require(type(value) is dict and set(value) == SELECTORS)
    _require(all(type(item) is str for item in value.values()))
    request = value["request_id"]
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", request) is not None)
    _require(value["scene_id"] == f"site-{request}" and (value["capture_id"] == f"walkthrough-{request}"
             or _SUPPLEMENT_CAPTURE.fullmatch(value["capture_id"]) is not None))
    _require(re.fullmatch(r"[1-9][0-9]{0,19}", value["completion_marker_generation"]) is not None)
    _require(all(re.fullmatch(r"sha256:[0-9a-f]{64}", value[key]) is not None
                 for key in ("producer_delivery_key", "task_context_digest")))
    _require(re.fullmatch(r"[0-9a-f]{64}", value["source_payload_sha256"]) is not None)
    return dict(value)


def _read(path: Path) -> dict[str, Any]:
    _require(not path.is_symlink())
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(type(value) is dict)
    return value


def _root(root: Path) -> Path:
    root = Path(root).absolute()
    _require(not any(item.is_symlink() for item in (root, *root.parents)))
    _require(root.is_dir())
    return root


def _retained_context(root: Path) -> dict[str, Any]:
    """The task context the intake kept (``pubsub_handoff_listener``); never replaced by a fresh read."""
    return _read(root / "pipeline" / "website_task_context.json")


def _current_context(*, request_id: str, scene_id: str, capture_id: str, purpose: str | None) -> dict[str, Any]:
    from .website_task_context import load_current_website_task_context
    return load_current_website_task_context(request_id=request_id, scene_id=scene_id, capture_id=capture_id,
                                             **({"purpose": purpose} if purpose else {}))


def preparation_state(root: Path, ledger: Mapping[str, Any]) -> tuple[str, str | None, dict[str, Any] | None]:
    """``(state, terminal_reason, outcome)`` of a job from its ledger and the files beside it.

    This is the one place the job's states are decided. A job whose waiting stage completed reads
    ``awaiting_inputs`` (outcome reason ``awaiting_simulation_request``) until a company's request is
    recorded, and ``preparing`` after it. The simulation runner's states are added here.
    """
    from .website_simulation_request import WAITING_STATUS, awaiting, read_request
    status = ledger.get("status")
    if status == "completed":
        _require(awaiting(root), "completed_stage_unrecognized")
        requested = read_request(root)
        if requested is not None:
            from .website_simulation import status_for
            return status_for(root, requested)
        handoff = _read(root / "pipeline" / "website_scene_preparation" / "handoff.json")
        _require(type(handoff.get("digest")) is str)
        return "awaiting_inputs", None, {"category": "held", "reason": WAITING_STATUS,
                                         "basis": "simulation_on_request", "robot_id": None,
                                         "evidence_digest": handoff["digest"]}
    _require(status in _LEDGER_STATES)
    return _LEDGER_STATES[status], None, None


def read_preparation_status(*, capture_root: Path, selectors: Mapping[str, Any],
                            schema_version: str = STATUS_VERSION) -> dict[str, Any]:
    """Read an as-of snapshot; refuse missing, changed or unverified authority."""
    from .capture_original_owner_observer import load_original_owner_observation
    from .consent_takedown import read_consent_state
    from .handoff_job_state import _output_commit, _read_job_ledger
    from .task_evaluation_scene_retirement_generations import capture_birth_source_projection
    from .website_task_context import validate_website_task_context

    try:
        _require(schema_version == STATUS_VERSION)
        selected = validate_selectors(dict(selectors))
        root = _root(capture_root)
        _require(root.name == selected["capture_id"] and root.parent.name == "captures"
                 and root.parent.parent.name == selected["scene_id"])
        _require(not (root / "pipeline_job_ledger.json").is_symlink())
        before = _read_job_ledger(root)
        _require(before.get("schema_version") == "pipeline_job_ledger.v1")
        _require(type(before.get("revision")) is int and before["revision"] > 0
                 and type(before.get("attempt_count")) is int and before["attempt_count"] > 0)
        _require(all(before.get(key) == selected[key] for key in
                     ("scene_id", "capture_id", "producer_delivery_key", "source_payload_sha256")))
        birth = capture_birth_source_projection(root, expected_purpose="scene_preparation")
        _require(type(birth) is dict, "capture_birth_missing")
        _require(all(birth.get(key) == selected[key] for key in ("request_id", "scene_id", "capture_id")))
        _require(birth.get("delivery_key") == selected["producer_delivery_key"])
        delivery = _read(Path(birth["birth_delivery_raw_ref"]["path"]))
        purpose = birth.get("capture_observation_purpose")
        _require(purpose in {None, "scene_preparation"}, "website_preparation_purpose_invalid")
        _require(delivery["source_finalize"]["generation"] == selected["completion_marker_generation"])
        owner = load_original_owner_observation(
            bucket=delivery["source_finalize"]["bucket"], scene_id=selected["scene_id"],
            capture_id=selected["capture_id"], marker_generation=selected["completion_marker_generation"],
            **({"expected_purpose": purpose} if purpose else {}))
        _require((owner["capture_owner"] or {}).get("user_id") == birth["capture_owner_user_id"],
                 "capture_owner_changed")
        _require(owner["producer_delivery"] == delivery["producer_delivery"], "capture_source_changed")
        _require(owner["producer_delivery"]["delivery_key"] == selected["producer_delivery_key"],
                 "capture_source_changed")
        _require(owner["producer_delivery"]["raw_video"]["generation"] == birth["raw_video"]["generation"],
                 "capture_source_changed")
        _require(owner["producer_delivery"]["raw_video"]["object_name"] == birth["raw_video"]["object_name"],
                 "capture_source_changed")
        # Current fresh owner transport validates rights; historical birth alone grants no current consent.
        _require(read_consent_state(root)["state"] != "revoked", "consent_revoked")
        retained = validate_website_task_context(
            _retained_context(root), request_id=selected["request_id"], scene_id=selected["scene_id"],
            capture_id=selected["capture_id"], purpose="scene_preparation")
        current = _current_context(request_id=selected["request_id"], scene_id=selected["scene_id"],
                                   capture_id=selected["capture_id"], purpose="scene_preparation")
        _require(current["context_digest"] == selected["task_context_digest"]
                 and retained["context_digest"] == current["context_digest"], "task_context_changed")
        if before.get("status") == "completed":
            _require(bool(_output_commit(root, scene_id=selected["scene_id"], capture_id=selected["capture_id"])))
        state, terminal_reason, outcome = preparation_state(root, before)
        _require(state in STATES)
        after = _read_job_ledger(root)
        _require(before == after, "ledger_changed")
        _require(read_consent_state(root)["state"] != "revoked", "consent_revoked")
        result = {"schema_version": schema_version, **selected,
                  "attempt_count": before["attempt_count"], "revision": before["revision"],
                  "state": state, "code": _CODES[state], "terminal_reason": terminal_reason,
                  "outcome": outcome, "question": None, "robot_fit": None, "robot_fit_precheck": None,
                  "packet_facts": None,
                  "correlation_id": cross_runtime_canonical_digest({**selected,
                      "attempt_count": before["attempt_count"], "revision": before["revision"]})}
        result["status_digest"] = cross_runtime_canonical_digest(result)
        return result
    except PreparationStatusUnavailable:
        raise
    except Exception as exc:
        raise PreparationStatusUnavailable(_UNAVAILABLE) from exc


def _delivery_key(ledger: Mapping[str, Any], root: Path) -> tuple[int, bool, str | None]:
    """What a delivered wake-up covers: the ledger revision, and whether the simulation was requested."""
    from .website_simulation import progress_key
    from .website_simulation_request import read_request
    return ledger["revision"], read_request(root) is not None, progress_key(root)


def retain_preparation_wakeup(capture_root: Path) -> None:
    """Persist selectors after a committed ledger or request; no network under lock.

    ``reconcile_preparation_wakeups`` also scans real ledgers, closing the crash gap between a ledger
    commit and this separate durable delivery record.
    """
    from .handoff_job_state import _existing_job_ledger_lock, _read_job_ledger
    from .task_evaluation_scene_retirement_generations import capture_birth_source_projection
    root = _root(capture_root)
    birth = capture_birth_source_projection(root, expected_purpose="scene_preparation")
    if not birth:
        return
    context = _retained_context(root) if (root / "pipeline" / "website_task_context.json").is_file() else None
    if context is None:
        return  # A job that kept no context has nothing the WebApp could read.
    with _existing_job_ledger_lock(root) as lock_state:
        if lock_state != "ledger_present":
            return
        ledger = _read_job_ledger(root)
        marker = _read(Path(birth["birth_delivery_raw_ref"]["path"]))["source_finalize"]["generation"]
        selected = validate_selectors({"request_id": birth["request_id"], "scene_id": birth["scene_id"],
            "capture_id": birth["capture_id"], "completion_marker_generation": marker,
            "producer_delivery_key": ledger.get("producer_delivery_key"),
            "source_payload_sha256": ledger.get("source_payload_sha256"),
            "task_context_digest": context.get("context_digest")})
        _require(birth["delivery_key"] == selected["producer_delivery_key"])
        _require(type(ledger.get("revision")) is int and ledger["revision"] > 0)
        revision, requested, progress = _delivery_key(ledger, root)
        path = root / DELIVERY_FILE
        old = _read(path) if path.is_file() else {}
        if (old.get("selectors") == selected and old.get("revision") == revision
                and old.get("simulation_requested") is requested
                and old.get("simulation_progress") == progress):
            return
        write_json(path, {"schema_version": DELIVERY_SCHEMA, "state": "pending", "selectors": selected,
                          "revision": revision, "simulation_requested": requested,
                          "simulation_progress": progress,
                          "delivery_attempt_count": 0, "delivery_failure_count": 0,
                          "pending_since_epoch": time.time(), "next_attempt_at_epoch": 0.0})


def validate_acceptance(value: Any, selected: Mapping[str, str]) -> dict[str, Any]:
    """Require the source-bound receipt issued only after the WebApp commit."""
    fields = SELECTORS | {"schema_version", "accepted", "status_digest", "state",
                          "native_execution_complete", "correlation_id"}
    _require(type(value) is dict and set(value) == fields)
    _require(value["schema_version"] == ACCEPTANCE_VERSION
             and value["accepted"] is True and value["native_execution_complete"] is False)
    _require(all(value[key] == selected[key] for key in SELECTORS))
    digest = value["status_digest"]
    _require(type(digest) is str and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is not None)
    _require(value["state"] in STATES)
    _require(value["correlation_id"] == "bp-prep-" + digest.removeprefix("sha256:")[:16])
    return dict(value)


def reconcile_preparation_wakeups(storage_root: Path, *, limit: int = 50,
                                  now_epoch: float | None = None) -> dict[str, int]:
    """Deliver each pending wake-up once the status it names reads back as the WebApp accepted it.

    A failed delivery stays pending and backs off; nothing here changes the job.
    """
    from .handoff_job_state import _existing_job_ledger_lock
    from .website_task_context import website_webapp_request
    counts = {"attempted": 0, "delivered": 0, "unavailable": 0}
    storage_root = Path(storage_root)
    now = time.time() if now_epoch is None else now_epoch
    roots = sorted(path.parent for path in storage_root.glob("*/scenes/site-*/captures/*/pipeline_job_ledger.json")
                   if path.parent.name.startswith(("walkthrough-", "supplement-")))
    cursor_path = storage_root / ".website_preparation_delivery_cursor.json"
    try:
        cursor = _read(cursor_path).get("last_capture_digest") if cursor_path.is_file() else None
    except (OSError, ValueError, PreparationStatusUnavailable):
        cursor = None
    keys = [hashlib.sha256(str(root).encode()).hexdigest() for root in roots]
    if cursor in keys:
        pivot = keys.index(cursor) + 1
        roots = roots[pivot:] + roots[:pivot]
    bounded = roots[:max(0, min(limit, 50))]
    for root in bounded:
        path = root / DELIVERY_FILE
        try:
            retain_preparation_wakeup(root)
            if not path.is_file():
                continue
            delivery = _read(path)
            if (delivery.get("schema_version") != DELIVERY_SCHEMA or delivery.get("state") != "pending"
                    or delivery.get("next_attempt_at_epoch", 0.0) > now):
                continue
            selected = validate_selectors(delivery["selectors"])
            read_preparation_status(capture_root=root, selectors=selected)
            counts["attempted"] += 1
            error = None
            try:
                acceptance = validate_acceptance(website_webapp_request(capture_id=selected["capture_id"],
                    operation="preparation-status", payload=selected), selected)
                current = read_preparation_status(capture_root=root, selectors=selected)
                _require(acceptance["status_digest"] == current["status_digest"]
                         and acceptance["state"] == current["state"])
            except Exception as exc:
                error = type(exc).__name__  # Private retry bookkeeping only, never a raw response or error.
            with _existing_job_ledger_lock(root) as lock_state:
                if lock_state != "ledger_present" or _read(path) != delivery:
                    continue  # A newer revision retained its own pending record meanwhile.
                failures = delivery.get("delivery_failure_count", 0) + int(error is not None)
                write_json(path, {**delivery, "state": "pending" if error else "delivered",
                                  "delivery_attempt_count": delivery.get("delivery_attempt_count", 0) + 1,
                                  "delivery_failure_count": failures,
                                  "next_attempt_at_epoch": now + min(1800, 60 * 2 ** min(failures - 1, 5)) if error else 0.0,
                                  "last_attempt_at_epoch": now,
                                  "delivered_at_epoch": now if error is None else None,
                                  "last_error_type": error})
            counts["delivered"] += int(error is None)
        except Exception:
            counts["unavailable"] += 1
    if bounded:
        try:
            write_json(cursor_path, {"schema_version": "website_preparation_delivery_cursor.v1",
                                     "last_capture_digest": hashlib.sha256(str(bounded[-1]).encode()).hexdigest()})
        except OSError:
            counts["unavailable"] += 1
    return counts


__all__ = ["ACCEPTANCE_VERSION", "DELIVERY_FILE", "PreparationStatusUnavailable", "SELECTORS", "STATES",
           "STATUS_VERSION", "VERSION_HEADER", "preparation_state", "read_preparation_status",
           "reconcile_preparation_wakeups", "requested_status_version", "retain_preparation_wakeup",
           "validate_acceptance", "validate_selectors"]
