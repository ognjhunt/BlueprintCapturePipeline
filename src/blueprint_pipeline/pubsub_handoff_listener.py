"""Pull website capture hand-offs from Pub/Sub and stage them for the job.

A hand-off is accepted only for a website capture. The listener stages the
capture's raw video, keeps the job ledger and its lease, fetches and keeps the
job's task context from the WebApp, and then stops as a completed stage that
waits (``awaiting_simulation_request``): a company's request for the
simulation starts the next step (``website_simulation_request``). A hand-off
that is not a website capture ends as ``device_capture_pipeline_removed``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import socket
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import google.auth
from google.cloud import storage

from .common import PipelineError, utc_now_iso, write_json
from .core.handoff_lease import HandoffLeaseError, bind_handoff_lease
from .pubsub_handoff_disk_admission import (  # noqa: F401 - native bodies resolve this live namespace
    HandoffStagingCapacityError,
    download_with_reservation,
    finish_staging_capacity_blocked,
    staging_manifest_row as _staging_manifest_row,
)
from .decision_evidence_contracts import canonical_digest
from .job_retry_policy import OWNER_CLOSED_CODE
from .handoff_job_state import (  # noqa: F401 - compatibility exports and shared durability primitives
    JOB_LEDGER_FILENAME,
    JOB_LEDGER_SCHEMA_VERSION,
    JOB_OUTPUT_COMMIT_FILENAME,
    JOB_OUTPUT_COMMIT_SCHEMA_VERSION,
    _existing_job_ledger_lock,
    _output_commit,
    _read_job_ledger,
)
from .core.security_controls import (
    SecurityValidationError,
    contained_path,
    strict_gcs_bucket,
    strict_identifier,
)
from .website_capture_entry import is_website_capture_identity

logger = logging.getLogger(__name__)
#: The ``extra`` fields a listener log line prints (``main``): identifiers, codes, counts and the
#: bounded error descriptions (``bounded_error``). Any other field a call passes (ledger error text,
#: message attributes, evidence paths) never reaches the journal.
LOG_FIELDS = frozenset({
    "scene_id", "capture_id", "message_id", "payload_sha256", "observation_digest", "status", "blockers",
    "queue_disposition", "delivery_attempt", "max_delivery_attempts", "retry_defer_seconds", "retry_count",
    "terminal_code", "stage", "recovery", "consecutive_failures", "error_type", "staging_reason",
    "staging_error", "owner_observation_reason", "owner_observation_error",
})
# A URL or an e-mail address is dropped from a printed value even after redaction.
_LOG_SCRUB = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://\S*|[^\s@\"']+@[^\s@\"']+")


def _log_value(value: Any) -> Any:
    from .bounded_error import bounded_error_text
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_log_value(item) for item in value[:10]]
    return _LOG_SCRUB.sub("<redacted>", bounded_error_text(value))


class _FieldsFormatter(logging.Formatter):
    """The message, then its allowed ``extra`` fields (``LOG_FIELDS``) as one JSON object."""

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 - logging API
        fields = {key: _log_value(value) for key, value in sorted(vars(record).items()) if key in LOG_FIELDS}
        text = super().formatMessage(record)
        return f"{text} {json.dumps(fields, sort_keys=True)}" if fields else text


def _install_log_fields() -> None:
    """Warnings and above to stderr, as Python's last-resort handler printed them, with their fields."""
    package = logging.getLogger(__name__.rsplit(".", 1)[0])
    if not any(isinstance(handler.formatter, _FieldsFormatter) for handler in package.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(logging.WARNING)
        handler.setFormatter(_FieldsFormatter("%(message)s"))
        package.addHandler(handler)


@dataclass(frozen=True)
class HandoffMessage:
    bucket: str
    scene_id: str
    capture_id: str
    raw_prefix_uri: str
    pipeline_handoff_uri: str | None
    source_finalize: Mapping[str, str] | None = None
    source_membership_selector: Mapping[str, Any] | None = None

    @property
    def capture_prefix(self) -> str:
        return f"scenes/{self.scene_id}/captures/{self.capture_id}"


def parse_handoff_payload(payload: bytes | str | Mapping[str, Any]) -> HandoffMessage:
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PipelineError("Pub/Sub handoff payload is not valid UTF-8.") from exc
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Pub/Sub handoff payload is not valid JSON: {exc}") from exc
    else:
        data = dict(payload)

    try:
        bucket = strict_gcs_bucket(_required_string(data, "bucket"))
        scene_id = strict_identifier(_required_string(data, "scene_id"), field="scene_id")
        capture_id = strict_identifier(
            _required_string(data, "capture_id"),
            field="capture_id",
        )
    except SecurityValidationError as exc:
        raise PipelineError(f"Invalid Pub/Sub handoff identity: {exc}") from exc
    raw_prefix_uri = _required_string(data, "raw_prefix_uri")
    if raw_prefix_uri != f"gs://{bucket}/scenes/{scene_id}/captures/{capture_id}/raw":
        raise PipelineError(
            "Pub/Sub handoff raw_prefix_uri does not match bucket/scene/capture identity: "
            f"{raw_prefix_uri}"
        )

    pipeline_handoff_uri = data.get("pipeline_handoff_uri")
    if pipeline_handoff_uri is not None and not isinstance(pipeline_handoff_uri, str):
        raise PipelineError("Pub/Sub handoff pipeline_handoff_uri must be a string when present.")
    expected_pipeline_handoff_uri = (
        f"gs://{bucket}/scenes/{scene_id}/captures/{capture_id}/pipeline_handoff.json"
    )
    source_finalize = data.get("source_finalize")
    if source_finalize is not None:
        expected_marker = f"scenes/{scene_id}/captures/{capture_id}/raw/capture_upload_complete.json"
        if (type(source_finalize) is not dict
                or set(source_finalize) != {"bucket", "object_name", "generation", "event_id", "event_source"}
                or any(type(value) is not str for value in source_finalize.values())
                or source_finalize["bucket"] != bucket
                or source_finalize["object_name"] != expected_marker
                or re.fullmatch(r"[1-9][0-9]{0,19}", source_finalize["generation"]) is None
                or not 0 < len(source_finalize["event_id"].encode("utf-8")) <= 256
                or not 0 < len(source_finalize["event_source"].encode("utf-8")) <= 1024
                or "\x00" in source_finalize["event_id"]
                or "\x00" in source_finalize["event_source"]):
            raise PipelineError("Pub/Sub handoff source finalize identity invalid.")

    source_membership_selector = data.get("source_membership_selector")
    if source_membership_selector is not None:
        if source_finalize is None or type(source_membership_selector) is not dict or set(source_membership_selector) != {
            "object_name", "generation", "size_bytes", "sha256"
        }:
            raise PipelineError("Pub/Sub handoff source membership selector invalid.")
        import hashlib
        delivery_key = hashlib.sha256(json.dumps([
            bucket, source_finalize["object_name"], source_finalize["generation"]
        ], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        expected_member = (f"scenes/{scene_id}/captures/{capture_id}/deliveries/"
                           f"{delivery_key}/capture_delivery_membership.json")
        if (source_membership_selector["object_name"] != expected_member
                or type(source_membership_selector["generation"]) is not str
                or re.fullmatch(r"[1-9][0-9]{0,19}", source_membership_selector["generation"]) is None
                or type(source_membership_selector["size_bytes"]) is not int
                or not 0 < source_membership_selector["size_bytes"] <= 65536
                or type(source_membership_selector["sha256"]) is not str
                or re.fullmatch(r"sha256:[0-9a-f]{64}", source_membership_selector["sha256"]) is None):
            raise PipelineError("Pub/Sub handoff source membership selector invalid.")

    # Selected deliveries use the immutable handoff beside their exact validated
    # membership record. A URI alone never selects a delivery or another owner.
    selected_handoff_uri = (
        f"gs://{bucket}/scenes/{scene_id}/captures/{capture_id}/deliveries/"
        f"{delivery_key}/pipeline_handoff.json"
        if source_membership_selector is not None else None
    )
    if pipeline_handoff_uri is not None and pipeline_handoff_uri not in (
        expected_pipeline_handoff_uri, selected_handoff_uri,
    ):
        raise PipelineError(
            "Pub/Sub handoff pipeline_handoff_uri does not match bucket/scene/capture identity."
        )

    return HandoffMessage(
        bucket=bucket,
        scene_id=scene_id,
        capture_id=capture_id,
        raw_prefix_uri=raw_prefix_uri,
        pipeline_handoff_uri=pipeline_handoff_uri,
        source_finalize=source_finalize,
        source_membership_selector=source_membership_selector,
    )


def _read_optional_json_object(path: Path) -> dict[str, Any]:
    """The JSON object at path, or {} when it is missing or unreadable.

    ValueError covers both invalid JSON and bytes that are not UTF-8.
    """

    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _set_aside(path: Path, label: str) -> Path:
    """Rename a record to <stem>.<label>-<UTC compact time><suffix>, keeping its bytes.

    Never overwrites: an existing name gets a numeric suffix. Callers hold the
    capture's ledger lock.
    """

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = path.with_name(f"{path.stem}.{label}-{stamp}{path.suffix}")
    counter = 1
    while target.exists() or target.is_symlink():
        target = path.with_name(f"{path.stem}.{label}-{stamp}-{counter}{path.suffix}")
        counter += 1
    path.rename(target)
    return target


TERMINAL_AUTHORITY_STATUS = "terminal_authority_ended"
JOB_TERMINAL_RECEIPT_FILENAME = "pipeline_job_terminal_receipt.json"
JOB_TERMINAL_RECEIPT_SCHEMA_VERSION = "pipeline_job_terminal_receipt.v1"
JOB_ACK_RECEIPT_FILENAME = "pipeline_job_ack_receipt.json"
JOB_ACK_RECEIPT_SCHEMA_VERSION = "pubsub_handoff_ack_receipt.v1"
# The only outcomes an ack receipt may record; retirement matches them to the ledger.
_ACK_RECEIPT_DISPOSITIONS = frozenset({"terminal_success", TERMINAL_AUTHORITY_STATUS})
STAGING_MANIFEST_FILENAME = "pipeline_staging_manifest.json"
STAGING_MANIFEST_SCHEMA_VERSION = "pipeline_handoff_staging_manifest.v1"
DEFAULT_JOB_LEASE_SECONDS = 900
DEFAULT_ACK_DEADLINE_SECONDS = 600
DEFAULT_MAX_DELIVERY_ATTEMPTS = 5
RETRY_DEFER_SECONDS = 600
_JOB_RETRYABLE_STATUSES = {
    "processing",
    "failed_retryable",
    "retryable_blocked",
    "lease_active_retryable",
}
# The WebApp ends a website scene's authority with a typed 409 refusal, which
# website_task_context raises as ValueError("website_control_<op>_http_409:<code>").
# Retrying the same handoff cannot revive an expired consent or a revoked
# source. Other 409 codes (task_brief_missing, idempotency_conflict, ...) can be
# fixed by a person, so they stay retryable. website_scene_job_no_grant_ended is
# the WebApp's own ending of a job whose grant never arrived (websiteJobWindowSweep):
# the site was told the job ended, so the host never asks for its first grant again.
# website_run_closed_by_owner (job_retry_policy.OWNER_CLOSED_CODE) is the site owner's own
# closure of this capture's run: the WebApp answers it to the reads that start or pay for work on
# the run (task context, scene sponsorship) until a new instruction, so re-running the same
# delivery can only meet it again.
AUTHORITY_ENDING_CODES = frozenset({"consent_expired", "source_revoked", "website_scene_job_no_grant_ended",
                                    OWNER_CLOSED_CODE})
# The same token boundary on both sides: no identifier character or hyphen may
# touch the typed refusal, so "...:source_revokedX" is not "source_revoked".
# Group 1 is the refusing operation (e.g. scene-sponsorship), group 2 the code.
_AUTHORITY_ENDING_RE = re.compile(
    r"(?<![A-Za-z0-9_-])website_control_([a-z0-9-]+)_http_409:("
    + "|".join(re.escape(code) for code in sorted(AUTHORITY_ENDING_CODES))
    + r")(?![A-Za-z0-9_-])"
)
_AUTHORITY_ENDING_CHAIN_LIMIT = 16


class HandoffCaptureRetired(PipelineError):
    """The capture's workspace was retired (or removed) while this process reached for its lock."""


def _lock_names_capture(lock_file: Any, lock_path: Path, capture_root: Path) -> bool:
    """Whether the lock file held open is still the one the capture's path names."""

    try:
        held = os.fstat(lock_file.fileno())
        named = os.stat(lock_path)
    except OSError:
        return False
    return (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino) and capture_root.is_dir()


@contextmanager
def _locked_job_ledger(capture_root: Path, *, create: bool = True) -> Iterator[dict[str, Any]]:
    """Hold the per-capture ledger lock while reading or committing state.

    ``flock`` supplies cross-process exclusion. ``write_json`` supplies the
    same-filesystem temp/fsync/replace commit, so a killed writer leaves either
    the prior complete ledger or the complete next revision. Scene workspace
    retirement takes this same lock and removes the workspace under it, so a
    lock acquired after that no longer names the capture: that raises
    ``HandoffCaptureRetired`` rather than recreating a retired workspace, as
    does ``create=False`` when the capture is already gone.
    """

    if create:
        capture_root.mkdir(parents=True, exist_ok=True)
    lock_path = capture_root / f".{JOB_LEDGER_FILENAME}.lock"
    try:
        lock_file = lock_path.open("a+b")
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise HandoffCaptureRetired("pubsub_handoff_capture_retired") from exc
    with lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not _lock_names_capture(lock_file, lock_path, capture_root):
                raise HandoffCaptureRetired("pubsub_handoff_capture_retired")
            yield _read_job_ledger(capture_root)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _commit_job_ledger(
    capture_root: Path,
    ledger: Mapping[str, Any],
    *,
    previous_revision: int,
) -> dict[str, Any]:
    committed = {
        **dict(ledger),
        "schema_version": JOB_LEDGER_SCHEMA_VERSION,
        "revision": previous_revision + 1,
    }
    write_json(capture_root / JOB_LEDGER_FILENAME, committed)
    return committed


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_at(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _lease_owner() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"


def _claim_job_lease(
    capture_root: Path,
    *,
    scene_id: str,
    capture_id: str,
    owner: str,
    lease_seconds: int,
    now: datetime | None = None,
    payload_sha256: str | None = None,
    producer_delivery_key: str | None = None,
    create_capture_root: bool = True,
    retired_ended_payload_sha256s: Sequence[str] = (),
    retired_ended_producer_delivery_keys: Sequence[str] = (),
) -> tuple[str, dict[str, Any]]:
    if producer_delivery_key is not None and re.fullmatch(r"sha256:[0-9a-f]{64}", producer_delivery_key) is None:
        raise PipelineError('capture_delivery_key_invalid')
    current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    with _locked_job_ledger(capture_root, create=create_capture_root) as ledger:
        revision = int(ledger.get("revision") or 0)
        status = _string(ledger.get("status"))
        if status == "corrupt":
            return "corrupt", dict(ledger)
        if producer_delivery_key is not None and ledger and ledger.get('producer_delivery_key') != producer_delivery_key:
            return 'source_conflict', dict(ledger)
        history = _attempt_history(ledger)
        if not ledger and retired_ended_payload_sha256s:
            history.extend({"status": TERMINAL_AUTHORITY_STATUS, "payload_sha256": digest,
                            "source": "scene_retirement_receipt"}
                           for digest in sorted(set(retired_ended_payload_sha256s))
                           if re.fullmatch(r"[0-9a-f]{64}", digest))
        if not ledger and retired_ended_producer_delivery_keys:
            history.extend({'status': TERMINAL_AUTHORITY_STATUS,
                            'producer_delivery_key': key,
                            'source': 'scene_retirement_receipt'}
                           for key in sorted(set(retired_ended_producer_delivery_keys))
                           if re.fullmatch(r"sha256:[0-9a-f]{64}", key))
        if producer_delivery_key is not None and producer_delivery_key in (
                _ended_delivery_keys(ledger) | set(retired_ended_producer_delivery_keys)):
            return 'terminal', dict(ledger)
        # A payload whose run ended for lost authority never runs again, even
        # while a later payload reopened the job and is running or retrying.
        # Only a completed job answers a redelivery from its output commit.
        if (
            status != "completed"
            and payload_sha256
            and payload_sha256 in _ended_payload_digests(ledger)
        ):
            return "terminal", dict(ledger)
        if status == TERMINAL_AUTHORITY_STATUS:
            if producer_delivery_key is not None:
                return 'terminal', dict(ledger)
            ended_by = _string(ledger.get("terminal_payload_sha256"))
            # Without both digests nothing proves this is a new request, so the
            # ending stands (a redelivery must not re-run an ended scene).
            if not payload_sha256 or not ended_by:
                return "terminal", dict(ledger)
            # A different message is a new request for this capture, for example
            # after the website renewed consent. Keep the ending in the history.
            history.append({
                "attempt_number": int(ledger.get("attempt_count") or 0) + 1,
                "status": "reopened_after_terminal_authority",
                "reopened_at": _iso_at(current_time),
                "terminal_code": ledger.get("terminal_code"),
                "terminal_payload_sha256": ended_by,
                "payload_sha256": payload_sha256,
            })
            # The ended run's receipt is kept, but never under the live name,
            # which only ever describes the ledger's current ending.
            live_receipt = capture_root / JOB_TERMINAL_RECEIPT_FILENAME
            if live_receipt.exists() or live_receipt.is_symlink():
                _set_aside(live_receipt, "superseded")
        if status == "completed":
            retained = _output_commit(capture_root, scene_id=scene_id, capture_id=capture_id)
            if retained and _read_optional_json_object(capture_root / JOB_OUTPUT_COMMIT_FILENAME) != retained:
                write_json(capture_root / JOB_OUTPUT_COMMIT_FILENAME, retained)
            return "completed", dict(ledger)
        expires_at = _parse_utc_timestamp(ledger.get("lease_expires_at"))
        if (
            status == "processing"
            and expires_at is not None
            and expires_at > current_time
            and _string(ledger.get("lease_owner")) != owner
        ):
            return "active", dict(ledger)

        attempt_count = int(ledger.get("attempt_count") or 0) + 1
        started_at = _string(ledger.get("started_at")) or _iso_at(current_time)
        token = uuid.uuid4().hex
        claimed = _commit_job_ledger(
            capture_root,
            {
                "status": "processing",
                "scene_id": scene_id,
                "capture_id": capture_id,
                "attempt_count": attempt_count,
                "started_at": started_at,
                "updated_at": _iso_at(current_time),
                "last_attempt_started_at": _iso_at(current_time),
                "attempt_history": history,
                "lease_owner": owner,
                "lease_token": token,
                "lease_acquired_at": _iso_at(current_time),
                "lease_heartbeat_at": _iso_at(current_time),
                "lease_expires_at": _iso_at(
                    current_time + timedelta(seconds=max(1, lease_seconds))
                ),
                "recovered_expired_lease": status == "processing",
                "previous_lease_owner": ledger.get("lease_owner")
                if status == "processing"
                else None,
                **({'producer_delivery_key': producer_delivery_key,
                    'source_payload_sha256': payload_sha256}
                   if producer_delivery_key is not None else {}),
            },
            previous_revision=revision,
        )
        return "claimed", claimed


def _heartbeat_job_lease(
    capture_root: Path,
    *,
    owner: str,
    token: str,
    lease_seconds: int,
) -> bool:
    now = datetime.now(timezone.utc)
    with _locked_job_ledger(capture_root) as ledger:
        if (
            ledger.get("status") != "processing"
            or _string(ledger.get("lease_owner")) != owner
            or _string(ledger.get("lease_token")) != token
        ):
            return False
        expires_at = _parse_utc_timestamp(ledger.get("lease_expires_at"))
        if expires_at is None or expires_at <= now:
            return False
        revision = int(ledger.get("revision") or 0)
        _commit_job_ledger(
            capture_root,
            {
                **ledger,
                "updated_at": _iso_at(now),
                "lease_heartbeat_at": _iso_at(now),
                "lease_expires_at": _iso_at(
                    now + timedelta(seconds=max(1, lease_seconds))
                ),
            },
            previous_revision=revision,
        )
    return True


def _finish_job_lease(
    capture_root: Path,
    *,
    owner: str,
    token: str,
    update: Mapping[str, Any],
    after_commit: Callable[[dict[str, Any]], Any] | None = None,
    expected_attempt_count: int | None = None,
) -> dict[str, Any]:
    """Commit the lease's final ledger; after_commit runs under the same lock.

    after_commit runs after the commit. If it raises, the commit stands (the
    ledger is already durable) and the exception propagates to the caller.
    The terminal path relies on this: a terminal receipt that failed to write
    leaves the message unacknowledged, and the redelivery repairs the receipt
    from the committed ledger.
    """

    with _locked_job_ledger(capture_root) as ledger:
        _require_job_lease(ledger, owner=owner, token=token)
        if expected_attempt_count is not None and ledger.get("attempt_count") != expected_attempt_count:
            raise HandoffLeaseError("lost")
        revision = int(ledger.get("revision") or 0)
        committed = _commit_job_ledger(
            capture_root,
            {
                **ledger,
                **dict(update),
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at": None,
            },
            previous_revision=revision,
        )
        if after_commit is not None:
            after_commit(committed)
        return committed


class _JobLeaseHeartbeat:
    def __init__(
        self,
        *,
        capture_root: Path,
        owner: str,
        token: str,
        lease_seconds: int,
    ) -> None:
        self.capture_root = capture_root
        self.owner = owner
        self.token = token
        self.lease_seconds = max(1, lease_seconds)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._failure: HandoffLeaseError | None = None
        self._entered = False
        self._binding: Any = None

    def checkpoint(self, boundary: str = "") -> None:
        if self._failure is not None:
            raise HandoffLeaseError(self._failure.state, boundary) from self._failure
        if self._entered and not self._thread.is_alive():
            self._failure = HandoffLeaseError("unproven", boundary)
            raise self._failure
        try:
            with _locked_job_ledger(self.capture_root, create=False) as ledger:
                _require_job_lease(ledger, owner=self.owner, token=self.token)
        except HandoffLeaseError as exc:
            self._failure = exc
            raise
        except Exception as exc:
            self._failure = HandoffLeaseError("unproven", boundary)
            raise self._failure from exc

    @contextmanager
    def effect(self, boundary: str) -> Iterator[None]:
        if self._failure is not None or (self._entered and not self._thread.is_alive()):
            raise HandoffLeaseError(self._failure.state if self._failure else "unproven", boundary)
        with _locked_job_ledger(self.capture_root, create=False) as ledger:
            _require_job_lease(ledger, owner=self.owner, token=self.token)
            yield

    def _run(self) -> None:
        interval = max(1.0, min(float(self.lease_seconds) / 3.0, 60.0))
        while not self._stop.wait(interval):
            try:
                healthy = _heartbeat_job_lease(
                    self.capture_root, owner=self.owner, token=self.token,
                    lease_seconds=self.lease_seconds,
                )
            except Exception:
                self._failure = HandoffLeaseError("unproven")
                return
            if not healthy:
                self._failure = HandoffLeaseError("lost")
                return

    def __enter__(self) -> "_JobLeaseHeartbeat":
        self.checkpoint("handler_start")
        self._thread.start()
        self._entered = True
        self._binding = bind_handoff_lease(self.checkpoint, self.effect)
        self._binding.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        try:
            if args[0] is None:
                self.checkpoint("handler_return")
        finally:
            self._binding.__exit__(*args)
            self._stop.set()
            self._thread.join(timeout=1.0)


def _require_job_lease(ledger: Mapping[str, Any], *, owner: str, token: str) -> None:
    if (ledger.get("status") != "processing"
            or _string(ledger.get("lease_owner")) != owner
            or _string(ledger.get("lease_token")) != token):
        raise HandoffLeaseError("lost")
    expires_at = _parse_utc_timestamp(ledger.get("lease_expires_at"))
    if expires_at is None or expires_at <= datetime.now(timezone.utc):
        raise HandoffLeaseError("expired")


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [str(item) for item in value if str(item).strip()]


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _relative_to(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _attempt_history(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    history = ledger.get("attempt_history")
    if not isinstance(history, list):
        return []
    return [dict(item) for item in history if isinstance(item, Mapping)]


def _ended_payload_digests(ledger: Mapping[str, Any]) -> set[str]:
    """Every payload digest whose run this capture ended for lost authority."""

    digests = {_string(ledger.get("terminal_payload_sha256"))}
    for row in _attempt_history(ledger):
        if row.get("status") == TERMINAL_AUTHORITY_STATUS:
            digests.add(_string(row.get("payload_sha256")))
        elif row.get("status") == "reopened_after_terminal_authority":
            digests.add(_string(row.get("terminal_payload_sha256")))
    digests.discard("")
    return digests


def _ended_delivery_keys(ledger: Mapping[str, Any]) -> set[str]:
    keys = {_string(ledger.get('terminal_producer_delivery_key'))}
    for row in _attempt_history(ledger):
        if row.get('status') == TERMINAL_AUTHORITY_STATUS:
            keys.add(_string(row.get('producer_delivery_key')))
        elif row.get('status') == 'reopened_after_terminal_authority':
            keys.add(_string(row.get('terminal_producer_delivery_key')))
    keys.discard('')
    return keys


def _write_output_commit(
    capture_root: Path,
    *,
    scene_id: str,
    capture_id: str,
    attempt_count: int,
    result: Mapping[str, Any],
    owner: str,
    token: str,
    ledger_update: Mapping[str, Any],
) -> dict[str, Any]:
    encoded = json.dumps(dict(result), sort_keys=True, default=str).encode("utf-8")
    commit = {
        "schema_version": JOB_OUTPUT_COMMIT_SCHEMA_VERSION,
        "status": "committed",
        "committed_at": utc_now_iso(),
        "scene_id": scene_id,
        "capture_id": capture_id,
        "attempt_count": attempt_count,
        "result_sha256": sha256(encoded).hexdigest(),
        "result_status": result.get("status"),
        "commit_is_idempotency_evidence_not_task_success": True,
    }
    # A stale worker may retain its own diagnostic output, never the live name.
    # The final ledger binds this immutable staging record before live promotion;
    # a crash after ledger fsync is repaired from that exact record on redelivery.
    attempt_path = f"pipeline/job_output_commits/{attempt_count}-{sha256(token.encode()).hexdigest()}.json"
    staged = capture_root / attempt_path
    if staged.is_symlink() or not staged.resolve().is_relative_to(capture_root.resolve()):
        raise PipelineError("handoff_output_attempt_path_unsafe")
    previous = _read_optional_json_object(staged)
    if staged.exists():
        if not previous:
            raise PipelineError("handoff_output_attempt_invalid")
        if any(previous.get(key) != commit.get(key) for key in (
                "scene_id", "capture_id", "attempt_count", "result_sha256", "result_status")):
            raise PipelineError("handoff_output_attempt_conflict")
        commit = previous
    else:
        write_json(staged, commit)
    _finish_job_lease(
        capture_root, owner=owner, token=token,
        update={**dict(ledger_update), "output_commit_attempt_path": attempt_path,
                "output_result_sha256": commit["result_sha256"],
                "output_commit_attempt_sha256": sha256(staged.read_bytes()).hexdigest()},
        after_commit=lambda _ledger: write_json(capture_root / JOB_OUTPUT_COMMIT_FILENAME, commit),
        expected_attempt_count=attempt_count,
    )
    return commit


def _handoff_capture_root(
    handoff: HandoffMessage,
    *,
    storage_root: Path,
) -> Path:
    try:
        bucket_root = contained_path(
            storage_root.resolve(),
            handoff.bucket,
            field="Pub/Sub lease bucket path",
        )
        return contained_path(
            bucket_root,
            "scenes",
            handoff.scene_id,
            "captures",
            handoff.capture_id,
            field="Pub/Sub lease capture path",
        )
    except SecurityValidationError as exc:
        raise PipelineError(str(exc)) from exc


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def authority_ending(exc: BaseException) -> tuple[str, str] | None:
    """(refusing operation, code) of the WebApp refusal that ended this job, if any.

    Walks the exception chain (__cause__, then __context__), at most 16 links, and
    guards against cycles. Only exact typed WebApp 409 codes qualify. The token may
    sit inside a longer message, because a StageError joins its blockers, but it
    must be whole.
    """

    seen: set[int] = set()
    current: BaseException | None = exc
    for _ in range(_AUTHORITY_ENDING_CHAIN_LIMIT):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        try:
            text = str(current)
        except Exception:  # noqa: BLE001 - an unprintable error carries no typed code
            text = ""
        match = _AUTHORITY_ENDING_RE.search(text)
        if match:
            return match.group(1), match.group(2)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return None


def authority_ending_code(exc: BaseException) -> str | None:
    """The WebApp authority code that permanently ended this job, if any."""

    ending = authority_ending(exc)
    return ending[1] if ending else None


def payload_sha256(payload: bytes | str | Mapping[str, Any]) -> str:
    """Hex sha256 of the message bytes, as `_write_delivery_evidence` already records it.

    str -> utf-8 bytes; Mapping -> json.dumps(sort_keys=True, separators=(",", ":")).
    """

    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8", errors="replace")
    else:
        raw = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(raw).hexdigest()


def _write_terminal_receipt(
    capture_root: Path,
    *,
    handoff: HandoffMessage,
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    """Record, from the committed terminal ledger, why this job ended."""

    receipt: dict[str, Any] = {
        "schema_version": JOB_TERMINAL_RECEIPT_SCHEMA_VERSION,
        "status": "authority_ended",
        "code": ledger.get("terminal_code"),
        "terminal_operation": ledger.get("terminal_operation"),
        "bucket": handoff.bucket,
        "scene_id": handoff.scene_id,
        "capture_id": handoff.capture_id,
        "attempt_count": int(ledger.get("attempt_count") or 0),
        "payload_sha256": ledger.get("terminal_payload_sha256"),
        "ended_at": ledger.get("terminal_at"),
        "error": str(ledger.get("last_error") or "")[:500],
    }
    if ledger.get("terminal_code") == "website_scene_job_no_grant_ended":
        # The WebApp declared this ending itself: no preparation status report is owed for it.
        receipt["preparation_status_report"] = "not_owed_webapp_recorded_this_ending"
    elif ledger.get("terminal_code") == OWNER_CLOSED_CODE:
        # The site's owner closed this run, and the WebApp shows that closure itself.
        receipt["preparation_status_report"] = "not_owed_owner_closed_this_run"
    receipt["receipt_digest"] = canonical_digest(receipt, digest_field="receipt_digest")
    write_json(capture_root / JOB_TERMINAL_RECEIPT_FILENAME, receipt)
    return receipt


def _terminal_receipt_current(receipt: Mapping[str, Any], ledger: Mapping[str, Any]) -> bool:
    """Whether receipt is an intact record of the ledger's current authority ending."""

    ended_by = _string(ledger.get("terminal_payload_sha256"))
    return bool(
        _string(ledger.get("status")) == TERMINAL_AUTHORITY_STATUS
        and ended_by
        and receipt.get("schema_version") == JOB_TERMINAL_RECEIPT_SCHEMA_VERSION
        and receipt.get("status") == "authority_ended"
        and receipt.get("payload_sha256") == ended_by
        and receipt.get("code") == ledger.get("terminal_code")
        and receipt.get("receipt_digest") == canonical_digest(receipt, digest_field="receipt_digest")
    )


def _replace_terminal_receipt(
    capture_root: Path,
    *,
    handoff: HandoffMessage,
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    """Write the ledger's receipt, first setting aside whatever held the live name.

    Callers hold the capture's ledger lock.
    """

    live = capture_root / JOB_TERMINAL_RECEIPT_FILENAME
    if live.exists() or live.is_symlink():
        _set_aside(live, "superseded")
    return _write_terminal_receipt(capture_root, handoff=handoff, ledger=ledger)


def _repair_terminal_receipt(capture_root: Path, *, handoff: HandoffMessage) -> None:
    """Under the ledger lock, make the live receipt describe the current ending.

    Covers a process that died between the terminal ledger commit and its
    receipt, and a receipt left behind by an earlier ending. Takes the lock
    without creating anything, so a capture retired after the claim stays
    retired.
    """

    with _existing_job_ledger_lock(capture_root) as state:
        if state != "ledger_present":
            return
        ledger = _read_job_ledger(capture_root)
        if (
            _string(ledger.get("status")) != TERMINAL_AUTHORITY_STATUS
            or not _string(ledger.get("terminal_code"))
            or not _string(ledger.get("terminal_payload_sha256"))
        ):
            return
        receipt = _read_optional_json_object(capture_root / JOB_TERMINAL_RECEIPT_FILENAME)
        if not _terminal_receipt_current(receipt, ledger):
            _replace_terminal_receipt(capture_root, handoff=handoff, ledger=ledger)


def _terminal_authority_result(
    handoff: HandoffMessage,
    *,
    capture_root: Path,
    ledger: Mapping[str, Any],
    status: str,
) -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "status": status,
        "queue_disposition": TERMINAL_AUTHORITY_STATUS,
        "bucket": handoff.bucket,
        "scene_id": handoff.scene_id,
        "capture_id": handoff.capture_id,
        "capture_root": str(capture_root),
        "blockers": [_string(ledger.get("terminal_code")) or TERMINAL_AUTHORITY_STATUS],
        "job_ledger": dict(ledger),
    }


def _finish_terminal_authority_ending(
    capture_root: Path,
    *,
    handoff: HandoffMessage,
    owner: str,
    token: str,
    operation: str,
    code: str,
    error: BaseException,
    stage: str,
    attempt_count: int,
    attempt_started_at: str,
    previous_history: Sequence[Mapping[str, Any]],
    payload_digest: str,
    producer_delivery_key: str | None = None,
) -> dict[str, Any]:
    """End the job for good: the website ended this scene's authority.

    The ledger commits first and the receipt follows under the same lock. A
    crash before the receipt is written leaves a terminal ledger, and the next
    redelivery writes the receipt from it.
    """

    ended_at = utc_now_iso()
    ledger = _finish_job_lease(
        capture_root,
        owner=owner,
        token=token,
        after_commit=lambda committed: _replace_terminal_receipt(
            capture_root, handoff=handoff, ledger=committed
        ),
        update={
            "status": TERMINAL_AUTHORITY_STATUS,
            "terminal_code": code,
            "terminal_operation": operation,
            "terminal_at": ended_at,
            "updated_at": ended_at,
            "terminal_payload_sha256": payload_digest,
            **({'terminal_producer_delivery_key': producer_delivery_key}
               if producer_delivery_key is not None else {}),
            "last_error_type": type(error).__name__,
            "last_error": str(error)[:500],
            "queue_disposition": TERMINAL_AUTHORITY_STATUS,
            "attempt_history": [
                *previous_history,
                {
                    "attempt_number": attempt_count,
                    "status": TERMINAL_AUTHORITY_STATUS,
                    "stage": stage,
                    "started_at": attempt_started_at,
                    "ended_at": ended_at,
                    "code": code,
                    "operation": operation,
                    "payload_sha256": payload_digest,
                    **({'producer_delivery_key': producer_delivery_key}
                       if producer_delivery_key is not None else {}),
                },
            ],
        },
    )
    logger.warning(
        "pubsub_handoff.terminal_authority_ended",
        extra={
            "scene_id": handoff.scene_id,
            "capture_id": handoff.capture_id,
            "terminal_code": code,
            "stage": stage,
        },
    )
    return _terminal_authority_result(
        handoff,
        capture_root=capture_root,
        ledger=ledger,
        status=TERMINAL_AUTHORITY_STATUS,
    )


#: A hand-off outside the WebApp's website namespace came from the capture app, whose processing
#: path was removed on 2026-11-11. It ends before any claim.
DEVICE_CAPTURE_REMOVED = "device_capture_pipeline_removed"
PERMANENT_INVALID = "permanent_invalid"
TASK_CONTEXT_FILE = ("pipeline", "website_task_context.json")


def device_capture_removed_result(handoff: HandoffMessage) -> dict[str, Any] | None:
    """The ending of a device-format hand-off, or None for a website capture.

    Nothing is claimed or staged. The pull loop acknowledges it on the
    permanent-invalid path: one evidence record, no retry, no dead letter.
    """
    if is_website_capture_identity(handoff.scene_id, handoff.capture_id):
        return None
    return {"schema_version": "v1", "status": DEVICE_CAPTURE_REMOVED, "queue_disposition": PERMANENT_INVALID,
            "bucket": handoff.bucket, "scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
            "blockers": [DEVICE_CAPTURE_REMOVED]}


def _retryable(handoff: HandoffMessage, capture_root: Path, status: str, blocker: str, **extra: Any) -> dict[str, Any]:
    return {"schema_version": "v1", "status": status, "queue_disposition": "retryable",
            "bucket": handoff.bucket, "scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
            "capture_root": str(capture_root), **extra, "blockers": [blocker]}


def stage_handoff_capture(handoff: HandoffMessage, *, storage_root: Path, storage_client: storage.Client | None = None,
                          expected_purpose: str | None = None) -> Path:
    """Stage the capture's raw video from the exact delivery the hand-off selects."""
    from .capture_delivery_staging import stage_selected_capture
    import sys
    return stage_selected_capture(sys.modules[__name__], handoff, storage_root=storage_root,
                                  storage_client=storage_client,
                                  **({"expected_purpose": expected_purpose} if expected_purpose else {}))


def _observe_owner(handoff: HandoffMessage, capture_root: Path):
    """The capture's owner observation and its purpose, or the retryable result that refuses it."""
    from .capture_original_owner_observer import (
        CaptureOwnerObservationError, OWNER_OBSERVATION_REASON_CODES, load_original_owner_observation,
    )

    def observe(purpose: str | None):
        return load_original_owner_observation(
            bucket=handoff.bucket, scene_id=handoff.scene_id, capture_id=handoff.capture_id,
            marker_generation=handoff.source_finalize["generation"],
            **({"expected_purpose": purpose} if purpose else {}))

    try:
        try:
            return observe(None), None, None
        except Exception as plain_refusal:
            # An unclaimed site is admitted only for Blueprint-funded preparation, so the plain read
            # refuses it by design. Continue in that scope only when the preparation read itself
            # proves there is no claimed owner; anything else keeps the original refusal.
            try:
                candidate = observe("scene_preparation")
            except Exception:
                candidate = None
            if candidate is None or candidate.get("capture_owner") is not None:
                raise plain_refusal
            return candidate, "scene_preparation", None
    except Exception as error:
        from .bounded_error import cause_description, error_description

        recognized = (isinstance(error, CaptureOwnerObservationError)
                      and str(error) in OWNER_OBSERVATION_REASON_CODES)
        reason = str(error) if recognized else "capture_owner_response_unavailable"
        described = (error_description(error) if not recognized
                     else cause_description(error) if reason == "capture_owner_response_unavailable" else None)
        unexpected = {} if described is None else {"owner_observation_error": described}
        logger.warning("pubsub_handoff.capture_owner_observation_unavailable",
                       extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
                              "owner_observation_reason": reason, **unexpected})
        return None, None, _retryable(handoff, capture_root, "capture_owner_observation_unavailable_retryable",
                                      "capture_owner_observation_unavailable",
                                      owner_observation_reason=reason, **unexpected)


def _stage_selected(handoff: HandoffMessage, capture_root: Path, *, storage_root: Path,
                    storage_client: storage.Client | None, purpose: str | None) -> tuple[Path | None, dict[str, Any] | None]:
    try:
        return stage_handoff_capture(handoff, storage_root=storage_root, storage_client=storage_client,
                                     expected_purpose=purpose), None
    except Exception as error:
        from .bounded_error import disk_capacity_refusal, error_description
        from .capture_delivery_staging import (
            CaptureStagingError, STAGING_REASON_CODES, STAGING_SUMMARY_REASON_CODES,
        )
        from .capture_original_owner_observer import CaptureOwnerObservationError

        recognized = (isinstance(error, (CaptureStagingError, CaptureOwnerObservationError, HandoffStagingCapacityError))
                      and str(error) in STAGING_REASON_CODES)
        reason = str(error) if recognized else "capture_staging_unavailable"
        cause = (error if not recognized
                 else error.__cause__ if reason in STAGING_SUMMARY_REASON_CODES else None)
        if disk_capacity_refusal(error):
            reason = "pubsub_handoff_staging_capacity_insufficient"
        unexpected = {} if cause is None else {"staging_error": error_description(cause)}
        logger.warning("pubsub_handoff.capture_source_membership_unavailable",
                       extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
                              "staging_reason": reason, **unexpected})
        return None, _retryable(handoff, capture_root, "capture_source_membership_unavailable_retryable",
                                "capture_source_membership_unavailable", staging_reason=reason, **unexpected)


def _keep_task_context(capture_root: Path, context: Mapping[str, Any]) -> None:
    """Keep the job's task context beside the capture; a newer read of the same job replaces it."""
    from .core.handoff_lease import guarded_handoff_write_json
    guarded_handoff_write_json(capture_root.joinpath(*TASK_CONTEXT_FILE), dict(context))


def process_handoff_payload(payload: bytes | str | Mapping[str, Any], *, storage_root: Path,
                            storage_client: storage.Client | None = None,
                            lease_owner: str | None = None, lease_seconds: int = DEFAULT_JOB_LEASE_SECONDS,
                            payload_digest: str | None = None) -> dict[str, Any]:
    """Process one hand-off: stage, keep the task context, end as the stage that waits for a request."""
    from contextlib import ExitStack

    with ExitStack() as lifetime:
        handoff = parse_handoff_payload(payload)
        ended = device_capture_removed_result(handoff)
        if ended is not None:
            return ended
        capture_root = _handoff_capture_root(handoff, storage_root=storage_root)
        if handoff.source_finalize is None or handoff.source_membership_selector is None:
            return _retryable(handoff, capture_root, "capture_original_birth_unavailable",
                              "capture_original_birth_unavailable")
        from .task_evaluation_scene_retirement_generations import _capture_admission
        try:
            lifetime.enter_context(_capture_admission(capture_root, birth=True))
        except (OSError, ValueError) as error:
            from .bounded_error import disk_capacity_refusal, error_description

            reason = ("pubsub_handoff_staging_capacity_insufficient" if disk_capacity_refusal(error)
                      else "capture_original_birth_refused")
            described = error_description(error)
            logger.warning("pubsub_handoff.capture_admission_refused",
                           extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
                                  "staging_reason": reason, "staging_error": described})
            return _retryable(handoff, capture_root, "capture_source_membership_unavailable_retryable",
                              "capture_source_membership_unavailable",
                              staging_reason=reason, staging_error=described)
        try:
            return _process_selected(handoff, payload, capture_root, storage_root=storage_root,
                                     storage_client=storage_client, lease_owner=lease_owner,
                                     lease_seconds=lease_seconds,
                                     digest=payload_digest or payload_sha256(payload))
        finally:
            # A separate durable wake-up for the WebApp's status read; it never reopens or fails processing.
            try:
                from .website_preparation_status import retain_preparation_wakeup
                if capture_root.is_dir():
                    retain_preparation_wakeup(capture_root)
            except Exception:
                logger.debug("pubsub_handoff.preparation_wakeup_unavailable")


def _process_selected(handoff: HandoffMessage, payload: Any, capture_root: Path, *, storage_root: Path,
                      storage_client: storage.Client | None, lease_owner: str | None, lease_seconds: int,
                      digest: str) -> dict[str, Any]:
    observation, purpose, refused = _observe_owner(handoff, capture_root)
    if refused is not None:
        return refused
    logger.info("pubsub_handoff.capture_owner_observed",
                extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
                       "observation_digest": observation["observation_digest"]})
    producer_delivery_key = observation["producer_delivery"]["delivery_key"]
    staged, refused = _stage_selected(handoff, capture_root, storage_root=storage_root,
                                      storage_client=storage_client, purpose=purpose)
    if refused is not None:
        return refused
    owner = lease_owner or _lease_owner()
    try:
        claim_status, ledger = _claim_job_lease(
            capture_root, scene_id=handoff.scene_id, capture_id=handoff.capture_id, owner=owner,
            lease_seconds=lease_seconds, payload_sha256=digest, producer_delivery_key=producer_delivery_key,
            create_capture_root=False)
    except HandoffCaptureRetired:
        return _retryable(handoff, capture_root, "capture_retired_retryable", "handoff_capture_retired_while_claiming")
    base = {"schema_version": "v1", "bucket": handoff.bucket, "scene_id": handoff.scene_id,
            "capture_id": handoff.capture_id, "capture_root": str(capture_root)}
    if claim_status == "terminal":
        _repair_terminal_receipt(capture_root, handoff=handoff)
        logger.info("pubsub_handoff.skipped_terminal_authority_ended",
                    extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id,
                           "terminal_code": ledger.get("terminal_code")})
        return _terminal_authority_result(handoff, capture_root=capture_root, ledger=ledger,
                                          status="skipped_terminal_authority_ended")
    if claim_status == "completed":
        commit = _output_commit(capture_root, scene_id=handoff.scene_id, capture_id=handoff.capture_id)
        if not commit:
            return _retryable(handoff, capture_root, "completed_output_commit_missing_retryable",
                              "completed_handoff_output_commit_missing_or_invalid", job_ledger=ledger)
        logger.info("pubsub_handoff.skipped_already_processed",
                    extra={"scene_id": handoff.scene_id, "capture_id": handoff.capture_id})
        return {**base, "status": "skipped_already_processed", "queue_disposition": "terminal_success",
                "output_commit": commit, "job_ledger": ledger}
    blockers = {"active": ("lease_active_retryable", "handoff_job_active_lease"),
                "corrupt": ("job_ledger_corrupt_retryable", "handoff_job_ledger_corrupt"),
                "source_conflict": ("capture_delivery_conflict_retryable", "capture_delivery_conflict")}
    if claim_status in blockers:
        status, blocker = blockers[claim_status]
        return _retryable(handoff, capture_root, status, blocker, job_ledger=ledger)
    attempt_count = int(ledger.get("attempt_count") or 0)
    previous_history = _attempt_history(ledger)
    attempt_started_at = _string(ledger.get("last_attempt_started_at")) or utc_now_iso()
    token = _string(ledger.get("lease_token"))
    recovered_commit = _output_commit(capture_root, scene_id=handoff.scene_id, capture_id=handoff.capture_id)
    if ledger.get("recovered_expired_lease") is True and recovered_commit:
        recovered_at = utc_now_iso()
        completed_ledger = _finish_job_lease(capture_root, owner=owner, token=token, update={
            "status": "completed", "updated_at": recovered_at, "completed_at": recovered_at,
            "output_commit_status": "committed", "output_commit_path": JOB_OUTPUT_COMMIT_FILENAME,
            "attempt_history": [*previous_history, {
                "attempt_number": attempt_count, "status": "completed_from_output_commit",
                "stage": "output_commit_recovery", "started_at": attempt_started_at,
                "completed_at": recovered_at, "result_sha256": recovered_commit.get("result_sha256")}]})
        return {**base, "status": "skipped_committed_output_recovered", "queue_disposition": "terminal_success",
                "output_commit": recovered_commit, "job_ledger": completed_ledger}
    failure_stage = "website_task_context"
    try:
        with _JobLeaseHeartbeat(capture_root=capture_root, owner=owner, token=token,
                                lease_seconds=lease_seconds) as lease:
            lease.checkpoint(failure_stage)
            from .website_task_context import load_current_website_task_context
            context = load_current_website_task_context(
                request_id=observation["request_id"], scene_id=handoff.scene_id,
                capture_id=handoff.capture_id, purpose="scene_preparation")
            _keep_task_context(capture_root, context)
            failure_stage = "awaiting_simulation_request"
            lease.checkpoint(failure_stage)
            from .website_simulation_request import retain_awaiting_simulation_request
            result = retain_awaiting_simulation_request(capture_root=capture_root, task_context=context)
    except Exception as exc:
        if isinstance(exc, HandoffLeaseError):
            # Lease uncertainty does not authorize a retry or rewrite a newer claimant's history.
            raise
        if isinstance(exc, HandoffStagingCapacityError):
            return finish_staging_capacity_blocked(
                capture_root=capture_root, handoff=handoff, owner=owner, token=token, attempt_count=attempt_count,
                attempt_started_at=attempt_started_at, previous_history=previous_history,
                failure_stage=failure_stage, finish_job_lease=_finish_job_lease)
        ending = authority_ending(exc)
        if ending is not None:
            operation, code = ending
            return _finish_terminal_authority_ending(
                capture_root, handoff=handoff, owner=owner, token=token, operation=operation, code=code,
                error=exc, stage=failure_stage, attempt_count=attempt_count,
                attempt_started_at=attempt_started_at, previous_history=previous_history,
                payload_digest=digest, producer_delivery_key=producer_delivery_key)
        failed_at = utc_now_iso()
        _finish_job_lease(capture_root, owner=owner, token=token, update={
            "status": "failed_retryable", "updated_at": failed_at, "last_failed_at": failed_at,
            "last_error_type": type(exc).__name__, "last_error": str(exc),
            "attempt_history": [*previous_history, {
                "attempt_number": attempt_count, "status": "failed_retryable", "stage": failure_stage,
                "started_at": attempt_started_at, "failed_at": failed_at,
                "error_type": type(exc).__name__, "error": str(exc)}]})
        raise
    completed_at = utc_now_iso()
    ledger_update = {
        "schema_version": JOB_LEDGER_SCHEMA_VERSION, "status": "completed", "scene_id": handoff.scene_id,
        "capture_id": handoff.capture_id, "attempt_count": attempt_count,
        "started_at": _string(ledger.get("started_at")) or completed_at, "updated_at": completed_at,
        "last_attempt_started_at": attempt_started_at, "completed_at": completed_at,
        "queue_disposition": "terminal_success", "output_commit_status": "committed",
        "output_commit_path": JOB_OUTPUT_COMMIT_FILENAME,
        "attempt_history": [*previous_history, {
            "attempt_number": attempt_count, "status": "completed", "stage": "awaiting_simulation_request",
            "started_at": attempt_started_at, "completed_at": completed_at,
            "queue_disposition": "terminal_success", "output_commit_status": "committed",
            "output_commit_path": JOB_OUTPUT_COMMIT_FILENAME}]}
    output_commit = _write_output_commit(
        capture_root, scene_id=handoff.scene_id, capture_id=handoff.capture_id, attempt_count=attempt_count,
        result=result, owner=owner, token=token, ledger_update=ledger_update)
    return {**base, "status": "processed", "queue_disposition": "terminal_success", "blockers": [],
            "result": result, "output_commit": output_commit}


class _AckDeadlineHeartbeat:
    """Keep a synchronous pull message leased while its durable job lease runs."""

    def __init__(
        self,
        *,
        subscriber: Any,
        subscription: str,
        ack_id: str,
        ack_deadline_seconds: int,
    ) -> None:
        self.subscriber = subscriber
        self.subscription = subscription
        self.ack_id = ack_id
        self.ack_deadline_seconds = max(10, min(600, ack_deadline_seconds))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _modify(self, seconds: int) -> None:
        modify = getattr(self.subscriber, "modify_ack_deadline", None)
        if not callable(modify):
            return
        modify(
            request={
                "subscription": self.subscription,
                "ack_ids": [self.ack_id],
                "ack_deadline_seconds": seconds,
            }
        )

    def _run(self) -> None:
        interval = max(5.0, min(float(self.ack_deadline_seconds) / 2.0, 60.0))
        while not self._stop.wait(interval):
            try:
                self._modify(self.ack_deadline_seconds)
            except Exception:  # noqa: BLE001 - durable lease remains authoritative
                logger.exception("pubsub_handoff.ack_deadline_extension_failed")

    def __enter__(self) -> "_AckDeadlineHeartbeat":
        try:
            self._modify(self.ack_deadline_seconds)
        except Exception:  # noqa: BLE001 - durable lease prevents duplicate execution
            logger.exception("pubsub_handoff.initial_ack_deadline_extension_failed")
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def defer_retry(self) -> None:
        """Keep blocked work unacked while giving other handoffs a pull window.

        A zero-second nack makes an expensive blocked scene immediately eligible
        again. One bounded Pub/Sub ack lease leaves it retryable without letting
        that same message dominate the next timer invocation. Pub/Sub redelivers
        it after the lease expires (or routes it to the configured dead letter
        topic after its delivery limit). If the lease change fails, the message
        remains unacked and its existing lease still expires normally.
        """
        try:
            self._modify(RETRY_DEFER_SECONDS)
        except Exception:  # noqa: BLE001 - an unacked message still retries
            logger.exception("pubsub_handoff.retry_deferral_failed")


def _write_delivery_evidence(
    *,
    storage_root: Path,
    message: Any,
    received: Any,
    disposition: str,
    blockers: Sequence[str],
) -> Path:
    raw_data = bytes(message.data) if isinstance(message.data, bytes) else str(
        message.data
    ).encode("utf-8", errors="replace")
    digest = sha256(raw_data).hexdigest()
    message_id = _string(getattr(message, "message_id", None))
    record_path = (
        storage_root
        / ".pubsub_delivery_evidence"
        / disposition
        / f"{digest[:24]}.json"
    )
    write_json(
        record_path,
        {
            "schema_version": "pubsub_delivery_failure_evidence.v1",
            "generated_at": utc_now_iso(),
            "status": disposition,
            "queue_disposition": disposition,
            "message_id": message_id or None,
            "payload_sha256": digest,
            "payload_byte_count": len(raw_data),
            "raw_payload_stored": False,
            "delivery_attempt": getattr(received, "delivery_attempt", None),
            "blockers": list(blockers),
        },
    )
    return record_path


def _write_ack_receipt(
    *,
    capture_root: Path,
    subscription: str,
    message_id: str | None,
    payload_digest: str,
    delivery_attempt: int | None,
    disposition: str,
) -> str | None:
    """Replace the capture's ack receipt; call only after acknowledge returned.

    Returns None once written. Returns "capture_absent" or "ledger_absent",
    writing nothing, when the capture has no ledger: a workspace retired after
    its cloud copy was verified must stay retired.
    """

    with _existing_job_ledger_lock(capture_root) as state:
        if state != "ledger_present":
            return state
        path = capture_root / JOB_ACK_RECEIPT_FILENAME
        previous = _read_optional_json_object(path)
        if not previous and path.is_file():
            _set_aside(path, "unreadable")  # a receipt that cannot be read is kept, not overwritten
        previous_count = previous.get("acknowledgement_count")
        if not isinstance(previous_count, int) or isinstance(previous_count, bool) or previous_count < 0:
            previous_count = 0
        write_json(
            path,
            {
                "schema_version": JOB_ACK_RECEIPT_SCHEMA_VERSION,
                "subscription": subscription,
                "message_id": message_id,
                "payload_sha256": payload_digest,
                "delivery_attempt": delivery_attempt,
                "disposition": disposition,
                "acknowledged_at": utc_now_iso(),
                "acknowledgement_count": previous_count + 1,
            },
        )
    return None


def _canonical_subscription_resource(subscription: str) -> str:
    value = _string(subscription)
    parts = value.split("/")
    if len(parts) == 4 and parts[0] == "projects" and parts[2] == "subscriptions":
        if parts[1] and parts[3]:
            return value
    if not value or "/" in value:
        raise PipelineError("Pub/Sub subscription must be a short id or full resource name")
    project = _string(os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCLOUD_PROJECT"))
    if not project:
        _credentials, default_project = google.auth.default()
        project = _string(default_project)
    if not project:
        raise PipelineError("Pub/Sub project id could not be resolved for short subscription id")
    return f"projects/{project}/subscriptions/{value}"


def _record_acknowledgement(
    result: Mapping[str, Any],
    *,
    subscription: str,
    message: Any,
    received: Any,
    payload_digest: str,
) -> None:
    """Write the capture's ack receipt; call only after acknowledge returned.

    A receipt never claims an ack that Pub/Sub did not accept. The ack is
    already final, so a receipt that cannot be written is logged, never raised.
    A capture with no ledger (its workspace was retired) gets no receipt.
    """

    capture_root = _string(result.get("capture_root"))
    if not capture_root:
        return
    message_id = _string(getattr(message, "message_id", None)) or None
    disposition = _string(result.get("queue_disposition"))
    if disposition not in _ACK_RECEIPT_DISPOSITIONS:
        logger.warning(
            "pubsub_handoff.ack_receipt_skipped_disposition_unrecognized",
            extra={"message_id": message_id, "queue_disposition": disposition or None},
        )
        return
    delivery_attempt = getattr(received, "delivery_attempt", None)
    try:
        skipped = _write_ack_receipt(
            capture_root=Path(capture_root),
            subscription=subscription,
            message_id=message_id,
            payload_digest=payload_digest,
            delivery_attempt=delivery_attempt
            if isinstance(delivery_attempt, int) and not isinstance(delivery_attempt, bool)
            else None,
            disposition=disposition,
        )
    except (OSError, ValueError):
        logger.exception("pubsub_handoff.ack_receipt_write_failed", extra={"message_id": message_id})
        return
    if skipped == "capture_absent":
        logger.warning("pubsub_handoff.ack_receipt_skipped_capture_absent", extra={"message_id": message_id})
    elif skipped == "ledger_absent":
        logger.warning("pubsub_handoff.ack_receipt_skipped_ledger_absent", extra={"message_id": message_id})


def _required_string(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PipelineError(f"Pub/Sub handoff missing required string: {key}")
    return value.strip()


def _optional_string(data: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = data.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise PipelineError(f"Pub/Sub handoff {key} must be a string when present.")
        if value.strip():
            return value.strip()
    return None


def pull_and_process(*, subscription: str, storage_root: Path, max_messages: int,
                     ack_deadline_seconds: int = DEFAULT_ACK_DEADLINE_SECONDS,
                     max_delivery_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS) -> int:
    """Pull and process hand-offs one at a time; the number acknowledged is returned.

    A message is acknowledged when its job ended (terminal success, or a permanent invalid) and deferred
    when it is retryable: Pub/Sub redelivers it, and past the delivery limit its dead-letter policy owns it.
    """
    if type(max_delivery_attempts) is not int or max_delivery_attempts < 1:
        raise ValueError("pubsub_handoff_max_delivery_attempts_invalid")
    from google.cloud import pubsub_v1
    from .pubsub_retry_deferrals import clear_deferral, record_deferral, wake_older_release_deferrals
    subscriber = pubsub_v1.SubscriberClient()
    subscription_resource = _canonical_subscription_resource(subscription)
    acknowledged = 0
    # A deploy may have fixed what an older release deferred: end those leases first.
    wake_older_release_deferrals(storage_root=storage_root, subscriber=subscriber,
                                 subscription=subscription_resource, max_delivery_attempts=max_delivery_attempts)

    def pulled_one_at_a_time() -> Iterator[Any]:
        for _ in range(max(1, max_messages)):
            response = subscriber.pull(request={"subscription": subscription_resource, "max_messages": 1}, timeout=30)
            received_messages = list(response.received_messages)
            if not received_messages:
                return
            yield from received_messages

    def acknowledge(ack_id: str) -> None:
        subscriber.acknowledge(request={"subscription": subscription_resource, "ack_ids": [ack_id]})

    for received in pulled_one_at_a_time():
        message = received.message
        logger.info("pubsub_handoff.received",
                    extra={"message_id": message.message_id, "attributes": dict(message.attributes)})
        try:
            ended = device_capture_removed_result(parse_handoff_payload(message.data))
        except PipelineError as exc:
            evidence_path = _write_delivery_evidence(storage_root=storage_root, message=message, received=received,
                                                     disposition="permanent_invalid", blockers=[str(exc)])
            logger.error("pubsub_handoff.permanent_invalid",
                         extra={"message_id": message.message_id, "error_type": type(exc).__name__,
                                "error": str(exc), "queue_disposition": "permanent_invalid_ack",
                                "failure_evidence_path": str(evidence_path)})
            acknowledge(received.ack_id)
            acknowledged += 1
            clear_deferral(storage_root=storage_root, received=received)
            continue
        if ended is not None:
            # The capture app's path was removed: acknowledged and ended, never retried or dead-lettered.
            evidence_path = _write_delivery_evidence(storage_root=storage_root, message=message, received=received,
                                                     disposition=PERMANENT_INVALID, blockers=ended["blockers"])
            logger.info("pubsub_handoff.device_capture_pipeline_removed",
                        extra={"message_id": message.message_id, "scene_id": ended["scene_id"],
                               "capture_id": ended["capture_id"], "queue_disposition": "permanent_invalid_ack",
                               "failure_evidence_path": str(evidence_path)})
            acknowledge(received.ack_id)
            acknowledged += 1
            clear_deferral(storage_root=storage_root, received=received)
            continue
        digest = payload_sha256(message.data)
        heartbeat = _AckDeadlineHeartbeat(subscriber=subscriber, subscription=subscription_resource,
                                          ack_id=received.ack_id, ack_deadline_seconds=ack_deadline_seconds)
        delivery_attempt = getattr(received, "delivery_attempt", None)

        def defer(blockers: list[str]) -> None:
            if isinstance(delivery_attempt, int) and delivery_attempt >= max_delivery_attempts:
                _write_delivery_evidence(storage_root=storage_root, message=message, received=received,
                                         disposition="retry_exhausted_pending_pubsub_dlq", blockers=blockers)
            heartbeat.defer_retry()
            record_deferral(storage_root=storage_root, subscription=subscription_resource, received=received,
                            payload_digest=digest, lease_seconds=RETRY_DEFER_SECONDS)

        # Pub/Sub's dead-letter count is approximate and may deliver beyond its cap. Such a delivery
        # stays unacknowledged for the broker's dead-letter route.
        if type(delivery_attempt) is int and delivery_attempt > max_delivery_attempts:
            _write_delivery_evidence(storage_root=storage_root, message=message, received=received,
                                     disposition="retry_exhausted_pending_pubsub_dlq",
                                     blockers=["handoff_delivery_attempt_limit_reached"])
            heartbeat.defer_retry()
            record_deferral(storage_root=storage_root, subscription=subscription_resource, received=received,
                            payload_digest=digest, lease_seconds=RETRY_DEFER_SECONDS)
            logger.warning("pubsub_handoff.delivery_limit_reached",
                           extra={"message_id": message.message_id, "delivery_attempt": delivery_attempt,
                                  "max_delivery_attempts": max_delivery_attempts})
            continue
        try:
            with heartbeat:
                result = process_handoff_payload(message.data, storage_root=storage_root, payload_digest=digest)
        except Exception:
            logger.exception("pubsub_handoff.processing_failed",
                             extra={"message_id": message.message_id, "queue_disposition": "retryable_deferred",
                                    "retry_defer_seconds": RETRY_DEFER_SECONDS, "delivery_attempt": delivery_attempt,
                                    "max_delivery_attempts": max_delivery_attempts})
            defer(["handoff_processing_exception"])
            continue
        if result.get("queue_disposition") == "retryable" or result.get("status") in _JOB_RETRYABLE_STATUSES:
            logger.warning("pubsub_handoff.retryable_result",
                           extra={"message_id": message.message_id, "status": result.get("status"),
                                  "blockers": result.get("blockers") or [], "delivery_attempt": delivery_attempt,
                                  "max_delivery_attempts": max_delivery_attempts,
                                  "retry_defer_seconds": RETRY_DEFER_SECONDS})
            defer([str(item) for item in result.get("blockers") or []])
            continue
        acknowledge(received.ack_id)
        acknowledged += 1
        clear_deferral(storage_root=storage_root, received=received)
        _record_acknowledgement(result, subscription=subscription_resource, message=message, received=received,
                                payload_digest=digest)
    return acknowledged


def _deliver_wakeups(storage_root: Path) -> None:
    """The listener's own tick also retries the WebApp wake-ups; a failure here never fails a pull."""
    try:
        from .website_preparation_status import reconcile_preparation_wakeups
        reconcile_preparation_wakeups(storage_root, limit=5)
    except Exception:
        logger.exception("pubsub_handoff.preparation_wakeups_failed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pull website capture hand-offs from Pub/Sub and stage them.")
    parser.add_argument("--subscription", required=True)
    parser.add_argument("--storage-root", type=Path)
    parser.add_argument("--max-messages", type=int, default=1)
    args = parser.parse_args(argv)
    _install_log_fields()
    storage_root = args.storage_root or Path(tempfile.gettempdir()) / "blueprint-pubsub-handoffs"
    try:
        acknowledged = pull_and_process(subscription=args.subscription, storage_root=storage_root,
                                        max_messages=max(1, args.max_messages))
    finally:
        _deliver_wakeups(storage_root)
    print(json.dumps({"acknowledged": acknowledged, "acknowledged_means_terminal_or_permanent_invalid": True,
                      "storage_root": str(storage_root)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
