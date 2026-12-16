"""The simulation of a job's site, made by SpAItial's Proxima-1 when a deployment company asks for it.

One tick-driven state machine per capture (``website_tick`` runs ``tick`` every minute). It starts only when
``pipeline/simulation_request/request.json`` exists, keeps its whole state in ``pipeline/simulation/state.json``
(atomic writes) and does at most one step of work per capture per tick. The plan is
``docs/architecture/proxima-only-pipeline.md``.

The gates (re-read every tick; nothing is spent while one holds, and the job keeps waiting, it never fails on one):

* the capture is not withdrawn (withdrawal stops it for good: the world and the uploaded file are deleted);
* consent and the sharing basis, read as the clip reads them (``company_share_permission``);
* the job's ``privacy_policy_version`` is in ``covered_privacy_versions`` of ``config/spaitial_provider.v1.json``;
* ``training_opt_out_confirmed`` and ``commercial_use_confirmed`` are true there (the owner's words, not ours);
* SpAItial's API key is on the host.

Then, per attempt: the capture bundle (frames and cameras, ``spaitial_capture_bundle``) -> the quote (the larger of
the config's formula and SpAItial's own, in credits) -> the job's reservation on the WebApp (``preparation-spend``,
the $75 cap) and the account's admission -> upload -> ``create_world`` with an Idempotency-Key that is the same
after a crash -> one status poll per tick -> exports (``mujoco``, ``isaac-usd``, ``urdf``, ``segmented-glb``) and
the ``scene``, ``properties`` and ``curation`` artifacts -> the package (``website_simulation_package``) -> published.
The reservation is settled exactly once (``preparation-settlement``), whatever the outcome.

Waits and ends. A provider failure is retried on ``job_retry_policy.refusal_retry_delay`` (15 minutes, 1, 3, 6, 12,
24 hours) inside the job window; an outage or a refusal of the account waits on ``outage_retry_delay``. What cannot
succeed ends the job with a code the WebApp already knows: ``simulation_video_unusable``,
``simulation_provider_rejected_input``, ``simulation_scene_too_large``, ``spending_cap_reached``. The processing
deadline is ``PROCESSING_DEADLINE_SECONDS`` after the world was created.

Nothing is made up: a field the provider did not return stays empty.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from . import company_share_permission as permission
from . import website_simulation_package as package
from .common import write_json
from .decision_evidence_contracts import canonical_digest

logger = logging.getLogger(__name__)

STATE_SCHEMA = "website_simulation_state.v1"
DIRECTORY = ("pipeline", "simulation")
STATE_FILE = "state.json"
WORK_DIRECTORY = "work"
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "spaitial_provider.v1.json"
LANE = "website_spaitial_simulation.v1"
PROVIDER = "spaitial"
RESOURCE_CLASS = "provider_reconstruction_api"

NOT_CLEARED = "simulation_provider_not_cleared"
VIDEO_UNUSABLE = "simulation_video_unusable"
REJECTED_INPUT = "simulation_provider_rejected_input"
SCENE_TOO_LARGE = "simulation_scene_too_large"
PROVIDER_FAILED = "simulation_provider_failed"
SPENDING_CAP_REACHED = "spending_cap_reached"
RETRIES_SPENT = "website_preparation_retries_spent"
NOT_POSSIBLE = "website_preparation_not_possible"

#: A world takes about 65 minutes to over 4 hours. Past 24 hours after it was created it is cancelled and the
#: attempt counts as a provider failure (retried on the schedule).
PROCESSING_DEADLINE_SECONDS = 24 * 3600
POLL_GAP_SECONDS = 30
#: Consecutive outage failures before a job reads ``failed_retryable`` instead of ``preparing``.
OUTAGE_VISIBLE_AFTER = 3
EXPORT_MAX_BYTES = 2 * 1024**3
SCENE_MAX_BYTES = 1024**3
JSON_ARTIFACT_MAX_BYTES = 64 * 1024 * 1024
_BUNDLE_UNUSABLE = frozenset({"video_unreadable", "video_resolution_too_low"})
_REJECTED_CODES = frozenset({"INVALID_INPUT", "MODERATION_REJECTED", "VALIDATION_FAILED", "CAPTURE_FRAME_LIMIT_EXCEEDED",
                             "MODEL_NOT_FOUND", "MODEL_FORBIDDEN"})
_ENDED = {"video_unusable": VIDEO_UNUSABLE, "rejected_input": REJECTED_INPUT, "scene_too_large": SCENE_TOO_LARGE,
          "spending_cap": SPENDING_CAP_REACHED, "retries_spent": RETRIES_SPENT, "package_refused": NOT_POSSIBLE}


class _Wait(Exception):
    """This pass can go no further; the state says when to come back."""


@dataclass
class Hooks:
    """Everything outside the host the state machine touches, so a test can replace each."""

    now: Callable[[], float] = time.time
    config_path: Path = CONFIG_PATH
    client: Callable[[], Any] | None = None
    webapp: Callable[..., Mapping[str, Any]] | None = None
    reserve: Callable[..., Any] | None = None
    admit: Callable[..., Any] | None = None
    check_rights: Callable[[Mapping[str, str]], Mapping[str, Any]] = permission.live_rights
    build_bundle: Callable[..., dict[str, Any]] | None = None
    clip_source: Callable[[Path], Mapping[str, Any] | None] | None = None
    archive: Callable[..., dict[str, Any]] = package.archive_package
    archive_view: Callable[..., dict[str, Any]] = package.archive_viewer
    retract: Callable[[str], None] = permission.retract_object
    deliver: Callable[..., None] = package.deliver_record
    needs_binaries: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def make_client(self) -> Any:
        if self.client is not None:
            return self.client()
        from .spaitial_client import SpaitialClient, load_api_key
        return SpaitialClient(load_api_key())

    def request(self, *, capture_id: str, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.webapp is not None:
            return self.webapp(capture_id=capture_id, operation=operation, payload=payload)
        from .website_task_context import website_webapp_request
        return website_webapp_request(capture_id=capture_id, operation=operation, payload=payload)


# --- state ------------------------------------------------------------------------------------------------------

def state_path(root: Path) -> Path:
    return Path(root).joinpath(*DIRECTORY) / STATE_FILE


def read_state(root: Path) -> dict[str, Any] | None:
    path = state_path(root)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("schema_version") == STATE_SCHEMA else None


def _save(root: Path, state: dict[str, Any]) -> None:
    path = state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    write_json(path, state)


def _new_state(root: Path, request: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema_version": STATE_SCHEMA, "capture_id": Path(root).name, "request_digest": request["request_digest"],
            "received_at_epoch": request["received_at_epoch"], "phase": "start", "attempt": 1, "generation": 1,
            "failure_retries": 0, "outage_failures": 0, "next_attempt_at_epoch": 0, "flags": []}


def _attempt_reset(state: dict[str, Any]) -> None:
    for key in ("binding_digest", "admission", "quote", "bundle", "file_id", "create_intent", "world_request_id",
                "processing_started_at_epoch", "last_poll_at_epoch", "exports", "artifacts", "settlement", "settled",
                "reserved", "reserved_usd", "idempotency_key", "provider_status", "package"):
        state.pop(key, None)


# --- config and gates -------------------------------------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def config_hold(config: Mapping[str, Any] | None, context: Mapping[str, Any] | None) -> str | None:
    """The first config gate that does not hold, as a short word; None when all hold. No network."""
    if config is None:
        return "config_unreadable"
    if config.get("commercial_use_confirmed") is not True:
        return "commercial_use_unconfirmed"
    if config.get("training_opt_out_confirmed") is not True:
        return "training_opt_out_unconfirmed"
    covered = config.get("covered_privacy_versions")
    version = (context or {}).get("privacy_policy_version")
    if not isinstance(version, str) or not version or not isinstance(covered, list) or version not in covered:
        return "privacy_policy_version_not_covered"
    return None


def _context(root: Path) -> dict[str, Any] | None:
    value = permission.read_json(Path(root) / "pipeline" / "website_task_context.json")
    return value if isinstance(value, dict) and isinstance(value.get("context_digest"), str) else None


def rights_hold(root: Path, h: Hooks, now: float) -> tuple[str | None, dict[str, Any] | None]:
    """Consent and the sharing basis, as the clip reads them. ``(reason, basis)``: one of them is None."""
    from .website_capture_store import capture_withdrawn
    if capture_withdrawn(root):
        return "withdrawn", None
    identity = permission.capture_identity(root)
    if not permission.may_be_permitted(root, identity, now):
        return "sharing_not_covered", None
    check = permission.read_check(root)
    if permission.live_due(check, now, root):
        check = permission.record_live(root, identity, h.check_rights, now)
    if check.get("outcome") == "rights_refused":
        return "rights_refused", None
    basis = permission.decided_basis(check)
    if basis is None:
        return "sharing_not_covered", None
    if not permission.delivery_gate_allows(root, surface="website_company_simulation"):
        return "takedown_gate_closed", None
    return None, basis


def _api_key_present(h: Hooks) -> bool:
    if h.client is not None:
        return True
    from .spaitial_client import SpaitialError, load_api_key
    try:
        load_api_key()
    except SpaitialError:
        return False
    return True


# --- errors -----------------------------------------------------------------------------------------------------

def classify(error: BaseException) -> str:
    """``outage`` (wait and retry), ``account`` (the provider refuses our account: wait), ``rejected`` (this input
    can never be accepted) or ``other`` (retry on the failure schedule)."""
    from .job_retry_policy import PROVIDER_ACCOUNT_STATUSES
    from .spaitial_client import SpaitialError
    if not isinstance(error, SpaitialError):
        return "outage"
    status = error.http_status
    if error.code in _REJECTED_CODES and (status is None or status < 500):
        return "rejected"
    if status in PROVIDER_ACCOUNT_STATUSES and error.code != "MODERATION_REJECTED":
        return "account"
    if error.retryable or status is None or status >= 500 or status in (408, 409, 425, 429):
        return "outage"
    if status is not None and 400 <= status < 500:
        return "rejected"
    return "outage"


def _outage(state: dict[str, Any], now: float, error: BaseException | None = None) -> _Wait:
    from .job_retry_policy import outage_retry_delay
    state["outage_failures"] = int(state.get("outage_failures") or 0) + 1
    delay = outage_retry_delay(state["outage_failures"])
    after = getattr(error, "retry_after", None)
    if isinstance(after, (int, float)) and not isinstance(after, bool) and after > 0:
        delay = max(delay, min(int(after), 3600))
    state["wait_until_epoch"] = int(now + delay)
    state["last_error"] = getattr(error, "code", None) or type(error).__name__ if error else None
    return _Wait()


# --- spend ------------------------------------------------------------------------------------------------------

def formula_credits(config: Mapping[str, Any], frame_count: int) -> int:
    return int(config["fixed_credits"]) + int(config["credits_per_frame"]) * int(frame_count)


def credits_usd(config: Mapping[str, Any], credits: int) -> Decimal:
    return Decimal(int(credits)) * Decimal(str(config["usd_per_credit"]))


def _binding(state: Mapping[str, Any]) -> str:
    return canonical_digest({"lane": LANE, "capture_id": state["capture_id"], "attempt": state["attempt"],
                             "generation": state["generation"]})


def _idempotency_key(state: Mapping[str, Any]) -> str:
    raw = f"spaitial|{state['capture_id']}|{state['request_digest']}|attempt={state['attempt']}"
    return "bp-" + hashlib.sha256(raw.encode()).hexdigest()[:40]


def _settle(root: Path, state: dict[str, Any], h: Hooks, outcome: str, *, credits: int = 0) -> None:
    """Settle this attempt's reservation once. The payload is kept before it is sent, so a retry sends the same."""
    if state.get("settled") or not state.get("reserved"):
        return
    pending = state.get("settlement")
    context = _context(root) or {}
    if not pending:
        world = state.get("world_request_id")
        if outcome == "refused":
            world = None
        facts = {"outcome": outcome, "credits": credits, "world": world, "attempt": state["attempt"]}
        pending = {"task_context_digest": context.get("context_digest"), "allocation_binding_digest": state["binding_digest"],
                   "provider": PROVIDER, "outcome": outcome, "world_request_id": world,
                   "credits_charged": credits if outcome == "completed" else 0,
                   "outcome_receipt_digest": canonical_digest(facts)}
        state["settlement"] = pending
        _save(root, state)
    identity = permission.capture_identity(root)
    h.request(capture_id=identity["capture_id"], operation="preparation-settlement",
              payload={"request_id": identity["request_id"], "scene_id": identity["scene_id"], "settlement": pending})
    state["settled"] = True
    _save(root, state)


def _reserve(root: Path, state: dict[str, Any], h: Hooks, usd: Decimal, video_digest: str) -> None:
    """The job's reservation and the account's admission. Raises ``_Ended("spending_cap")`` when money refuses."""
    from .hard_stops import MoneyStop, PrivacyRightsStop
    from .paid_resource_admission import PaidResourceAdmissionBlocked, PaidResourceAlreadyReserved
    from .website_task_context import reserve_website_preparation_spend
    context = _context(root)
    if context is None:
        raise _Wait()

    def retain(admission: Mapping[str, Any]) -> None:
        state["admission"] = dict(admission)
        _save(root, state)

    reserve = h.reserve or reserve_website_preparation_spend
    try:
        reserve(task_context=context, binding_digest=state["binding_digest"], maximum_cost_usd=float(usd),
                request_count=1, resource_class=RESOURCE_CLASS, provider=PROVIDER, source_video_digest=video_digest,
                retain_admission=retain)
    except PaidResourceAlreadyReserved:
        if "admission" in state:
            state["reserved"] = True  # this run holds the original receipt: it carries on
            return
        # Reserved by an earlier run that kept no receipt: settle that binding as never used, then start a new one.
        state["reserved"] = True
        _settle(root, state, h, "refused")
        state["generation"] += 1
        _drop_reservation(state)
        raise _Wait() from None
    except PrivacyRightsStop:
        raise _Held("disclosure_not_allowed") from None
    except (MoneyStop, PaidResourceAdmissionBlocked) as error:
        raise _Ended("spending_cap", str(error)) from None
    except Exception as error:
        if "website_scene_preparation_budget_exhausted" in str(error):
            raise _Ended("spending_cap", "job_cap") from None
        raise
    state["reserved"] = True
    state["reserved_usd"] = str(usd)


def _drop_reservation(state: dict[str, Any]) -> None:
    for key in ("binding_digest", "settlement", "settled", "reserved", "reserved_usd", "admission"):
        state.pop(key, None)


def _hold_covers(state: Mapping[str, Any], usd: Decimal) -> bool:
    """False when the amount about to be spent is more than the job's reservation holds."""
    held = state.get("reserved_usd")
    try:
        return held is None or usd <= Decimal(str(held))
    except ArithmeticError:
        return False


def _rehold(root: Path, state: dict[str, Any], h: Hooks) -> None:
    """The reservation is smaller than the purchase: settle it as never used, and reserve again at the new amount."""
    _settle(root, state, h, "refused")
    state["generation"] += 1
    _drop_reservation(state)
    state["binding_digest"] = _binding(state)
    _save(root, state)


class _Ended(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(kind)
        self.kind, self.detail = kind, detail


class _Held(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# --- cleaning up at the provider --------------------------------------------------------------------------------

def _remember(state: dict[str, Any], provider_id: str) -> None:
    """Every id this capture ever made at the provider, kept for deletion and for the withdrawal ledger."""
    ids = state.setdefault("provider_ids", [])
    if provider_id not in ids:
        ids.append(provider_id)


def _undeleted(state: Mapping[str, Any]) -> list[str]:
    """Every world and uploaded file this capture made at the provider and has not yet deleted."""
    deleted = state.get("deleted_ids") or []
    return [item for item in state.get("provider_ids") or [] if item not in deleted]


def _cleanup(state: dict[str, Any], client: Any, ids: list[str], *, cancel: bool) -> bool:
    """Cancel and delete the given worlds and uploaded files. True when none of them is left to delete.

    The caller names the ids: a failed attempt, a withdrawal or an end passes ``_undeleted(state)``; the quiet retry
    of an earlier attempt's leftovers passes only the ids that are not the live attempt's.
    """
    from .spaitial_client import SpaitialError
    done = True
    deleted = state.setdefault("deleted_ids", [])
    for provider_id in list(ids):
        if provider_id in deleted:
            continue
        try:
            if provider_id.startswith("req_"):
                if cancel:
                    try:
                        client.cancel(provider_id)
                    except SpaitialError as error:
                        if error.http_status not in (404, 409):
                            raise
                gone = bool(client.delete_world(provider_id))
            else:
                gone = bool(client.delete_file(provider_id))
        except SpaitialError as error:
            gone = error.http_status == 404
        if gone:
            deleted.append(provider_id)
        done = done and gone
    return done


def _retry_leftovers(root: Path, state: dict[str, Any], h: Hooks) -> None:
    """Provider copies of earlier attempts that could not be deleted yet: tried again, quietly, every pass."""
    current = {state.get("world_request_id"), state.get("file_id")}
    leftovers = [item for item in _undeleted(state) if item not in current]
    if leftovers:
        try:
            _cleanup(state, h.make_client(), leftovers, cancel=False)
        except Exception as error:  # noqa: BLE001
            logger.warning("website_simulation_leftover_cleanup_failed type=%s", type(error).__name__)
        else:
            _save(root, state)


def _fail_attempt(root: Path, state: dict[str, Any], h: Hooks, now: float, client: Any, *, outcome: str) -> None:
    """The attempt failed at the provider: settle (no credits), clean up, and wait for the next try or end."""
    from .job_retry_policy import refusal_retry_delay
    from .website_job_window import WEBSITE_JOB_WINDOW_MAX_SECONDS
    _settle(root, state, h, outcome)
    cleaned = _cleanup(state, client, _undeleted(state), cancel=False)
    delay = refusal_retry_delay(int(state.get("failure_retries") or 0))
    window_end = state["received_at_epoch"] + WEBSITE_JOB_WINDOW_MAX_SECONDS
    state["last_failure"] = {"attempt": state["attempt"], "at_epoch": int(now), "outcome": outcome,
                             "provider_cleaned": cleaned}
    if delay is None or now + delay > window_end:
        state["phase"], state["ended"] = "ended", "retries_spent"
    else:
        state["failure_retries"] = int(state.get("failure_retries") or 0) + 1
        state["phase"], state["next_attempt_at_epoch"] = "waiting_retry", int(now + delay)
        state["attempt"] += 1
        state["generation"] = 1
        _attempt_reset(state)
    _save(root, state)


def _wind_down(root: Path, state: dict[str, Any], h: Hooks, now: float) -> str:
    """A withdrawal: cancel, delete the world and the file, settle, remove local work. Retried until done."""
    if state.get("phase") == "withdrawn" and state.get("wound_down"):
        return "withdrawn"
    needs_client = bool(state.get("world_request_id") or state.get("file_id"))
    cleaned = True
    if needs_client:
        try:
            cleaned = _cleanup(state, h.make_client(), _undeleted(state), cancel=True)
        except Exception as error:  # noqa: BLE001 - the key may be gone; the ledger's deleter retries too
            logger.warning("website_simulation_withdrawal_cleanup_failed type=%s", type(error).__name__)
            cleaned = False
    if state.get("reserved") and not state.get("settled"):
        try:
            _settle(root, state, h, "cancelled" if state.get("world_request_id") else "refused")
        except Exception as error:  # noqa: BLE001 - settled by the next pass
            logger.warning("website_simulation_withdrawal_settle_failed type=%s", type(error).__name__)
    shutil.rmtree(Path(root).joinpath(*DIRECTORY) / WORK_DIRECTORY, ignore_errors=True)
    state["phase"] = "withdrawn"
    state["wound_down"] = bool(cleaned and (state.get("settled") or not state.get("reserved")))
    _save(root, state)
    return "withdrawn"


# --- the attempt ------------------------------------------------------------------------------------------------

def _work(root: Path) -> Path:
    path = Path(root).joinpath(*DIRECTORY) / WORK_DIRECTORY
    path.mkdir(parents=True, exist_ok=True, mode=0o750)
    return path


def _video(root: Path, h: Hooks) -> tuple[Path, str] | None:
    from .website_company_clip import clip_source
    source = (h.clip_source or clip_source)(root)
    if not source:
        return None
    path = Path(source["path"])
    digest = source.get("digest") or permission.sha256_file(path)
    return path, digest


def _start_attempt(root: Path, state: dict[str, Any], h: Hooks, now: float, config: Mapping[str, Any]) -> str:
    from .spaitial_capture_bundle import BundleError, build_capture_bundle
    from .website_job_spend_cap import per_job_cap_usd
    video = _video(root, h)
    if video is None:
        return "no_source"
    path, video_digest = video
    if state.get("bundle") is None:
        if h.needs_binaries and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            state["wait_until_epoch"] = int(now + 600)
            state["last_error"] = "ffmpeg_missing"
            _save(root, state)
            return "waiting"
        work = _work(root)
        build = h.build_bundle or build_capture_bundle
        try:
            info = build(path, work / "bundle.zip", workdir=work, max_frames=int(config["max_frames"]),
                         frames_per_second=float(config["frames_per_second"]))
        except BundleError as error:
            code = getattr(error, "code", None) or str(error)
            if code in _BUNDLE_UNUSABLE:
                raise _Ended("video_unusable", code) from None
            raise _outage(state, now, error) from None
        state["bundle"] = {key: info[key] for key in ("frame_count", "zip_sha256", "zip_bytes", "flags") if key in info}
        _save(root, state)
    bundle = state["bundle"]
    client = h.make_client()
    if state.get("quote") is None:
        credits = formula_credits(config, bundle["frame_count"])
        try:
            offered = client.quote(bundle["frame_count"])
        except Exception as error:  # noqa: BLE001
            raise _outage(state, now, error) from None
        required = offered.get("required_credits") if isinstance(offered, Mapping) else None
        if isinstance(required, int) and not isinstance(required, bool) and required > credits:
            credits = required
        state["quote"] = {"credits": credits, "usd": str(credits_usd(config, credits))}
    # The quote is fixed for the attempt: the reservation, the admission and the settlement all use this one, so
    # a retry after an upload or create failure cannot buy more than the job's hold covers.
    usd = Decimal(state["quote"]["usd"])
    if usd > per_job_cap_usd():
        raise _Ended("spending_cap", "quote_over_cap")
    if state.get("reserved") and "admission" in state and not _hold_covers(state, usd):
        _rehold(root, state, h)
    if "binding_digest" not in state:
        state["binding_digest"] = _binding(state)
    _save(root, state)
    if not state.get("reserved") or "admission" not in state:
        _reserve(root, state, h, usd, video_digest)
        _save(root, state)
    if not _hold_covers(state, usd):  # a reservation that did not cover the quote never reaches create_world
        raise _Wait()
    admission = _admit(state, h, usd)
    if not state.get("file_id"):
        try:
            state["file_id"] = client.upload_zip(_work(root) / "bundle.zip", frame_count=bundle["frame_count"])
            _remember(state, state["file_id"])
        except Exception as error:  # noqa: BLE001
            _after_provider_error(root, state, h, now, client, error)
        _save(root, state)
    if "idempotency_key" not in state:
        state["idempotency_key"] = _idempotency_key(state)
        state["create_intent"] = True
        _save(root, state)  # before the call: a crash replays the same key
    try:
        world = client.create_world(file_id=state["file_id"], title="Blueprint site " + state["capture_id"][-12:],
                                    idempotency_key=state["idempotency_key"], admission=admission)
    except Exception as error:  # noqa: BLE001
        _after_provider_error(root, state, h, now, client, error)
    state["world_request_id"] = world
    _remember(state, world)
    state["processing_started_at_epoch"] = int(now)
    state["phase"] = "processing"
    state["outage_failures"] = 0
    state.pop("wait_until_epoch", None)
    _save(root, state)
    return "created"


def _admit(state: Mapping[str, Any], h: Hooks, usd: Decimal) -> Mapping[str, Any]:
    """The stored admission, checked again before the paid call (also after a restart)."""
    from .paid_resource_admission import require_paid_resource_admission
    from .website_task_context import metered_admission
    admission = state.get("admission")
    if not isinstance(admission, Mapping):
        raise _Wait()
    check = h.admit or require_paid_resource_admission
    check(metered_admission(admission, job_id=None, provider=PROVIDER), resource_class=RESOURCE_CLASS,
          expected_schema_version="paid_lane_admission.v1", maximum_cost_usd=float(usd))
    return admission


def _after_provider_error(root: Path, state: dict[str, Any], h: Hooks, now: float, client: Any,
                          error: BaseException) -> None:
    kind = classify(error)
    if kind == "rejected":
        raise _Ended("rejected_input", getattr(error, "code", "")) from None
    raise _outage(state, now, error) from None


def _error_code(status: Mapping[str, Any]) -> str:
    error = status.get("error")
    if isinstance(error, Mapping):
        return str(error.get("code") or "")
    return str(error or "")


def _poll(root: Path, state: dict[str, Any], h: Hooks, now: float) -> str:
    from .spaitial_client import SpaitialError
    if now < state.get("wait_until_epoch", 0) or now - state.get("last_poll_at_epoch", 0) < POLL_GAP_SECONDS:
        return "waiting"
    client = h.make_client()
    state["last_poll_at_epoch"] = int(now)
    try:
        status = client.status(state["world_request_id"])
    except SpaitialError as error:
        if error.http_status == 404:
            _fail_attempt(root, state, h, now, client, outcome="failed")
            return "failed"
        raise _outage(state, now, error) from None
    state["outage_failures"] = 0
    state.pop("wait_until_epoch", None)
    name = str(status.get("status") or "").upper()
    state["provider_status"] = name
    if name == "COMPLETED":
        credits = int((state.get("quote") or {}).get("credits") or 0)
        _settle(root, state, h, "completed", credits=credits)
        state["phase"] = "exporting"
        state["exports"] = {}
        _save(root, state)
        return "completed"
    if name in ("FAILED", "CANCELLED"):
        code = _error_code(status)
        if name == "FAILED" and code == "SCENE_TOO_LARGE":
            _settle(root, state, h, "failed")
            _cleanup(state, client, _undeleted(state), cancel=False)
            raise _Ended("scene_too_large", code)
        if name == "FAILED" and code == "INVALID_INPUT":
            _settle(root, state, h, "failed")
            _cleanup(state, client, _undeleted(state), cancel=False)
            raise _Ended("rejected_input", code)
        _fail_attempt(root, state, h, now, client, outcome="cancelled" if name == "CANCELLED" else "failed")
        return "failed"
    started = state.get("processing_started_at_epoch") or now
    if now - started > PROCESSING_DEADLINE_SECONDS:
        try:
            cancelled = client.cancel(state["world_request_id"])
        except SpaitialError as error:
            raise _outage(state, now, error) from None
        if cancelled:
            _fail_attempt(root, state, h, now, client, outcome="cancelled")
            return "deadline"
    after = status.get("retry_after")
    if isinstance(after, (int, float)) and not isinstance(after, bool) and after > 0:
        state["wait_until_epoch"] = int(now + min(after, 3600))
    _save(root, state)
    return "processing"


def _exports(root: Path, state: dict[str, Any], h: Hooks, config: Mapping[str, Any], now: float) -> str:
    """Request, then download, each export and artifact; each across ticks. True progress is saved each time."""
    from .spaitial_client import SpaitialError
    client = h.make_client()
    world = state["world_request_id"]
    work = _work(root)
    exports = state.setdefault("exports", {})
    artifacts = state.setdefault("artifacts", {})
    try:
        for kind in config["exports"]:
            entry = exports.get(kind) or {}
            if entry.get("state") in ("downloaded", "dropped"):
                continue
            if client.request_export(world, kind) == "building":
                exports[kind] = {"state": "building"}
                _save(root, state)
                continue
            target = work / f"export_{kind}.zip"
            try:
                client.download_export(world, kind, target, max_bytes=EXPORT_MAX_BYTES)
                exports[kind] = {"state": "downloaded", "path": target.name}
            except SpaitialError as error:
                if error.code != "spaitial_download_too_large":
                    raise
                target.unlink(missing_ok=True)
                if kind in ("isaac-usd", "urdf"):
                    exports[kind] = {"state": "dropped"}
                else:
                    raise _Ended("scene_too_large", kind) from None
            _save(root, state)
        for name in config["simulation_artifacts"]:
            entry = artifacts.get(name) or {}
            if entry.get("state") in ("downloaded", "too_large"):
                continue
            target = work / f"artifact_{name}"
            limit = SCENE_MAX_BYTES if name == "scene" else JSON_ARTIFACT_MAX_BYTES
            try:
                client.download_simulation_artifact(world, name, target, max_bytes=limit)
                artifacts[name] = {"state": "downloaded", "path": target.name}
            except SpaitialError as error:
                if error.code != "spaitial_download_too_large":
                    raise
                target.unlink(missing_ok=True)
                if name != "scene":
                    raise _Ended("scene_too_large", name) from None
                artifacts[name] = {"state": "too_large"}
            _save(root, state)
    except SpaitialError as error:
        raise _outage(state, now, error) from None
    if all((exports.get(kind) or {}).get("state") in ("downloaded", "dropped") for kind in config["exports"]):
        state["phase"] = "packaging"
        _save(root, state)
        return "exported"
    return "exporting"


def _json_file(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size > package.MAX_JSON_BYTES:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _package(root: Path, state: dict[str, Any], h: Hooks, now: float, basis: Mapping[str, Any]) -> str:
    work = _work(root)
    if any(entry.get("state") == "downloaded" and not (work / entry["path"]).is_file()
           for entry in (state.get("exports") or {}).values()):
        return _restart_exports(root, state)
    context = _context(root) or {}
    exports = {kind: (work / entry["path"] if entry.get("state") == "downloaded" else None)
               for kind, entry in state["exports"].items()}
    scene = (state.get("artifacts") or {}).get("scene") or {}
    scene_path = work / scene["path"] if scene.get("state") == "downloaded" else None
    try:
        built = package.build_package(
            work=work, output=work / "simulation.zip", exports=exports,
            properties=_json_file(work / "artifact_properties"), curation=_json_file(work / "artifact_curation"),
            success_criteria=context.get("success_criteria"), task_family=context.get("task_family"),
            bundle_flags=(state.get("bundle") or {}).get("flags") or [], scene_glb=scene_path,
            viewer_too_large=scene.get("state") == "too_large", literals=package.scan_literals(root))
    except package.SceneTooLarge:
        raise _Ended("scene_too_large", "package") from None
    except package.PackageRefused as error:
        raise _Ended("package_refused", (error.reason + " " + error.detail).strip()) from None
    state["package"] = {"digest": built.digest, "size_bytes": built.size_bytes, "flags": built.flags,
                        "files": built.files}
    state["phase"] = "publishing"
    _save(root, state)
    return "packaged"


def _restart_exports(root: Path, state: dict[str, Any]) -> str:
    """The exports are gone from disk (the work directory is removed after a publish): fetch them again.

    The world still exists at SpAItial until a withdrawal, so ``exporting`` asks for and downloads each export again.
    """
    state["phase"] = "exporting"
    state["exports"] = {}
    state["artifacts"] = {}
    state.pop("package", None)
    state.pop("wait_until_epoch", None)
    _save(root, state)
    return "re-exporting"


def _kept_package(root: Path) -> package.BuiltPackage | None:
    """The package (and 3D view) kept in the simulation store, when both are still the bytes the manifest records."""
    directory = root.joinpath(*package.store.DIRECTORY)
    manifest = permission.read_json(directory / package.store.MANIFEST_FILE)
    info = manifest.get("package") if isinstance(manifest, Mapping) else None
    kept = directory / package.store.PACKAGE_FILE
    if not isinstance(info, Mapping) or kept.is_symlink() or not kept.is_file():
        return None
    if permission.sha256_file(kept) != info.get("digest") or not isinstance(info.get("files"), list):
        return None
    viewer = manifest.get("viewer") if isinstance(manifest.get("viewer"), Mapping) else None
    viewer_path = directory / package.store.VIEWER_FILE
    if viewer is not None and (viewer_path.is_symlink() or not viewer_path.is_file()
                               or permission.sha256_file(viewer_path) != viewer.get("digest")):
        return None
    return package.BuiltPackage(path=kept, digest=info["digest"], size_bytes=int(info["size_bytes"]),
                                files=list(info["files"]), flags=list(info.get("flags") or []),
                                viewer=dict(viewer) if viewer is not None else None,
                                viewer_path=viewer_path if viewer is not None else None)


def _publish(root: Path, state: dict[str, Any], h: Hooks, now: float, basis: Mapping[str, Any]) -> str:
    work = _work(root)
    built_path = work / "simulation.zip"
    if not built_path.is_file():
        # A basis that comes back after a take-back republishes the package the store kept; with none kept, the
        # exports are fetched again. (Packaging from files that are gone would never finish.)
        kept = _kept_package(root)
        if kept is None:
            return _restart_exports(root, state)
        return _publish_built(root, state, h, now, basis, kept)
    scene = (state.get("artifacts") or {}).get("scene") or {}
    viewer = work / scene["path"] if scene.get("state") == "downloaded" else None
    info = state["package"]
    viewer_info = None
    if viewer is not None and viewer.is_file() and viewer.stat().st_size <= package.MAX_VIEWER_BYTES and (
            "viewer_too_large" not in info["flags"]):
        viewer_info = {"format": "glb", "content_type": package.store.VIEWER_CONTENT_TYPE,
                       "digest": permission.sha256_file(viewer), "size_bytes": viewer.stat().st_size}
    else:
        viewer = None
    built = package.BuiltPackage(path=built_path, digest=info["digest"], size_bytes=info["size_bytes"],
                                 files=info["files"],
                                 flags=info["flags"], viewer=viewer_info, viewer_path=viewer)
    return _publish_built(root, state, h, now, basis, built)


def _publish_built(root: Path, state: dict[str, Any], h: Hooks, now: float, basis: Mapping[str, Any],
                   built: package.BuiltPackage) -> str:
    work = _work(root)
    result = package.publish(root, built, world_request_id=state["world_request_id"], basis=basis, now=h.now,
                             archive=h.archive, archive_view=h.archive_view, retract=h.retract, deliver=h.deliver)
    status = result["status"]
    if status in ("published", "current"):
        state["phase"] = "published"
        state["published"] = {"simulation_revision": result.get("simulation_revision"),
                              "simulation_digest": result.get("simulation_digest"), "at_epoch": int(now)}
        _save(root, state)
        shutil.rmtree(work, ignore_errors=True)
    elif status == "refused":
        state["publish_refused"] = result.get("reason")
        _save(root, state)
    return status


# --- one pass ---------------------------------------------------------------------------------------------------

def advance(root: Path, hooks: Hooks | None = None) -> str:
    """One step for one capture. Returns a short status word; never raises for a provider or WebApp fault."""
    from .website_capture_store import capture_withdrawn
    from .website_simulation_request import read_request
    h = hooks or Hooks()
    root = Path(root)
    request = read_request(root)
    if request is None:
        return "no_request"
    state = read_state(root)
    now = h.now()
    if capture_withdrawn(root):
        return _wind_down(root, state, h, now) if state else "withdrawn"
    if state is None:
        state = _new_state(root, request)
    elif state.get("request_digest") != request["request_digest"]:
        return "request_changed"
    phase = state["phase"]
    if phase == "withdrawn":
        return "withdrawn"
    if phase == "ended":
        return "ended"
    try:
        _finish_pending_settlement(root, state, h)
        _retry_leftovers(root, state, h)
        return _step(root, state, h, now)
    except _Ended as ended:
        return _end(root, state, h, ended)
    except _Held as held:
        state["held"] = held.reason
        _save(root, state)
        return "held"
    except _Wait:
        _save(root, state)
        return "waiting"
    except Exception as error:  # noqa: BLE001 - one capture never stops a pass; the next pass retries
        logger.warning("website_simulation_failed capture=%s type=%s", root.name, type(error).__name__)
        state["last_error"] = type(error).__name__
        try:
            _save(root, state)
        except OSError:
            pass
        return "failed"


def _finish_pending_settlement(root: Path, state: dict[str, Any], h: Hooks) -> None:
    if state.get("settlement") and not state.get("settled"):
        _settle(root, state, h, state["settlement"]["outcome"])


def _end(root: Path, state: dict[str, Any], h: Hooks, ended: _Ended) -> str:
    """A terminal end: the reservation settled, the provider's copies deleted, the reason kept."""
    now = h.now()
    try:
        if state.get("reserved") and not state.get("settled"):
            _settle(root, state, h, "failed" if state.get("world_request_id") else "refused")
        if state.get("world_request_id") or state.get("file_id"):
            _cleanup(state, h.make_client(), _undeleted(state), cancel=True)
    except Exception as error:  # noqa: BLE001 - the ledger's deleter and the next pass retry these
        logger.warning("website_simulation_end_cleanup_failed type=%s", type(error).__name__)
    state.update({"phase": "ended", "ended": ended.kind, "ended_detail": ended.detail, "ended_at_epoch": int(now)})
    _save(root, state)
    shutil.rmtree(Path(root).joinpath(*DIRECTORY) / WORK_DIRECTORY, ignore_errors=True)
    return "ended_" + ended.kind


def _step(root: Path, state: dict[str, Any], h: Hooks, now: float) -> str:
    config = load_config(h.config_path)
    context = _context(root)
    phase = state["phase"]
    if phase == "published":
        return _keep_published(root, state, h, now)
    held = config_hold(config, context) or (None if _api_key_present(h) else "api_key_missing")
    reason, basis = (None, None)
    if held is None:
        reason, basis = rights_hold(root, h, now)
        held = reason
    if held is not None:
        # No world yet: a held gate always holds, whatever the upload or the create intent say. The upload is free;
        # only create_world spends, and it must not run while a gate holds. A file left behind stays in
        # provider_ids; withdrawal and _end delete it.
        if state.get("world_request_id") is None:
            state["held"] = held
            _save(root, state)
            return "held"
        if held == "withdrawn":
            return _wind_down(root, state, h, now)
        # A world exists at the provider: it carries on (processing, polling, exports); the run holds only at
        # packaging and publishing.
        if phase in ("publishing", "packaging"):
            state["held"] = held
            _save(root, state)
            return "held"
    state.pop("held", None)
    if basis is None:
        basis = permission.decided_basis(permission.read_check(root)) or {}
    if now < state.get("wait_until_epoch", 0):
        return "waiting"
    if phase in ("start", "waiting_retry"):
        if now < state.get("next_attempt_at_epoch", 0):
            return "waiting"
        state["phase"] = "start"
        result = _start_attempt(root, state, h, now, config or {})
        _save(root, state)
        return result
    if phase == "processing":
        return _poll(root, state, h, now)
    if phase == "exporting":
        return _exports(root, state, h, config or {}, now)
    if phase == "packaging":
        return _package(root, state, h, now, basis)
    if phase == "publishing":
        return _publish(root, state, h, now, basis)
    return "unknown_phase"


def _keep_published(root: Path, state: dict[str, Any], h: Hooks, now: float) -> str:
    """A published simulation keeps its basis or is taken back (hidden from companies); retried if it fails."""
    manifest = permission.read_json(root.joinpath(*package.store.DIRECTORY) / package.store.MANIFEST_FILE)

    def holds() -> bool:
        return permission.basis_still_holds(root, root.name, manifest, now)
    kept = package.keep_or_take_back(root, basis_holds=holds, retract=h.retract)
    if kept == "taken_back":
        state["phase"] = "publishing"
        state.pop("published", None)
        _save(root, state)
    return "published" if kept != "taken_back" else "taken_back"


# --- the status the WebApp reads --------------------------------------------------------------------------------

_ENDED_STATUS = {
    "video_unusable": ("permanent_invalid", VIDEO_UNUSABLE, "insufficient_evidence", "missing_evidence"),
    "rejected_input": ("permanent_invalid", REJECTED_INPUT, "insufficient_evidence", "missing_evidence"),
    "scene_too_large": ("out_of_scope", SCENE_TOO_LARGE, "insufficient_evidence", "missing_evidence"),
    "spending_cap": ("budget_exhausted", SPENDING_CAP_REACHED, "processing_failure", "execution_failure"),
    "retries_spent": ("retry_exhausted", RETRIES_SPENT, "processing_failure", "execution_failure"),
    "package_refused": ("permanent_invalid", NOT_POSSIBLE, "processing_failure", "execution_failure"),
}


def _evidence(request: Mapping[str, Any], reason: str, extra: Any = None) -> str:
    return canonical_digest({"lane": LANE, "request_digest": request["request_digest"], "reason": reason, "extra": extra})


def status_for(root: Path, request: Mapping[str, Any]) -> tuple[str, str | None, dict[str, Any] | None]:
    """``(state, terminal_reason, outcome)`` for a capture whose simulation was requested, from its state file."""
    state = read_state(root)
    if state is None:
        return "preparing", None, None
    phase = state.get("phase")
    if phase == "published":
        return "handed_off", None, None
    if phase == "ended":
        terminal, reason, category, basis = _ENDED_STATUS.get(state.get("ended"),
                                                              ("permanent_invalid", NOT_POSSIBLE, "processing_failure",
                                                               "execution_failure"))
        return "failed_terminal", terminal, {"category": category, "reason": reason, "basis": basis, "robot_id": None,
                                              "evidence_digest": _evidence(request, reason)}
    if state.get("held"):
        return "awaiting_inputs", None, {"category": "held", "reason": NOT_CLEARED, "basis": "simulation_not_available",
                                         "robot_id": None, "evidence_digest": _evidence(request, NOT_CLEARED)}
    failing = phase == "waiting_retry" or int(state.get("outage_failures") or 0) >= OUTAGE_VISIBLE_AFTER
    if failing:
        return "failed_retryable", None, {"category": "processing_failure", "reason": PROVIDER_FAILED,
                                           "basis": "execution_failure", "robot_id": None,
                                           "evidence_digest": _evidence(request, PROVIDER_FAILED,
                                                                         [state.get("attempt"), phase])}
    return "preparing", None, None


def progress_key(root: Path) -> str | None:
    """What a delivered status wake-up covers beyond the ledger: the simulation's own visible state."""
    state = read_state(root)
    if state is None:
        return None
    return canonical_digest({"phase": state.get("phase"), "held": state.get("held"), "ended": state.get("ended"),
                             "attempt": state.get("attempt"), "failing": int(state.get("outage_failures") or 0) >= OUTAGE_VISIBLE_AFTER})


# --- the tick ---------------------------------------------------------------------------------------------------

def capture_roots(storage_root: Path) -> list[Path]:
    """Every capture with a recorded simulation request."""
    from .website_simulation_request import DIRECTORY as REQUEST_DIRECTORY
    from .website_simulation_request import MARK_FILE
    return sorted(path.parents[len(REQUEST_DIRECTORY)] for path in
                  Path(storage_root).glob("*/scenes/site-*/captures/*/" + "/".join(REQUEST_DIRECTORY) + "/" + MARK_FILE))


def tick(storage_root: Path, *, stop_reason: Callable[[], str | None] | None = None, hooks: Hooks | None = None,
         budget_seconds: float = 3000.0, clock: Callable[[], float] = time.monotonic) -> dict[str, int]:
    """One pass over every capture with a request; counts of each outcome. Stops for a hold or a quiesce."""
    counts: dict[str, int] = {}
    started = clock()
    roots = capture_roots(storage_root)
    for index, capture in enumerate(roots):
        reason = stop_reason() if stop_reason is not None else None
        if reason or clock() - started >= budget_seconds:
            counts["deferred"] = len(roots) - index
            counts["stopped_" + (reason or "time_budget")] = 1
            break
        status = advance(capture, hooks)
        counts[status] = counts.get(status, 0) + 1
    return counts

