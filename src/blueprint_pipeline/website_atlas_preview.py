"""Automatic, consented Atlas previews of website uploads, beside the main preparation.

ADP-040 / Day 28; owner decisions D1-D6 of 2026-10-22. Intake only records a job
(``enqueue_preview``, which never raises); this worker alone calls Atlas, on its
own timer, so a slow provider never holds the shared upload listener and the
existing preparation is unchanged. ``BLUEPRINT_WEBSITE_ATLAS_ROUTING``, read by
intake, selects uploads: ``off`` (the default, and any unreadable value),
``allowlist`` (walkthroughs named in ``BLUEPRINT_WEBSITE_ATLAS_CAPTURE_IDS_JSON``)
or ``consented`` (every walkthrough). The WebApp grant derived from that upload's
own consent still gates every paid call.

Each tick moves a job at most one bounded step and leaves it in one plain state:
processing, ready, needs_input, failed or withdrawn. A finished preview is
archived privately under a key named for its capture, so withdrawal deletion
finds it after the workspace is retired; then every Atlas asset the job uploaded
or received is deleted at World Labs, and the WebApp is told each state. A
withdrawal, re-checked before every paid stage, stops the job, archives nothing
and deletes its Atlas assets.

A failed step is retried on a timer until the job ends (``job_retry_policy``):
an outage until the job's seven-day deadline; any other refusal, a defect or a
step killed before it returned on the bounded refusal schedule. A money refusal
waits as ``needs_input`` with its own code, re-asked every
``AUTHORITY_RECHECK_SECONDS`` until the job expires, as a missing grant does.
Only a privacy or rights refusal fails at once. A wall is read by its type
(``hard_stops``) and then by its code's words, and a typed one stays parked on
its wall (``WALL``), never reopened as a stop on no wall. A deterministic refusal
(``deterministic_refusal``: the same inputs and code repeat it) gets no timed
schedule: it waits as ``needs_input`` and its step runs again only once a
release decides that step differently. One that only a new capture clears
(``_NEEDS_NEW_CAPTURE``: a room mesh that lies on none of its splat, 2026-11-24)
ends at once as ``needs_input`` instead, and the website asks the site for a
new video; one an earlier release left waiting ends so at its next check. A job
parked for input on no wall (``_reopen_parked``) is reopened by the clock on the
same refusal schedule, a new release bringing the next reopen forward, six
reopens for each stop it parks on (18 at most in all); then its stop is its end (2026-11-24: only deploys reopened it,
while its preparation waited seven days). A retry re-asks every gate; it never
bypasses one. No operator command or deploy is needed for a retry;
``retry_failed_job`` reopens a job that has already ended.
"""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import faulthandler
import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .atlas_preparation_job_control import (
    REOPEN_MARGIN_SECONDS, STEP_IN_FLIGHT, _NEEDS_TASK_INPUT, _WITHDRAWN, _Withdrawn, PreparationJobBusy, _transition,
    WALL, _reason, _NEEDS_NEW_CAPTURE, admission_refusal_code, parked_without_wall as _parked_without_wall,
    preparation_job_lock as preparation_job_lock, retry_preparation_job as retry_preparation_job,
)
from .common import write_json
from .decision_evidence_contracts import cross_runtime_canonical_digest
from .deterministic_refusal import find as find_deterministic_refusal, unchanged as deterministic_unchanged
from .file_digest_cache import SIDECAR as DIGEST_CACHE_FILE, file_digest_cache
from .job_retry_policy import (
    MONEY, PRIVACY_RIGHTS, REFUSAL_RETRY_DELAYS_SECONDS, hard_stop_kind, outage_retry_delay, refusal_retry_delay,
    release_switching)
from .website_atlas_preview_store import (
    ARTIFACT_KIND, JOB_FILE, LOCK_FILE, MAXIMUM_JOB_SECONDS, SCHEMA, SHIPPED_RESULT_FILE, TERMINAL,
    bundle_filename, capture_name_matches_request, capture_withdrawn as _withdrawn,
    read_job as _read)

logger = logging.getLogger(__name__)

ROUTING_ENV = "BLUEPRINT_WEBSITE_ATLAS_ROUTING"
ALLOWLIST_ENV = "BLUEPRINT_WEBSITE_ATLAS_CAPTURE_IDS_JSON"
ROUTING_MODES = ("off", "allowlist", "consented")
PREVIEW_SCHEMA = "website_atlas_preview.v1"
#: Automatic refusal retries in a job's whole life, across streaks that forward
#: progress ended, so refusals alternating with progress cannot retry without bound.
MAXIMUM_REFUSAL_RETRIES = 2 * len(REFUSAL_RETRY_DELAYS_SECONDS)
MAXIMUM_CLEANUP_ATTEMPTS = 12
AUTHORITY_RECHECK_SECONDS = 1800
#: While a pass advances jobs, the tick command steps those jobs again at once,
#: for at most this long, instead of idling until the timer's next tick.
CONTINUE_SECONDS_ENV = "BLUEPRINT_WEBSITE_ATLAS_PREVIEW_CONTINUE_SECONDS"
DEFAULT_CONTINUE_SECONDS = 480
MAXIMUM_CONTINUE_SECONDS = 3600
#: The unit's ``TimeoutStartSec`` (deploy/systemd/blueprint-website-atlas-preview.service; a test pins them equal).
UNIT_TIMEOUT_SECONDS = 2 * 3600
#: The longest one paid stage runs once started (one bought editor round is about 16 minutes,
#: ``atlas_background_automation``), and the longest the work after a step's last paid stage runs, with margin.
#: A step can hold several paid stages; the tick's ``checkpoint`` runs before each one, so this bounds what can
#: still be running when the start budget below is spent, however many rounds a step has.
LONGEST_STEP_SECONDS = 20 * 60
#: What the unit runs after the Atlas passes, each at its own bound (a test pins them): the company clip pass
#: (its budget and one encode) and the company simulation pass (its budget and one build). The unit runs the
#: same two passes before the Atlas passes too (``main``), so a new job's video waits behind no paid step.
LATER_PASSES_SECONDS = 900 + 900 + 600 + 900
#: A tick starts no job step, and no paid stage inside a step, after this long from the unit's start, so what it
#: starts and the passes after it end inside the unit's limit: a tick the limit killed mid-step left a paid
#: edit's receipt ``submitting`` (2026-11-16, 16:23). The passes run first count against it, so the unit still
#: ends in time: they leave the tick less, or (past this budget) no step at all.
STEP_START_BUDGET_SECONDS = UNIT_TIMEOUT_SECONDS - LONGEST_STEP_SECONDS - LATER_PASSES_SECONDS
#: A step still running this long after the unit's start has outrun the plan above, with every other job waiting
#: behind it (2026-11-24, 11:41: one job's scale review, slowed at the batch slice's memory bound, held the tick
#: two hours until the unit's limit killed it). The tick ends it here (``_ended_if_still_running``), as that
#: limit would, 55 minutes sooner, and names where it stood.
STEP_END_SECONDS = STEP_START_BUDGET_SECONDS + LONGEST_STEP_SECONDS
#: The running tick's clock and the moment past which no paid stage starts (``tick`` sets it).
_PAID_STAGE_DEADLINE: contextvars.ContextVar[tuple[Callable[[], float], float] | None] = contextvars.ContextVar(
    "website_atlas_preview_paid_stage_deadline", default=None)


class _TickBudgetSpent(BaseException):
    """A paid stage would start past the tick's budget: the step ends before buying it, unchanged, and a later tick
    resumes it from its receipts. A ``BaseException`` so that no stage's own ``except Exception`` turns it into a
    refusal; only ``_step`` catches it."""


#: Checkpoints that buy nothing after them (the archive's completion, a correction's source check before its
#: publish): never stopped by the budget, so finished work is always recorded.
_UNPAID_CHECKPOINTS = frozenset({"archive_complete", "target_correction_current_source"})
TRIGGER_UNIT = "blueprint-website-atlas-preview.timer"
#: The operator door's hold on the timer (its ConditionPathExists guard).
HOLD_RECORD = Path("/var/lib/blueprint-operator-door/requests/holds") / f"{TRIGGER_UNIT}.json"
RELEASE_ENV = "BLUEPRINT_TASK_EVALUATION_CONTROL_PLANE_REPO"
# A job waiting on an admission, a budget or a provider gains nothing from an
# immediate pass; the timer polls it.
_WAITING_STAGES = frozenset({"paid_admission_wait", "capacity_wait"})
_WAITING_SUBMISSIONS = frozenset({"submitting", "submitted", "capacity_wait"})

# Refusals an owner or operator can lift: re-checked, not final, until the job expires.
_AWAITING_AUTHORITY = frozenset({
    "website_atlas_source_consent_required", "website_atlas_consent_expired",
    "provider_terms_not_configured_or_changed", "website_atlas_planner_consent_required",
    "website_atlas_runtime_policy_required", "website_atlas_authorization_invalid", "task_brief_missing",
    "website_atlas_api_key_missing", "website_atlas_api_base_url_missing",
    "website_atlas_provider_retention_decision_required", "atlas_runtime_price_review_expired",
    # The site names its job (or the website drafts the sentence from the footage): re-checked
    # with the website's current context until the job's own deadline.
    "website_task_not_named",
    # The WebApp's own configuration states (stress round 2, 2026-11-24), once sent as the consent and
    # brief codes: Blueprint repairs them, never the site, so they wait here, rechecked, and the word
    # "consent" never makes one read as the site's privacy wall.
    "website_atlas_consent_unconfigured", "website_scene_grant_policy_unconfigured",
    # The WebApp's noncreating configuration read refuses to summarise a job's preparation ledger past its
    # own bound (128 rows, then 200 KB: ``websitePreparationAccounting.ts``). A resumed step reads it every
    # time and a row is never removed, so the same job repeats it until the WebApp's bound changes; it was
    # unclassified, took the refusal schedule, ended failed and was reopened six times for nothing. It is
    # the WebApp's limit, never money (each reservation is still judged on its own, against the $40), and
    # a WebApp release lifts it with no Pipeline deploy: rechecked here until then or the deadline.
    "website_atlas_reservation_summary_too_large", "website_atlas_accounting_response_too_large"})
# A planner abstention can be re-examined after a source-review fix. It is not proof that the recording must be
# replaced. It, the other stops waiting on the site's input (``_NEEDS_TASK_INPUT``) and the withdrawal codes
# (``_WITHDRAWN``) live in ``atlas_preparation_job_control``, which the preparation's own readers import too.


def routing_mode() -> str:
    mode = os.getenv(ROUTING_ENV, "").strip() or "off"
    if mode not in ROUTING_MODES:
        logger.warning("website_atlas_routing_invalid; routing off")
        return "off"
    return mode


def routed(capture_id: str) -> bool:
    """Whether intake hands this walkthrough to the worker; an unreadable setting routes none."""
    mode = routing_mode()
    if mode != "allowlist":
        return mode == "consented"
    try:
        values = json.loads(os.getenv(ALLOWLIST_ENV, "[]"))
    except ValueError:
        values = None
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        logger.warning("website_atlas_allowlist_invalid; routing none")
        return False
    return capture_id in values


def enqueue_preview(*, descriptor: Any, capture_root: Path, pipeline_dir: Path,
                    source_video: Callable[[], Path | None]) -> dict[str, Any] | None:
    """Record one job for a routed walkthrough; never raises into intake or holds its work.

    ``source_video`` resolves the raw video only once the upload is routed, so an
    unrouted upload is never read or downloaded for this.
    """
    try:
        request_id = str(descriptor.site_submission_id or descriptor.metadata.get("site_submission_id") or "")
        capture_id, scene_id = descriptor.capture_id, descriptor.scene_id
        if (not capture_name_matches_request(request_id, capture_id) or scene_id != f"site-{request_id}"
                or not routed(capture_id)):
            return None
        root = Path(capture_root).resolve()
        if (root.name != capture_id or root.parent.parent.name != scene_id
                or Path(pipeline_dir).resolve() != root / "pipeline"):
            return None
        path = Path(pipeline_dir) / "atlas" / JOB_FILE
        if path.is_file():
            job = _read(path)
            return job if (job.get("request_id"), job.get("scene_id"), job.get("capture_id")) == (
                request_id, scene_id, capture_id) else None
        if _withdrawn(root):
            return None
        resolved = source_video()
        source = None if resolved is None else Path(resolved).resolve()
        usable = source is not None and source.is_file() and source.is_relative_to(root)
        now = int(time.time())
        job = {"schema_version": SCHEMA, "request_id": request_id, "scene_id": scene_id, "capture_id": capture_id,
               "source_video": str(source.relative_to(root)) if usable else None, "routing_mode": routing_mode(),
               "enqueued_at_epoch": now, "state": "processing" if usable else "failed",
               "reason": None if usable else "atlas_preview_source_video_unavailable", "stage": "queued",
               "revision": 1, "revised_at_epoch": now, "updated_at_epoch": now, "next_attempt_at_epoch": now,
               "retry_at_epoch": None,
               "transient_failures": 0, "archive": None, "provider_cleanup": None, "delivered_revision": 0,
               "delivery_attempts": 0, "delivery_next_at_epoch": 0}
        path.parent.mkdir(parents=True, exist_ok=True)
        # Withdrawal deletion holds this same lock, so it exists before any job does.
        (path.parent / LOCK_FILE).touch()
        write_json(path, job)
        return job
    except Exception:  # noqa: BLE001 - the preview is optional; intake continues without it
        logger.warning("website_atlas_preview_enqueue_failed", exc_info=True)
        return None


#: The owner confirmed or edited the task while a step ran: what it reserved
#: against the old task context is refused, and the next tick reloads the current one.
_TASK_CONTEXT_CHANGED = frozenset({"website_scene_sponsorship_binding_invalid"})


def _release_switching(error: BaseException) -> bool:
    """A ``<stage>_release_not_admitted:<blockers>`` refusal whose every blocker is a release switching
    (``job_retry_policy.release_switching``; 2026-11-16, 19:13: it cost a job a refusal retry and a three-hour
    wait). The job only waits as for an outage (2 min, doubling to 1 h, never past its deadline), with no
    refusal counted, since the next tick runs on the new release."""
    return release_switching(str(error))


def _outage(error: BaseException) -> bool:
    """A provider 429 or 5xx, a provider's refusal of Blueprint's own key or account (401, 402, 403:
    ``job_retry_policy.provider_account_refused``, paged once by ``preparation_fault_alert``), a changed task
    context, a release switching (``_release_switching``), or a transport or OS error (timeouts included). A provider
    SDK's own error (OpenAI's ``RateLimitError`` for ``insufficient_quota`` on 2026-11-23) is read by the rule the
    preparation retry uses too (``job_retry_policy.provider_error_waits``)."""
    from .job_retry_policy import PROVIDER_ACCOUNT_STATUSES, provider_account_refused, provider_error_waits
    if provider_error_waits(error):
        return True
    status = getattr(error, "status", None)
    if isinstance(status, int):
        return status == 429 or status >= 500 or status in PROVIDER_ACCOUNT_STATUSES
    if isinstance(error, ValueError):
        return (_reason(error) in _TASK_CONTEXT_CHANGED or _release_switching(error)
                or provider_account_refused(_reason(error)) or provider_account_refused(str(error))
                or re.match(r"(?:website_control_|owned_capture_atlas_control_)[a-z-]+_http_(429|5\d\d)\b", str(error)) is not None)
    return isinstance(error, OSError)


def _by_deadline(job: Mapping[str, Any], at: int) -> int:
    """Never later than the job's deadline, so the expiry check ends a waiting job on time."""
    return min(at, job["enqueued_at_epoch"] + MAXIMUM_JOB_SECONDS)


def _outage_retry(job: Mapping[str, Any], current: int, code: str, detail: Mapping[str, Any]) -> dict[str, Any]:
    failures = job.get("transient_failures", 0) + 1
    job = dict(job)
    streak = job.get("refusal_retries")
    if code == job.get("last_refusal_reason") and isinstance(streak, int) and streak > 0:
        # The same code's refusal streak was this outage read as a refusal (a provider SDK's 429 or "no credit"
        # before 2026-11-23): the retries it took are given back, so it never ends the job early.
        total = job.get("refusal_retries_total")
        job.update(refusal_retries=0,
                   refusal_retries_total=max(0, total - streak) if isinstance(total, int) else total)
        job.pop("last_refusal_reason")
    return {**job, "transient_failures": failures, "last_transient_reason": code, **detail,
            "next_attempt_at_epoch": _by_deadline(job, current + outage_retry_delay(failures))}


def _refusal_retry(job: Mapping[str, Any], current: int, code: str, detail: Mapping[str, Any]) -> dict[str, Any]:
    """The bounded schedule; once spent (or the job's lifetime allowance is), the refusal ends the job."""
    done, total = job.get("refusal_retries", 0), job.get("refusal_retries_total", 0)
    delay = (refusal_retry_delay(done) if isinstance(total, int) and 0 <= total < MAXIMUM_REFUSAL_RETRIES
             else None)
    if delay is None:
        return _transition(job, current, "failed", code, **detail)
    return {**job, "refusal_retries": done + 1, "refusal_retries_total": total + 1, "last_refusal_reason": code,
            **detail, "next_attempt_at_epoch": _by_deadline(job, current + delay)}


def _interrupted(job: dict[str, Any], current: int) -> dict[str, Any]:
    """A step whose process died before it returned (a memory kill, a restart): an unclassified refusal."""
    mark = job.pop(STEP_IN_FLIGHT)
    if job["state"] in TERMINAL and not job.get("retry_at_epoch"):
        return job
    mark = mark if isinstance(mark, dict) else {}
    logger.warning("website_atlas_preview_step_interrupted capture=%s stage=%s", job.get("capture_id"),
                   mark.get("stage"))
    detail = {"last_error": {"type": "step_interrupted", "message": f"a step at stage {mark.get('stage')} "
                             f"started at {mark.get('since_epoch')} never returned"}}
    return _refusal_retry(job, current, "atlas_preview_step_interrupted", detail)


def _answered(job: Mapping[str, Any], stage: Any) -> dict[str, Any]:
    """Counters after a step returned: an outage streak ends; a refusal streak ends only at a new stage."""
    fields: dict[str, Any] = {"transient_failures": 0}
    if job.get("refusal_retries") and stage != job.get("stage"):
        fields["refusal_retries"] = 0
    return fields


def _wall_kind(*kinds: str | None) -> str | None:
    """The wall a stop is read as from its type and its words: privacy and rights first, as ``hard_stop_kind``."""
    return PRIVACY_RIGHTS if PRIVACY_RIGHTS in kinds else MONEY if MONEY in kinds else None


def _walled(job: Mapping[str, Any], current: int, code: str, kind: str, *, typed: bool,
            **fields: Any) -> dict[str, Any]:
    """The job parked on its wall under the stop's own code: privacy or rights end it failed at once; money waits as
    needs_input, asked again every ``AUTHORITY_RECHECK_SECONDS`` until the job's deadline (an account-wide wait can
    clear when the month turns or a hold settles). A wall its type named (``typed``) is kept on the job (``WALL``), so
    no reopen reads its code's words as a stop on no wall (``_parked_without_wall``)."""
    walled = {WALL: kind} if typed else {}
    if kind == PRIVACY_RIGHTS:
        return _transition(job, current, "failed", code, **fields, **walled)
    return _transition(job, current, "needs_input", code, **fields, **walled,
                       retry_at_epoch=_by_deadline(job, current + AUTHORITY_RECHECK_SECONDS))


def _failed_step(job: Mapping[str, Any], error: BaseException, current: int) -> dict[str, Any]:
    """The job after a failed step: the explicit sets first, then ``job_retry_policy``.

    Jobs failed before this policy may carry ``atlas_preview_retries_exhausted``;
    it is no longer produced and reads as any other recoverable failure.
    """
    code = _reason(error)
    from .job_retry_policy import OWNER_CLOSED_CODE, owner_closed
    if owner_closed(code) or owner_closed(str(error)):
        # The site's owner closed this run: the step ends now, never on the refusal schedule. Only an
        # operator's Atlas retry (door selected-handoff --atlas-retry), after a new instruction from
        # the site, opens it again.
        from .bounded_error import error_description
        return _transition(job, current, "failed", OWNER_CLOSED_CODE, last_error=error_description(error))
    if code in _WITHDRAWN:
        return _transition(job, current, "withdrawn", "website_capture_withdrawn" if job.get("schema_version") == SCHEMA else code)
    if code in _AWAITING_AUTHORITY:
        if code == "website_task_not_named":
            # Until the released website lists it, the wait travels as the brief it already words as missing.
            from .website_preparation_outcome import website_lists_new_reasons
            if not website_lists_new_reasons():
                code = "task_brief_missing"
        return _transition(job, current, "needs_input", code, retry_at_epoch=current + AUTHORITY_RECHECK_SECONDS)
    from .website_recapture_required import ABSTENTION_CODES
    if (code in _NEEDS_NEW_CAPTURE or code in _NEEDS_TASK_INPUT or code == "atlas_scene_planner_abstained"
            or code in ABSTENTION_CODES.values()):
        return _transition(job, current, "needs_input", code)
    from .bounded_error import error_description
    if admission_refusal_code(error) is not None:
        # The paid-resource chokepoint refused (a RuntimeError, so it took the defect's refusal schedule and
        # ended failed as ``paid_resource_admission_blocked``): a money wall by its type. It waits as every
        # money wait does, rechecked until the job's deadline, under the refusing limit's own code (the
        # account's month: ``account_monthly_spend_limit_reached``, ``_report_stale``...), which the
        # website words as paused on our side (stress round 2, 2026-11-24).
        return _transition(job, current, "needs_input", code, last_error=error_description(error),
                           retry_at_epoch=_by_deadline(job, current + AUTHORITY_RECHECK_SECONDS))
    if not isinstance(error, ValueError):
        # Typed refusals are ValueErrors with their own code. Anything else (transport, storage
        # or a defect) keeps only its type name in the code, so record where it was raised.
        logger.warning("website_atlas_preview_step_error capture=%s code=%s", job.get("capture_id"), code,
                       exc_info=error)
    # The retained job, never the WebApp's preview, keeps the failure behind the
    # code: its type and a redacted, trimmed message. It is the last one seen.
    detail = {"last_error": error_description(error)}
    if _outage(error):
        return _outage_retry(job, current, code, detail)
    from .job_retry_policy import provider_says_retry_later, request_cannot_succeed
    if provider_says_retry_later(code):
        # An outside service's "try again later" (408, 409, 425, 429, any 5xx): the bounded refusal
        # schedule, as on main (6 timed retries per streak, at most 12 in the job's life), then failed
        # with the code. Each retry of a refused SAM dispatch reserves anew: no call releases a hold.
        return _refusal_retry(job, current, code, detail)
    if request_cannot_succeed(code):
        # An outside service refused the request itself (a 413, a 400...), or it cannot be made
        # to fit: sending it again unchanged cannot succeed, so the step ends now with that code. A
        # rate limit (429), coded or raised by a provider SDK, is an outage above; an operator's retry reopens the job after a fix.
        return _transition(job, current, "failed", code, **detail)
    if not isinstance(error, ValueError):
        return _refusal_retry(job, current, code, detail)  # a defect: not proven permanent, not an outage
    from .hard_stops import JOB_SPEND_CAP, wall_kind
    # By its type first (``hard_stops``), then its words: a wall's code may name none (2026-11-24: five typed walls,
    # ``website_atlas_pose_disclosure_not_authorized`` among them, took the refusal schedule and were reopened).
    typed = wall_kind(error)
    kind = _wall_kind(typed, hard_stop_kind(code))
    if kind == PRIVACY_RIGHTS:
        return _walled(job, current, code, kind, typed=typed is not None, **detail)
    from .website_job_spend_cap import SPENDING_CAP_REACHED
    if code == JOB_SPEND_CAP:
        return _transition(job, current, "failed", SPENDING_CAP_REACHED, **detail)
    if kind == MONEY:
        return _walled(job, current, code, kind, typed=typed is not None, **detail)
    deterministic = find_deterministic_refusal(error)
    if deterministic is not None:
        # The same inputs and code repeat it: no timed schedule. It waits, rechecked without running,
        # until a release decides the step differently (``advance_preparation_step``) or the job expires.
        return _transition(job, current, "needs_input", code, **detail, deterministic_refusal=deterministic.record(),
                           retry_at_epoch=_by_deadline(job, current + AUTHORITY_RECHECK_SECONDS))
    return _refusal_retry(job, current, code, detail)


def _ended_for_a_new_video(job: Mapping[str, Any], current: int) -> dict[str, Any]:
    """A job an earlier release left waiting on a deterministic refusal that now only a new capture clears
    (``_NEEDS_NEW_CAPTURE``): ended as ``_failed_step`` ends a fresh one, with no retry time and no key to wait on.
    Its state and reason are unchanged, so its revision moves on by hand: the website is told again (``_deliver``)."""
    ended = _transition({key: value for key, value in job.items() if key != "deterministic_refusal"}, current,
                        "needs_input", job["reason"])
    if ended["revision"] == job["revision"]:
        ended.update(revision=job["revision"] + 1, revised_at_epoch=current)
    return ended


def _archive(job: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """Publish the bundle to the private B2 store, never the legacy fallback, and prove its bytes."""
    from .local_reconstruction_adapters import _sha256_file
    from .task_evaluation_configured_scene_object_store import (
        publish_configured_scene_artifact, verify_dedicated_artifact_store)
    download = result["download"]
    path = Path(download["zip_path"])
    if path.is_symlink() or _sha256_file(path) != download["zip_sha256"]:
        raise ValueError("atlas_preview_bundle_changed")
    verify_dedicated_artifact_store()
    filename = bundle_filename(job["capture_id"], job["request_id"])
    reference = publish_configured_scene_artifact(path=path, artifact_kind=ARTIFACT_KIND, filename=filename)
    if reference["digest"] != download["zip_sha256"]:
        raise ValueError("atlas_preview_archive_mismatch")
    return {"uri": reference["uri"], "digest": reference["digest"], "size_bytes": reference["size_bytes"],
            "filename": filename, "manifest_digest": download["manifest_digest"],
            "remote_verified_at": reference["remote_verified_at"]}


def _step(job: dict[str, Any], *, job_dir: Path, capture_root: Path, now: Callable[[], float]) -> dict[str, Any]:
    current = int(now())
    # Written every live tick: a changing tree also keeps workspace retirement away.
    job = {**job, "last_tick_epoch": current}
    if _withdrawn(capture_root):
        return _transition(job, current, "withdrawn", "website_capture_withdrawn")
    if current < max(job["next_attempt_at_epoch"], job.get("retry_at_epoch") or 0):
        return job
    if current - job["enqueued_at_epoch"] > MAXIMUM_JOB_SECONDS:
        return _transition(job, current, "failed", "atlas_preview_expired")
    from .website_task_context import load_current_website_task_context

    # Stages may report details with their name (coverage refinement passes its
    # export digest); capture-4b60431e failed every tick on that call.
    def checkpoint(_stage: str, **_details: Any) -> None:
        if _withdrawn(capture_root):
            raise _Withdrawn()
        deadline = _PAID_STAGE_DEADLINE.get()
        if deadline is not None and _stage not in _UNPAID_CHECKPOINTS and deadline[0]() >= deadline[1]:
            raise _TickBudgetSpent(_stage)
    try:
        context = load_current_website_task_context(request_id=job["request_id"], scene_id=job["scene_id"],
                                                    capture_id=job["capture_id"], purpose="scene_preparation")
        if job["state"] == "processing" and not job.get("target_correction") and _waiting_on_provider(job_dir, now):
            # The step would replay its receipts only to reach the same poll; the job is left as that step leaves it.
            logger.info("website_atlas_preview_provider_wait capture=%s stage=%s", job.get("capture_id"),
                        job.get("stage"))
            return _transition(job, current, "processing", None, stage=job.get("stage"),
                               next_attempt_at_epoch=_by_deadline(job, current), **_answered(job, job.get("stage")))
        correction = {}
        if job.get('target_correction'):
            from .website_target_background_worker import advance_correction, publish_correction
            correction = {
                "run_step": lambda: advance_correction(job=job, job_dir=job_dir, capture_root=capture_root,
                    context=context, max_polls=1, checkpoint=checkpoint),
                "publish_result": lambda result: publish_correction(job_dir=job_dir, result=result,
                    capture_root=capture_root, context=context, checkpoint=checkpoint),
            }
        return advance_preparation_step(job, job_dir=job_dir, source_video=capture_root / job["source_video"],
                                        task_context=context, checkpoint=checkpoint, now=now, **correction)
    except _TickBudgetSpent as spent:
        # Nothing was bought for this stage; the job is as it was, and a later tick goes on from its receipts.
        logger.info("website_atlas_preview_paid_stage_deferred capture=%s stage=%s", job.get("capture_id"), spent)
        return job
    except Exception as error:  # noqa: BLE001 - the source adapter owns its typed refusal
        return _failed_step(job, error, current)


def advance_preparation_step(job: dict[str, Any], *, job_dir: Path, source_video: Path,
                             task_context: Mapping[str, Any], checkpoint: Callable[[str], None],
                             now: Callable[[], float],
                             run_step: Callable[[], Mapping[str, Any]] | None = None,
                             publish_result: Callable[[Mapping[str, Any]], None] | None = None) -> dict[str, Any]:
    """The shared controller/result step; source adapters retain their own identity and authority.

    Website previews and owned uploads use the same bounded provider resume,
    archive, incomplete-completion refusal and teardown lifecycle. This helper
    issues no grant and never constructs a website source for another upload.
    """
    from .hard_stops import JOB_SPEND_CAP
    from .website_atlas_pipeline import run_atlas_pipeline
    from .website_job_spend_cap import SPENDING_CAP_REACHED
    current = int(now())
    if job["state"] == "needs_input" and "deterministic_refusal" in job:
        if job.get("reason") in _NEEDS_NEW_CAPTURE:
            # An earlier release left this stop waiting on its key; it now ends at once, as a fresh one does
            # (``_failed_step``), and the website is told again so it asks the site for a new video.
            return _ended_for_a_new_video(job, current)
        if deterministic_unchanged(job["deterministic_refusal"]):
            # Nothing it decided on has changed: the step is not run, so nothing is bought or redone.
            return {**job, "retry_at_epoch": _by_deadline(job, current + AUTHORITY_RECHECK_SECONDS)}
        # This release decides the step differently: run it once more.
        job = {key: value for key, value in job.items() if key != "deterministic_refusal"}
    try:
        result = (run_step() if run_step is not None else run_atlas_pipeline(source_video=source_video,
            output_root=job_dir, task_context=task_context, max_polls=1, checkpoint=checkpoint))
        if result["status"] == "processing":
            # A step may name when it is next due (a refined splat's timed retry); otherwise at once.
            due = result.get("next_attempt_at_epoch")
            due = int(due) if isinstance(due, (int, float)) and not isinstance(due, bool) and due > current else current
            return _transition(job, current, "processing", None, stage=result["stage"],
                               next_attempt_at_epoch=_by_deadline(job, due), **_answered(job, result["stage"]))
        completion = result.get('scene_completion') or {}
        if completion.get('status') not in (None, 'completed'):
            # A downloadable source reconstruction is retained evidence, not a
            # successfully repaired scene. Do not publish it as a ready preview.
            reason = _reason(ValueError(completion.get('reason') or 'atlas_preserved_completion_not_admitted'))
            return _transition(job, current, 'needs_input', reason,
                               stage='preserved_scene_completion', result_digest=result.get('digest'))
        if not result.get("download"):
            blockers = result.get('blockers') or []
            if result.get("reason") == SPENDING_CAP_REACHED or any(
                    _reason(ValueError(code)) == JOB_SPEND_CAP for code in (result.get("reason"), *blockers) if code):
                return _transition(job, current, "failed", SPENDING_CAP_REACHED, stage=result.get("stage", "preparation"))
            from .job_retry_policy import provider_answer, release_refusal, request_cannot_succeed
            answers = sorted((str(row) for row in blockers if provider_answer(str(row)) is not None
                              or request_cannot_succeed(str(row)) or release_refusal(str(row))),
                             key=lambda code: not release_refusal(code))
            if blockers and len(answers) == len(blockers):
                # Every blocker is a provider's answer (capture-39ecdc97 kept meta_sam_http_413) or a
                # release refusal (2026-11-19: two jobs parked with no retry time while a deploy switched
                # releases): the retry policy decides it, never needs_input. A release refusal goes first:
                # the next step runs on the admitted release. When any blocker is not, that one may
                # need a person, and the outcome below is main's, naming the first blocker.
                return _failed_step(job, ValueError(answers[0]), current)
            stated, named = result.get("reason"), result.get("wall")
            named = named if named in (PRIVACY_RIGHTS, MONEY) else None
            own = result.get("stage") in {"source_pose", "target_correction"} and bool(stated)
            if own or blockers:
                reason = _reason(ValueError(stated if own else blockers[0]))
                # A source pose's or target correction's own stop is read by its wall and its words, as
                # ``website_atlas_pipeline._source_pose`` reads it. A blocker is read by the wall its stage typed
                # (``wall``) alone: a background keeps codes that only read like money (an image completion's own
                # allowance, which no wait refills) as stops of their own.
                kind = _wall_kind(named, hard_stop_kind(reason)) if own else named
            else:
                # "A step on our side" (``atlas_background_review_required``) names no wall.
                kind = _wall_kind(named, hard_stop_kind(stated)) if isinstance(stated, str) and stated else None
                reason = _reason(ValueError(stated)) if kind is not None else "atlas_background_review_required"
            if kind is not None and reason in _WITHDRAWN:
                return _failed_step(job, ValueError(reason), current)  # a withdrawal ends as one, wherever it stops
            if kind is not None:
                # A stop the result names as a wall keeps its own code and waits on that wall, whichever stage
                # stopped on it: a money wait is asked again every ``AUTHORITY_RECHECK_SECONDS`` until the deadline,
                # privacy and rights end the job at once. A source pose or a background that a paid call refused
                # for money was parked with no retry time, so nothing ever asked again (the code sweep of
                # 2026-11-24).
                return _walled(job, current, reason, kind, typed=named is not None,
                               stage=result.get("stage", "preparation"), result_digest=result.get("digest"))
            return _transition(job, current, "needs_input", reason,
                               stage=result.get("stage", "preparation" if blockers else "background_review"),
                               result_digest=result.get("digest"))
        # The last paid-stage checkpoint is behind the final provider call, fusion and export.
        checkpoint("archive")
        archive = _archive(job, result)
        if publish_result is not None:
            publish_result(result)
    except Exception as error:  # noqa: BLE001 - every outcome is a typed job state, never a raise
        return _failed_step(job, error, current)
    try:
        checkpoint("archive_complete")
    except Exception as error:  # noqa: BLE001 - retract a copy overtaken by loss of source authority
        return _failed_step({**job, "archive": archive, "archive_retraction": "pending"}, error, current)
    # A retraction left pending by an earlier attempt's failed authority check
    # never ran (it runs only once a job ends); the source is authorized now.
    if job.get("archive_retraction") == "pending":
        job = {**job, "archive_retraction": None}
    # The adopted refined-splat form; a minimal one that left gap views out may be upgraded once. A look that
    # is the draft for good names why (``preparation_fault_alert`` pages it once).
    fallback = (result.get("appearance") or {}).get("fallback_reason")
    cap_reason = SPENDING_CAP_REACHED if result.get("reason") == SPENDING_CAP_REACHED else None
    return _transition(job, current, "ready", cap_reason, stage="archived", archive=archive, transient_failures=0,
                       **_scale_review_wait(job, result, current),
                       result_digest=result["digest"], splat_available=bool(result.get("splat_available")),
                       mesh_available=bool(result.get("mesh_available")), refined_splat=result.get("refined_splat"),
                       **({"look_fallback": fallback if isinstance(fallback, str) else None}
                          if isinstance(fallback, str) or "look_fallback" in job else {}))


def atlas_asset_ids(job_dir: Path) -> list[str]:
    """Every Atlas asset the job uploaded or received, from its own retained records."""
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


def _pending_operations(job_dir: Path) -> list[str]:
    """Operations submitted but never collected: only World Labs knows their outputs."""
    found = []
    for path in sorted(job_dir.rglob("atlas_pose/submission.json")):
        state = {} if path.is_symlink() else json.loads(path.read_text())
        if state.get("status") == "submitted" and isinstance(state.get("operation_id"), str):
            found.append(state["operation_id"])
        # A duplicate purchase that reconciliation found is never collected either.
        found.extend(operation_id for row in state.get("reconciliations") or []
                     for operation_id in row.get("duplicate_operation_ids") or [] if isinstance(operation_id, str))
    return found


def _operation_outputs(client: Any, operation_id: str) -> list[str] | None:
    """A finished operation's output asset ids; None while it runs (its cancellation is requested)."""
    from . import website_atlas_pose as pose
    status, payload = client.send("GET", f"/operations/{pose._safe_id(operation_id)}")
    if status in {404, 410}:
        return []  # Past the provider's retention nothing names its outputs any more.
    operation = pose._json_object(status, payload)
    if operation.get("done") is not True:
        try:
            client.call("POST", f"/operations/{operation_id}:cancel", {})
        except Exception:  # noqa: BLE001 - best effort; the next attempt polls it again
            pass
        return None
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "assetId" and isinstance(item, str):
                    found.append(item)
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(operation.get("response"))
    return found


def _delete_assets(client: Any, asset_ids: list[str]) -> tuple[list[str], list[str]]:
    """Delete each asset at World Labs (needs ``assets.delete``); one already gone counts as deleted."""
    from . import website_atlas_pose as pose
    deleted, failed = [], []
    for asset_id in asset_ids:
        try:
            client.call("DELETE", f"/assets/{pose._safe_id(asset_id)}")
        except pose.AtlasHttpError as error:
            if error.status != 404:
                failed.append(asset_id)
                continue
        except Exception:  # noqa: BLE001 - recorded and retried; the provider text may echo URLs
            failed.append(asset_id)
            continue
        deleted.append(asset_id)
    return deleted, failed


def _clean_provider(job: dict[str, Any], *, job_dir: Path, now: Callable[[], float],
                    transport: Any = None) -> dict[str, Any]:
    """Delete every Atlas asset the job made, reconciling operations it never collected first."""
    current = int(now())
    # A record missing a field, as an operator reset to "pending" leaves it,
    # resumes from these defaults instead of failing every later tick.
    cleanup = {"state": "pending", "attempts": 0, "deleted": [], "remaining": [], "operations_running": [],
               "next_attempt_at_epoch": 0, **(job.get("provider_cleanup") or {})}
    if cleanup["state"] != "pending" or current < cleanup["next_attempt_at_epoch"]:
        return job
    operations = _pending_operations(job_dir)
    assets = [asset for asset in atlas_asset_ids(job_dir) if asset not in set(cleanup["deleted"])]
    failed, running = [], []
    if operations or assets:
        try:
            from . import website_atlas_pose as pose
            base, key = pose.atlas_api_config()
            client = pose.AtlasClient(base_url=base, api_key=key, transport=transport)
            for operation_id in operations:
                outputs = _operation_outputs(client, operation_id)
                if outputs is None:
                    running.append(operation_id)
                else:
                    assets.extend(asset for asset in outputs if asset not in set(cleanup["deleted"]))
            deleted, failed = _delete_assets(client, sorted(set(assets)))
        except Exception as error:  # noqa: BLE001 - e.g. no key on this host yet; retried with backoff
            from .bounded_error import error_description

            # Every asset stays to delete; keep why the attempt could not start or finish.
            deleted, failed, running = [], sorted(set(assets)), operations
            cleanup = {**cleanup, "last_error": error_description(error)}
        cleanup = {**cleanup, "deleted": sorted({*cleanup["deleted"], *deleted})}
    attempts = cleanup["attempts"] + 1
    done = not failed and not running
    state = "complete" if done else ("failed" if attempts >= MAXIMUM_CLEANUP_ATTEMPTS else "pending")
    return {**job, "provider_cleanup": {**cleanup, "state": state, "attempts": attempts, "remaining": failed,
                                        "operations_running": running,
                                        "next_attempt_at_epoch": current + min(6 * 3600, 300 * 2 ** attempts)}}


def _retract_archive(job: dict[str, Any]) -> dict[str, Any]:
    """Delete every version of a bundle a withdrawal overtook; retried each tick until gone."""
    if job.get("archive_retraction") != "pending":
        return job
    try:
        from .b2_object_versions import B2ObjectVersions
        store, uri = B2ObjectVersions.configured(), job["archive"]["uri"]
        for key, version in store.versions(uri):
            store.delete(key, version)
        if store.versions(uri):
            raise ValueError("atlas_preview_archive_versions_remaining")
    except Exception as error:  # noqa: BLE001 - storage errors retry on the next tick
        return {**job, "archive_retraction_error": _reason(error)}
    return {**job, "archive_retraction": "complete", "archive_retraction_error": None}


def preview(job: Mapping[str, Any]) -> dict[str, Any]:
    """What the WebApp may show: state, plain reason code and the archived bundle's identity."""
    archive = job.get("archive") if job["state"] == "ready" else None
    value = {"schema_version": PREVIEW_SCHEMA, "capture_id": job["capture_id"], "revision": job["revision"],
             "state": job["state"], "reason": job["reason"], "updated_at_epoch": int(job["revised_at_epoch"]),
             "bundle": None if archive is None else {key: archive[key] for key in ("digest", "size_bytes", "filename")},
             "splat_available": bool(job.get("splat_available")), "mesh_available": bool(job.get("mesh_available")),
             "claim_ceiling": "development_only", "scale_status": "unscaled_provider_world_units"}
    value["preview_digest"] = cross_runtime_canonical_digest(value)
    return value


def _deliver(job: dict[str, Any], *, now: Callable[[], float]) -> dict[str, Any]:
    current = int(now())
    if job["delivered_revision"] >= job["revision"] or current < job["delivery_next_at_epoch"]:
        return job
    from .website_task_context import website_webapp_request
    value = preview(job)
    error = None
    try:
        acceptance = website_webapp_request(capture_id=job["capture_id"], operation="atlas-preview", payload={
            "request_id": job["request_id"], "scene_id": job["scene_id"], "preview": value})
        if (acceptance.get("schema_version") != "website_atlas_preview_acceptance.v1"
                or acceptance.get("accepted") is not True or acceptance.get("revision") != job["revision"]
                or acceptance.get("preview_digest") != value["preview_digest"]):
            error = "website_atlas_preview_acceptance_invalid"
    except Exception as exc:  # noqa: BLE001 - delivery retries; the job state stands
        error = _reason(exc)
        if error in _WITHDRAWN and job["state"] != "withdrawn":
            return _transition(job, current, "withdrawn", "website_capture_withdrawn")
        from .job_retry_policy import OWNER_CLOSED_CODE, owner_closed
        if owner_closed(error) or owner_closed(str(exc)):
            # The WebApp refused this preview because the site's owner closed the run: it keeps and
            # shows the closure, so this revision is not sent again.
            return {**job, "delivered_revision": job["revision"], "delivery_attempts": 0,
                    "delivery_next_at_epoch": 0, "delivery_error": None, "delivery_not_owed": OWNER_CLOSED_CODE}
    if error is None:
        return {**job, "delivered_revision": job["revision"], "delivery_attempts": 0, "delivery_next_at_epoch": 0,
                "delivery_error": None}
    attempts = job["delivery_attempts"] + 1
    return {**job, "delivery_error": error, "delivery_attempts": attempts,
            "delivery_next_at_epoch": current + min(3600, 30 * 2 ** attempts)}


#: On a ready job whose built room shipped unscaled while its scale review waited on its provider
#: (``atlas_unscaled_room.SCALE_REVIEW_WAITING``): when the job asks the review again, on the outage schedule.
SCALE_REVIEW_DUE = "scale_review_due_at_epoch"
_SCALE_REVIEW_ASKING = "scale_review_asking"
#: A shipped room's scale review that ended with no valid answer from its planner call (before 2026-11-23, every
#: review the provider refused for no credit ended so). The planner reopens such a call once on a changed release
#: (``atlas_scene_planner.review_survey``), so the ready job asks once per release (``_ask_on_new_release``). Not
#: ``atlas_scale_review_unresolved`` (the review answered: its receipt is reused and answers the same), nor
#: ``website_atlas_pose_attempt_failed`` (a failed pose attempt is closed and never bought again,
#: ``website_atlas_pose.refuse_closed_or_uncertain_attempt``); ``atlas_scale_review_waiting_on_provider`` is asked on
#: the outage schedule (``_scale_review_wait``).
RELEASE_REASKED = frozenset({"atlas_scene_planner_output_invalid"})
#: On the ready job: the release that last asked (or made) its result for a ``RELEASE_REASKED`` review.
SCALE_REVIEW_RELEASE = "scale_review_release"
#: On the ready job: why a re-asked review stopped for good (money, the owner's closing of the run, the window).
SCALE_REVIEW_STOPPED = "scale_review_stopped"


def _scale_review_wait(job: Mapping[str, Any], result: Mapping[str, Any], current: int) -> dict[str, Any]:
    """The ready job's next ask of a scale review that waits on its provider (2 min doubling to 1 h, never past
    the job's deadline), or none once the review answered or the spending cap was reached."""
    from .atlas_unscaled_room import SCALE_REVIEW_WAITING
    from .website_job_spend_cap import SPENDING_CAP_REACHED
    if ((result.get("source_pose") or {}).get("reason") != SCALE_REVIEW_WAITING
            or result.get("reason") == SPENDING_CAP_REACHED):
        cleared = {key: None for key in (SCALE_REVIEW_DUE, "scale_review_waits") if job.get(key) is not None}
        if (result.get("source_pose") or {}).get("reason") in RELEASE_REASKED:
            from .website_preparation_retry import _release
            # The release this result was made on has decided it: the next release asks (``_ask_on_new_release``).
            cleared[SCALE_REVIEW_RELEASE] = _release() or job.get(SCALE_REVIEW_RELEASE)
        return cleared
    waits = (job.get("scale_review_waits") or 0) + 1
    return {"scale_review_waits": waits, SCALE_REVIEW_DUE: _by_deadline(job, current + outage_retry_delay(waits))}


def _ask_scale_review_again(job: dict[str, Any], *, job_dir: Path, now: Callable[[], float]) -> dict[str, Any]:
    """A ready job whose scale review is due runs its step once more, from its receipts: the shipped room stays
    final for everything that reads it (no ``retry_at_epoch``) until the step runs, and the step asks every
    consent, withdrawal and money admission again before the review is bought. Its result is kept aside first
    (``SHIPPED_RESULT_FILE``): the step writes the new one before the job names it.

    An ask whose step never returned (a memory kill, a restart) ends as any other unfinished ask: the shipped room
    is put back, result and job together, and asked again on the outage schedule."""
    current = int(now())
    if job.get(_SCALE_REVIEW_ASKING) and STEP_IN_FLIGHT in job:
        before = {key: value for key, value in job.items() if key != STEP_IN_FLIGHT}
        return _keep_shipped_room(before, {"state": job["state"], "retry_at_epoch": current,
                                           "reason": "atlas_preview_step_interrupted"}, current, job_dir)
    due = job.get(SCALE_REVIEW_DUE)
    if (job.get("state") != "ready" or job.get("retry_at_epoch") or isinstance(due, bool)
            or not isinstance(due, (int, float)) or current < due):
        return job
    _put_result(job_dir, "result.json", SHIPPED_RESULT_FILE, job.get("result_digest"))
    return {**job, "retry_at_epoch": current, _SCALE_REVIEW_ASKING: True}


def _ask_on_new_release(job: dict[str, Any], *, job_dir: Path, now: Callable[[], float]) -> dict[str, Any]:
    """A ready room whose scale review ended on a ``RELEASE_REASKED`` code is asked once on each new release: due now,
    so ``_ask_scale_review_again`` runs it with the shipped room kept. Never after a wall on the pose, the spending
    cap, a stop recorded by an earlier ask (``SCALE_REVIEW_STOPPED``), a withdrawal, the owner's closing of the run or
    the job's window (``_may_reopen``); a release that cannot be read asks nothing."""
    from .website_atlas_preview_store import job_result
    from .website_job_spend_cap import SPENDING_CAP_REACHED
    from .website_preparation_retry import _release
    if (job.get("state") != "ready" or job.get("retry_at_epoch") or job.get(SCALE_REVIEW_DUE) is not None
            or job.get(SCALE_REVIEW_STOPPED) or job.get("reason") == SPENDING_CAP_REACHED):
        return job
    result = job_result(job_dir, job.get("result_digest"))
    pose = result.get("source_pose") or {}
    if (pose.get("reason") not in RELEASE_REASKED or pose.get("wall") or result.get("reason") == SPENDING_CAP_REACHED
            or SPENDING_CAP_REACHED in (result.get("blockers") or ())):
        return job
    release, current = _release(), int(now())
    if (release is None or job.get(SCALE_REVIEW_RELEASE) == release
            or not _may_reopen(job, capture_root=job_dir.parents[1], current=current)):
        return job
    return {**job, SCALE_REVIEW_RELEASE: release, SCALE_REVIEW_DUE: current}


def _put_result(job_dir: Path, source: str, target: str, digest: Any) -> None:
    """Copy the result ``digest`` names from ``source`` to ``target`` whole: a crash leaves one file or the other."""
    path = job_dir / source
    try:
        data = b"" if path.is_symlink() else path.read_bytes()
        value = json.loads(data)
    except (OSError, ValueError):
        return
    if isinstance(value, dict) and value.get("digest") == digest and not (job_dir / target).is_symlink():
        staged = job_dir / f".{target}.staged"
        staged.write_bytes(data)
        os.replace(staged, job_dir / target)


def _keep_shipped_room(before: Mapping[str, Any], after: dict[str, Any], current: int,
                       job_dir: Path) -> dict[str, Any]:
    """A scale review asked again never takes a shipped room away unless privacy or rights do.

    A fresh ready result stands (measured, or still waiting with its next ask). A withdrawal or a privacy or
    rights stop stands. Any other outcome puts the ready job back as it was, with the result it names (the step
    may have written a new ``result.json`` before archiving failed): asked again on the outage schedule, or,
    after the job's window, a money stop or the owner's closing of the run, not asked again.
    """
    if not before.get(_SCALE_REVIEW_ASKING):
        return after
    if after.get("state") == "ready" and not after.get("retry_at_epoch"):
        return {key: value for key, value in after.items() if key != _SCALE_REVIEW_ASKING}
    reason = after.get("reason")
    wall = _wall_kind(after.get(WALL), hard_stop_kind(reason))
    if after.get("state") == "withdrawn" or reason in _WITHDRAWN or wall == PRIVACY_RIGHTS:
        return after
    from .atlas_preparation_job_control import _NOT_RETRYABLE
    from .hard_stops import JOB_SPEND_CAP
    from .job_retry_policy import owner_closed
    from .website_job_spend_cap import SPENDING_CAP_REACHED
    stop = (reason in _NOT_RETRYABLE or wall == MONEY or owner_closed(reason)
            or reason in (SPENDING_CAP_REACHED, JOB_SPEND_CAP))
    waits = (before.get("scale_review_waits") or 0) + 1
    _put_result(job_dir, SHIPPED_RESULT_FILE, "result.json", before.get("result_digest"))
    kept = {key: value for key, value in before.items() if key != _SCALE_REVIEW_ASKING}
    return {**kept, "retry_at_epoch": None, "last_tick_epoch": after.get("last_tick_epoch", current),
            "scale_review_last_outcome": {"state": after.get("state"), "at_epoch": current, "reason": (
                reason or after.get("last_refusal_reason") or after.get("last_transient_reason"))},
            **({SCALE_REVIEW_DUE: None, SCALE_REVIEW_STOPPED: reason or "stopped"} if stop else
               {"scale_review_waits": waits, SCALE_REVIEW_DUE: _by_deadline(before, current + outage_retry_delay(waits))})}


def _reopen_observed_room(job: dict[str, Any], *, job_dir: Path, now: Callable[[], float]) -> dict[str, Any]:
    """Reopen, once, a ready job whose observed room rests on an abstention that is not final.

    Before 2026-11-11 a scene review could abstain for a doubt it is now told to propose through
    (a destination end only partly filmed, an unclear subject origin); the room it then bought was
    final and the site was told Blueprint would review it. The job's next step reviews the task once
    more under the current instructions (``website_atlas_pipeline``); everything bought is reused.
    """
    from .atlas_observed_room import reopens_for_review
    if job.get("state") != "ready" or job.get("observed_room_reopened"):
        return job
    current = int(now())
    if not _may_reopen(job, capture_root=job_dir.parents[1], current=current):
        # Expired, ended, closed, withdrawn or without a live grant: left exactly as it is, for ever.
        return job
    marker = reopens_for_review(job_dir)
    if marker is None:
        return job
    return _transition(job, current, "processing", None, stage="observed_room_review",
                       next_attempt_at_epoch=current, retry_at_epoch=None, observed_room_reopened=marker,
                       reopened_from=dict(job))


# A reopened review needs room to finish inside the job's own window (``REOPEN_MARGIN_SECONDS``). A job parked on no
# wall (``_parked_without_wall``), and when its stop is its end (``ended_for_good``), are read in
# ``atlas_preparation_job_control``, so the preparation that waits on the job reads them the same way.


def _reopen_parked(job: dict[str, Any], *, job_dir: Path, now: Callable[[], float]) -> dict[str, Any]:
    """Run a parked job (``_parked_without_wall``) once more, by itself, on ``job_retry_policy``'s refusal schedule.

    2026-11-22: a parked job ran once more on each new release, and only then (move-the-lamp-2 waited from
    2026-11-19, reopened by three deploys, refusing alike on the same retained bytes while its preparation waited
    for a reopen). Now a job parked for input is reopened by the clock: the k-th reopen is due
    ``refusal_retry_delay(k)`` after it stopped (15 min, then 1 h, 3 h, 6 h, 12 h, 24 h). A new release reopens it
    at once, since a release may decide the step differently, and counts as one of them. A job that ended failed
    has had its own timed schedule: only a release reopens it, counted the same way. Once the count is spent
    (``reopens_spent``) nothing reopens it by itself: the stop, with its own code, is the job's end, and the
    preparation that waited on it goes on (``website_reconstruction_resume.reopenable``). Only while it can still
    finish inside its window and its grant is live (``_may_reopen``); the step asks every consent, withdrawal and
    money admission again and resumes from its receipts, so nothing is bought twice."""
    from .atlas_preparation_job_control import _AUTOMATIC_RETRY_FIELDS, automatic_reopens, reopens_spent
    from .website_preparation_retry import _release
    if not _parked_without_wall(job):
        return job
    delay = refusal_retry_delay(automatic_reopens(job))
    if delay is None or reopens_spent(job):  # the schedule is per stop, under one bound in all
        return job
    current = int(now())
    release = _release()
    released = release is not None and job.get("release_reopened") != release
    stopped = job.get("revised_at_epoch")
    due = (job.get("state") == "needs_input" and isinstance(stopped, (int, float)) and not isinstance(stopped, bool)
           and current >= stopped + delay)
    if not (released or due) or not _may_reopen(job, capture_root=job_dir.parents[1], current=current):
        return job
    retries = [*job.get("retries", []), {"reason": "release_reopened" if released else "parked_retry",
                                         "at_epoch": current, "stopped_on": job.get("reason")}]
    cleanup = {**(job.get("provider_cleanup") or {}), "state": "pending", "attempts": 0, "next_attempt_at_epoch": 0}
    job = {key: value for key, value in job.items() if key not in _AUTOMATIC_RETRY_FIELDS}
    return _transition(job, current, "processing", None, stage="queued", transient_failures=0,
                       next_attempt_at_epoch=current, retries=retries, provider_cleanup=cleanup,
                       **({"release_reopened": release} if release is not None else {}))


def _may_reopen(job: Mapping[str, Any], *, capture_root: Path, current: int) -> bool:
    """Only a job that can still finish is reopened (review 2026-11-12: a reopened job past its window
    failed at once as ``atlas_preview_expired`` and lost its ready preview)."""
    from .website_preparation_terminal import GRANT_FILE
    enqueued = job.get("enqueued_at_epoch")
    if not isinstance(enqueued, (int, float)) or current - enqueued > MAXIMUM_JOB_SECONDS - REOPEN_MARGIN_SECONDS:
        return False
    try:
        if _withdrawn(capture_root):
            return False
        ledger_path, grant_path = capture_root / "pipeline_job_ledger.json", capture_root / GRANT_FILE
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() and not ledger_path.is_symlink() else {}
        if (ledger.get("status") == "terminal_authority_ended" or ledger.get("terminal_code")
                or "website_run_closed_by_owner" in str(ledger.get("last_error") or "")):
            return False
        grant = json.loads(grant_path.read_text()) if grant_path.is_file() and not grant_path.is_symlink() else {}
    except (OSError, ValueError):
        return False
    expiry = grant.get("expires_at_epoch") if isinstance(grant, dict) else None
    return isinstance(expiry, (int, float)) and not isinstance(expiry, bool) and expiry > current


def _restore_unfinished_reopen(job: dict[str, Any]) -> dict[str, Any]:
    """A reopened review that cannot run never ends the job: it goes back to the ready job it was."""
    before = job.get("reopened_from")
    if job.get("state") == "ready" and before is not None:
        # The review finished: the new result is the job's; nothing to go back to any more.
        return {key: value for key, value in job.items() if key != "reopened_from"}
    if not isinstance(before, dict) or job.get("state") not in {"failed", "needs_input"} or job.get("retry_at_epoch"):
        return job
    return {**before, "observed_room_reopened": job["observed_room_reopened"],
            "observed_room_review_outcome": {"state": job["state"], "reason": job.get("reason")}}


def advance_job(path: Path, *, now: Callable[[], float] = time.time, transport: Any = None) -> str:
    """One bounded step for one job: Atlas progress, provider cleanup, WebApp delivery."""
    return advance_preparation_job(path, reader=_read,
        step=lambda job: _keep_shipped_room(job, _restore_unfinished_reopen(
            _step(job, job_dir=path.parent, capture_root=path.parents[2], now=now)), int(now()), path.parent),
        deliver=lambda job: _deliver(job, now=now),
        refresh=lambda job: _ask_scale_review_again(_ask_on_new_release(_reopen_parked(
            _reopen_observed_room(job, job_dir=path.parent, now=now), job_dir=path.parent, now=now),
            job_dir=path.parent, now=now), job_dir=path.parent, now=now),
        now=now, transport=transport)


def advance_preparation_job(path: Path, *, reader: Callable[[Path], dict[str, Any]],
                            step: Callable[[dict[str, Any]], dict[str, Any]],
                            deliver: Callable[[dict[str, Any]], dict[str, Any]],
                            refresh: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
                            now: Callable[[], float] = time.time, transport: Any = None) -> str:
    """One shared lock, terminal cleanup and delivery cycle for an admitted source adapter.

    A step that will run is marked in flight in the job file first; the write
    after it removes the mark. Under this lock a mark can only be one a killed
    process left, so it takes the bounded refusal schedule instead of re-running
    every tick. A tick that only waits writes no mark.
    """
    job_dir = path.parent
    try:
        # Retained files are re-verified every tick; their unchanged ones are not re-hashed.
        with preparation_job_lock(job_dir), file_digest_cache(job_dir / DIGEST_CACHE_FILE):
            job = reader(path)
            before = json.dumps(job, sort_keys=True)
            if refresh is not None:
                job = refresh(job)
            current = int(now())
            if STEP_IN_FLIGHT in job:
                job = _interrupted({**job}, current)
            if job["state"] not in TERMINAL or job.get("retry_at_epoch"):
                if current >= max(job["next_attempt_at_epoch"], job.get("retry_at_epoch") or 0):
                    marked = {**job, STEP_IN_FLIGHT: {"since_epoch": current, "stage": job.get("stage")}}
                    write_json(path, marked)
                    before = json.dumps(marked, sort_keys=True)
                job = step(job)
            if job["state"] in TERMINAL and not job.get("retry_at_epoch"):
                job = _retract_archive(job)
                job = _clean_provider(job, job_dir=job_dir, now=now, transport=transport)
            job = deliver(job)
            if json.dumps(job, sort_keys=True) != before:
                write_json(path, job)
            return job["state"]
    except PreparationJobBusy:
        return "busy"


#: Failures a retry cannot cure: the job outlived its window, or its source is gone.


def retry_failed_job(path: Path, *, now: Callable[[], float] = time.time,
                     preflight: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Reopen one job that has ended as failed or needs_input, once its cause is fixed in the deployed release.

    Until a job ends, its retries are automatic and timed (module docstring);
    this operator action is for a job that has ended. The next tick resumes at the first
    unfinished stage, so the survey, plans and other receipts already bought are
    reused, not bought again. A job stopped for input (a background that needs
    review) resumes the same way. A ready job reopens only when its minimal
    refined splat left generated views out and the reviewed whole-view form was
    never tried; that form is then tried once. It also reopens once to rebuild a
    refined splat bought from views that disagree (``atlas_splat_rebuild``). A withdrawn capture, a job that only a new
    capture can help, or one that cannot recover, is refused.
    """
    def source_check(_job):
        if _withdrawn(path.parents[2]):
            raise ValueError("website_capture_withdrawn")
    return retry_preparation_job(path, reader=_read, source_check=source_check, now=now, preflight=preflight)


def _submissions(job_dir: Path) -> tuple[tuple[str, Any, Any], ...]:
    """Each provider attempt's status and operation, as its retained submission names them."""
    rows = []
    for path in sorted(job_dir.rglob("atlas_pose/submission.json")):
        try:
            state = {} if path.is_symlink() else json.loads(path.read_text())
        except (OSError, ValueError):
            state = {}
        state = state if isinstance(state, dict) else {}
        rows.append((path.relative_to(job_dir).as_posix(), state.get("status"), state.get("operation_id")))
    return tuple(rows)


def _progress(path: Path) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    try:
        job = _read(path)
    except Exception:  # noqa: BLE001 - an unreadable job is never stepped again at once
        return None
    return (job.get("state"), job.get("stage"), job.get("revision"), _submissions(path.parent)), job


def _advanced(before: Any, after: Any, current: float) -> bool:
    """The pass moved this job, and its next step can start now rather than wait for a provider."""
    if before is None or after is None or before[0] == after[0]:
        return False
    (state, stage, _revision, submissions), job = after
    return (state == "processing" and stage not in _WAITING_STAGES
            and max(job.get("next_attempt_at_epoch") or 0, job.get("retry_at_epoch") or 0) <= current
            and not any(status in _WAITING_SUBMISSIONS for _path, status, _operation in submissions))


def tick(storage_root: Path, *, now: Callable[[], float] = time.time, continue_seconds: float = 0,
         stop_reason: Callable[[], str | None] = lambda: None,
         clock: Callable[[], float] = time.monotonic, budget_started: float | None = None,
         end_overrun_steps: bool = False) -> dict[str, int]:
    """Step every job once; while a pass advances jobs, step those again within ``continue_seconds``.

    Each step takes the job's own lock, as one tick always did. ``stop_reason``
    is asked before every further pass; any reason (an operator hold, a deploy's
    quiesce) ends the tick. Counts are each job's last outcome. Jobs are stepped
    least recently ticked first, and no step starts after ``STEP_START_BUDGET_SECONDS``,
    counted from ``budget_started`` (the unit's start, so the publication passes the
    unit runs before the tick count against it) or else from the tick's own start:
    the jobs left are counted ``deferred`` and go first on the next tick.

    The steps are serial, one job at a time. A job whose own step ran longer than
    ``continue_seconds`` has had its turn and is not stepped again this tick; the
    window opens again where that step ended, so the other jobs' short steps run
    back to back after one job's long step instead of one a round (2026-11-18: a
    single step of one job ran 54 min). A job whose live World Labs operations all
    still run is answered by one read-only poll, not a replay (``_waiting_on_provider``).
    With ``end_overrun_steps`` (the unit's tick), a step still running ``STEP_END_SECONDS``
    after the budget's start ends the process (``_ended_if_still_running``).
    """
    paths = sorted((path for path in Path(storage_root).glob(f"*/scenes/site-*/captures/*/pipeline/atlas/{JOB_FILE}")
                    if capture_name_matches_request(path.parents[4].name.removeprefix("site-"), path.parents[2].name)),
                   key=lambda path: (_last_tick(path), str(path)))
    started = clock()
    begun = started if budget_started is None else budget_started
    deadline = begun + STEP_START_BUDGET_SECONDS
    # Paid stages inside a step ask the tick's checkpoint first: none starts past the same budget.
    token = _PAID_STAGE_DEADLINE.set((clock, deadline))
    try:
        return _tick_passes(paths, started=started, now=now, continue_seconds=continue_seconds,
                            stop_reason=stop_reason, clock=clock, deadline=deadline,
                            step_end=begun + STEP_END_SECONDS if end_overrun_steps else None)
    finally:
        _PAID_STAGE_DEADLINE.reset(token)


def _tick_passes(paths: list[Path], *, started: float, now: Callable[[], float], continue_seconds: float,
                 stop_reason: Callable[[], str | None], clock: Callable[[], float],
                 deadline: float, step_end: float | None = None) -> dict[str, int]:
    outcomes: dict[Path, str] = {}
    passes, deferred, spent = 1, 0, False
    # The continuation window opens at the tick's start, and again where a step ends that alone outran it.
    window = started
    while True:
        advanced, starts = [], []
        for index, path in enumerate(paths):
            at = clock()
            if at >= deadline:
                # In the first pass these jobs were not stepped at all this tick; later, only not again.
                spent, deferred = True, len(paths) - index if passes == 1 else 0
                logger.info("website_atlas_preview_step_budget_spent pass=%d jobs_left=%d", passes,
                            len(paths) - index)
                break
            starts.append((path, at))
            before = _progress(path) if continue_seconds > 0 else None
            try:
                with _ended_if_still_running(None if step_end is None else step_end - at):
                    outcome = advance_job(path, now=now)
            except Exception as error:  # noqa: BLE001 - one unreadable job never stops the others
                logger.warning("website_atlas_preview_job_unreadable type=%s", type(error).__name__)
                outcome = "unreadable"
            outcomes[path] = outcome
            if before is not None and outcome == "processing" and _advanced(before, _progress(path), now()):
                advanced.append(path)
        if not advanced or spent:
            break
        ended = clock()
        # Each step ran until the next one's start (the last, until now). A job whose step alone outran the window
        # has had its turn: it is not stepped again this tick, and the jobs after it get a whole window of short
        # steps, so one job's long steps never hold another's short ones to one a round (``tick``).
        for (path, at), (_next, until) in zip(starts, [*starts[1:], (None, ended)]):
            if until - at >= continue_seconds:
                window = until
                if path in advanced:
                    advanced.remove(path)
        reason = "budget_spent" if not advanced or ended - window >= continue_seconds else stop_reason()
        if reason is not None:
            logger.info("website_atlas_preview_continuation_stopped reason=%s passes=%d", reason, passes)
            break
        passes += 1
        logger.info("website_atlas_preview_continuing jobs=%d pass=%d elapsed_seconds=%d",
                    len(advanced), passes, ended - started)
        paths = advanced
    counts: dict[str, int] = {"deferred": deferred} if deferred else {}
    for outcome in outcomes.values():
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


@contextlib.contextmanager
def _ended_if_still_running(seconds: float | None):
    """End the process if the step inside is still running after ``seconds`` (None: never).

    The way the unit's limit ends it, only sooner: at once, with no handler or cleanup run, so a paid hold or a
    ``submitting`` receipt is left exactly as a kill leaves it. faulthandler's own thread does it, on its own
    clock, so a step stuck in native code or a system call is ended too; it first writes every thread's
    traceback to the journal, which names the sub-step that never returned. The step's in-flight mark stays,
    so the next tick, a minute later, retries the job on the refusal schedule (``atlas_preview_step_interrupted``)
    and steps the other jobs, after the passes it runs first.
    """
    if seconds is None:
        yield
        return
    # To the process's own standard error (the journal), whatever ``sys.stderr`` is now.
    faulthandler.dump_traceback_later(max(1.0, seconds), exit=True, file=2)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def _last_tick(path: Path) -> float:
    """When a tick last stepped this job (an unreadable or new job: never, so first)."""
    try:
        value = _read(path).get("last_tick_epoch")
    except Exception:  # noqa: BLE001 - an unreadable job goes first, where its step reports it
        return 0.0
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _read_only_client(transport: Any = None) -> Any:
    """An Atlas client that can read operations, assets and output read URLs, and nothing else."""
    from . import website_atlas_pose as pose
    base, key = pose.atlas_api_config()
    send = transport or pose._safe_transport(base)

    def read_only(method: str, url: str, headers: Mapping[str, str], data: bytes | None) -> Any:
        read_url = method == "POST" and url.startswith(base + "/assets/") and url.endswith(":createReadUrl")
        if method != "GET" and not read_url:
            raise ValueError("atlas_provider_poll_read_only")
        return send(method, url, headers, data)
    return pose.AtlasClient(base_url=base, api_key=key, transport=read_only)


def _live_submissions(job_dir: Path) -> list[Path]:
    """Roots of submissions whose operation World Labs is still running, as far as the record knows."""
    roots = []
    for path in sorted(job_dir.rglob("atlas_pose/submission.json")):
        state = {} if path.is_symlink() else json.loads(path.read_text())
        if state.get("status") == "submitted" and isinstance(state.get("operation_id"), str):
            roots.append(path.parent.parent)
    return roots


def _waiting_on_provider(job_dir: Path, now: Callable[[], float]) -> bool:
    """Whether every World Labs operation the job has live is still running, read once each, read-only.

    A step resumes from its receipts, so stepping a job whose operations all still run replays its retained work
    only to reach the same poll and return. On 2026-11-18 that was 44 ticks of about 100 s of CPU and 0.4-0.8 GB
    each while one job's refined splat (28 min) and mesh (1 h 56 min) ran at World Labs, and every other job
    waited behind each one. The read here is the provider poll's own (``poll_jobs``): a finished operation is
    retained or its failure recorded, exactly as that poll records it, and the step then runs at once. Any other
    answer, an error included, runs the step as before.
    """
    try:
        roots = _live_submissions(job_dir)
        if not roots:
            return False
        client = _read_only_client()
        return all(_poll_submission(root, client=client, now=now) == "processing" for root in roots)
    except Exception as error:  # noqa: BLE001 - the step itself polls and records whatever this could not read
        logger.info("website_atlas_preview_provider_wait_unread type=%s code=%s", type(error).__name__,
                    _reason(error))
        return False


def _poll_submission(root: Path, *, client: Any, now: Callable[[], float]) -> str:
    """One read through the submission's own adapter, recording exactly what its poll records."""
    from . import website_atlas_pose as pose
    from .website_atlas_tasks import poll_atlas_task_submission
    try:
        if (pose.atlas_pose_submission_state(root) or {}).get("schema_version") == pose.SUBMISSION_SCHEMA:
            result = pose.collect_atlas_pose_operation(output_root=root, client=client, sleep=time.sleep, now=now,
                                                       max_polls=1, poll_interval_seconds=0)
        else:
            result = poll_atlas_task_submission(root, client=client, now=now)
    except ValueError as error:
        if str(error) in {"website_atlas_pose_operation_failed", "atlas_task_operation_failed"}:
            return "failed"  # recorded; whether to resubmit is the next tick's decision
        raise
    return str(result.get("status") or "completed")


def poll_jobs(jobs: list[tuple[Path, Callable[[Path], dict[str, Any]], Callable[[dict[str, Any]], bool]]], *,
              now: Callable[[], float] = time.time, transport: Any = None) -> dict[str, int]:
    """Read each processing job's live Atlas operations once; the deploy-safe half of a tick.

    A finished operation is retained, or its failure recorded, exactly as the
    adapter's own poll would, so the next tick moves the job on at once. Nothing
    here loads a task context or reaches an admission, reservation, upload,
    submission, settlement or retry, the job record is never written, and the
    client refuses every provider mutation but an output read URL: it cannot
    spend, which is why ``blueprint-website-atlas-provider-poll`` keeps running
    through control-plane deploys. Each entry is (job path, reader, source still live).
    """
    counts: dict[str, int] = {}
    client = None
    for path, reader, source_live in jobs:
        outcomes = ["idle"]
        try:
            # The tick's own lock: a tick finding the adapter's lock taken would fail its job.
            with preparation_job_lock(path.parent):
                job, current = reader(path), int(now())
                if (job["state"] == "processing" and current >= job["next_attempt_at_epoch"]
                        and current - job["enqueued_at_epoch"] <= MAXIMUM_JOB_SECONDS and source_live(job)):
                    roots = _live_submissions(path.parent)
                    if roots:
                        client = client or _read_only_client(transport)
                        outcomes = []
                    for root in roots:
                        try:
                            outcomes.append(_poll_submission(root, client=client, now=now))
                        except Exception as error:  # noqa: BLE001 - the next tick sees the same record
                            logger.warning("website_atlas_provider_poll_failed type=%s code=%s",
                                           type(error).__name__, _reason(error))
                            outcomes.append("error")
        except PreparationJobBusy:
            outcomes = ["busy"]
        except Exception as error:  # noqa: BLE001 - one job (or a missing key) never stops the others
            logger.warning("website_atlas_provider_poll_job_failed type=%s code=%s", type(error).__name__,
                           _reason(error))
            outcomes = ["error"]
        for outcome in outcomes:
            counts[outcome] = counts.get(outcome, 0) + 1
    return counts


def poll(storage_root: Path, *, now: Callable[[], float] = time.time, transport: Any = None) -> dict[str, int]:
    """``poll_jobs`` over the website preview jobs; a withdrawn capture is left to the tick."""
    jobs = [(path, _read, lambda _job, capture=path.parents[2]: not _withdrawn(capture))
            for path in sorted(Path(storage_root).glob(f"*/scenes/site-*/captures/*/pipeline/atlas/{JOB_FILE}"))
            if capture_name_matches_request(path.parents[4].name.removeprefix("site-"), path.parents[2].name)]
    return poll_jobs(jobs, now=now, transport=transport)


def continue_seconds_from_environment() -> float:
    """The continuation budget; an unreadable setting keeps the default, 0 turns it off."""
    text = os.getenv(CONTINUE_SECONDS_ENV, "").strip()
    try:
        value = float(text) if text else float(DEFAULT_CONTINUE_SECONDS)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        logger.warning("website_atlas_preview_continue_seconds_invalid; using %ss", DEFAULT_CONTINUE_SECONDS)
        return float(DEFAULT_CONTINUE_SECONDS)
    return min(value, float(MAXIMUM_CONTINUE_SECONDS))


def trigger_stop_reason(*, unit: str = TRIGGER_UNIT, hold_record: Path = HOLD_RECORD,
                        release_env: str = RELEASE_ENV) -> Callable[[], str | None]:
    """Why the tick must not start another pass: a hold, a stopped timer or a new release.

    A hold and a deploy's quiesce both stop the timer, so a tick continues only
    while its timer is active, no hold record exists and the release it started
    from is still the active one (a finished deploy re-arms the timer). A check
    that cannot be made stops it.
    """
    def release() -> str | None:
        link = os.getenv(release_env, "").strip()
        return os.path.realpath(link) if link else None
    started = release()

    def reason() -> str | None:
        if os.path.lexists(hold_record):
            return "operator_hold"
        if release() != started:
            return "release_changed"
        try:
            code = subprocess.run(["systemctl", "is-active", "--quiet", unit], capture_output=True,
                                  timeout=10, check=False).returncode
        except (OSError, subprocess.SubprocessError):
            code = None
        # is-active exits 3 for a unit that is not active; anything else is an unanswered question.
        return None if code == 0 else "trigger_inactive" if code == 3 else "trigger_state_unknown"
    return reason


def scene_preview_tick(storage_root: Path) -> dict[str, int]:
    """The site's web-sized scene previews (``website_scene_preview``), published by the same timer.

    It reads retained scenes and pays for nothing; a failure is counted, never raised into the tick.
    """
    try:
        from .website_scene_preview import tick as publish_scene_previews
        return publish_scene_previews(storage_root)
    except Exception as error:  # noqa: BLE001 - previews are optional; never stops the unit's other passes
        logger.warning("website_scene_preview_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def job_thumbnail_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None) -> dict[str, int]:
    """A still of each job's simulation for its thumbnail (``website_job_thumbnail``), after its scene preview.

    A CPU render of retained splats; it pays for nothing and never touches a job. It keeps to its own render and
    time budget, and a failure is counted, never raised into the tick, and retried by the next one.
    """
    try:
        from .website_job_thumbnail import tick as publish_job_thumbnails
        return publish_job_thumbnails(storage_root, stop_reason=stop_reason)
    except Exception as error:  # noqa: BLE001 - thumbnails are optional; the Atlas tick has finished
        logger.warning("website_job_thumbnail_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def company_clip_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None) -> dict[str, int]:
    """The silent clip approved deployment companies watch (``website_company_clip``), made by the same timer before
    and after the Atlas steps (``main``), so it never waits behind a paid step.

    Local ffmpeg on retained clips; it pays for nothing and never touches a job. It stops between
    captures for a hold, a quiesce or a new release (``stop_reason``) and keeps to its own time budget.
    A failure is counted, never raised into the tick, and retried by the next one.
    """
    try:
        from .website_company_clip import tick as publish_company_clips
        return publish_company_clips(storage_root, stop_reason=stop_reason)
    except Exception as error:  # noqa: BLE001 - clips are optional; never stops the unit's other passes
        logger.warning("website_company_clip_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def company_simulation_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None
                            ) -> dict[str, int]:
    """The simulation package deployment companies download (``website_company_simulation``), after the clip, before
    and after the Atlas steps (``main``).

    Local files and ``pxr`` on compiled team scene halves; it pays for nothing and never touches a job. A
    failure is counted, never raised into the tick, and retried by the next one.
    """
    try:
        from .website_company_simulation import tick as publish_company_simulations
        return publish_company_simulations(storage_root, stop_reason=stop_reason)
    except Exception as error:  # noqa: BLE001 - packages are optional; never stops the unit's other passes
        logger.warning("website_company_simulation_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    advance = commands.add_parser("tick", help="advance every preview job one bounded step, and jobs that "
                                  "advanced again at once for up to " + CONTINUE_SECONDS_ENV + " seconds")
    advance.add_argument("--storage-root", type=Path, required=True)
    read = commands.add_parser("poll", help="read live Atlas operations once; never spends or advances a job")
    read.add_argument("--storage-root", type=Path, required=True)
    retry = commands.add_parser("retry", help="resume one failed job after its cause is fixed (run as the service user)")
    retry.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.command == "retry":
        job = retry_failed_job(args.job)
        print(json.dumps({key: job[key] for key in ("capture_id", "state", "revision", "retries")},
                         sort_keys=True), flush=True)
        return 0
    if args.command == "poll":
        from .owned_capture_atlas_worker import poll_from_environment
        counts = poll(args.storage_root)
        counts.update({"owned_" + key: value for key, value in poll_from_environment().items()})
        print(json.dumps(counts, sort_keys=True), flush=True)
        return 0
    unit_started, stop_reason = time.monotonic(), trigger_stop_reason()
    counts: dict[str, int] = {}

    def publish(prefix: str) -> None:
        """The cheap, rights-gated passes: each re-reads its own rights per capture and never raises."""
        counts.update({prefix + "company_clip_" + key: value
                       for key, value in company_clip_tick(args.storage_root, stop_reason).items()})
        counts.update({prefix + "company_simulation_" + key: value
                       for key, value in company_simulation_tick(args.storage_root, stop_reason).items()})
    # First, so a job handed off a minute ago is shown to companies without waiting behind any job's paid
    # Atlas steps; again after them, so a room or video that became ready in this pass is published in it.
    publish("before_atlas_")
    failure: Exception | None = None
    try:
        counts.update(tick(args.storage_root, continue_seconds=continue_seconds_from_environment(),
                           stop_reason=stop_reason, budget_started=unit_started, end_overrun_steps=True))
        from .owned_capture_atlas_worker import tick_from_environment
        counts.update({"owned_" + key: value for key, value in tick_from_environment().items()})
    except Exception as error:  # noqa: BLE001 - re-raised below, after the publication passes have run
        logger.warning("website_atlas_preview_tick_failed type=%s", type(error).__name__)
        failure = error
    counts.update({"scene_preview_" + key: value for key, value in scene_preview_tick(args.storage_root).items()})
    counts.update({"job_thumbnail_" + key: value for key, value in job_thumbnail_tick(args.storage_root, stop_reason).items()})
    publish("")
    print(json.dumps(counts, sort_keys=True), flush=True)
    if failure is not None:
        raise failure
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
