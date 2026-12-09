"""Persistent owner intent, distinct from immutable release-bound execution attempts.

Only an authenticated intake service may issue these records. A record copied
directly into a database is not an execution capability. This module never
allocates resources and does not substitute user declarations for source proof.
"""

from __future__ import annotations

from .task_evaluation_scene_retirement_access import scene_participant
import fcntl
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from .task_evaluation_scene_intent_storage import (
    _scene_publisher_checkpoint,
    write_exclusive,
)

from .control_plane_registered_reference_gate import _publisher_checkpoint, _publisher_observation  # noqa: F401 - compatibility re-export
from .task_evaluation_launch_preparation_queue import (
    _write_launch_preparation_record_exclusive_locked as _write_exclusive_native,  # noqa: F401
)
from .task_evaluation_scene_execution_budget_evidence import (
    ATTEMPT_GRANT_FIELD,
    effective_execution_budget,
    validate_attempt_execution_budget,
)
from .task_evaluation_scene_execution_window_evidence import effective_execution_expiry
from .task_evaluation_scene_intent_contracts import (
    _COMMIT,
    _DIGEST,
    _ID,
    ARTICULATION_JOINT_TYPES,
    ATTEMPT_SCHEMA,
    CLIENTS_ENV,
    CONFIGURED_CONTROLS_FIELDS,
    CONFIGURED_CONTROLS_RETIRED_BLOCKER,
    INTENT_SCHEMA,
    NAVIGATION_STRATEGY,
    REQUEST_SCHEMA,
    ROOT_ENV,
    SUPPORTED_POLICY_CANDIDATE_IDS,
    TASK_STRATEGIES,
    SceneIntakeError,
    _identifier,
    _number,
    _read,
    _require,
    _seal,
    canonical_digest,
    validate_request,
)
from .validation_file_digests import file_digest_scope

TERMINAL_SETTLEMENT_SCHEMA = "task_evaluation_terminal_scene_attempt_settlement.v1"
_DEPENDENT_ROW_PREFIXES = ("scene-configuration-", "controls-")


def _dependent_row_id(attempt_id: str) -> bool:
    """Rows a scene attempt reserves for its own scene-configuration and controls phases."""
    return attempt_id.startswith(_DEPENDENT_ROW_PREFIXES)






#: Set on a scene-configuration row that is its intent's own paid attempt: an
#: intent with no paid source row (a Website scene's source is a $0 preparation
#: attempt). Only rows reserved since 2026-11-10 carry it, so an intent already
#: in flight counts its paid attempts from then on and is never refused for
#: rows it reserved before the count existed.
PAID_ATTEMPT_FIELD = "counts_as_paid_attempt"


def _source_row(row: Mapping[str, Any]) -> bool:
    return not _dependent_row_id(str(row.get("attempt_id") or "")) and not row.get("visual_review_correction")


def _counted_scene_configuration_attempts(directory: Path, rows: list[dict[str, Any]]) -> int:
    """Marked scene-configuration rows that hold, or may have spent, money.

    A settled row whose evidence proves it spent nothing (its retained hold is
    $0) is no paid attempt; a live row, or one keeping any hold, is one.
    """
    from .task_evaluation_retained_controls_evidence import validated_cancellation
    count = 0
    for row in rows:
        if row.get(PAID_ATTEMPT_FIELD) is not True:
            continue
        cancellation = validated_cancellation(directory, row)
        hold = _settled_hold(cancellation)
        if cancellation is None or hold is not None and Decimal(str(hold["retained_spend_usd"])) > 0:
            count += 1
    return count


def _root(root: Path) -> Path:
    _require(not root.is_symlink(), "root_unsafe")
    _scene_publisher_checkpoint()
    root.mkdir(parents=True, exist_ok=True, mode=0o750)
    return root.resolve(strict=True)


@contextmanager
def _lock(root: Path):
    _scene_publisher_checkpoint()
    descriptor = os.open(root / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@scene_participant('queue_root')
@_publisher_observation
def stage_scene_intent(*, value: Mapping[str, Any], queue_root: str | Path,
                       authenticated_client: str, trusted_clients: set[str],
                       now: float | None = None) -> dict[str, Any]:
    from .control_plane_lane_experiment_errors import OwnerTargetVersionError
    from .control_plane_registered_reference_gate import refuse_registered_references
    try:
        refuse_registered_references(value, queue_root)
    except OwnerTargetVersionError as exc:
        # Preserve the public intake refusal type before any native mutation.
        # Codes are fixed/screened; no rejected destination is used for a receipt.
        raise SceneIntakeError(exc.code) from None
    _require(bool(authenticated_client) and authenticated_client in trusted_clients,
             "issuer_not_authorized")
    moment = datetime.now(timezone.utc).timestamp() if now is None else now
    request = validate_request(value, now=moment)
    # Retired with control search (owner, 2026-12-09): refused before anything is written.
    _require(not any(key in request["task"] for key in CONFIGURED_CONTROLS_FIELDS), CONFIGURED_CONTROLS_RETIRED_BLOCKER)
    from .website_preparation_revision_identity import requires_retained_authority
    if requires_retained_authority(request):
        from .website_preparation_authority import require_retained_preparation_authority
        try:
            moment = require_retained_preparation_authority(request=request, queue_root=queue_root, now=moment)
        except (ValueError, OSError, KeyError, TypeError):
            raise SceneIntakeError("scene_intake_preparation_authority_invalid") from None
    root = _root(Path(queue_root))
    # Tenant plus user plus idempotency key: another owner cannot alias this intent.
    identity = canonical_digest({"owner": request["owner"], "submission_id": request["submission_id"]})
    intent_id = "scene-" + identity.removeprefix("sha256:")
    with _lock(root):
        directory = root / intent_id
        _require(not directory.is_symlink(), "record_unsafe")
        _scene_publisher_checkpoint()
        directory.mkdir(mode=0o750, exist_ok=True)
        path = directory / "intent.json"
        if path.exists():
            intent = _read(path, "intent_digest")
            _require(intent["request"] == request, "idempotency_conflict")
        else:
            intent = _seal({"schema_version": INTENT_SCHEMA, "intent_id": intent_id,
                "request": request, "authenticated_issuer": authenticated_client,
                "accepted_at_epoch": moment, "source_content_digest": request["source"]["content_digest"],
                "task_content_digest": canonical_digest(request["task"]),
                "provider_mutation_performed": False}, "intent_digest")
            write_exclusive(path, intent)
    return _seal({"schema_version": "task_evaluation_scene_intake_receipt.v1",
                  "status": "accepted", "intent_id": intent_id, "intent_digest": intent["intent_digest"],
                  "request_digest": canonical_digest(request),
                  "provider_mutation_performed_inside_http_request": False}, "receipt_digest")


def _settled_hold(cancellation: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The hold a row settled after a terminal attempt keeps against the cap.

    ``None`` for a live row and for a never-started cancellation, which
    releases everything. Reservation and the status read share this, so the
    status reports the same figure ``committed_spend_usd`` counts.
    """
    if cancellation is None or cancellation.get("schema_version") != TERMINAL_SETTLEMENT_SCHEMA:
        return None
    from .task_evaluation_terminal_scene_attempt_settlement import budget_retained_hold
    return budget_retained_hold(cancellation)


def _committed_holds(root: Path, directory: Path, intent: Mapping[str, Any],
                     rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Decimal, int]:
    """Live attempt rows, then the settled exposure and attempt count the caps already carry.

    A settled row is not a refund: it keeps the hold its evidence cannot
    prove unspent and, for the retired source attempt, its place in the
    paid-attempt count (2026-09-13 audit). Never-started cancellations
    release everything.
    """
    from .task_evaluation_retained_controls_evidence import validated_cancellation
    from .website_preparation_revision import shared_reserved_budget
    settled_exposure, settled_attempts = shared_reserved_budget(root, directory, intent)
    live_rows = []
    for row in rows:
        cancellation = validated_cancellation(directory, row)
        hold = _settled_hold(cancellation)
        if cancellation is None:
            live_rows.append(row)
        elif hold is not None:
            settled_exposure += Decimal(str(hold["retained_spend_usd"]))
            settled_attempts += 1 if hold["counts_as_attempt"] else 0
    return live_rows, settled_exposure, settled_attempts


def committed_spend_usd(directory: str | Path, intent: Mapping[str, Any]) -> Decimal:
    """What an intent's holds already commit against its spend cap, as reservation counts them.

    Read without the intake lock, to size a new attempt before it is built;
    reservation recounts under the lock, so a race can only refuse, never
    overspend.
    """
    directory = Path(directory)
    rows = [_read(path, "attempt_digest") for path in (directory / "attempts").glob("*.json")]
    live, settled, _ = _committed_holds(directory.parent, directory, intent, rows)
    return sum((Decimal(str(row["maximum_spend_usd"])) for row in live), settled)


def scene_spend_budget(intent: Mapping[str, Any]) -> dict[str, Any]:
    """The budget every new reservation of ``intent`` is checked against (owner decision 2026-11-19).

    It is what the intent's grant sealed (``request.execution``), never above the job's spending cap
    (``website_job_spend_cap``). Nothing raises it: owner grants and automatic extensions are gone.
    Their records from before (``execution-budget-extensions/``, ``standing-budget-extensions/``) stay
    on disk, and an attempt reserved under one still validates against it
    (``validate_attempt_execution_budget``), but they add nothing to a new reservation. So an in-flight
    intent whose holds already pass its sealed figure reserves nothing more, and its outcome is
    ``spending_cap_reached``.
    """
    from .website_job_spend_cap import per_job_cap_usd
    execution = intent["request"]["execution"]
    return {"max_total_spend_usd": min(Decimal(str(execution["max_total_spend_usd"])), per_job_cap_usd()),
            "max_paid_attempts": execution["max_paid_attempts"]}


@scene_participant('queue_root')
def reserve_scene_attempt(*, queue_root: str | Path, intent_id: str, attempt_id: str,
                          source_commit: str, runtime_digest: str, input_digest: str,
                          provider: str, maximum_spend_usd: float,
                          now: float | None = None,
                          recovery_from_attempt_id: str | None = None,
                          recovery_evidence: dict[str, Any] | None = None,
                          visual_review_authority: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Debit maximum exposure before dispatch; retries never reset the cap (``scene_spend_budget``)."""
    _require(_identifier(intent_id) and _identifier(attempt_id), "attempt_id_invalid")
    _require(_COMMIT.fullmatch(source_commit) is not None and _DIGEST.fullmatch(runtime_digest) is not None
             and _DIGEST.fullmatch(input_digest) is not None, "attempt_identity_invalid")
    _require(_number(maximum_spend_usd) and maximum_spend_usd > 0, "attempt_spend_invalid")
    root = _root(Path(queue_root))
    moment = datetime.now(timezone.utc).timestamp() if now is None else now
    with _lock(root):
        directory = root / intent_id
        _require(not directory.is_symlink(), "record_unsafe")
        intent = _read(directory / "intent.json", "intent_digest")
        # Owner, 2026-11-07: a navigation intake reserves $0 and grants no construction allowance;
        # its intent completes without paid configuration, so it can hold no attempt at all.
        _require(intent["request"]["task"].get("strategy") != NAVIGATION_STRATEGY,
                 "navigation_intent_reserves_nothing")
        from .website_preparation_revision_identity import requires_retained_authority
        if requires_retained_authority(intent["request"]):
            trusted = {item.strip() for item in os.getenv(CLIENTS_ENV, "blueprint-webapp").split(",") if item.strip()}
            _require(intent.get("authenticated_issuer") in trusted, "issuer_not_authorized")
            from .website_preparation_authority import require_retained_preparation_authority
            try:
                moment = require_retained_preparation_authority(request=intent["request"], queue_root=root, now=moment)
            except (ValueError, OSError, KeyError, TypeError):
                raise SceneIntakeError("scene_intake_preparation_authority_invalid") from None
        execution = intent["request"]["execution"]
        _require(not (directory / "revoked.json").exists(), "authority_revoked")
        _require(moment < effective_execution_expiry(directory, intent), "authority_expired")
        _require(provider in execution["allowed_providers"], "provider_not_authorized")
        attempts = directory / "attempts"
        _require(not attempts.is_symlink(), "record_unsafe")
        attempts.mkdir(mode=0o750, exist_ok=True)
        body = {"schema_version": ATTEMPT_SCHEMA, "intent_id": intent_id,
                "intent_digest": intent["intent_digest"], "attempt_id": attempt_id,
                "source_commit": source_commit, "runtime_digest": runtime_digest,
                "input_digest": input_digest, "provider": provider,
                "maximum_spend_usd": maximum_spend_usd, "status": "reserved"}
        if visual_review_authority is not None:
            from .task_evaluation_visual_review_authority import read_authority
            grant = read_authority(directory=directory, source_attempt_id=str(visual_review_authority.get('source_attempt_id')),
                admission=True, now=moment)
            _require(grant is not None and grant == dict(visual_review_authority)
                and provider == 'openai' and maximum_spend_usd <= grant['maximum_cost_usd']
                and recovery_from_attempt_id is None and recovery_evidence is None,
                'visual_review_correction_authority_invalid')
            body['visual_review_correction'] = {'scope':'placement_visual_review_only',
                'authority_digest':grant['authority_digest'],'source_attempt_id':grant['source_attempt_id']}
        path = attempts / (attempt_id + ".json")
        from .task_evaluation_retained_controls_evidence import validated_cancellation
        if path.exists():
            _require(validated_cancellation(directory, _read(path, "attempt_digest")) is None,
                     "attempt_cancelled_before_execution")
        _require((recovery_from_attempt_id is None) == (recovery_evidence is None),
                 "recovery_lineage_required")
        if recovery_from_attempt_id is not None:
            _require(_identifier(recovery_from_attempt_id) and recovery_from_attempt_id != attempt_id,
                     "recovery_new_attempt_required")
            prior = _read(attempts / (recovery_from_attempt_id + ".json"), "attempt_digest")
            # A never-started cancellation has nothing to recover from. A terminal
            # settlement is the opposite case: the predecessor ran to a terminal state
            # and only its unspent hold was released, so its authorized recovery stays
            # admissible (2026-09-13 audit: settling first stranded every retry).
            prior_cancellation = validated_cancellation(directory, prior)
            _require(prior_cancellation is None
                     or prior_cancellation.get("schema_version") == TERMINAL_SETTLEMENT_SCHEMA,
                     "recovery_prior_attempt_cancelled")
            _require(prior["intent_digest"] == intent["intent_digest"] and prior["provider"] == provider,
                     "recovery_prior_attempt_mismatch")
            # An idempotent read must not require fresh inventory after the
            # reservation has already been durably debited.
            if path.exists():
                existing = _read(path, "attempt_digest")
                validate_attempt_execution_budget(directory, intent, existing)
                _require(all(existing.get(k) == v for k, v in body.items())
                         and existing.get("recovery", {}).get("prior_attempt_id") == recovery_from_attempt_id
                         and existing["recovery"].get("evidence") == recovery_evidence,
                         "attempt_immutable_conflict")
                return existing
            rows = [_read(p, "attempt_digest") for p in attempts.glob("*.json")]
            _require(not any(row.get("recovery", {}).get("prior_attempt_id") == recovery_from_attempt_id
                             for row in rows), "recovery_successor_already_reserved")
            from .task_evaluation_scene_recovery import (
                MAX_MARKET_MISS_RECOVERIES,
                MAX_PREALLOCATION_CAPACITY_RECOVERIES,
                validate_recovery_evidence,
            )
            recovery = validate_recovery_evidence(recovery_evidence,
                prior_attempt=prior, provider=provider, now=moment)
            # `max_retries` is the owner's consent to automatic retries at all, and its
            # count is spent by attempts that reached the provider. A $0 marketplace miss
            # (no instance ever created) draws on its own bounded budget; rows sealed
            # before budgets existed count as ordinary retries.
            _require(execution["max_retries"] > 0, "retry_cap_exhausted")
            budgets = [(row.get("recovery") or {}).get("budget", "retry") for row in rows if "recovery" in row]
            if recovery["budget"] == "preallocation_capacity":
                _require(budgets.count("preallocation_capacity") < MAX_PREALLOCATION_CAPACITY_RECOVERIES,
                         "preallocation_capacity_recovery_cap_exhausted")
            elif recovery["budget"] == "market_miss":
                _require(budgets.count("market_miss") < MAX_MARKET_MISS_RECOVERIES,
                         "market_miss_recovery_cap_exhausted")
            else:
                _require(budgets.count("retry") < execution["max_retries"], "retry_cap_exhausted")
            body["recovery"] = recovery
        if path.exists():
            existing = _read(path, "attempt_digest")
            validate_attempt_execution_budget(directory, intent, existing)
            _require(all(existing.get(k) == v for k, v in body.items())
                     and ("recovery" in existing) == ("recovery" in body), "attempt_immutable_conflict")
            return existing
        # Only new debits use the new cap. Retained rows are checked against the authority they were sealed with.
        budget = scene_spend_budget(intent)
        _require(Decimal(str(maximum_spend_usd)) <= budget["max_total_spend_usd"], "attempt_spend_exceeds_authorized_limit")
        rows = [_read(p, "attempt_digest") for p in attempts.glob("*.json")]
        if visual_review_authority is not None:
            _require(not any((row.get('visual_review_correction') or {}).get('authority_digest')
                == visual_review_authority['authority_digest'] for row in rows), 'visual_review_correction_already_reserved')
        # An intent without a paid source row pays through its scene-configuration
        # rows; each is one of its max_paid_attempts (finding 5, 2026-11-10).
        own_paid_attempt = (visual_review_authority is None and attempt_id.startswith("scene-configuration-")
                            and not any(_source_row(row) for row in rows))
        if own_paid_attempt:
            _require(_counted_scene_configuration_attempts(directory, rows) + 1 <= budget["max_paid_attempts"],
                     "attempt_cap_exhausted")
            body[PAID_ATTEMPT_FIELD] = True
        rows, settled_exposure, settled_attempts = _committed_holds(root, directory, intent, rows)
        # The owner-approved single visual correction is an explicit additional
        # review, never an extra GPU attempt. All ordinary attempts keep their
        # original count limit; every hold still counts toward the spend cap.
        # A paid attempt is its source row: the scene-configuration and controls
        # rows are holds of that same attempt, never attempts of their own.
        ordinary = []
        for row in rows:
            correction = row.get('visual_review_correction')
            if correction is None:
                if not _dependent_row_id(str(row.get("attempt_id") or "")):
                    ordinary.append(row)
                continue
            from .task_evaluation_visual_review_authority import read_authority
            grant = read_authority(directory=directory,source_attempt_id=correction['source_attempt_id'])
            _require(grant is not None and correction.get('authority_digest') == grant['authority_digest']
                and correction.get('scope') == 'placement_visual_review_only'
                and row['provider'] == 'openai' and row['maximum_spend_usd'] <= grant['maximum_cost_usd'],
                'stored_visual_review_correction_invalid')
        if visual_review_authority is None:
            dependent = _dependent_row_id(attempt_id)
            if dependent and len(ordinary) + settled_attempts >= budget["max_paid_attempts"]:
                _require(any(row['source_commit'] == source_commit for row in ordinary),
                         'dependent_source_attempt_required')
            _require(len(ordinary) + settled_attempts + (0 if dependent else 1)
                     <= budget["max_paid_attempts"], "attempt_cap_exhausted")
        for row in rows:
            validate_attempt_execution_budget(directory, intent, row)
        # What the intent already spent or holds (every retry included) plus this attempt's quote.
        exposure = sum((Decimal(str(row["maximum_spend_usd"])) for row in rows), settled_exposure)
        required = exposure + Decimal(str(maximum_spend_usd))
        _require(required <= budget["max_total_spend_usd"], "spend_cap_exhausted")
        result = _seal({**body, "reserved_at_epoch": moment}, "attempt_digest")
        validate_attempt_execution_budget(directory, intent, result)
        write_exclusive(path, result)
        return result


@file_digest_scope()
def scene_intent_status(*, queue_root: str | Path, intent_id: str,
                        now: float | None = None) -> dict[str, Any]:
    """Public projection from retained records; a status read never changes state."""
    _require(_identifier(intent_id), "intent_id_invalid")
    root = Path(queue_root)
    directory = root / intent_id
    _require(root.is_dir() and not root.is_symlink() and not directory.is_symlink(), "root_unsafe")
    intent = _read(directory / "intent.json", "intent_digest")
    moment = datetime.now(timezone.utc).timestamp() if now is None else now
    status, phase, blockers, result_reference = "accepted", None, [], None
    result_run_id = None
    progress_path = directory / "progression.json"
    if progress_path.exists():
        progress = _read(progress_path, "progression_digest")
        _require(progress.get("intent_digest") == intent["intent_digest"], "progression_binding_invalid")
        permitted = {"accepted", "preparing", "awaiting_source", "awaiting_execution", "running",
                     "completed", "needs_input", "blocked"}
        _require(progress.get("status") in permitted, "progression_status_invalid")
        status = progress["status"]
        phase = progress.get("phase")
        _require(phase is None or _identifier(phase), "progression_phase_invalid")
        raw_blockers = progress.get("blockers", [])
        _require(isinstance(raw_blockers, list), "progression_blockers_invalid")
        # Internal diagnostics stay in worker receipts; never return paths,
        # secrets, or arbitrary exception text as a customer-facing blocker.
        blockers = sorted({str(b).split(":", 1)[0] for b in raw_blockers
                           if re.fullmatch(r"[a-z][a-z0-9_:-]{0,255}", str(b))})
        result_reference = progress.get("result_reference")
        result_run_id = (progress.get("state") or {}).get("result_run_id")
        _require(result_run_id is None or _identifier(result_run_id), "result_run_id_invalid")
        from .website_navigation_preparation_result import (
            RESULT_PHASE as NAVIGATION_PHASE, RESULT_SCHEMA as NAVIGATION_RESULT,
            validate_navigation_preparation_result,
        )
        if phase == "family_native_prepared":
            _require(isinstance(result_reference, Mapping)
                     and result_reference.get("schema_version") == "website_task_family_preparation_result.v1",
                     "result_reference_invalid")
        if phase == NAVIGATION_PHASE:
            _require(isinstance(result_reference, Mapping)
                     and result_reference.get("schema_version") == NAVIGATION_RESULT, "result_reference_invalid")
        if isinstance(result_reference, Mapping) and result_reference.get("schema_version") == NAVIGATION_RESULT:
            try:
                validate_navigation_preparation_result(result_reference, request=intent["request"],
                                                       status=status, phase=phase)
            except (ValueError, KeyError, TypeError):
                raise SceneIntakeError("scene_intake_result_reference_invalid") from None
        elif (isinstance(result_reference, Mapping)
                and result_reference.get("schema_version") == "website_task_family_preparation_result.v1"):
            from .task_family_dispatch_contracts import validate_family_preparation_result_reference
            try:
                validate_family_preparation_result_reference(result_reference, request=intent["request"],
                    status=status, phase=phase)
            except (ValueError, KeyError, TypeError):
                raise SceneIntakeError("scene_intake_result_reference_invalid") from None
        elif result_reference is not None:
            _require(isinstance(result_reference, Mapping)
                     and set(result_reference) == {"uri", "digest", "size_bytes"}
                     and isinstance(result_reference["digest"], str)
                     and _DIGEST.fullmatch(result_reference["digest"]) is not None
                     and type(result_reference["size_bytes"]) is int and result_reference["size_bytes"] > 0
                     and isinstance(result_reference["uri"], str)
                     and result_reference["uri"].startswith(("https://", "s3://", "b2://", "gs://", "r2://"))
                     and "?" not in result_reference["uri"], "result_reference_invalid")
        _require(status != "completed" or result_reference is not None, "completed_result_missing")
    attempts_path = directory / "attempts"
    _require(not attempts_path.is_symlink(), "record_unsafe")
    attempts = []
    for path in sorted(attempts_path.glob("*.json")):
        row = _read(path, "attempt_digest")
        _require(row.get("intent_digest") == intent["intent_digest"], "attempt_binding_invalid")
        validate_attempt_execution_budget(directory, intent, row)
        attempts.append({key: row[key] for key in (
            "attempt_id", "source_commit", "runtime_digest", "input_digest", "provider",
            "maximum_spend_usd", "status")})
        from .task_evaluation_retained_controls_evidence import validated_cancellation
        cancellation = validated_cancellation(directory, row)
        if cancellation is not None:
            attempts[-1]["status"] = "cancelled_before_execution"
        hold = _settled_hold(cancellation)
        if hold is not None:
            # A settlement is not a refund: the row keeps the hold its evidence
            # cannot prove unspent, the figure reservation counts. The WebApp's
            # job ceiling reads it; without it a settled row counted as nothing.
            attempts[-1]["retained_spend_usd"] = hold["retained_spend_usd"]
            attempts[-1]["retained_spend_basis"] = hold["basis"]
    # Expiry and revocation close the authority to admit *new* execution. They
    # do not erase the status of an attempt that was already reserved while the
    # authority was valid. Keep that attempt's running or terminal failure
    # visible so the owner and Website can continue a read-only closeout. The
    # paid attempt records live under ``attempts``; preparation-only records use
    # the separate ``preparation-attempts`` namespace and therefore cannot keep
    # an unexecuted intent alive after its authority ends.
    execution_attempt_reserved = bool(attempts)
    authority_blocker = None
    if (directory / "revoked.json").exists():
        authority_blocker = "scene_intake_authority_revoked"
    elif moment >= effective_execution_expiry(directory, intent):
        authority_blocker = "scene_intake_authority_expired"
    if status != "completed" and authority_blocker is not None:
        if execution_attempt_reserved:
            if authority_blocker not in blockers:
                blockers = [*blockers, authority_blocker]
        else:
            status, blockers = ("revoked" if authority_blocker.endswith("revoked") else "expired"), [authority_blocker]
    # C-04: the job's one outcome, only once it has one (the WebApp's status
    # schema is strict, so an absent field stays absent). Completed has none.
    from .task_evaluation_scene_outcome import SceneOutcomeError, status_outcome
    try:
        outcome = status_outcome(directory, intent, status=status, blockers=blockers, now=moment)
    except SceneOutcomeError:
        raise SceneIntakeError("scene_intake_outcome_invalid") from None
    return _seal({"schema_version": "task_evaluation_scene_intent_status.v1", "intent_id": intent_id,
        "intent_digest": intent["intent_digest"], "request_digest": canonical_digest(intent["request"]),
        "owner": intent["request"]["owner"], "status": status, "phase": phase, "blockers": blockers,
        "attempts": attempts, "result_reference": result_reference,
        **({"result_run_id": result_run_id} if result_run_id is not None else {}),
        **({"outcome": outcome} if outcome is not None else {}),
        "effective_execution_budget": effective_execution_budget(directory, intent),
        "provider_mutation_performed_by_status_read": False}, "status_digest")


def revoke_scene_intent(*, queue_root: str | Path, intent_id: str, intent_digest: str,
                        owner: Mapping[str, Any], now: float | None = None,
                        revocation_cause: str | None = None) -> dict[str, Any]:
    """Revoke future admissions without deleting evidence or pretending to stop a GPU.

    The receipt records why (G-05): ``revocation_cause`` is the code the WebApp revoked for
    (``source_revoked`` is the site's own withdrawal; any other code is Blueprint's), or
    ``unknown`` when the caller named none. The cause changes nothing the revocation does."""
    _require(_identifier(intent_id), "intent_id_invalid")
    _require(revocation_cause is None or (isinstance(revocation_cause, str)
                                          and re.fullmatch(r"[a-z][a-z0-9_]{0,95}", revocation_cause) is not None),
             "revocation_cause_invalid")
    root = Path(queue_root)
    directory = root / intent_id
    _require(root.is_dir() and not root.is_symlink() and not directory.is_symlink(), "root_unsafe")
    with _lock(root):
        intent = _read(directory / "intent.json", "intent_digest")
        _require(intent["intent_digest"] == intent_digest and intent["request"]["owner"] == owner,
                 "owner_or_intent_mismatch")
        path = directory / "revoked.json"
        if path.exists():
            return _read(path, "receipt_digest")
        receipt = _seal({"schema_version": "task_evaluation_scene_intent_revocation.v1",
            "intent_id": intent_id, "intent_digest": intent_digest, "owner": dict(owner),
            "status": "revoked", "revoked_at_epoch": datetime.now(timezone.utc).timestamp() if now is None else now,
            "scope": "future_execution", "provider_mutation_performed": False,
            "revocation_cause": revocation_cause or "unknown"}, "receipt_digest")
        write_exclusive(path, receipt)
        return receipt


# Preserve the original import surface while validation lives in pure readers.
__all__ = [
    'ARTICULATION_JOINT_TYPES',
    'ATTEMPT_GRANT_FIELD',
    'ATTEMPT_SCHEMA',
    'CLIENTS_ENV',
    'INTENT_SCHEMA',
    'REQUEST_SCHEMA',
    'ROOT_ENV',
    'SUPPORTED_POLICY_CANDIDATE_IDS',
    'TASK_STRATEGIES',
    'TERMINAL_SETTLEMENT_SCHEMA',
    '_COMMIT',
    '_DIGEST',
    '_ID',
    'SceneIntakeError',
    '_identifier',
    '_number',
    '_read',
    '_require',
    '_seal',
    'canonical_digest',
    'effective_execution_budget',
    'effective_execution_expiry',
    'reserve_scene_attempt',
    'revoke_scene_intent',
    'scene_spend_budget',
    'scene_intent_status',
    'stage_scene_intent',
    'validate_attempt_execution_budget',
    'validate_request',
    'write_exclusive',
]
