"""Single fail-closed admission chokepoint for canonical paid allocators."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import os
import time
from typing import Any, Mapping


PAID_LANE_ADMISSION_SCHEMA_VERSION = "paid_lane_admission.v1"
#: GPU lanes are gone (owner decision 2026-12-16: SpAItial Proxima-1 is the only reconstruction and
#: simulation provider). ``provider_reconstruction_api`` is the SpAItial scan the website job's cap pays for.
PAID_RESOURCE_CLASSES = frozenset(
    {
        "cloud_run_cpu_job",
        "cpu_build",
        "evaluator_api",
        "fullenrich_work_email",
        "openai_api_candidate",
        "parallel_findall",
        "provider_reconstruction_api",
    }
)
_GRANT_ISSUER = object()


@dataclass(frozen=True)
class PaidResourceAdmissionGrant:
    resource_class: str
    schema_version: str
    _issuer: object = field(repr=False, compare=False)
    allocation_binding_digest: str | None = None
    _lease_check: Any = field(default=None, repr=False, compare=False)


class PaidResourceAdmissionBlocked(RuntimeError):
    def __init__(self, blockers: list[str]):
        self.blockers = blockers
        super().__init__("paid_resource_admission_blocked:" + ",".join(blockers))


class PaidResourceAlreadyReserved(PaidResourceAdmissionBlocked):
    """The website already holds this exact reservation (``already_reserved``) and this run holds no record of it, so
    the answer pays nothing here: the same refusal every caller has always seen (``paid_resource_admission_not_admitted``).
    ``admission`` is the website's answer, kept so a caller that proves it sent nothing under that hold can set it aside
    and reserve again under a new binding, the old hold still counted (``meta_sam31``)."""

    def __init__(self, blockers: list[str], admission: Mapping[str, Any]):
        super().__init__(blockers)
        self.admission = dict(admission)


def _monthly_budget_blockers(resource_class: str) -> list[str]:
    explicit = os.getenv("BLUEPRINT_GCP_MONTHLY_BUDGET_REPORT", "").strip()
    reconstruction = (resource_class == "provider_reconstruction_api"
                      and os.getenv("BLUEPRINT_GCP_BUDGET_GUARD_CONFIG", "").strip())
    if not explicit and not reconstruction:
        return []
    try:
        from blueprint_pipeline.gcp_monthly_budget_admission import admission_blockers, project_admission_blockers

        if explicit:
            return admission_blockers()
        project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        return project_admission_blockers(project) if project else ["gcp_monthly_budget_project_binding_missing"]
    except Exception:
        return ["gcp_monthly_budget_report_unavailable"]


#: What a paid admission does to spend. ``new_spend`` (the default) starts or
#: extends spend and is checked against the account monthly limit. ``stop`` only
#: stops, tears down or destroys what is already running; neither the account
#: limit nor the GCP monthly budget ever blocks it, so an operator can always stop spend. A stop must say so twice: the caller
#: passes ``spend_effect="stop"`` and the admission record it built carries
#: ``"spend_effect": "stop"``. Anything else is checked as new spend.
SPEND_EFFECT_NEW_SPEND = "new_spend"
SPEND_EFFECT_STOP = "stop"
SPEND_EFFECTS = frozenset({SPEND_EFFECT_NEW_SPEND, SPEND_EFFECT_STOP})


def _spend_effect_blockers(admission: Mapping[str, Any], spend_effect: str) -> tuple[list[str], bool]:
    """Blockers for the declared spend effect, and whether this is a clear stop."""
    if spend_effect not in SPEND_EFFECTS:
        return ["paid_resource_admission_spend_effect_invalid"], False
    if spend_effect != SPEND_EFFECT_STOP:
        return [], False
    if admission.get("spend_effect") != SPEND_EFFECT_STOP:
        return ["paid_resource_admission_spend_effect_mismatch"], False
    return [], True


def _account_monthly_limit_blockers(*, maximum_cost_usd: Any = None, meter_key: str | None = None,
                                    now: float | None = None) -> list[str]:
    """The account-wide monthly limit (``account_monthly_spend``).

    ``[]`` while the month, with the admissions journaled since its report,
    has room for this call: for ``maximum_cost_usd`` when the call names one,
    else while it is under its limit. With no limit file the production control
    plane refuses (``account_monthly_spend_limit_not_configured``); any other
    process has no limit and gets ``[]``.

    Checked where a new paid admission is made or about to be reserved, never
    for a clear stop (``spend_effect``) and never when an issued grant is
    re-validated: stops, work already admitted, teardown and reconciliation are
    never refused by it.
    """
    try:
        from blueprint_pipeline.account_monthly_spend import admission_blockers

        return admission_blockers(now=now, maximum_cost_usd=maximum_cost_usd, exclude_meter_key=meter_key)
    except Exception:
        return ["account_monthly_spend_limit_unavailable"]


def _account_clock() -> float:
    """The clock the account's month is judged by, so a grant is journaled at the moment it was judged."""
    try:
        from blueprint_pipeline.account_monthly_spend import _clock

        return float(_clock())
    except Exception:
        return time.time()


def _call_cost(admission: Mapping[str, Any], maximum_cost_usd: Any) -> Any:
    """The most the admitted call can cost, or None when nothing names it.

    The larger of the caller's figure and the admission's own (a website
    preparation receipt carries ``maximum_cost_usd``; a priced meter names
    ``held_usd``). A figure that is no amount is returned as it is, so the
    account check refuses it by name instead of judging the call without it.
    """
    from .paid_spend_meter import money

    meter = admission.get("meter") if isinstance(admission.get("meter"), Mapping) else {}
    named = [value for value in (maximum_cost_usd, admission.get("maximum_cost_usd"), meter.get("held_usd"))
             if value is not None]
    amounts = [money(value) for value in named]
    for value, amount in zip(named, amounts):
        if amount is None:
            return value
    return max(amounts) if amounts else None


def require_paid_resource_budget(*, resource_class: str, maximum_cost_usd: Any = None,
                                 allocation_binding_digest: str | None = None) -> None:
    """Refuse a known budget blocker before reserving external sponsorship.

    This issues no grant. Dispatch still checks the complete admission and
    current budget again after the remote transaction.

    ``maximum_cost_usd`` is the most the call about to be reserved can cost:
    with it the account's month must have room for that call; a caller with no
    amount is refused only once the month reaches its limit.
    ``allocation_binding_digest`` names that reservation, so a grant already
    journaled for it is not counted beside its cost.
    """
    blockers = _monthly_budget_blockers(resource_class)
    blockers.extend(_account_monthly_limit_blockers(maximum_cost_usd=maximum_cost_usd,
                                                    meter_key=allocation_binding_digest))
    if resource_class not in PAID_RESOURCE_CLASSES:
        blockers.append("paid_resource_class_invalid")
    if blockers:
        raise PaidResourceAdmissionBlocked(sorted(set(blockers)))


def require_paid_resource_admission(
    admission: Mapping[str, Any],
    *,
    resource_class: str,
    expected_schema_version: str,
    spend_effect: str = SPEND_EFFECT_NEW_SPEND,
    maximum_cost_usd: Any = None,
) -> PaidResourceAdmissionGrant:
    """Return an in-process grant or raise before a provider mutation.

    ``spend_effect="stop"`` marks an admission that only stops or destroys
    running spend; see ``SPEND_EFFECTS``.

    ``maximum_cost_usd`` is the most this call can cost; the admission's own
    figure counts too (``_call_cost``). With one, new spend is admitted only
    when the account's month has room for it, and the grant is journaled at it,
    so the calls judged before the next report count it. The account check and
    the journal line are taken under one lock (``paid_spend_meter.admission_lock``).
    """
    from .core.handoff_lease import handoff_lease_checkpoint, current_handoff_lease_check
    from .paid_spend_meter import (JOURNAL_UNWRITABLE, JournalUnwritable, admission_lock, admission_meter_key,
                                   meter_chokepoint_admission, money)

    handoff_lease_checkpoint("paid_resource_admission")
    effect_blockers, clear_stop = _spend_effect_blockers(admission, spend_effect)
    blockers: list[str] = list(effect_blockers)
    if not clear_stop:
        # A budget refuses new spend only. A stop refused for a budget reason
        # would leave the spend it was meant to end running.
        blockers.extend(_monthly_budget_blockers(resource_class))
    if resource_class not in PAID_RESOURCE_CLASSES:
        blockers.append("paid_resource_class_invalid")
    admission_resource_class = admission.get("resource_class")
    if (admission_resource_class is not None and admission_resource_class != resource_class) or (
        expected_schema_version == PAID_LANE_ADMISSION_SCHEMA_VERSION
        and admission_resource_class is None
    ):
        blockers.append("paid_resource_admission_class_mismatch")
    if admission.get("schema_version") != expected_schema_version:
        blockers.append("paid_resource_admission_schema_invalid")
    if admission.get("status") != "admitted":
        blockers.append("paid_resource_admission_not_admitted")
    raw_blockers = admission.get("blockers")
    if raw_blockers not in ([], None):
        blockers.append("paid_resource_admission_has_blockers")
    # A stop is judged against no budget, so it names no cost and waits on no lock.
    cost = None if clear_stop else _call_cost(admission, maximum_cost_usd)
    with nullcontext() if clear_stop else admission_lock():
        moment = _account_clock()
        if not clear_stop:
            blockers.extend(_account_monthly_limit_blockers(maximum_cost_usd=cost,
                                                            meter_key=admission_meter_key(admission), now=moment))
        if blockers:
            raise PaidResourceAdmissionBlocked(sorted(set(blockers)))
        # Every grant is metered against its job (``paid_spend_meter``). The account's month counts the grants it
        # journals, so new spend whose line cannot be written while the meter root exists is refused (stress round 2:
        # a full disk let every grant through unseen); a clear stop is never refused for it.
        try:
            meter_chokepoint_admission(admission, resource_class=resource_class,
                                       schema_version=expected_schema_version,
                                       spend_effect=SPEND_EFFECT_STOP if clear_stop else SPEND_EFFECT_NEW_SPEND,
                                       now=moment, maximum_cost_usd=money(cost))
        except JournalUnwritable:
            if not clear_stop:
                raise PaidResourceAdmissionBlocked([JOURNAL_UNWRITABLE]) from None
    return PaidResourceAdmissionGrant(
        resource_class=resource_class,
        schema_version=expected_schema_version,
        allocation_binding_digest=(
            str(admission.get("allocation_binding_digest"))
            if admission.get("allocation_binding_digest") is not None
            else None
        ),
        _issuer=_GRANT_ISSUER,
        _lease_check=current_handoff_lease_check(),
    )


def require_paid_resource_admission_grant(
    grant: PaidResourceAdmissionGrant | None,
    *,
    resource_class: str,
    allocation_binding_digest: str | None = None,
    require_allocation_binding: bool = False,
    permit_reconciliation: bool = False,
) -> None:
    """Validate the opaque in-process capability issued by the chokepoint."""

    if not permit_reconciliation:
        from .core.handoff_lease import handoff_lease_checkpoint
        if isinstance(grant, PaidResourceAdmissionGrant) and grant._lease_check is not None:
            grant._lease_check("paid_provider_effect")
        else:
            handoff_lease_checkpoint("paid_provider_effect")
    blockers: list[str] = _monthly_budget_blockers(resource_class)
    if not isinstance(grant, PaidResourceAdmissionGrant):
        blockers.append("paid_resource_admission_grant_missing")
    else:
        if grant._issuer is not _GRANT_ISSUER:
            blockers.append("paid_resource_admission_grant_issuer_invalid")
        if grant.resource_class != resource_class:
            blockers.append("paid_resource_admission_grant_class_mismatch")
        if require_allocation_binding and not grant.allocation_binding_digest:
            blockers.append("paid_resource_admission_grant_binding_missing")
        if (
            allocation_binding_digest is not None
            and grant.allocation_binding_digest != allocation_binding_digest
        ):
            blockers.append("paid_resource_admission_grant_binding_mismatch")
    if blockers:
        raise PaidResourceAdmissionBlocked(blockers)


def build_paid_lane_admission(
    *,
    resource_class: str,
    blockers: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Normalize an existing lane's checks into the one shared admission shape.

    Provider-specific preflights may remain richer, but no paid mutation may
    treat their bespoke status fields as an alternate admission mechanism.
    The caller passes every blocker accumulated immediately before mutation,
    then calls :func:`require_paid_resource_admission` on this record.
    """

    normalized = sorted({str(item).strip() for item in blockers if str(item).strip()})
    if resource_class not in PAID_RESOURCE_CLASSES:
        normalized.append("paid_resource_class_invalid")
    return {
        "schema_version": PAID_LANE_ADMISSION_SCHEMA_VERSION,
        "status": "admitted" if not normalized else "blocked",
        "resource_class": resource_class,
        "blockers": normalized,
        "provider_mutations_performed": 0,
        "raw_secret_values_recorded": False,
    }
