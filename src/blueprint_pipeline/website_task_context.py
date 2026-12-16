"""Read the website's confirmed task immediately before scene preparation.

The original upload manifest is never rewritten to impersonate a later
confirmation. The authenticated snapshot is retained as derived run evidence.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit

from .safe_outbound_http import pinned_api_policy
from .safe_outbound_http import request as safe_request
from .webapp_sync import _pipeline_sync_headers, load_pipeline_sync_token, validated_https_sync_url
from .website_task_context_contracts import validate_website_task_context as validate_website_task_context


def load_current_website_task_context(
    *, request_id: str, scene_id: str, capture_id: str,
    purpose: str | None = None,
) -> dict[str, Any]:
    """One authenticated bounded read; errors hold preparation without fallback."""
    payload: dict[str, Any] = {"request_id": request_id, "scene_id": scene_id}
    if purpose is not None:
        if purpose != "scene_preparation":
            raise ValueError("website_task_context_purpose_invalid")
        payload["purpose"] = purpose
    value = website_webapp_request(capture_id=capture_id, operation="task-context", payload=payload)
    return validate_website_task_context(value, request_id=request_id,
                                         scene_id=scene_id, capture_id=capture_id, purpose=purpose)


#: What the signed transport carries to the WebApp, each by its own route
#: (``/api/internal/pipeline/creator-captures/{capture}/{operation}``).
WEBSITE_OPERATIONS = frozenset({
    "task-context", "preparation-spend", "preparation-settlement", "company-clip", "company-simulation",
    "job-thumbnail", "preparation-status",
})
#: Operations that change something at the WebApp: the job's lease is proven current first.
_EFFECT_OPERATIONS = frozenset({"preparation-spend", "company-clip", "company-simulation", "job-thumbnail"})


def website_webapp_request(*, capture_id: str, operation: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Use the existing signed transport for private preparation control data."""
    if operation in _EFFECT_OPERATIONS:
        from .core.handoff_lease import handoff_lease_checkpoint
        handoff_lease_checkpoint("website_control_effect:" + operation)
    if operation not in WEBSITE_OPERATIONS:
        raise ValueError("website_control_operation_invalid")
    configured = os.getenv("PIPELINE_SYNC_WEBAPP_URL", "").strip()
    if not configured:
        raise ValueError("website_task_context_webapp_url_missing")
    parsed = urlsplit(validated_https_sync_url(configured))
    origin = f"{parsed.scheme}://{parsed.netloc}"
    token = load_pipeline_sync_token()
    body = json.dumps(payload, separators=(",", ":")).encode()
    # A control response stays finite.
    response_limit = 100_000
    try:
        response = safe_request(
            f"{origin}/api/internal/pipeline/creator-captures/{quote(capture_id, safe='')}/{operation}",
            method="POST", data=body, headers=_pipeline_sync_headers(token, body),
            timeout_seconds=10, policy=pinned_api_policy(origin, max_response_bytes=response_limit),
            max_response_bytes=response_limit,
        )
    except HTTPError as exc:
        # Preserve the owning service's typed refusal, never its raw body or
        # request headers. In particular, an exhausted request allowance must
        # not look like an unexplained model/provider failure.
        code = None
        try:
            failure = json.loads(exc.read(4096))
            if isinstance(failure, dict):
                code = failure.get("code")
        except (ValueError, OSError):
            pass
        finally:
            exc.close()
        if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,99}", code):
            code = "unclassified"
        prefix = "website_control"
        # A wall keeps the same text and comes back as its type (``hard_stops``).
        from .hard_stops import webapp_refusal
        raise webapp_refusal(f"{prefix}_{operation}_http_{exc.code}:{code}", code) from None
    value = json.loads(response.body)
    if not isinstance(value, Mapping):
        raise ValueError("website_task_context_response_invalid")
    return dict(value)


#: The meter's name for each preparation provider: the bill its spend lands on.
METER_PROVIDERS = {"spaitial": "spaitial"}


def metered_admission(admission: Mapping[str, Any], *, job_id: Any, provider: Any) -> dict[str, Any]:
    """The admission as the paid chokepoint journals it: against its job, under the bill it lands on.

    It names no price, so the journal counts it as a call (``paid_spend_meter``); its cost reaches the job's meter
    when the call settles. The admission itself is never changed: callers keep and compare the WebApp's own.
    """

    if not isinstance(job_id, str) or not job_id:
        return dict(admission)
    return {**admission, "meter": {"job_id": job_id, "provider": METER_PROVIDERS.get(str(provider), str(provider))}}


#: What a website job may reserve: the one paid provider call that is left.
RESERVABLE = frozenset({("provider_reconstruction_api", "spaitial")})


def reserve_website_preparation_spend(*, task_context: Mapping[str, Any], binding_digest: str,
                                     maximum_cost_usd: float, request_count: int,
                                     resource_class: str, provider: str,
                                     source_video_digest: str | None = None,
                                     retain_admission: Callable[[Mapping[str, Any]], None] | None = None,
                                     ) -> tuple[dict[str, Any], Any]:
    """The controller obtains an exact, one-dispatch grant from the shared cap.

    The WebApp reserves the quote on the job's ledger (``preparation-spend``; the job's $75 cap), then
    the account's monthly admission (``paid_resource_admission``) judges the same purchase.
    """
    import time

    from .paid_resource_admission import require_paid_resource_admission, require_paid_resource_budget
    if (resource_class, provider) not in RESERVABLE:
        raise ValueError("website_preparation_provider_resource_mismatch")
    command = {"task_context_digest": task_context["context_digest"], "allocation_binding_digest": binding_digest,
               "resource_class": resource_class, "provider": provider, "maximum_cost_usd": maximum_cost_usd,
               "request_count": request_count}
    if source_video_digest is not None:
        command["source_video_digest"] = source_video_digest
    # Avoid an orphaned remote hold when the local monitor already refuses.
    # A report can still expire during the RPC, so this is only a precheck.
    # The account's month must have room for this purchase's quote; the grant
    # below is judged again at the receipt's own ``maximum_cost_usd``.
    require_paid_resource_budget(resource_class=resource_class, maximum_cost_usd=maximum_cost_usd,
                                 allocation_binding_digest=binding_digest)
    value = website_webapp_request(capture_id=task_context["capture_id"], operation="preparation-spend",
        payload={"request_id": task_context["request_id"], "scene_id": task_context["scene_id"], "spend": command})
    if (any(value.get(key) != expected for key, expected in command.items())
            or not isinstance(value.get("expires_at_epoch"), (int, float)) or value["expires_at_epoch"] <= time.time()):
        # An admission for another purchase, or one already lapsed, covers nothing: a money wall.
        from .hard_stops import MoneyStop
        raise MoneyStop("website_preparation_spend_receipt_invalid")
    if value.get("external_disclosure_allowed") is not True:
        # The site's frames may not leave for this provider: a privacy wall, under the code it always had.
        from .hard_stops import PrivacyRightsStop
        raise PrivacyRightsStop("website_preparation_spend_receipt_invalid")
    if (retain_admission is not None and value.get("status") == "admitted"
            and value.get("schema_version") == "paid_lane_admission.v1"
            and value.get("blockers") in ([], None)):
        # Preserve the original authenticated transaction before rechecking
        # local budget. A restart must never turn a bare already_reserved
        # answer into authority or overwrite the original receipt with it.
        retain_admission(dict(value))
    if value.get("status") == "already_reserved":
        # The website lets only the first transaction dispatch, and this run holds no record of that one: no grant.
        # The lease is read first, as the chokepoint reads it: a worker that lost the capture says so, not this.
        from .core.handoff_lease import handoff_lease_checkpoint
        from .paid_resource_admission import PaidResourceAlreadyReserved
        handoff_lease_checkpoint("paid_resource_admission")
        raise PaidResourceAlreadyReserved(["paid_resource_admission_not_admitted"], value)
    grant = require_paid_resource_admission(
        metered_admission(value, job_id=task_context.get("request_id"), provider=provider),
        resource_class=resource_class, expected_schema_version="paid_lane_admission.v1")
    return value, grant
