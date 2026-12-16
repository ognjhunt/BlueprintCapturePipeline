"""Page when Google Cloud or account spend crosses a line; never spend or block.

Provider funding is monitored and paged. Each capacity tick
(``control_plane_capacity_controller``) pages on spend:

Google Cloud project ``blueprint-8c1ca`` (Gemini bills here)
    The monthly budget guard's own report (``gcp_monthly_budget_guard``). It
    pages at 80 % of the month's effective limit and never changes the limit.
The account (owner decision 2026-11-07, "Meter + monthly cap")
    The spend guard's account-wide monthly report (``account_monthly_spend``):
    a warn at 50 % of the limit, a page at 80 % and at 100 % (where new paid
    admissions are refused), and a warn that says no cap is set while none is
    configured. The SpAItial bill is read by the provider billing reconciler,
    not here.
The WebApp's own paid agent runs
    Named overhead, read over the signed WebApp transport and left where the
    account report reads it.

A page code repeats hourly on the capacity alert route while it lasts and makes
the capacity level critical. Missing credentials, an unreadable source, a
malformed answer or a failed request are warn codes: they never page and raise
the level to warning at most. Nothing here reserves, admits or refuses work.
"""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .account_monthly_spend import ACCOUNT_PAGE_CODES, ACCOUNT_WARN_CODES
from .account_monthly_spend import account_alerts as _account_alerts
from .account_monthly_spend import describe as _describe_account
from .account_monthly_spend import observe_account_spend, persist_provider_observation
from .gcp_monthly_budget_admission import CONFIG_ENV as GCP_BUDGET_CONFIG_ENV

SCHEMA_VERSION = "provider_spend_observation.v1"
DISABLE_ENV = "BLUEPRINT_PROVIDER_SPEND_ALERTS"
#: The same names, and the same files, as the lanes that spend.
GCP_PAGE_FRACTION_ENV = "BLUEPRINT_GCP_SPEND_PAGE_FRACTION"

#: The project's month pages at 80 % of the budget guard's effective limit
#: ($80 of the $100 ceiling), well before the guard refuses paid work at 100 %.
GCP_PAGE_FRACTION = 0.8

PAGE_CODES = frozenset({
    "gcp_spend_month_high",
    *ACCOUNT_PAGE_CODES,
})
#: Warn only: the check could not see. ``provider_spend_check_failed`` is the
#: capacity controller's own, for a check that raised.
WARN_CODES = frozenset({
    "gcp_spend_unverifiable", "provider_spend_config_invalid",
    "provider_spend_check_failed",
    *ACCOUNT_WARN_CODES,
})

MAX_JSON_BYTES = 4 * 1024 * 1024
#: The budget guard rewrites its report every few minutes.
GCP_REPORT_MAX_AGE_SECONDS = 30 * 60

_LINES = (
    ("gcp_fraction", GCP_PAGE_FRACTION_ENV, GCP_PAGE_FRACTION),
)
_LABELS = {"gcp": "Google Cloud", "account": "Account"}
_SUMMARY_KEYS = (
    "status", "blockers", "reason", "http_status", "month", "day_usd", "month_to_date_usd", "spend_24h_usd",
    "held_usd", "attempts", "complete", "project_id", "period", "observed_cost_usd", "limit_usd", "generated_at",
    "cap_status", "spend_usd", "counted_usd", "fraction", "alert_threshold_percent", "alert_lines_usd",
    "limit_reached", "admission_allowed", "gaps",
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _utc(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, timezone.utc)


def _month_start(now: float) -> int:
    current = _utc(now)
    return int(datetime(current.year, current.month, 1, tzinfo=timezone.utc).timestamp())


def _small_json(path: Path) -> dict[str, Any] | None:
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_JSON_BYTES:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def default_lines() -> dict[str, float]:
    return {key: default for key, _name, default in _LINES}


def lines_from_environment(environ: Mapping[str, str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Each page line, from its override when that is a usable number; a bad one keeps the default."""

    lines, warns = default_lines(), []
    for key, name, _default in _LINES:
        raw = str(environ.get(name) or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value <= 0 or (key == "gcp_fraction" and value > 1):
            warns.append({"code": "provider_spend_config_invalid", "reason": name})
        else:
            lines[key] = value
    return lines, warns


#: The WebApp's month of its own paid agent runs (first look, brief reading and the rest), as named overhead.
WEBAPP_OVERHEAD_ROUTE = "/api/internal/pipeline/account-spend-overhead"
WEBAPP_OVERHEAD_SCHEMA = "blueprint.account_spend_overhead.v1"
_OVERHEAD_TEXT = r"[a-z][a-z0-9_.-]{0,79}"


def _fetch_webapp_overhead(configured_url: str, month: str) -> Mapping[str, Any]:
    """One signed read over the Pipeline's existing WebApp transport."""

    from urllib.parse import urlsplit

    from .safe_outbound_http import pinned_api_policy, request
    from .webapp_sync import _pipeline_sync_headers, load_pipeline_sync_token, validated_https_sync_url

    parsed = urlsplit(validated_https_sync_url(configured_url))
    origin = f"{parsed.scheme}://{parsed.netloc}"
    body = json.dumps({"month": month}, separators=(",", ":")).encode()
    response = request(f"{origin}{WEBAPP_OVERHEAD_ROUTE}", method="POST", data=body,
                       headers=_pipeline_sync_headers(load_pipeline_sync_token(), body), timeout_seconds=10,
                       policy=pinned_api_policy(origin, max_response_bytes=100_000), max_response_bytes=100_000)
    value = json.loads(response.body)
    if not isinstance(value, Mapping):
        raise TypeError("webapp_overhead_response_invalid")
    return value


def observe_webapp_overhead(*, now: float, environ: Mapping[str, str],
                            fetch: Callable[[str, str], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """What the WebApp's own paid agent runs cost this UTC month, per run kind and provider.

    Owner rule 2026-11-20: the first look and brief reading stay outside every job's $40 cap. The WebApp's other
    runs for a job (the free-text pass, the follow-up picker) are held against that job's cap on the WebApp's own
    ledger since 2026-11-24 (WebApp ``jobLaneSpend.ts``). Every run, held or not, counts toward the account's month
    once, here, as named overhead: a hold is a stop on the job, not a second count. Each row names the run kind
    (``name``), the provider that served it, the cost the WebApp recorded for its runs and how many runs had no
    cost recorded (``unpriced_runs``). A failed or malformed read says so; it never reads as zero.
    """

    import re

    month = _utc(now).strftime("%Y-%m")
    row: dict[str, Any] = {"status": "unknown", "blockers": [], "month": month, "charges": [], "complete": False}
    configured = str(environ.get("PIPELINE_SYNC_WEBAPP_URL") or "").strip()
    if not configured:
        return {**row, "blockers": ["webapp_overhead_url_unset"]}
    try:
        value = (fetch or _fetch_webapp_overhead)(configured, month)
    except Exception:  # noqa: BLE001 - transport errors may carry headers; one warn code
        return {**row, "blockers": ["webapp_overhead_unreadable"]}
    rows = value.get("rows")
    if value.get("schema_version") != WEBAPP_OVERHEAD_SCHEMA or value.get("month") != month or not isinstance(rows, list):
        return {**row, "blockers": ["webapp_overhead_invalid"]}
    charges = []
    for item in rows:
        usd = _number(item.get("usd")) if isinstance(item, Mapping) else None
        runs, unpriced = (item.get("runs"), item.get("unpriced_runs")) if isinstance(item, Mapping) else (None, None)
        if (usd is None or usd < 0 or not re.fullmatch(_OVERHEAD_TEXT, str(item.get("name") or ""))
                or not re.fullmatch(_OVERHEAD_TEXT, str(item.get("provider") or ""))
                or type(runs) is not int or type(unpriced) is not int or not 0 <= unpriced <= runs):
            return {**row, "blockers": ["webapp_overhead_invalid"]}
        charges.append({"name": item["name"], "provider": item["provider"], "usd": round(usd, 6), "runs": runs,
                        "unpriced_runs": unpriced, "at_epoch": now})
    unpriced = sum(charge["unpriced_runs"] for charge in charges)
    return {**row, "status": "observed", "charges": charges, "unpriced_runs": unpriced,
            "complete": value.get("complete") is True and unpriced == 0}


def observe_gcp_spend(*, now: float, config_path: str | None) -> dict[str, Any]:
    """The budget guard's month cost and effective limit, read from its own report."""

    from .gcp_monthly_budget_admission import SCHEMA, _money, _period, _read, _time, load_policy

    row: dict[str, Any] = {"status": "unknown", "blockers": [], "project_id": None, "period": _period(_utc(now)),
                           "observed_cost_usd": None, "limit_usd": None}
    configured = str(config_path or "").strip()
    if not configured:
        return {**row, "blockers": ["gcp_budget_guard_not_configured"]}
    try:
        policy = load_policy(Path(configured))
        report = _read(Path(policy["report_path"]))
    except Exception:  # noqa: BLE001 - any unreadable policy or report is one warn
        return {**row, "blockers": ["gcp_budget_report_unreadable"]}
    if report.get("schema_version") != SCHEMA or report.get("project_id") != policy["project_id"]:
        return {**row, "blockers": ["gcp_budget_report_invalid"]}
    row["project_id"] = policy["project_id"]
    if report.get("period") != row["period"]:
        return {**row, "blockers": ["gcp_budget_report_other_month"]}
    try:
        limit = float(_money(report.get("limit_usd")))
        cost = None if report.get("observed_cost_usd") is None else float(_money(report["observed_cost_usd"]))
    except Exception:  # noqa: BLE001 - Decimal and value errors alike
        return {**row, "blockers": ["gcp_budget_report_invalid"]}
    blockers = []
    try:
        age = now - _time(str(report.get("generated_at"))).timestamp()
    except (TypeError, ValueError):
        age = math.inf
    if not 0 <= age <= GCP_REPORT_MAX_AGE_SECONDS:
        blockers.append("gcp_budget_report_stale")
    if cost is None:
        blockers.append("gcp_month_cost_not_reported")
    return {**row, "status": "observed" if cost is not None else "unknown", "blockers": blockers,
            "observed_cost_usd": cost, "limit_usd": limit, "generated_at": str(report.get("generated_at"))}


def _page(code: str, provider: str, spend_usd: float, line: float, window: str, **extra: Any) -> dict[str, Any]:
    return {"code": code, "provider": provider, "spend_usd": round(spend_usd, 2), "threshold_usd": line,
            **extra, "window": window}


def _warns(provider: str, row: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for blocker in row.get("blockers") or []:
        warn = {"code": f"{provider}_spend_unverifiable", "provider": provider, "reason": str(blocker)}
        rows.append(warn)
    return rows


def spend_alerts(providers: Mapping[str, Mapping[str, Any]], lines: Mapping[str, float]) -> list[dict[str, Any]]:
    """Page rows for spend at or over a line, then a warn row for each blind spot.

    A partial reading is a lower bound, so what it did count still pages.
    """

    alerts: list[dict[str, Any]] = []
    gcp = providers.get("gcp")
    if isinstance(gcp, Mapping):
        cost, limit = _number(gcp.get("observed_cost_usd")), _number(gcp.get("limit_usd"))
        if cost is not None and limit is not None and limit > 0:
            line = round(limit * lines["gcp_fraction"], 2)
            if cost >= line:
                alerts.append(_page("gcp_spend_month_high", "gcp", cost, line, f"billing_month:{gcp.get('period')}",
                                    limit_usd=limit))
        alerts.extend(_warns("gcp", gcp))
    account = providers.get("account")
    if isinstance(account, Mapping):
        alerts.extend(_account_alerts(account))
    return alerts


def observe_provider_spend(now: float, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """One read of all providers and the alerts it raises. Reads only; spends nothing."""

    env = os.environ if environ is None else environ
    lines, alerts = lines_from_environment(env)
    providers = {
        "gcp": observe_gcp_spend(now=now, config_path=env.get(GCP_BUDGET_CONFIG_ENV)),
        "account": observe_account_spend(now=now, environ=env),
    }
    if str(env.get("PIPELINE_SYNC_WEBAPP_URL") or "").strip():
        # Named overhead: the WebApp's own agent runs, each counted toward the account once. The first look and
        # brief reading are outside every job's cap; the WebApp holds its other runs for a job against that job's cap.
        # A host with no WebApp to read (development, tests) has none to report.
        providers["webapp_overhead"] = observe_webapp_overhead(now=now, environ=env)
    alerts.extend(spend_alerts(providers, lines))
    return {"schema_version": SCHEMA_VERSION, "observed_at_epoch": now, "lines": lines, "providers": providers,
            "alerts": alerts, "provider_mutations_performed": 0}


def configured_spend_check() -> Callable[[float], Mapping[str, Any]] | None:
    """The capacity service's check; ``BLUEPRINT_PROVIDER_SPEND_ALERTS=0`` turns it off."""

    if str(os.getenv(DISABLE_ENV) or "").strip().lower() in {"0", "false", "no", "off"}:
        return None

    def check(now: float) -> Mapping[str, Any]:
        observation = observe_provider_spend(now)
        # The spend guard's account report reads the WebApp overhead reading.
        persist_provider_observation(observation)
        return observation

    return check


def summary_projection(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Amounts, lines and reason codes for the door-readable summary: no paths or keys."""

    providers = observation.get("providers")
    lines = observation.get("lines")
    return {"observed_at_epoch": observation.get("observed_at_epoch"),
            "lines": dict(lines) if isinstance(lines, Mapping) else None,
            "providers": {str(name): {key: row[key] for key in _SUMMARY_KEYS if key in row}
                          for name, row in (providers.items() if isinstance(providers, Mapping) else ())
                          if isinstance(row, Mapping)}}


def describe(alert: Mapping[str, Any]) -> str | None:
    """One human line for a spend page, or ``None`` for any other alert."""

    if alert.get("code") not in PAGE_CODES:
        return None
    if alert.get("code") in ACCOUNT_PAGE_CODES:
        return _describe_account(alert)
    provider = str(alert.get("provider") or "")
    spent, line, limit = (_number(alert.get(key)) for key in ("spend_usd", "threshold_usd", "limit_usd"))
    kind, _, value = str(alert.get("window") or "").partition(":")
    when = {"utc_day": f"on {value} UTC", "utc_month": f"in UTC month {value}", "rolling_24h": "in the last 24 h",
            "billing_month": f"in billing month {value}"}.get(kind, kind)
    of_limit = f" of ${limit:.2f}" if limit is not None else ""
    return f"{_LABELS.get(provider, provider)} ${spent or 0:.2f}{of_limit} {when} (line ${line or 0:.2f})"


__all__ = [
    "DISABLE_ENV",
    "GCP_BUDGET_CONFIG_ENV",
    "GCP_PAGE_FRACTION",
    "GCP_PAGE_FRACTION_ENV",
    "PAGE_CODES",
    "WARN_CODES",
    "configured_spend_check",
    "default_lines",
    "describe",
    "lines_from_environment",
    "observe_gcp_spend",
    "observe_provider_spend",
    "spend_alerts",
    "summary_projection",
]
