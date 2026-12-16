"""B-08: OpenAI, World Labs and Google Cloud spend pages; blind spots warn; nothing is blocked."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


from blueprint_pipeline import control_plane_capacity_controller as capacity
from blueprint_pipeline import provider_spend_alerts as spend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "operator-door"))

REPO = Path(__file__).resolve().parents[1]
DAY = 86_400
NOW = datetime(2026, 11, 20, 16, 0, tzinfo=timezone.utc).timestamp()
TODAY = int(NOW // DAY) * DAY
YESTERDAY = TODAY - DAY
MONTH_START = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
ADMIN_KEY = "sk-admin-fixture-not-a-provider-key"


def _admin_key(tmp_path: Path, mode: int = 0o600) -> Path:
    path = tmp_path / "openai_admin_api_key"
    path.write_text(ADMIN_KEY + "\n", encoding="utf-8")
    path.chmod(mode)
    return path


def _page(days: dict[int, float], *, has_more: bool = False, next_page: str | None = None) -> dict:
    return {"object": "page", "has_more": has_more, "next_page": next_page, "data": [
        {"object": "bucket", "start_time": start, "end_time": start + DAY,
         "results": [{"object": "organization.costs.result", "amount": {"value": usd, "currency": "usd"},
                      "line_item": None, "project_id": None}]}
        for start, usd in sorted(days.items())]}


class Transport:
    """The Costs API, stubbed: answers pages in order and records each request."""

    def __init__(self, *pages):
        self.pages, self.calls = list(pages), []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, dict(headers), timeout))
        page = self.pages.pop(0)
        if isinstance(page, BaseException):
            raise page
        return page


def _month(*, today: float = 0.0, yesterday: float = 0.0, other: float = 1.0) -> dict[int, float]:
    days = {start: other for start in range(MONTH_START, TODAY + DAY, DAY)}
    days.update({YESTERDAY: yesterday, TODAY: today})
    return days


def _observe(tmp_path, transport, *, now=NOW, env=None, key=True):
    environ = {spend.ATLAS_STORAGE_ROOT_ENV: str(tmp_path / "no-handoffs"), **(env or {})}
    if key:
        environ[spend.OPENAI_ADMIN_KEY_FILE_ENV] = str(_admin_key(tmp_path))
    return spend.observe_provider_spend(now, environ=environ, openai_transport=transport)


def _codes(result, provider=None):
    return {row["code"]: row for row in result["alerts"] if provider is None or row.get("provider") == provider}


# --- OpenAI -----------------------------------------------------------------------------------


























# --- Google Cloud (Gemini) --------------------------------------------------------------------


def _gcp(tmp_path, *, cost="80", limit="100", period="2026-11", generated=None, project="blueprint-8c1ca"):
    report = tmp_path / "gcp" / "latest.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    policy = tmp_path / "gcp" / "policy.json"
    policy.write_text(json.dumps({
        "project_id": "blueprint-8c1ca", "project_number": "123456789012",
        "billing_account_id": "ABCDEF-123456-ABCDEF", "budget_id": "0" * 8 + "-0000-0000-0000-" + "0" * 12,
        "limit_usd": 100, "topic": "projects/blueprint-8c1ca/topics/budget",
        "subscription": "projects/blueprint-8c1ca/subscriptions/budget-guard",
        "state_path": str(tmp_path / "gcp" / "state.json"), "report_path": str(report)}))
    generated = generated or datetime.fromtimestamp(NOW - 120, timezone.utc).isoformat()
    report.write_text(json.dumps({
        "schema_version": "blueprint.gcp_monthly_budget_guard.v1", "generated_at": generated,
        "project_id": project, "period": period, "limit_usd": limit, "base_limit_usd": "100",
        "observed_cost_usd": cost, "admission_allowed": True, "blockers": []}))
    return {spend.GCP_BUDGET_CONFIG_ENV: str(policy)}








# --- World Labs -------------------------------------------------------------------------------


def _attempt(directory: Path, *, price, sent_at, status="completed", operation_id="op-1", layout="task",
             terminal_error=False, admission=True):
    """One Atlas attempt as the adapters retain it: a task keeps its admission beside
    ``atlas_pose/``, a pose keeps it inside, an archived pose attempt is its own directory."""
    state_dir = directory if layout == "archived" else directory / "atlas_pose"
    state_dir.mkdir(parents=True, exist_ok=True)
    digest = "sha256:" + hashlib.sha256(str(directory).encode()).hexdigest()
    if admission:
        (directory if layout == "task" else state_dir).joinpath("controller_admission.json").write_text(json.dumps({
            "schema_version": "paid_lane_admission.v1", "status": "admitted", "blockers": [],
            "provider": "world_labs_atlas", "resource_class": "provider_reconstruction_api",
            "maximum_cost_usd": price, "allocation_binding_digest": digest}))
    sends = ([{"at_epoch": sent_at, "status": 402}] if status == "rejected"
             else [{"at_epoch": sent_at - 600, "status": 402}, {"at_epoch": sent_at, "status": 201}])
    state = {"status": status, "request_digest": digest, "binding": {"maximum_cost_usd": price}, "sends": sends}
    if operation_id:
        state["operation_id"] = operation_id
    if status == "completed":
        state["result_digest"] = "sha256:" + "1" * 64
    if terminal_error:
        state["terminal_operation"] = {"id": operation_id, "done": True, "error": {"code": 13}}
    path = state_dir / "submission.json"
    path.write_text(json.dumps(state))
    os.utime(path, (sent_at + 60, sent_at + 60))


def _job(root: Path, name: str = "a") -> Path:
    return root / "bucket" / "scenes" / f"site-capture-{name}" / "captures" / f"walkthrough-capture-{name}" / (
        "pipeline/atlas")


def _world_labs(tmp_path) -> Path:
    root = tmp_path / "handoffs"
    atlas = _job(root)
    _attempt(atlas / "automation/splat/native", price=5.0, sent_at=NOW - 3600)             # bought today
    _attempt(atlas / "automation/splat/native/retry", price=5.0, sent_at=NOW - 1800,      # failed: free
             status="failed", terminal_error=True)
    _attempt(atlas, price=0.75, sent_at=NOW - 900, status="submitted", layout="pose")      # in flight: held
    _attempt(atlas / "automation/mesh", price=0.5, sent_at=NOW - 600, status="rejected",    # refused: nothing bought
             operation_id=None)
    _attempt(_job(root, "b") / "automation/views", price=2.0, sent_at=NOW - 5 * DAY)         # earlier this month
    _attempt(_job(root, "b") / "atlas_pose_attempts/0", price=1.25, sent_at=NOW - 2 * DAY,  # archived pose attempt
             layout="archived")
    _attempt(_job(root, "b") / "atlas_pose_attempts/1", price=9.0, sent_at=MONTH_START - 3 * DAY,
             layout="archived")                                                            # last month
    return root














# --- OpenAI per job (the settlements each job keeps) ------------------------------------------


def _settlement(path: Path, *, usd, binding, at, provider="openai", status="settled"):
    """The WebApp's settlement receipt for one call, as the job keeps it beside the call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task_context_digest": "sha256:" + "c" * 64, "allocation_binding_digest": binding,
                                "provider": provider, "completed_request_count": 1,
                                "provider_charge_amount_usd": usd, "actual_cost_usd": usd, "status": status}))
    os.utime(path, (at, at))






# --- Lines and wiring -------------------------------------------------------------------------






def test_the_service_check_is_on_unless_disabled(monkeypatch):
    monkeypatch.delenv(spend.DISABLE_ENV, raising=False)
    assert callable(spend.configured_spend_check())
    monkeypatch.setenv(spend.DISABLE_ENV, "0")
    assert spend.configured_spend_check() is None


GIB = 1024**3
HEALTHY_DISKS = SimpleNamespace(total=100 * GIB, used=10 * GIB, free=90 * GIB)
CRITICAL_DISKS = SimpleNamespace(total=154 * GIB, used=134 * GIB, free=20 * GIB)


def _gc_found_nothing(tmp_path) -> Path:
    """A fresh, applied storage-GC summary with nothing to free: on critical disks it is
    exactly what pages ``reclaim_ineffective``."""
    from blueprint_pipeline.control_plane_storage_gc_reasons import build_storage_gc_summary

    path = tmp_path / "storage-gc" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_storage_gc_summary({
        "observed_at_epoch": NOW - 60, "status": "applied",
        "opt_in": {"evidence_offload": True, "scene_workspace_retirement": False},
        "derived_directories": {"status": "applied", "candidate_bytes": 0, "removed_bytes": 0,
                                "retained_by_reason": {"pinned": {"count": 1, "bytes": 3 * GIB}}},
        "content_store": {"status": "applied", "candidate_bytes": 0, "removed_bytes": 0,
                          "retained_by_reason": {"young": {"count": 1, "bytes": 4 * GIB}}},
        "evidence_offload": {"status": "applied", "candidate_bytes": 0, "offloaded_bytes": 0,
                             "retained_by_reason": {"protected_process": {"count": 1, "bytes": 5 * GIB}}},
        "scene_workspaces": {"status": "dry_run", "candidate_bytes": 10 * GIB,
                             "retained_by_reason": {"not_enabled": {"count": 1, "bytes": 2 * GIB}}},
    })), encoding="utf-8")
    return path


def _tick(tmp_path, spend_check, *, now=NOW, disks=HEALTHY_DISKS, webhook="https://alerts.example/hook",
          posted=None):
    return capacity.run_controller(
        mounts=[str(tmp_path)], report_root=tmp_path / "capacity", reservation_root=tmp_path / "ledger",
        webhook_url=webhook, volume=None, ack="", token="", survey=None, now=now,
        disk_usage=lambda _path: disks,
        poster=lambda _url, value: (posted if posted is not None else []).append(value),
        release_retirement_summary_path=tmp_path / "absent-retirement",
        break_glass_notes_root=tmp_path / "absent-notes", storage_gc_summary_path=_gc_found_nothing(tmp_path),
        spend_check=spend_check)


def _payload(report, monkeypatch) -> dict:
    """The webhook body ``post_alert`` sends for this report."""
    payloads = []

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def urlopen(request, *, timeout):
        payloads.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(capacity.urllib.request, "urlopen", urlopen)
    capacity.post_alert("https://alerts.example/hook", report)
    [payload] = payloads
    return payload










def test_no_launch_or_admission_path_reads_the_spend_alerts():
    # Alerts only observe: the capacity tick is the one reader, and it never admits work.
    readers = set()
    for path in (REPO / "src" / "blueprint_pipeline").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "provider_spend_alerts" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            if any("provider_spend_alerts" in name.split(".") for name in names):
                readers.add(path.stem)
    assert readers == {"control_plane_capacity_controller"}


def test_the_capacity_unit_reads_the_admin_key_read_only():
    unit = (REPO / "deploy/systemd/blueprint-control-plane-capacity.service").read_text(encoding="utf-8")
    assert "Environment=OPENAI_ADMIN_API_KEY_FILE=/etc/blueprint/provider-secrets/openai_admin_api_key" in unit
    assert "ReadOnlyPaths=/etc/blueprint/provider-secrets" in unit


def test_the_webapps_own_runs_are_read_as_named_overhead_and_a_bad_read_never_reads_as_zero():
    rows = [{"name": "webapp.site_task_brief_reading", "provider": "openai", "usd": 0.0005, "runs": 3,
             "unpriced_runs": 0},
            {"name": "webapp.site_task_brief_reading", "provider": "deepseek", "usd": 0, "runs": 10,
             "unpriced_runs": 10}]
    sent = []

    def fetch(url, month):
        sent.append((url, month))
        return {"schema_version": spend.WEBAPP_OVERHEAD_SCHEMA, "month": month, "rows": rows, "complete": True}

    env = {"PIPELINE_SYNC_WEBAPP_URL": "https://tryblueprint.io"}
    row = spend.observe_webapp_overhead(now=NOW, environ=env, fetch=fetch)
    assert sent == [("https://tryblueprint.io", "2026-11")]
    assert row["status"] == "observed" and row["month"] == "2026-11" and row["unpriced_runs"] == 10
    # Ten runs had no recorded cost: the reading is a lower bound.
    assert row["complete"] is False
    assert [charge["usd"] for charge in row["charges"]] == [0.0005, 0]
    assert spend.observe_webapp_overhead(now=NOW, environ={}, fetch=fetch)["blockers"] == ["webapp_overhead_url_unset"]

    def broken(_url, _month):
        raise OSError("connection reset")

    assert spend.observe_webapp_overhead(now=NOW, environ=env, fetch=broken)["blockers"] == ["webapp_overhead_unreadable"]
    for bad in ({"schema_version": spend.WEBAPP_OVERHEAD_SCHEMA, "month": "2026-10", "rows": rows},
                {"schema_version": spend.WEBAPP_OVERHEAD_SCHEMA, "month": "2026-11",
                 "rows": [{**rows[0], "usd": -1}]},
                {"schema_version": spend.WEBAPP_OVERHEAD_SCHEMA, "month": "2026-11",
                 "rows": [{**rows[0], "unpriced_runs": 4}]}):
        row = spend.observe_webapp_overhead(now=NOW, environ=env, fetch=lambda _u, _m, bad=bad: bad)
        assert row["status"] == "unknown" and row["blockers"] == ["webapp_overhead_invalid"] and row["charges"] == []


def test_gcp_spend_at_the_page_fraction_of_its_limit_pages_and_below_it_does_not():
    row = {"status": "observed", "blockers": [], "period": "2026-11", "observed_cost_usd": 80.0, "limit_usd": 100.0}
    lines = {"gcp_fraction": 0.8}
    [page] = spend.spend_alerts({"gcp": row}, lines)
    assert page["code"] == "gcp_spend_month_high" and page["threshold_usd"] == 80.0 and page["spend_usd"] == 80.0
    assert spend.spend_alerts({"gcp": {**row, "observed_cost_usd": 79.99}}, lines) == []
    assert "gcp_spend_month_high" in spend.PAGE_CODES


def test_a_gcp_blind_spot_is_a_warning_never_a_zero():
    row = {"status": "unknown", "blockers": ["gcp_budget_report_unreadable"], "observed_cost_usd": None,
           "limit_usd": None}
    assert spend.spend_alerts({"gcp": row}, {"gcp_fraction": 0.8}) == [
        {"code": "gcp_spend_unverifiable", "provider": "gcp", "reason": "gcp_budget_report_unreadable"}]
    missing = spend.observe_gcp_spend(now=NOW, config_path=None)
    assert missing["status"] == "unknown" and missing["blockers"] == ["gcp_budget_guard_not_configured"]
    unreadable = spend.observe_gcp_spend(now=NOW, config_path="/nonexistent/gcp-budget.json")
    assert unreadable["blockers"] == ["gcp_budget_report_unreadable"] and unreadable["observed_cost_usd"] is None


def test_the_observation_reads_only_and_names_no_provider_that_is_gone():
    observation = spend.observe_provider_spend(NOW, environ={})
    assert set(observation["providers"]) == {"gcp", "account"}
    assert observation["provider_mutations_performed"] == 0
