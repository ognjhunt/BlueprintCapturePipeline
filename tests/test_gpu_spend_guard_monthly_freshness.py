"""Clock replays of native GCP budget freshness across slow fleet reconciliation."""
import base64
from datetime import datetime
import json

import pytest

from blueprint_pipeline import gcp_monthly_budget_admission as admission
from blueprint_pipeline import gcp_monthly_budget_guard as monthly
from scripts import gpu_spend_guard as fleet

START = datetime.fromisoformat("2026-10-28T01:08:34+00:00")
FINISH = datetime.fromisoformat("2026-10-28T01:12:59+00:00")
ATTEMPT = datetime.fromisoformat("2026-10-28T01:15:12+00:00")


class NativeClient:
    """Only canned native budget, IAM, inventory and cutoff responses; no network."""

    def __init__(self, policy):
        self.policy, self.enabled, self.messages, self.calls = policy, True, [], []
        self.observe("114.61")

    def observe(self, cost):
        data = {"currencyCode": "USD", "costAmount": cost, "budgetAmount": "100",
                "budgetAmountType": "SPECIFIED_AMOUNT", "costIntervalStart": "2026-10-01T07:00:00Z"}
        self.messages = [{"ackId": "fixture-ack", "message": {
            "publishTime": "2026-10-28T01:01:31.631000Z", "data": base64.b64encode(json.dumps(data).encode()).decode(),
            "attributes": {"budgetId": self.policy["budget_id"], "billingAccountId": self.policy["billing_account_id"],
                           "schemaVersion": "1.0"}}}]

    def inventory(self, project):
        assert project == self.policy["project_id"]
        return {"api_confirmed": True, "resources": [], "live_resource_count": 0}

    def call(self, method, service, path, body=None):
        self.calls.append((method, service, path))
        if service == "billingbudgets":
            return {"name": f"billingAccounts/{self.policy['billing_account_id']}/budgets/{self.policy['budget_id']}",
                    "budgetFilter": {"projects": ["projects/123456"], "calendarPeriod": "MONTH"},
                    "amount": {"specifiedAmount": {"units": "100", "currencyCode": "USD"}},
                    "notificationsRule": {"pubsubTopic": self.policy["topic"]}}
        if service == "pubsub":
            if path.endswith(":pull"):
                messages, self.messages = self.messages, []
                return {"receivedMessages": messages}
            return {}
        if service == "cloudresourcemanager":
            return {"permissions": ["resourcemanager.projects.deleteBillingAssignment"]}
        assert service == "cloudbilling"
        if method == "PUT":
            assert body == {"billingAccountName": ""}
            self.enabled = False
        return {"projectId": self.policy["project_id"], "billingEnabled": self.enabled,
                "billingAccountName": f"billingAccounts/{self.policy['billing_account_id']}"}


@pytest.fixture
def policy(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({
        "project_id": "blueprint-test", "project_number": "123456", "billing_account_id": "ABCDEF-123456-ABCDEF",
        "budget_id": "11111111-1111-1111-1111-111111111111", "limit_usd": "100",
        "monthly_limit_overrides": {"2026-10": "125"}, "billing_shutdown_authorized": True,
        "topic": "projects/blueprint-test/topics/monthly-budget", "subscription": "projects/blueprint-test/subscriptions/monthly-budget",
        "state_path": str(tmp_path / "state.json"), "report_path": str(tmp_path / "report.json"),
    }))
    monkeypatch.setenv(admission.CONFIG_ENV, str(path))
    monkeypatch.setenv(admission.REPORT_ENV, str(tmp_path / "report.json"))
    return admission.load_policy(path)


def test_saved_clock_replay_refuses_stale_report_without_extending_five_minutes(policy):
    client = NativeClient(policy)
    original = monthly.run_guard(policy, client=client, now=START)
    assert original["admission_allowed"] is True
    assert (ATTEMPT - START).total_seconds() == 398
    assert admission.admission_blockers(now=ATTEMPT) == ["gcp_monthly_budget_admission_blocked"]
    second_age = (datetime.fromisoformat("2026-10-28T01:23:24+00:00")
                  - datetime.fromisoformat("2026-10-28T01:15:51.117614+00:00")).total_seconds()
    assert second_age == pytest.approx(452.882386)


@pytest.fixture
def slow_reconciliation(policy, tmp_path, monkeypatch):
    clock, events = {"now": START, "finish": FINISH}, []
    client = NativeClient(policy)

    def refresh():
        events.append(("monthly", clock["now"]))
        return monthly.run_guard(policy, client=client, now=clock["now"])

    def inventory(*, provider, required, **_kwargs):
        events.append((provider, clock["now"]))
        if provider == "gcp":
            clock["now"] = clock["finish"]
        return [], {"provider": provider, "required": required, "status": "succeeded", "row_count": 0,
                    "credential_present": True, "blockers": []}

    monkeypatch.setattr(monthly, "run_configured_guard", refresh)
    monkeypatch.setattr(fleet, "_read_secret", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(fleet, "cloud_provider_configured", lambda provider: provider == "gcp")
    monkeypatch.setattr(fleet, "_inventory_query", inventory)
    monkeypatch.setattr(fleet, "_now", lambda: clock["now"].timestamp())
    monkeypatch.setattr(fleet, "list_process_cmdlines", lambda: [])
    monkeypatch.setattr(fleet, "find_protected_pod_ids", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(fleet, "find_expected_serve_pod_ids", lambda *_args, **_kwargs: set())
    return clock, events, client, ["--output-root", str(tmp_path)]








