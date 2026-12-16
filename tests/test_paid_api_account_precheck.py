"""WP-23 / G48: API-priced calls reachable from automatic jobs ask the account-wide monthly limit first.

A refusal spends nothing, reserves nothing, dispatches nothing, and is never a state an
operator must clear: the next pass (or the next run of the stage) asks again by itself.
"""
from __future__ import annotations


import pytest

from blueprint_pipeline import paid_resource_admission

REACHED = "account_monthly_spend_limit_reached"


@pytest.fixture()
def limit(monkeypatch):
    """Switch the real account-limit check between refusing and admitting."""

    state = {"blockers": [REACHED], "asked": []}
    monkeypatch.setattr(paid_resource_admission, "_account_monthly_limit_blockers",
                        lambda **asked: state["asked"].append(asked) or list(state["blockers"]))
    for name in ("BLUEPRINT_GCP_MONTHLY_BUDGET_REPORT", "BLUEPRINT_GCP_BUDGET_GUARD_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    return state










