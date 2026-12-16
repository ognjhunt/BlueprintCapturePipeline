"""One cap at $75 per job (owner decision 2026-12-16): the number, and that nothing can raise it.

The job-wide sum across every provider is the WebApp's ledger (``websiteJobCeiling.ts``); these tests
cover the Pipeline's side: one committed figure that fails closed, and the account's monthly limit on top.
"""
import json
from pathlib import Path

import pytest

from blueprint_pipeline import website_job_spend_cap as cap

REPO = Path(__file__).resolve().parents[1]


def test_the_committed_figure_is_seventy_five_dollars_and_the_webapp_mirror_matches_it_byte_for_byte():
    assert cap.per_job_cap_usd() == 75
    mirror = REPO.parent / "Blueprint-WebApp" / "contracts" / "pipeline" / "website-job-spend-cap.v1.json"
    if mirror.exists():  # a sibling checkout; the WebApp's own test pins its copy otherwise
        assert mirror.read_bytes() == cap.CONFIG_PATH.read_bytes()


@pytest.mark.parametrize("change", [
    {"per_job_cap_usd": 75}, {"per_job_cap_usd": "0"}, {"per_job_cap_usd": "forty"},
    {"per_job_cap_usd": "75.001"}, {"schema_version": "blueprint.website_job_spend_cap.v2"}, {"extra": True},
])
def test_a_cap_file_that_does_not_validate_fails_closed(tmp_path, change):
    path = tmp_path / "cap.json"
    path.write_text(json.dumps({**json.loads(cap.CONFIG_PATH.read_text()), **change}))
    with pytest.raises(ValueError, match=cap.UNAVAILABLE):
        cap.load(path)
    with pytest.raises(ValueError, match=cap.UNAVAILABLE):
        cap.load(tmp_path / "missing.json")


def test_the_accounts_monthly_limit_still_applies_under_the_job_cap(monkeypatch):
    """A job far under its $75 is still refused once the account's month is spent, before the website is asked."""
    from blueprint_pipeline import paid_resource_admission as admission
    from blueprint_pipeline import website_task_context as context
    monkeypatch.setattr(admission, "_account_monthly_limit_blockers",
                        lambda **_: ["account_monthly_spend_limit_reached"])
    monkeypatch.setattr(admission, "_monthly_budget_blockers", lambda _resource_class: [])
    monkeypatch.setattr(context, "website_webapp_request",
                        lambda **_: pytest.fail("the website was asked for a reservation past the account's limit"))
    task_context = {"context_digest": "sha256:" + "1" * 64, "request_id": "req-1", "scene_id": "site-req-1",
                    "capture_id": "walkthrough-req-1"}
    with pytest.raises(admission.PaidResourceAdmissionBlocked, match="account_monthly_spend_limit_reached"):
        context.reserve_website_preparation_spend(task_context=task_context, binding_digest="sha256:" + "2" * 64,
            maximum_cost_usd=0.25, request_count=1, resource_class="provider_reconstruction_api", provider="spaitial")
