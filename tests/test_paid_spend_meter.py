"""Metered spend, stage 1: every paid admission and its settlement, per job, summing to the totals."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from blueprint_pipeline import paid_spend_meter as meter
from blueprint_pipeline import paid_spend_meter_sources as sources
from blueprint_pipeline.paid_resource_admission import (
    PAID_LANE_ADMISSION_SCHEMA_VERSION,
    PaidResourceAdmissionBlocked,
    build_paid_lane_admission,
    require_paid_resource_admission,
)

NOW = datetime(2026, 11, 20, 16, 0, tzinfo=timezone.utc).timestamp()
LAST_MONTH = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def journal(tmp_path, monkeypatch):
    root = tmp_path / "paid-spend-meter"
    monkeypatch.setenv(meter.METER_ROOT_ENV, str(root))
    monkeypatch.delenv(meter.JOB_ID_ENV, raising=False)
    return root


def _events(root: Path) -> list[dict]:
    events, gaps = meter.read_journal(root)
    assert gaps == []
    return events


def test_every_grant_is_journaled_against_the_job_it_names(journal, monkeypatch):
    admission = {**build_paid_lane_admission(resource_class="provider_reconstruction_api"),
                 "meter": {"job_id": "site-req-1", "meter_key": "attempt-1", "held_usd": "4.00"}}
    require_paid_resource_admission(admission, resource_class="provider_reconstruction_api",
                                    expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    monkeypatch.setenv(meter.JOB_ID_ENV, "req-2")
    require_paid_resource_admission(build_paid_lane_admission(resource_class="openai_api_candidate"),
                                    resource_class="openai_api_candidate",
                                    expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    monkeypatch.delenv(meter.JOB_ID_ENV)
    require_paid_resource_admission({"schema_version": "example.v1", "status": "admitted", "blockers": []},
                                    resource_class="cpu_build", expected_schema_version="example.v1")

    events = _events(journal)
    assert [(row["job_id"], row["resource_class"], row["provider"], row["held_usd"]) for row in events] == [
        ("req-1", "provider_reconstruction_api", "spaitial", "4.00"),
        ("req-2", "openai_api_candidate", "openai", None),
        (meter.UNATTRIBUTED, "cpu_build", None, None),
    ]
    assert all(row["event"] == "admission" and row["schema_version"] == meter.EVENT_SCHEMA for row in events)


def test_an_admission_that_carries_its_request_id_is_metered_against_it(journal, monkeypatch):
    monkeypatch.setenv(meter.JOB_ID_ENV, "req-from-env")
    admission = {**build_paid_lane_admission(resource_class="provider_reconstruction_api"),
                 "request_id": "req-9", "allocation_binding_digest": "sha256:" + "a" * 64}
    require_paid_resource_admission(admission, resource_class="provider_reconstruction_api",
                                    expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    [row] = _events(journal)
    assert (row["job_id"], row["meter_key"], row["provider"]) == ("req-9", "sha256:" + "a" * 64, "spaitial")


def test_a_refused_admission_is_not_metered(journal):
    with pytest.raises(PaidResourceAdmissionBlocked):
        require_paid_resource_admission(build_paid_lane_admission(resource_class="provider_reconstruction_api",
                                                                  blockers=["budget_missing"]),
                                        resource_class="provider_reconstruction_api",
                                        expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    assert _events(journal) == []


def test_an_unwritable_meter_never_blocks_the_admission(tmp_path, monkeypatch):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("x")
    monkeypatch.setenv(meter.METER_ROOT_ENV, str(blocked))
    grant = require_paid_resource_admission(build_paid_lane_admission(resource_class="provider_reconstruction_api"),
                                            resource_class="provider_reconstruction_api",
                                            expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    assert grant.resource_class == "provider_reconstruction_api"


def test_no_meter_root_off_the_host_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv(meter.METER_ROOT_ENV, raising=False)
    monkeypatch.setattr(meter, "DEFAULT_METER_ROOT", tmp_path / "absent" / "paid-spend-meter")
    assert meter.meter_root() is None
    require_paid_resource_admission(build_paid_lane_admission(resource_class="provider_reconstruction_api"),
                                    resource_class="provider_reconstruction_api",
                                    expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION)
    assert not (tmp_path / "absent").exists()


def test_journal_folds_admission_and_settlement_and_counts_repeats_once(tmp_path):
    root = tmp_path / "meter"
    meter.record_admission(job_id="req-1", meter_key="k1", resource_class="provider_reconstruction_api",
                           held_usd="6.00", root=root, now=NOW - 100)
    meter.record_admission(job_id="req-1", meter_key="k1", resource_class="provider_reconstruction_api",
                           held_usd="6.00", root=root, now=NOW - 90)
    meter.record_settlement(job_id="req-1", meter_key="k1", settled_usd="2.50", basis="fixture",
                            provider="vast", root=root, now=NOW - 50)
    meter.record_admission(job_id="req-1", meter_key="k2", resource_class="provider_reconstruction_api",
                           held_usd="3.00", root=root, now=NOW - 40)
    meter.record_admission(job_id="req-2", meter_key="k3", resource_class="cpu_build", root=root, now=NOW - 30)
    rows = {row["meter_key"]: row for row in meter.journal_rows(_events(root))}
    assert rows["k1"]["status"] == "settled" and rows["k1"]["settled_usd"] == Decimal("2.50")
    assert rows["k2"]["status"] == "held" and rows["k2"]["held_usd"] == Decimal("3.00")
    assert rows["k3"]["status"] == "unpriced"
    view = meter.meter_view(rows.values(), now=NOW)
    jobs = {row["job_id"]: row for row in view["jobs"]}
    assert jobs["req-1"]["settled_usd"] == 2.5 and jobs["req-1"]["held_usd"] == 3.0
    assert jobs["req-1"]["admissions"] == 2 and jobs["req-2"]["unpriced_admissions"] == 1
    with pytest.raises(ValueError):
        meter.record_settlement(job_id="req-1", meter_key="k2", settled_usd="-1", basis="fixture", root=root)




















def test_job_key_reads_the_website_request_id():
    assert meter.job_key("site-abc123") == "abc123"
    assert meter.job_key("abc123") == "abc123"
    assert meter.job_key("") == meter.UNATTRIBUTED
    assert meter.job_key("../etc") == meter.UNATTRIBUTED




# ----------------------------- a hold counts only while its attempt could be billed (audit 2026-11-10) -----------------------------


def _utc(*parts: int) -> float:
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def _held_for_good(attempt_id: str, *, launched: str | None, held_at: str | None, cap: str = "4.00") -> dict:
    """A committed attempt whose settlement could not be proven: the coordinator keeps its whole cap."""
    attempt = {"attempt_id": attempt_id, "maximum_cost_usd": cap, "reservation_status": "committed",
               "provider_allocation_observed": True}
    if launched is not None:
        attempt["launch_intent_at"] = launched
    if held_at is not None:
        attempt["settlement_held"] = {"reason": "beta_screening_settlement_unproven", "held_at": held_at}
    return attempt




def _screening_view(queue: Path, *, now: float) -> dict:
    rows, gaps = sources.screening_rows(queue)
    assert gaps == []
    return meter.meter_view(rows, now=now)










def test_a_journal_hold_follows_the_same_rule_from_its_recorded_end(tmp_path):
    root = tmp_path / "meter"
    meter.record_admission(job_id="req-7", meter_key="ended", resource_class="provider_reconstruction_api",
                           held_usd="3.00", root=root, now=LAST_MONTH, billable_until_epoch=LAST_MONTH + 3600)
    meter.record_admission(job_id="req-7", meter_key="spans", resource_class="provider_reconstruction_api",
                           held_usd="2.00", root=root, now=LAST_MONTH, billable_until_epoch=_utc(2026, 11, 1, 1))
    meter.record_admission(job_id="req-7", meter_key="open", resource_class="provider_reconstruction_api",
                           held_usd="1.00", root=root, now=LAST_MONTH)
    meter.record_admission(job_id="req-7", meter_key="not-a-number", resource_class="provider_reconstruction_api",
                           held_usd="0.50", root=root, now=LAST_MONTH, billable_until_epoch="2026-10-30")
    view = meter.meter_view(meter.journal_rows(_events(root)), now=NOW)
    assert view["totals"]["held_usd"] == 3.5  # the spanning one, the open one and the unreadable end
    assert [(row["meter_key"], row["held_usd"]) for row in view["old_unsettled_holds"]] == [("ended", 3.0)]
    assert view["old_unsettled_holds"][0]["source"] == "paid_resource_admission"
    assert "reason" not in view["old_unsettled_holds"][0]


def test_many_old_holds_are_capped_in_the_public_view_and_summed_in_full():
    rows = [{"source": "beta_policy_screening", "job_id": f"req-{index}", "meter_key": f"a{index}", "status": "held",
             "held_usd": Decimal(index + 1), "provider": "vast", "billable_until_epoch": LAST_MONTH}
            for index in range(5)]
    view = meter.meter_view(rows, now=NOW)
    assert view["totals"]["held_usd"] == 0.0 and view["jobs"] == []
    assert view["old_unsettled_held_usd"] == 15.0
    public = meter.public_view(view, max_jobs=2)
    assert [row["held_usd"] for row in public["old_unsettled_holds"]] == [5.0, 4.0]
    assert public["old_unsettled_holds_omitted"] == 3 and public["old_unsettled_held_usd"] == 15.0


def test_per_job_metering_sums_match_the_totals(tmp_path):
    root = tmp_path / "meter"
    meter.record_admission(job_id="req-1", meter_key="k1", resource_class="provider_reconstruction_api",
                           held_usd="2.00", root=root, now=NOW - 400)
    meter.record_admission(job_id="req-3", meter_key="k2", resource_class="provider_reconstruction_api",
                           held_usd="5.00", root=root, now=NOW - 300)
    meter.record_settlement(job_id="req-3", meter_key="k2", settled_usd="3.333333", basis="fixture",
                            provider="spaitial", root=root, now=NOW - 200)
    meter.record_admission(job_id="req-4", meter_key="old", resource_class="provider_reconstruction_api",
                           held_usd="1.00", root=root, now=LAST_MONTH)
    view = sources.collect_meter_view(now=NOW, environ={meter.METER_ROOT_ENV: str(root)})
    assert view["gaps"] == [] and view["complete"] is True
    totals = view["totals"]
    for key in ("settled_usd", "held_usd", "metered_usd"):
        assert round(sum(job[key] for job in view["jobs"]), 6) == totals[key]
    for key in ("admissions", "unpriced_admissions"):
        assert sum(job[key] for job in view["jobs"]) == totals[key]
    assert totals["settled_usd"] == 3.333333
    # Held now, whatever month: this month's 2.00 and last month's still-open 1.00 (a hold with no
    # recorded end keeps counting).
    assert totals["held_usd"] == 3.0
    assert totals["by_provider_settled_usd"] == {"spaitial": 3.333333}


def test_the_webapps_own_runs_are_named_overhead_outside_every_job(tmp_path):
    overhead = {"status": "observed", "complete": True, "month": "2026-11", "charges": [
        {"name": "webapp.site_task_brief_reading", "provider": "openai", "usd": 0.4, "runs": 3,
         "unpriced_runs": 0, "at_epoch": NOW - 10},
        {"name": "webapp.capture_coverage", "provider": "gemini", "usd": 0.03, "runs": 26, "unpriced_runs": 0,
         "at_epoch": NOW - 10},
        {"name": "../bad", "provider": "openai", "usd": 9, "runs": 1, "unpriced_runs": 0, "at_epoch": NOW}]}
    env = {meter.METER_ROOT_ENV: str(tmp_path / "m")}
    view = sources.collect_meter_view(now=NOW, overhead=overhead, environ=env)
    assert view["gaps"] == []
    jobs = {row["job_id"]: row for row in view["jobs"]}
    assert set(jobs) == {"overhead:webapp.site_task_brief_reading", "overhead:webapp.capture_coverage"}
    assert jobs["overhead:webapp.capture_coverage"]["by_provider_settled_usd"] == {"gcp": 0.03}
    assert view["totals"]["overhead_by_provider_settled_usd"] == {"gcp": 0.03, "openai": 0.4}
    assert view["_exact"]["overhead_by_provider_settled_usd"]["openai"] == Decimal("0.4")
    unread = sources.collect_meter_view(
        now=NOW, overhead={"status": "unknown", "blockers": ["webapp_overhead_unreadable"]}, environ=env)
    assert unread["gaps"] == ["paid_spend_meter_webapp_overhead_unobserved"]
    partial = sources.collect_meter_view(now=NOW, overhead={**overhead, "complete": False}, environ=env)
    assert partial["gaps"] == ["paid_spend_meter_webapp_overhead_partial"]
