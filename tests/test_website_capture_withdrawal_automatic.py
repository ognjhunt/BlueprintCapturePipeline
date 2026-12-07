"""Automatic consent-withdrawal deletion: timer passes with no operator, applying only under a standing approval.

Beta journey step: site withdrawal. Every test runs on the offline drill's synthetic world under a
temporary root, with in-memory B2 and source-bucket fakes; nothing reads or writes /etc/blueprint
or /var/lib/blueprint.
"""
# Covers: src/blueprint_pipeline/website_capture_withdrawal_automatic.py
# Covers: src/blueprint_pipeline/website_capture_withdrawal_deletion.py
# Covers: src/blueprint_pipeline/website_capture_withdrawal_drill.py
from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from blueprint_pipeline import website_capture_withdrawal as withdrawal
from blueprint_pipeline import website_capture_withdrawal_automatic as automatic
from blueprint_pipeline import website_capture_withdrawal_deletion as deletion
from blueprint_pipeline import website_capture_withdrawal_drill as drill

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "tests/fixtures/website-withdrawal-vector.json"
EXAMPLE = ROOT / "deploy/website-withdrawal-deletion/standing-approval.example.json"
HOUR = 3600.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _command(request_id: str) -> dict:
    return {"schema_version": "website_capture_withdrawal.v1", "request_id": request_id,
            "scene_id": f"site-{request_id}", "capture_id": f"walkthrough-{request_id}",
            "withdrawal_id": f"withdrawal-{request_id}", "requested_at_iso": "2026-10-06T00:00:00Z"}


class Harness:
    def __init__(self, tmp_path: Path, *, sites: tuple[str, ...] = ("req1",)):
        self.world = drill.build_world(tmp_path, sites[0])
        self.partition = self.world["partition"]
        self.captures = {sites[0]: self.world["capture"]}
        for request_id in sites[1:]:
            self.captures[request_id], _ = drill._capture(self.partition, request_id)
        for request_id, capture in self.captures.items():
            withdrawal.acknowledge_withdrawal(capture_root=capture, command=_command(request_id))
        self.uncovered = self.world["resolution"]["uncovered_roots"][0]
        # The drill's entry no record attributes stays for the owner (its own test); most tests start without it.
        import shutil
        shutil.rmtree(self.uncovered / "drill-entry")
        self.index_root = tmp_path / "report/site-index"
        self.provider_calls: list[tuple[str, str]] = []
        self.provider_failures: dict[str, Exception] = {}

        def deleter(provider: str):
            def delete(object_id: str):
                self.provider_calls.append((provider, object_id))
                if object_id in self.provider_failures:
                    raise self.provider_failures[object_id]
                return {"deleted": True}
            return delete

        self.resolution = {**self.world["resolution"],
                           "object_store": deletion.B2ObjectVersions(self.world["store"], drill.BUCKET),
                           "cloud_storage": self.world["gcs"], "site_index_root": self.index_root,
                           "provider_copies": True,
                           "provider_deleters": {name: deleter(name) for name in ("gemini", "meta", "world_labs")}}
        self.approval_path = tmp_path / "etc/website-withdrawal-deletion-approval.json"
        self.report_root = tmp_path / "report"
        self.now = time.time()
        self.busy: list[str] = []
        self.posts: list[dict] = []
        self.plans: list[str] = []
        self.applies: list[str] = []
        self.planner = deletion.plan_withdrawal_deletion

    def approve(self, **overrides) -> None:
        value = {"schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner (synthetic test)",
                 "approved_at": _iso(self.now - HOUR), "policy_class": automatic.POLICY_CLASS,
                 "cool_off_hours": 0, **overrides}
        self.approval_path.parent.mkdir(parents=True, exist_ok=True)
        self.approval_path.write_text(json.dumps({key: item for key, item in value.items() if item is not None}))
        self.approval_path.chmod(0o644)

    def run(self, offset: float = 0.0, **kwargs) -> dict:
        def planner(**arguments):
            self.plans.append(arguments["capture_root"].name)
            return self.planner(**arguments)

        def applier(**arguments):
            self.applies.append(arguments["capture_root"].name)
            return deletion.apply_withdrawal_deletion(**arguments)

        return automatic.run_pass(
            site_roots=[self.partition], report_root=self.report_root, resolution=lambda: self.resolution,
            quiet=lambda: list(self.busy), approval_path=self.approval_path, approval_owner_uid=os.getuid(),
            now=self.now + offset, webhook_url="https://alerts.invalid/hook",
            poster=lambda url, report: self.posts.append(report), planner=planner, applier=applier,
            **{"site_index_root": self.index_root, "indexed_roots": [self.uncovered], **kwargs})

    def site(self, request_id: str = "req1") -> Path:
        return self.captures[request_id].parents[1]

    def state(self, request_id: str = "req1") -> dict:
        return json.loads((self.site(request_id) / "website_withdrawal" / automatic.STATE_FILENAME).read_text())

    def site_files(self, request_id: str = "req1") -> int:
        return drill._site_files(self.site(request_id))

    def posted_codes(self) -> list[str]:
        return [alert["code"] for report in self.posts for alert in report["alerts"]]


@pytest.fixture()
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def test_a_timer_pass_plans_a_withdrawal_with_no_operator_and_deletes_nothing_without_approval(harness):
    files = harness.site_files()
    summary = harness.run()
    state = harness.state()
    assert harness.plans == ["walkthrough-req1"] and harness.applies == []
    assert state["status"] == "planned" and state["waiting_on"] == ["standing_approval_absent"]
    assert state["unresolved_count"] == 0 and state["money"]["screening_incomplete"] is False
    assert state["uncovered_pipeline_roots"] == [str(harness.world["work"] / "inputs/sam31-preparations")]
    plan = json.loads((harness.site() / "website_withdrawal" / automatic.PLAN_FILENAME).read_text())
    assert plan["digest"] == state["plan_digest"]
    # Nothing deleted: the scene files, every B2 version and the source bucket object are still there.
    assert harness.site_files() == files and harness.world["store"].deleted == []
    assert len(harness.world["gcs"].objects("scenes/site-req1/")) == 1
    assert not (harness.site() / "website_withdrawal/deletion_receipts").exists()
    # The owner sees it waiting only on the approval; an absent approval is not an alert by itself.
    assert summary["approval"]["status"] == "absent"
    assert summary["withdrawals"]["awaiting_owner_approval"] == 1 and summary["alerts"] == []
    assert harness.posts == []
    assert json.loads((harness.report_root / "summary.json").read_text())["withdrawals"]["waiting"] == 1


def test_a_valid_standing_approval_deletes_and_seals_a_receipt_naming_it(harness):
    harness.approve()
    summary = harness.run()
    state = harness.state()
    assert state["status"] == "applied", state.get("last_error")
    assert harness.applies == ["walkthrough-req1"]
    receipt = json.loads((harness.site() / "website_withdrawal/deletion_receipts"
                          / f"{state['plan_digest'][7:]}.json").read_text())
    assert receipt["digest"] == state["receipt_digest"]
    authorization = receipt["authorization"]
    assert authorization["kind"] == "standing_owner_approval"
    assert authorization["approval_digest"] == summary["approval"]["digest"]
    assert authorization["policy_class"] == automatic.POLICY_CLASS
    assert authorization["class_checks"]["money_settled"] is True
    assert receipt["covered_copies_deleted"] is True and harness.site_files() == 0
    # The other site's run, capture and objects, and the tombstone and audit journal, stay.
    assert harness.world["store"].versions_of(harness.world["other_uri"]) == 1
    assert (harness.world["other_capture"] / "raw/video.mp4").is_file()
    assert (harness.site() / "website_withdrawal/tombstone.json").is_file()
    assert summary["withdrawals"]["completed"] == 1

    # A second pass after success does nothing at all.
    again = harness.run(offset=10 * HOUR)
    assert harness.plans == ["walkthrough-req1"] and again["action"] is None
    assert again["withdrawals"] == {**again["withdrawals"], "completed": 1, "waiting": 0}


@pytest.mark.parametrize("override, reason", [
    ({"expires_at": "EXPIRED"}, "approval_expired"),
    ({"policy_class": "website_withdrawal_deletion.everything.v1"}, "approval_policy_class_mismatch"),
    ({"surprise": True}, "approval_unknown_field"),
    ({"cool_off_hours": "72"}, "approval_cool_off_hours_invalid"),
])
def test_an_expired_or_malformed_approval_only_plans_and_alerts(harness, override, reason):
    if override.get("expires_at") == "EXPIRED":
        override = {"expires_at": _iso(harness.now - 60)}
    harness.approve(**override)
    summary = harness.run()
    state = harness.state()
    assert harness.applies == [] and harness.site_files() > 0
    expected = "standing_approval_expired" if reason == "approval_expired" else "standing_approval_invalid"
    assert state["status"] == "planned" and state["waiting_on"] == [expected]
    assert summary["approval"]["reason"] == reason
    assert harness.posted_codes() == ["website_withdrawal_approval_invalid"]
    # Deduplicated: the same alert again within a day does not post again.
    harness.run(offset=1.0)
    assert len(harness.posts) == 1


def test_approval_files_that_are_not_strictly_valid_never_authorize(tmp_path):
    path = tmp_path / "approval.json"
    now = time.time()
    good = {"schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner", "approved_at": _iso(now - 60),
            "policy_class": automatic.POLICY_CLASS, "cool_off_hours": 72, "expires_at": None}
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["status"] == "absent"
    path.write_text(json.dumps(good))
    path.chmod(0o644)
    loaded = automatic.load_approval(path, now=now, owner_uid=os.getuid())
    assert loaded["status"] == "valid" and loaded["approval"]["cool_off_hours"] == 72
    assert loaded["digest"].startswith("sha256:")
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid() + 1)["reason"] == "approval_owner_unexpected"
    path.chmod(0o664)
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["reason"] == "approval_writable_by_others"
    path.chmod(0o644)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    assert automatic.load_approval(link, now=now, owner_uid=os.getuid())["reason"] == "approval_symlink"
    for bad, reason in (({**good, "approved_at": _iso(now + 3600)}, "approval_approved_at_in_future"),
                        ({**good, "approved_at": "2026-11-10T00:00:00"}, "approval_approved_at_invalid"),
                        ({**good, "cool_off_hours": True}, "approval_cool_off_hours_invalid"),
                        ({**good, "cool_off_hours": 721}, "approval_cool_off_hours_invalid"),
                        ({**good, "expires_at": _iso(now - 120)}, "approval_expires_before_approval"),
                        ({**good, "schema_version": "v0"}, "approval_schema_unknown"),
                        ({key: good[key] for key in good if key != "approved_by"}, "approval_field_missing")):
        path.write_text(json.dumps(bad))
        assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["reason"] == reason, reason
    path.write_text("[1]")
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["reason"] == "approval_not_an_object"


def test_the_shipped_example_approval_does_not_validate_until_the_owner_fills_it_in(tmp_path):
    example = json.loads(EXAMPLE.read_text())
    path = tmp_path / "approval.json"
    path.write_text(EXAMPLE.read_text())
    path.chmod(0o644)
    now = time.time()
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["status"] == "invalid"
    filled = {**example, "approved_by": "Owner Name", "approved_at": _iso(now - 60), "expires_at": None}
    path.write_text(json.dumps(filled))
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["status"] == "valid"
    # The deploy installs nothing from that directory, and nothing at the host's own path: the owner's
    # approval reaches a host with the release's config (below), and the host path is the owner's override.
    deploy_tool = (ROOT / "scripts/deploy_control_plane_commit.py").read_text()
    installer = (ROOT / "scripts/install_live_pipeline_control_plane.sh").read_text()
    assert "website-withdrawal-deletion/" not in deploy_tool and "website-withdrawal-deletion/" not in installer
    assert "website-withdrawal-deletion-approval.json" not in deploy_tool + installer


def test_the_release_ships_the_owners_recorded_approval_and_it_validates():
    path = automatic.RELEASE_APPROVAL_PATH
    assert path == ROOT / "config" / automatic.RELEASE_APPROVAL_FILENAME
    recorded = json.loads(path.read_text())
    # A release is unpacked group-writable and its owner is the deploy's: neither is checked for this file.
    loaded = automatic.load_approval(path, now=time.time(), owner_uid=None)
    assert loaded["status"] == "valid", loaded["reason"]
    assert loaded["approval"]["approved_by"] == "owner" and loaded["approval"]["cool_off_hours"] == 72
    assert loaded["approval"]["expires_at"] is None
    # The owner approved deleting a withdrawn site's copies, not the separate clean-up of unreferenced blobs.
    assert loaded["approval"]["garbage_collection_approved"] is False
    assert "garbage_collection_policy_class" not in recorded
    # The repository is public: the record names the decision, never a person's name or address.
    assert "@" not in path.read_text()


def test_the_release_file_is_held_to_every_rule_but_owner_and_mode(tmp_path):
    path = tmp_path / "release.json"
    now = time.time()
    good = {"schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner", "approved_at": _iso(now - 60),
            "policy_class": automatic.POLICY_CLASS, "cool_off_hours": 72}
    path.write_text(json.dumps(good))
    path.chmod(0o664)
    assert automatic.load_approval(path, now=now, owner_uid=os.getuid())["reason"] == "approval_writable_by_others"
    assert automatic.load_approval(path, now=now, owner_uid=None)["status"] == "valid"
    for bad, reason in (({**good, "policy_class": "website_withdrawal_deletion.everything.v1"},
                         "approval_policy_class_mismatch"),
                        ({**good, "approved_at": _iso(now + 3600)}, "approval_approved_at_in_future"),
                        ({**good, "surprise": True}, "approval_unknown_field"),
                        ({**good, "expires_at": _iso(now - 30)}, "approval_expired")):
        path.write_text(json.dumps(bad))
        assert automatic.load_approval(path, now=now, owner_uid=None)["reason"] == reason, reason
    link = tmp_path / "link.json"
    link.symlink_to(path)
    assert automatic.load_approval(link, now=now, owner_uid=None)["reason"] == "approval_symlink"


def test_the_hosts_own_file_is_read_instead_of_the_releases_whenever_it_exists(tmp_path):
    now = time.time()
    release, host = tmp_path / "release.json", tmp_path / "etc/approval.json"
    base = {"schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner", "approved_at": _iso(now - 60),
            "policy_class": automatic.POLICY_CLASS}
    release.write_text(json.dumps({**base, "cool_off_hours": 72}))

    def read(release_path=release):
        return automatic.standing_approval(host, release_path, now=now, owner_uid=os.getuid())

    # No file on the host: the release's approval is in force, and the result says where it was read.
    loaded = read()
    assert (loaded["status"], loaded["source"], loaded["path"]) == ("valid", "release", str(release))
    assert loaded["approval"]["cool_off_hours"] == 72
    # No release file either (and a caller that names none): absent, as before.
    assert read(tmp_path / "missing.json")["status"] == "absent"
    assert read(None) == {**automatic.load_approval(host, now=now, owner_uid=os.getuid()),
                          "source": "host_file", "path": str(host)}
    # The owner's own file on the host wins when valid ...
    host.parent.mkdir()
    host.write_text(json.dumps({**base, "cool_off_hours": 0}))
    host.chmod(0o644)
    loaded = read()
    assert (loaded["status"], loaded["source"], loaded["approval"]["cool_off_hours"]) == ("valid", "host_file", 0)
    # ... and when it is not: an expired or broken file there stops deletion; the release's is not read.
    host.write_text(json.dumps({**base, "cool_off_hours": 0, "expires_at": _iso(now - 30)}))
    assert (read()["status"], read()["source"]) == ("expired", "host_file")
    host.write_text("{")
    assert (read()["status"], read()["source"]) == ("invalid", "host_file")


def test_a_pass_applies_under_the_releases_approval_and_the_receipt_says_where_it_was_read(harness, tmp_path):
    release = tmp_path / "release/config/approval.json"
    release.parent.mkdir(parents=True)
    release.write_text(json.dumps({
        "schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner", "approved_at": _iso(harness.now - HOUR),
        "policy_class": automatic.POLICY_CLASS, "cool_off_hours": 0}))
    release.chmod(0o664)
    summary = harness.run(release_approval_path=release)
    state = harness.state()
    assert state["status"] == "applied", state.get("last_error")
    assert summary["approval"]["status"] == "valid" and summary["approval"]["source"] == "release"
    receipt = json.loads((harness.site() / "website_withdrawal/deletion_receipts"
                          / f"{state['plan_digest'][7:]}.json").read_text())
    authorization = receipt["authorization"]
    assert authorization["approval_source"] == "release" and authorization["approval_path"] == str(release)
    assert authorization["approval_digest"] == summary["approval"]["digest"]
    assert receipt["covered_copies_deleted"] is True and harness.site_files() == 0
    assert automatic.capacity_projection(summary)["approval_source"] == "release"


def test_an_expired_file_on_the_host_stops_deletion_although_the_release_approves(harness, tmp_path):
    release = tmp_path / "release.json"
    release.write_text(json.dumps({
        "schema_version": automatic.APPROVAL_SCHEMA, "approved_by": "owner", "approved_at": _iso(harness.now - HOUR),
        "policy_class": automatic.POLICY_CLASS, "cool_off_hours": 0}))
    harness.approve(expires_at=_iso(harness.now - 60))
    files = harness.site_files()
    summary = harness.run(release_approval_path=release)
    assert harness.applies == [] and harness.site_files() == files
    assert harness.state()["waiting_on"] == ["standing_approval_expired"]
    assert summary["approval"]["source"] == "host_file"


def test_a_legal_hold_refuses_even_with_a_valid_approval(harness):
    harness.approve()
    hold = harness.site() / "website_withdrawal/legal_hold.json"
    hold.write_text(json.dumps({"legal_hold": True}))
    harness.run()
    assert harness.state()["status"] == "legal_hold" and harness.applies == [] and harness.site_files() > 0
    # A held withdrawal is not overdue: the hold is the reason it stays.
    later = harness.run(offset=30 * 86400.0)
    assert "website_withdrawal_deletion_overdue" not in [alert["code"] for alert in later["alerts"]]
    assert harness.site_files() > 0


def test_an_unresolved_plan_refuses_is_recorded_and_alerts_after_the_bound(harness):
    harness.approve()
    harness.resolution["object_store"] = None  # every B2 object is then unresolved
    harness.run()
    state = harness.state()
    assert state["status"] == "unresolved" and harness.applies == []
    # One per object plus one per by-name listing (Atlas previews, scene previews, company clips, the
    # simulation packages deployment companies download and the archives of slimmed Atlas files).
    assert state["unresolved_reasons"] == {"website_withdrawal_deletion_object_store_unconfigured": 7}
    assert harness.site_files() > 0 and harness.posts == []
    # Re-planned within the bound: still recorded, still quiet.
    harness.run(offset=7 * HOUR)
    assert harness.state()["blocked_since_epoch"] == harness.now and harness.posts == []
    harness.run(offset=automatic.BLOCKED_ALERT_SECONDS + 1)
    assert "website_withdrawal_deletion_unresolved" in harness.posted_codes()
    assert harness.applies == [] and harness.site_files() > 0


def test_a_live_paid_stage_makes_the_pass_do_nothing(harness):
    harness.approve()
    harness.busy = ["paid_launch_lock_held:vast_paid_launch.lock"]
    summary = harness.run()
    assert harness.plans == [] and summary["action"] is None
    assert not (harness.site() / "website_withdrawal" / automatic.STATE_FILENAME).exists()
    assert summary["host"] == {"quiet": False, "reasons": ["paid_launch_lock_held:vast_paid_launch.lock"]}
    harness.busy = []
    harness.run(offset=60.0)
    assert harness.state()["status"] == "applied"


def test_a_held_paid_launch_slot_or_live_screening_candidates_count_as_busy(tmp_path):
    locks = tmp_path / "provider-locks"
    locks.mkdir()
    slot = locks / "vast_paid_launch.slot1.lock"
    slot.write_text("")
    (locks / "vast_paid_launch.lock").write_text("")
    status = tmp_path / "worker_status.json"
    assert automatic.paid_stage_reasons(provider_lock_dir=locks, screening_status=status) == []
    with slot.open("r") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        info = os.stat(slot)
        holders = {(os.major(info.st_dev), os.minor(info.st_dev), info.st_ino): [os.getpid()]}
        assert automatic.paid_stage_reasons(provider_lock_dir=locks, screening_status=status,
                                            lock_reader=lambda: holders) == [
            "paid_launch_lock_held:vast_paid_launch.slot1.lock"]
    status.write_text(json.dumps({"candidate_counts": {"launching": 0, "running": 2}}))
    assert automatic.paid_stage_reasons(provider_lock_dir=locks, screening_status=status,
                                        lock_reader=lambda: {}) == ["screening_candidates_live"]
    status.write_text("{not json")

    def unreadable():
        raise OSError("synthetic")

    assert automatic.paid_stage_reasons(provider_lock_dir=locks, screening_status=status,
                                        lock_reader=unreadable) == [
        "paid_launch_locks_unknown", "screening_status_unknown"]


def test_two_waiting_sites_are_handled_one_per_pass(tmp_path):
    harness = Harness(tmp_path, sites=("req1", "req2"))
    harness.approve()
    first = harness.run()
    assert harness.plans == ["walkthrough-req1"] and first["withdrawals"]["completed"] == 1
    assert not (harness.site("req2") / "website_withdrawal" / automatic.STATE_FILENAME).exists()
    assert harness.site_files("req2") > 0
    second = harness.run(offset=60.0)
    assert harness.plans == ["walkthrough-req1", "walkthrough-req2"]
    assert harness.state("req2")["status"] == "applied", harness.state("req2").get("last_error")
    assert second["withdrawals"]["completed"] == 2


_ROOT_READS_EVERYTHING = pytest.mark.skipif(os.geteuid() == 0, reason="root reads a 0o000 folder anyway")


@_ROOT_READS_EVERYTHING
def test_a_hidden_folder_the_service_cannot_read_is_not_a_bucket(harness):
    # Production, 2026-11-11: the storage GC's root-only 0700 `.scene-workspace-inventory` cache sits beside the
    # buckets, and the first pass crashed on it with PermissionError. A bucket is named after a GCS bucket, which
    # never starts with a dot, so hidden folders (spools, evidence, caches) are never read as buckets.
    hidden = harness.partition / ".scene-workspace-inventory"
    hidden.mkdir()
    hidden.chmod(0o000)
    try:
        summary = harness.run()
    finally:
        hidden.chmod(0o700)
    assert harness.plans == ["walkthrough-req1"]
    assert summary["scan_complete"] is True and summary["scan_problems"] == []
    assert summary["alerts"] == []


@_ROOT_READS_EVERYTHING
def test_a_bucket_the_service_cannot_read_is_reported_and_the_rest_still_scanned(harness):
    locked = harness.partition / "locked-bucket"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        summary = harness.run()
    finally:
        locked.chmod(0o700)
    # Never read as empty: the pass names what it could not read, and still plans the site it found.
    assert harness.plans == ["walkthrough-req1"]
    assert summary["scan_complete"] is False
    assert summary["scan_problems"] == [{"path": str(locked), "reason": "unlistable:PermissionError"}]
    assert "website_withdrawal_scan_incomplete" in harness.posted_codes()


@_ROOT_READS_EVERYTHING
def test_a_site_the_service_cannot_read_is_reported_and_the_other_site_still_planned(tmp_path):
    harness = Harness(tmp_path, sites=("req1", "req2"))
    locked = harness.site("req1")
    locked.chmod(0o000)
    try:
        summary = harness.run()
    finally:
        locked.chmod(0o750)
    assert harness.plans == ["walkthrough-req2"]
    assert summary["scan_problems"] == [{"path": str(locked), "reason": "site_unreadable:PermissionError"}]
    assert "website_withdrawal_scan_incomplete" in harness.posted_codes()


def test_a_tombstone_under_a_hidden_folder_is_not_a_withdrawal(tmp_path):
    root = tmp_path / "pubsub-handoffs"
    for bucket in ("blueprint-8c1ca.appspot.com", ".website_preparation_pending"):
        tombstone = root / bucket / "scenes" / "site-a" / "website_withdrawal" / "tombstone.json"
        tombstone.parent.mkdir(parents=True)
        tombstone.write_text("{}")
    sites, problems = automatic.discover_withdrawals([root])
    assert sites == [root / "blueprint-8c1ca.appspot.com" / "scenes" / "site-a"] and problems == []


def test_a_failing_plan_backs_off_and_is_retried_and_alerts_when_it_keeps_failing(harness):
    calls = []

    def failing(**arguments):
        calls.append(arguments)
        raise OSError("synthetic_disk_error")

    harness.planner = failing
    harness.run()
    state = harness.state()
    assert state["status"] == "failed" and state["failure_count"] == 1
    assert state["last_error"] == "synthetic_disk_error"
    assert state["next_attempt_at_epoch"] == harness.now + HOUR
    harness.run(offset=HOUR - 1)
    assert len(calls) == 1  # backing off
    harness.run(offset=HOUR + 1)
    assert len(calls) == 2 and harness.state()["next_attempt_at_epoch"] == harness.now + HOUR + 1 + 4 * HOUR
    assert harness.posts == []
    harness.run(offset=6 * HOUR)
    assert len(calls) == 3 and harness.state()["failure_count"] == 3
    assert "website_withdrawal_deletion_failing" in harness.posted_codes()
    # Never terminal: once the cause is gone the next due pass plans.
    harness.planner = deletion.plan_withdrawal_deletion
    harness.run(offset=31 * HOUR)
    assert harness.state()["status"] == "planned" and harness.state()["failure_count"] == 0


def test_an_apply_that_fails_counts_as_a_failure_in_a_row_and_an_apply_that_then_succeeds_clears_it(
        harness, monkeypatch):
    harness.approve()
    real_apply = deletion.apply_withdrawal_deletion

    def refused(**_arguments):
        raise deletion.WithdrawalDeletionError("website_withdrawal_deletion_object_delete_refused")

    monkeypatch.setattr(deletion, "apply_withdrawal_deletion", refused)
    harness.run()
    assert (harness.state()["status"], harness.state()["failure_count"]) == ("failed", 1)
    # Each pass plans cleanly and then fails to apply: the clean plan does not start the count again.
    harness.run(offset=HOUR + 1)
    assert (harness.state()["status"], harness.state()["failure_count"]) == ("failed", 2)
    harness.run(offset=6 * HOUR)
    assert (harness.state()["status"], harness.state()["failure_count"]) == ("failed", 3)
    assert "website_withdrawal_deletion_failing" in harness.posted_codes()
    assert harness.site_files() > 0
    # The cause goes away: the next due pass applies, and the count is cleared.
    monkeypatch.setattr(deletion, "apply_withdrawal_deletion", real_apply)
    harness.run(offset=31 * HOUR)
    state = harness.state()
    assert state["status"] == "applied" and state["failure_count"] == 0 and state["last_error"] is None, state
    assert state["blocked_since_epoch"] is None


def test_an_apply_that_fails_keeps_the_time_the_withdrawal_has_been_blocked(harness, monkeypatch):
    harness.approve()
    # A run offloaded as the site came cannot be judged without its archive: the plan is unresolved.
    launches = harness.world["other_run"].parent
    uri = drill._uri("control-plane-evidence", "9", "evidence.tar")
    harness.world["store"].put(uri, b"a run archived as the site came")
    pointer = drill._write(launches / "website-offloaded-as-the-site-came.offloaded.v1.json", drill._sealed({
        "schema_version": "control_plane_evidence_offload_pointer.v1", "status": "offloaded",
        "directory": "website-offloaded-as-the-site-came", "uri": uri, "members": [],
        "retained_receipt_bytes": {}, "offloaded_at_epoch": harness.now}, "pointer_digest"))
    harness.run()
    assert harness.state()["status"] == "unresolved" and harness.state()["blocked_since_epoch"] == harness.now
    # The owner settles that run by hand; the next plan is clean, and the apply then fails.
    pointer.unlink()
    monkeypatch.setattr(deletion, "apply_withdrawal_deletion", lambda **_: (_ for _ in ()).throw(
        deletion.WithdrawalDeletionError("website_withdrawal_deletion_object_delete_refused")))
    harness.run(offset=automatic.REPLAN_SECONDS + 1)
    state = harness.state()
    assert state["status"] == "failed" and state["blocked_since_epoch"] == harness.now, state
    assert harness.applies == ["walkthrough-req1"]
    harness.run(offset=automatic.BLOCKED_ALERT_SECONDS + 1)
    assert "website_withdrawal_deletion_unresolved" in harness.posted_codes()


def test_a_pass_killed_inside_a_step_is_recorded_as_a_failure_with_backoff(harness):
    harness.run()
    state = harness.state()
    state.update(status="planning")
    (harness.site() / "website_withdrawal" / automatic.STATE_FILENAME).write_text(json.dumps(state))
    summary = harness.run(offset=60.0)
    recovered = harness.state()
    assert recovered["status"] == "failed" and recovered["last_error"] == "interrupted_while_planning"
    assert recovered["next_attempt_at_epoch"] == harness.now + 60.0 + HOUR
    assert summary["action"] is None and summary["withdrawals"]["failing"] == 1


def test_cool_off_is_counted_from_the_acknowledgement(harness):
    harness.approve(cool_off_hours=48)
    harness.run()
    state = harness.state()
    assert state["status"] == "planned" and state["waiting_on"] == ["cool_off"] and harness.applies == []
    harness.run(offset=47 * HOUR)
    assert harness.applies == []
    harness.run(offset=48 * HOUR + 60)
    assert harness.state()["status"] == "applied"


def test_an_overdue_withdrawal_alerts_whatever_it_waits_on(harness):
    harness.run()
    summary = harness.run(offset=automatic.OVERDUE_ALERT_SECONDS + 60)
    assert "website_withdrawal_deletion_overdue" in harness.posted_codes()
    assert summary["withdrawals"]["overdue"] == 1 and summary["withdrawals"]["awaiting_owner_approval"] == 1


def test_capacity_summary_carries_the_counts_for_door_status(harness, tmp_path, monkeypatch):
    from collections import namedtuple

    from blueprint_pipeline import control_plane_capacity_controller as cap

    monkeypatch.setattr("blueprint_pipeline.task_evaluation_scene_spend.observe_configured_scene_project_spend",
                        lambda **_kwargs: None)
    usage = namedtuple("Usage", "total used free")(100 * 2**30, 0, 100 * 2**30)
    harness.run()
    report = cap.run_controller(
        mounts=[str(tmp_path)], report_root=tmp_path / "capacity", reservation_root=tmp_path / "ledger",
        webhook_url="", volume=None, ack="", token="", now=harness.now, survey=None,
        disk_usage=lambda _path: usage, website_withdrawal_summary_path=harness.report_root / "summary.json")
    summary = json.loads((tmp_path / "capacity/summary.json").read_text())
    section = summary["website_withdrawal_deletion"]
    assert section == report["website_withdrawal_deletion"]
    assert section["withdrawals"]["awaiting_owner_approval"] == 1 and section["approval_status"] == "absent"
    assert section["approval_source"] == "host_file"
    assert set(section) == {"status", "observed_at_epoch", "approval_status", "approval_source", "host_quiet",
                            "scan_complete", "unreferenced_content_blobs",
                            "withdrawals", "alert_codes"}


def test_the_automatic_drill_plans_then_applies_under_a_synthetic_approval(tmp_path):
    result = drill.run_automatic_drill(tmp_path, vector_path=VECTOR)
    assert result["outside_work_root_unchanged"] is True
    assert result["plan_pass"]["action"]["waiting_on"] == ["standing_approval_absent"]
    assert result["apply_pass"]["action"]["status"] == "applied"
    assert result["idle_pass"]["action"] is None
    assert result["receipt"]["authorization"]["kind"] == "standing_owner_approval"


def test_the_preparation_retry_copies_of_the_site_are_deleted_and_unreadable_ones_reported(harness):
    unclaimed = harness.world["resolution"]["unclaimed_handoff_root"]
    # The per-capture retry payload lies inside the site's capture, so it goes with the scene files.
    retry = harness.captures["req1"] / ".pipeline_preparation_retry_payload.json"
    retry.write_text(json.dumps({"bucket": "synthetic", "scene_id": "site-req1"}))
    (unclaimed / "garbled.json").write_text("{not json")
    harness.approve()
    harness.run()
    state = harness.state()
    # The unreadable entry keeps it incomplete: whether it is the site's is unknown.
    assert state["status"] == "incomplete", state.get("last_error")
    assert state["waiting_on"] == ["unclaimed_preparation_handoffs_unreadable"]
    receipt = json.loads((harness.site() / "website_withdrawal/deletion_receipts"
                          / f"{state['plan_digest'][7:]}.json").read_text())
    assert receipt["deletion_status"] == "incomplete"
    assert not retry.exists()
    assert receipt["deleted"]["unclaimed_handoffs"] == [str(unclaimed / "handoff-req1")]
    assert not (unclaimed / "handoff-req1").exists()
    assert (unclaimed / "handoff-drill-other.json").is_file() and (unclaimed / "garbled.json").is_file()
    reported = next(row for row in receipt["remaining"] if row["holder"] == "unclaimed_preparation_handoffs_unreadable")
    assert reported["entries"] == [{"path": str(unclaimed / "garbled.json"), "reason": "no_scene_or_capture_named"}]
    assert receipt["pipeline_controlled_deletion_complete"] is False


def test_an_unclaimed_handoff_naming_two_sites_is_unresolved_and_kept(harness):
    unclaimed = harness.world["resolution"]["unclaimed_handoff_root"]
    shared = unclaimed / "handoff-shared.json"
    shared.write_text(json.dumps({"scene_id": "site-req1", "capture_id": "walkthrough-drill-other"}))
    harness.approve()
    harness.run()
    state = harness.state()
    assert state["status"] == "unresolved" and harness.applies == []
    assert state["unresolved_reasons"] == {"website_withdrawal_deletion_unclaimed_names_another_site": 1}
    assert shared.is_file() and (unclaimed / "handoff-req1").exists()


def _receipt(harness) -> dict:
    state = harness.state()
    return json.loads((harness.site() / "website_withdrawal/deletion_receipts"
                       / f"{state['plan_digest'][7:]}.json").read_text())


def test_a_finished_deletion_names_the_copies_that_remain_at_providers(harness):
    harness.approve()
    summary = harness.run()
    receipt = _receipt(harness)
    assert harness.state()["status"] == "applied"
    # Everything this system can delete is gone; copies at providers with no delete remain, named.
    assert receipt["deletion_status"] == "complete_provider_retention_remains"
    assert receipt["incomplete_reasons"] == []
    assert {row["provider"] for row in receipt["provider_retention_remains"]} == {
        "openai", "gemini", "world_labs", "vast"}
    assert all(row["reason"] for row in receipt["provider_retention_remains"])
    # Every reader shows the value as it is, never plain "complete".
    assert summary["action"]["deletion_status"] == "complete_provider_retention_remains"
    assert summary["withdrawals"]["complete_provider_retention_remains"] == 1
    assert summary["withdrawals"]["complete"] == 0
    assert summary["sites"] == [{"scene_id": "site-req1", "status": "complete_provider_retention_remains",
                                 "backup_copies": "no_backup_taken",
                                 "provider_retention_remains": ["gemini", "openai", "vast", "world_labs"],
                                 "acknowledged_at_epoch": summary["sites"][0]["acknowledged_at_epoch"]}]
    projected = automatic.capacity_projection(summary)
    assert projected["withdrawals"]["complete_provider_retention_remains"] == 1
    assert projected["withdrawals"]["complete"] == 0
    # The passes end there.
    again = harness.run(offset=30 * 86400.0)
    assert again["action"] is None and again["alerts"] == []
    assert receipt["deleted"]["indexed_root_entries"] == [str(harness.uncovered / "site-entry")]
    # Another site's entry in the same root is never touched.
    assert (harness.uncovered / "other-entry/record.json").is_file()


def test_an_unindexed_root_makes_the_result_incomplete(harness):
    harness.approve()
    harness.run(site_index_root=None)  # no index pass has ever read the root
    state = harness.state()
    receipt = _receipt(harness)
    assert state["status"] == "incomplete" and receipt["deletion_status"] == "incomplete"
    reason = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "pipeline_root_not_indexed")
    assert reason["path"] == str(harness.uncovered) and reason["reason"] == "index_never_completed"
    assert (harness.uncovered / "site-entry").is_dir()  # nothing deleted where the index has not read
    # Incomplete stays waiting: blocked for 72 h it alerts, like an unresolved plan.
    harness.run(offset=automatic.BLOCKED_ALERT_SECONDS + 1, site_index_root=None)
    assert "website_withdrawal_deletion_unresolved" in harness.posted_codes()


def test_a_root_read_only_part_way_reads_unknown_never_nothing_found(harness):
    from blueprint_pipeline import website_withdrawal_site_index as site_index

    for name in ("a-entry", "b-entry", "c-entry"):
        (harness.uncovered / name).mkdir()
        (harness.uncovered / name / "record.json").write_text(json.dumps({"scene_id": "site-drill-other"}))
    report = site_index.advance(harness.index_root, [harness.uncovered], now=harness.now, max_entries=2)
    assert report == {harness.uncovered.name: "in_progress"}
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert rows[0]["status"] == "unknown" and rows[0]["reason"] == "index_never_completed"
    # Resumed from its cursor, the next bounded run finishes the sweep.
    while site_index.advance(harness.index_root, [harness.uncovered], now=harness.now,
                             max_entries=2)[harness.uncovered.name] != "complete":
        pass
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert rows[0]["status"] == "indexed" and [row["name"] for row in rows[0]["owned"]] == ["site-entry"]
    # An entry written after the sweep is unknown until it is read.
    (harness.uncovered / "d-entry").mkdir()
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert rows[0]["status"] == "unknown" and rows[0]["unscanned"] == ["d-entry"]


def test_an_entry_whose_owner_is_unknown_or_shared_is_never_deleted(harness):
    unknown = harness.uncovered / "anonymous"
    unknown.mkdir()
    (unknown / "blob.bin").write_bytes(b"shared bytes")
    shared = harness.uncovered / "both-entry"
    shared.mkdir()
    (shared / "record.json").write_text(json.dumps({"scenes": ["site-req1", "site-drill-other"]}))
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    assert receipt["deletion_status"] == "incomplete"
    holders = {row["holder"]: row for row in receipt["incomplete_reasons"]}
    assert holders["pipeline_root_owner_unknown"]["examples"] == [
        {"name": "anonymous", "reason": "no_site_named"}]
    assert holders["pipeline_root_shared_entries"]["entries"] == ["both-entry"]
    assert (unknown / "blob.bin").is_file() and (shared / "record.json").is_file()
    assert not (harness.uncovered / "site-entry").exists()


def test_old_index_less_receipts_and_plans_stay_readable(harness):
    # A receipt sealed before indexing (no deletion_status) is read, and the site is planned again.
    plan = deletion.plan_withdrawal_deletion(capture_root=harness.captures["req1"], **{
        key: value for key, value in harness.resolution.items()
        if key not in {"site_index_root", "provider_copies", "provider_deleters"}})
    assert plan["indexed_roots"] is None and plan["provider_copies"] is None
    receipt = deletion.apply_withdrawal_deletion(
        capture_root=harness.captures["req1"], expected_plan_digest=plan["digest"], authorize_complete_deletion=True,
        **{key: value for key, value in harness.resolution.items()
           if key not in {"site_index_root", "provider_copies", "provider_deleters"}})
    assert receipt["deletion_status"] == "incomplete"
    assert {row["holder"] for row in receipt["incomplete_reasons"]} >= {"pipeline_root_not_indexed",
                                                                      "provider_copies_not_checked"}
    legacy = {key: value for key, value in receipt.items() if key not in {"deletion_status", "incomplete_reasons"}}
    from blueprint_pipeline.decision_evidence_contracts import canonical_digest
    legacy["digest"] = canonical_digest(legacy, digest_field="digest")
    (harness.site() / "website_withdrawal/deletion_receipts" / "legacy.json").write_text(json.dumps(legacy))
    harness.approve()
    summary = harness.run()
    assert summary["action"]["scene_id"] == "site-req1"  # not counted complete; planned again
    assert harness.state()["status"] == "applied"


def _provider_records(harness) -> None:
    pipeline = harness.captures["req1"] / "pipeline"
    (pipeline / "review").mkdir(parents=True, exist_ok=True)
    (pipeline / "review/review-media-abc.json").write_text(json.dumps({
        "schema_version": "website_review_media.v1", "images": [{"name": "files/gem-1"}, {"name": "files/gem-2"}],
        "cleanup_errors": [{"name": "files/gem-2", "error_type": "TimeoutError"}], "cleanup_status": "incomplete"}))
    (pipeline / "sam").mkdir(parents=True, exist_ok=True)
    (pipeline / "sam/uploaded-video.json").write_text(json.dumps({"file_id": "file-meta1", "clip_digest": "x"}))


def test_provider_copies_are_deleted_through_their_clients_and_recorded(harness):
    _provider_records(harness)
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    # The job's own cleanup reported gem-1 deleted and gem-2 failed; meta's file was never cleaned up.
    assert sorted(harness.provider_calls) == [("gemini", "files/gem-2"), ("meta", "file-meta1")]
    statuses = {row["id"]: row["status"] for row in receipt["provider_copies"]["copies"]}
    assert statuses == {"files/gem-1": "deleted_by_job", "files/gem-2": "deleted_at_provider",
                        "file-meta1": "deleted_at_provider"}
    assert {row["provider"] for row in receipt["provider_copies"]["not_deleted_at_provider"]} >= {"openai", "vast"}
    assert receipt["deletion_status"] == "complete_provider_retention_remains"
    # The ids outlive the local records that held them.
    ledger = json.loads((harness.site() / "website_withdrawal/provider_copies.json").read_text())
    assert set(ledger["copies"]) == {"gemini:files/gem-1", "gemini:files/gem-2", "meta:file-meta1"}


def test_a_failed_provider_delete_is_retried_next_pass_and_never_reported_done(harness):
    from blueprint_pipeline.website_capture_withdrawal_provider_copies import ProviderAnswer

    _provider_records(harness)
    harness.provider_failures["file-meta1"] = ProviderAnswer(503, "meta_files_delete_refused")
    harness.approve()
    harness.run()
    state, receipt = harness.state(), _receipt(harness)
    assert state["status"] == "incomplete" and receipt["deletion_status"] == "incomplete"
    meta = next(row for row in receipt["provider_copies"]["copies"] if row["id"] == "file-meta1")
    assert meta["status"] == "delete_failed" and meta["last_error"] == "meta_files_delete_refused:503"
    assert state["next_attempt_at_epoch"] == harness.now + HOUR
    harness.run(offset=HOUR - 1)
    assert harness.provider_calls.count(("meta", "file-meta1")) == 1
    # A 404 next time means the copy is gone at the provider: recorded as absent, not as deleted by us.
    harness.provider_failures["file-meta1"] = ProviderAnswer(404, "meta_files_delete_refused")
    harness.run(offset=HOUR + 1)
    assert harness.provider_calls.count(("meta", "file-meta1")) == 2
    assert harness.provider_calls.count(("gemini", "files/gem-2")) == 1  # done once, never again
    statuses = {row["id"]: row["status"] for row in _receipt(harness)["provider_copies"]["copies"]}
    assert statuses["file-meta1"] == "absent_at_provider" and harness.state()["status"] == "applied"


def test_a_provider_copy_with_no_recorded_id_is_unknown(harness):
    sam = harness.captures["req1"] / "pipeline/sam"
    sam.mkdir(parents=True)
    (sam / "video-upload-intent.json").write_text(json.dumps({"clip_digest": "x"}))
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    assert receipt["deletion_status"] == "incomplete"
    # Meta offers a delete, so a copy without its id keeps the deletion incomplete, by name.
    unknown = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "provider_copy_id_not_recorded")
    assert unknown["copies"][0]["provider"] == "meta" and harness.provider_calls == []
    assert harness.state()["status"] == "incomplete"


def test_without_the_approval_no_provider_copy_is_deleted(harness):
    _provider_records(harness)
    harness.run()
    assert harness.provider_calls == [] and harness.state()["status"] == "planned"


def test_complete_only_when_nothing_known_remains_anywhere(harness, monkeypatch):
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as provider_copy

    # A host whose jobs left nothing at any provider without a delete.
    monkeypatch.setattr(provider_copy, "NOT_DELETED_AT_PROVIDER", ())
    harness.approve()
    summary = harness.run()
    receipt = _receipt(harness)
    assert receipt["deletion_status"] == "complete" and receipt["provider_retention_remains"] == []
    assert summary["withdrawals"]["complete"] == 1 and summary["sites"][0]["status"] == "complete"


def test_an_unknown_copy_at_a_provider_with_no_delete_is_retention_not_incomplete():
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as provider_copy

    section = {"copies": [], "not_deleted_at_provider": [],
               "unknown": [{"provider": "vast", "reason": "no instance id recorded"}]}
    assert provider_copy.blocking(section) == []
    assert provider_copy.retention_remains(section)[0]["provider"] == "vast"
    assert deletion.deletion_status([], provider_copy.retention_remains(section)) == \
        "complete_provider_retention_remains"
    assert deletion.deletion_status([{"holder": "x"}], []) == "incomplete"
    assert deletion.deletion_status([], []) == "complete"


def test_door_status_shows_the_middle_value_as_it_is(harness, tmp_path, monkeypatch):
    from collections import namedtuple

    from blueprint_pipeline import control_plane_capacity_controller as cap

    monkeypatch.setattr("blueprint_pipeline.task_evaluation_scene_spend.observe_configured_scene_project_spend",
                        lambda **_kwargs: None)
    harness.approve()
    harness.run()
    usage = namedtuple("Usage", "total used free")(100 * 2**30, 0, 100 * 2**30)
    cap.run_controller(mounts=[str(tmp_path)], report_root=tmp_path / "capacity", reservation_root=tmp_path / "ledger",
                       webhook_url="", volume=None, ack="", token="", now=harness.now, survey=None,
                       disk_usage=lambda _path: usage,
                       website_withdrawal_summary_path=harness.report_root / "summary.json")
    section = json.loads((tmp_path / "capacity/summary.json").read_text())["website_withdrawal_deletion"]
    assert section["withdrawals"]["complete_provider_retention_remains"] == 1
    assert section["withdrawals"]["complete"] == 0


def test_an_owned_entry_whose_nested_record_now_names_another_site_is_kept_and_reported(harness):
    nested = harness.uncovered / "site-entry/deep/more"
    nested.mkdir(parents=True)
    record = nested / "record.json"
    changed = json.dumps({"scene_id": "site-req1", "also": "site-drill-other"})
    record.write_text(json.dumps({"scene_id": "site-req1", "also": ""}).ljust(len(changed)))
    from blueprint_pipeline import website_withdrawal_site_index as site_index
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)
    plan = deletion.plan_withdrawal_deletion(capture_root=harness.captures["req1"], **harness.resolution)
    assert [row["name"] for row in plan["indexed_roots"][0]["owned"]] == ["site-entry"]
    # After the plan, a nested record gains another site with its size and every mtime put back, so even
    # the index's fingerprint cannot see it: only the fresh read before deletion can.
    top = harness.uncovered / "site-entry"
    stamps = {path: os.stat(path) for path in (top, nested, record)}
    record.write_text(changed)  # in place, same size and inode: a test-owned writable file
    for path, before in stamps.items():
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert site_index.fingerprint(top) == site_index.read_index(harness.index_root, harness.uncovered)[
        "entries"]["site-entry"]["fingerprint"]
    receipt = deletion.apply_withdrawal_deletion(capture_root=harness.captures["req1"],
                                                 expected_plan_digest=plan["digest"],
                                                 authorize_complete_deletion=True, **harness.resolution)
    assert record.is_file() and receipt["deletion_status"] == "incomplete"
    refused = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "pipeline_root_entry_not_confirmed")
    assert refused["entries"] == [{"path": str(top), "reason": "fresh_read_names_another_owner"}]
    # The index reads it again: unknown until then, then shared and never deleted.
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert "site-entry" in rows[0]["unscanned"]
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert rows[0]["shared"] == ["site-entry"] and rows[0]["owned"] == []


def test_the_index_notices_a_nested_record_changed_behind_an_unchanged_entry_mtime(harness):
    from blueprint_pipeline import website_withdrawal_site_index as site_index
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)
    top = harness.uncovered / "site-entry"
    before = os.stat(top)
    (top / "added.json").write_text(json.dumps({"scene_id": "site-drill-other"}))
    os.utime(top, ns=(before.st_atime_ns, before.st_mtime_ns))
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"}, site_tokens={"site-req1"})
    assert rows[0]["unscanned"] == ["site-entry"] and rows[0]["owned"] == [] and rows[0]["status"] == "unknown"


def test_an_unchanged_owned_entry_is_deleted_after_its_fresh_read(harness):
    harness.approve()
    harness.run()
    assert not (harness.uncovered / "site-entry").exists()
    assert _receipt(harness)["deleted"]["indexed_root_entries"] == [str(harness.uncovered / "site-entry")]


def test_an_unrecorded_provider_copy_is_still_reported_after_the_local_files_are_gone(harness):
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as provider_copy

    sam = harness.captures["req1"] / "pipeline/sam"
    sam.mkdir(parents=True)
    (sam / "video-upload-intent.json").write_text(json.dumps({"clip_digest": "x"}))
    harness.approve()
    harness.run()
    assert harness.state()["status"] == "incomplete" and not (sam / "video-upload-intent.json").exists()
    second = harness.run(offset=7 * HOUR)
    receipt = _receipt(harness)
    assert second["action"]["deletion_status"] == "incomplete"
    unknown = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "provider_copy_id_not_recorded")
    key = unknown["copies"][0]["key"]
    assert key == "unknown:meta:captures/walkthrough-req1/pipeline/sam/video-upload-intent.json"
    assert harness.provider_calls == []
    # The 21-day alert covers it.
    harness.run(offset=automatic.OVERDUE_ALERT_SECONDS + 60)
    assert "website_withdrawal_deletion_overdue" in harness.posted_codes()
    # Only the owner's recorded provider answer settles it; it never reads as deleted.
    resolved = provider_copy.resolve_unknown_copy(harness.site(), key, answer="Meta's file list holds no such file",
                                                  by="owner")
    assert resolved["status"] == "owner_resolved"
    harness.run(offset=automatic.OVERDUE_ALERT_SECONDS + 7 * HOUR)
    receipt = _receipt(harness)
    assert receipt["deletion_status"] == "complete_provider_retention_remains"
    ledger = json.loads((harness.site() / "website_withdrawal/provider_copies.json").read_text())
    assert ledger["copies"][key]["status"] == "owner_resolved"
    assert ledger["copies"][key]["owner_answer"] == "Meta's file list holds no such file"



# ---- the shared content-addressed stores -------------------------------------------------------------------


def _blob(harness, payload: bytes, *, links: tuple[str, ...] = (), age: float = 0.0) -> Path:
    import hashlib

    store = harness.uncovered / "content-addressed/sha256"
    store.mkdir(parents=True, exist_ok=True)
    blob = store / hashlib.sha256(payload).hexdigest()
    blob.write_bytes(payload)
    blob.chmod(0o440)  # the store's read-only mode
    for name in links:
        target = harness.uncovered / name / ("ref-" + blob.name[:8])
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(blob, target)
    if age:
        stamp = time.time() - age
        os.utime(blob, (stamp, stamp))
    return blob


def _refresh(harness) -> None:
    """Every re-read in these tests: the index is a cache, and a test changing disk re-reads it."""
    from blueprint_pipeline import website_withdrawal_site_index as site_index
    import shutil as _shutil
    _shutil.rmtree(harness.index_root, ignore_errors=True)
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)


def test_a_blob_referred_to_only_by_the_site_is_deleted_and_a_shared_one_is_kept_and_named(harness):
    mine = _blob(harness, b"site only", links=("site-entry",))
    shared = _blob(harness, b"shared", links=("site-entry", "other-entry"))
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    assert not mine.exists() and receipt["deleted"]["content_blobs"] == [str(mine)]
    assert shared.is_file() and (harness.uncovered / "other-entry" / ("ref-" + shared.name[:8])).is_file()
    named = next(row for row in receipt["remaining"] if row["holder"] == "content_blobs_shared")
    assert named["blobs"] == [{"path": str(shared), "size": 6, "referrers": ["other-entry", "site-entry"],
                               "reason": "also referred to by another site's entry"}]
    # Once the site's entry is gone the shared blob is only the other site's: the deletion is finished.
    assert receipt["deletion_status"] == "complete_provider_retention_remains"
    assert receipt["content_stores"][0]["site_blobs"] == 1 and receipt["content_stores"][0]["shared_blobs"] == 1


def test_an_unreferenced_blob_is_never_deleted_by_a_withdrawal_and_keeps_it_incomplete(harness):
    old = _blob(harness, b"nobody", age=30 * 86400.0)
    harness.approve()
    summary = harness.run()
    receipt = _receipt(harness)
    assert old.is_file()
    # Unreferenced blobs that predate the withdrawal may be its leftover: without garbage collection, incomplete.
    assert receipt["deletion_status"] == "incomplete"
    reason = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "unreferenced_content_blobs")
    assert reason["count"] == 1 and reason["bytes"] == 6
    assert receipt["content_stores"][0]["unreferenced"] == {"count": 1, "bytes": 6, "possible_leftover_count": 1,
                                                           "possible_leftover_bytes": 6}
    assert summary["content_gc"]["unreferenced_blobs"] == {"count": 1, "bytes": 6}
    assert summary["content_gc"]["approved"] is False and summary["content_gc"]["applied"] is None


def test_an_unreferenced_blob_written_after_the_withdrawal_cannot_be_its_leftover(harness):
    young = _blob(harness, b"later")
    stamp = harness.now + 60
    os.utime(young, (stamp, stamp))
    harness.approve()
    harness.run(offset=120)
    receipt = _receipt(harness)
    assert young.is_file() and receipt["deletion_status"] == "complete_provider_retention_remains"
    assert receipt["content_stores"][0]["unreferenced"]["count"] == 1
    assert receipt["content_stores"][0]["unreferenced"]["possible_leftover_count"] == 0


def test_garbage_collection_only_plans_without_its_own_policy_class(harness):
    from blueprint_pipeline import website_withdrawal_content_blobs as content_blobs

    old = _blob(harness, b"nobody", age=30 * 86400.0)
    harness.approve()  # the withdrawal approval alone
    summary = harness.run()
    assert summary["content_gc"]["candidates"] == 1 and summary["content_gc"]["applied"] is None and old.is_file()
    harness.approve(garbage_collection_policy_class="website_withdrawal.everything.v1")
    assert harness.run(offset=10.0)["approval"]["reason"] == "approval_garbage_collection_policy_class_mismatch"
    assert old.is_file()
    harness.approve(garbage_collection_policy_class=content_blobs.GC_POLICY_CLASS)
    summary = harness.run(offset=20.0)
    assert summary["content_gc"]["applied"] == {"deleted": 1, "kept": 0, "bytes_deleted": 6}
    assert not old.exists()


def test_garbage_collection_rechecks_each_blob_before_deleting(harness):
    from blueprint_pipeline import website_withdrawal_content_blobs as content_blobs

    old = _blob(harness, b"nobody", age=30 * 86400.0)
    _refresh(harness)
    plan = content_blobs.plan_gc(harness.index_root, [harness.uncovered], now=harness.now)
    assert [row["path"] for row in plan["candidates"]] == [str(old)]
    os.link(old, harness.uncovered / "other-entry" / "late-ref")  # a referrer appears after the plan
    result = content_blobs.apply_gc(plan, now=harness.now)
    assert result["deleted"] == [] and result["kept"] == [{"path": str(old), "reason": "referred_to_now"}]
    assert old.is_file()


def test_garbage_collection_waits_until_every_store_is_fully_read(harness):
    from blueprint_pipeline import website_withdrawal_content_blobs as content_blobs

    _blob(harness, b"nobody", age=30 * 86400.0)
    plan = content_blobs.plan_gc(harness.index_root, [harness.uncovered], now=harness.now)
    assert plan["complete"] is False and plan["candidates"] == []


def test_a_referrer_added_between_plan_and_delete_stops_the_delete(harness):
    from blueprint_pipeline import website_withdrawal_site_index as site_index

    mine = _blob(harness, b"site only", links=("site-entry",))
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)
    plan = deletion.plan_withdrawal_deletion(capture_root=harness.captures["req1"], **harness.resolution)
    assert [row["path"] for row in plan["indexed_roots"][0]["content_store"]["site_blobs"]] == [str(mine)]
    os.link(mine, harness.uncovered / "other-entry" / "late-ref")
    receipt = deletion.apply_withdrawal_deletion(capture_root=harness.captures["req1"],
                                                 expected_plan_digest=plan["digest"],
                                                 authorize_complete_deletion=True, **harness.resolution)
    assert mine.is_file() and receipt["deletion_status"] == "incomplete"
    refused = next(row for row in receipt["incomplete_reasons"] if row["holder"] == "content_blob_not_confirmed")
    assert refused["blobs"] == [{"path": str(mine), "reason": "blob_has_another_referrer_now"}]
    # The other site's new link still holds the bytes; the site's own entry went after the blob decision.
    assert (harness.uncovered / "other-entry/late-ref").read_bytes() == b"site only"


def test_a_pass_interrupted_after_the_sites_entries_went_finishes_the_blob_next_pass(harness):
    import shutil as _shutil

    from blueprint_pipeline import website_withdrawal_content_blobs as content_blobs
    from blueprint_pipeline import website_withdrawal_site_index as site_index

    mine = _blob(harness, b"site only", links=("site-entry",))
    site_index.advance(harness.index_root, [harness.uncovered], now=harness.now)
    rows = site_index.lookup(harness.index_root, [harness.uncovered], seeds={"site-req1"},
                             site_tokens={"site-req1", "walkthrough-req1"})
    blobs = rows[0]["content_store"]["site_blobs"]
    assert [row["path"] for row in blobs] == [str(mine)]
    # The interrupted pass: the decision is in the journal and the site's entry is gone, the blob is not.
    content_blobs.record_decision(harness.site() / "website_withdrawal", blobs)
    _shutil.rmtree(harness.uncovered / "site-entry")
    assert os.stat(mine).st_nlink == 1
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    assert not mine.exists() and str(mine) in receipt["deleted"]["content_blobs"]
    journal = json.loads((harness.site() / "website_withdrawal/content_blobs.json").read_text())
    assert journal["blobs"][str(mine)]["status"] == "deleted"


class _BackupBucket:
    """The state backup's bucket: one older generation's objects, or a bucket that cannot be listed."""

    def __init__(self, generation: str, *, listable: bool = True):
        self.rows = [(f"control-plane-state/generations/{generation}/{name}", "v1")
                     for name in ("part-000000.bin", "index.bin", "seal.json")]
        self.listable = listable

    def versions(self, prefix):
        if not self.listable:
            raise ConnectionError("bucket unreachable")
        return [row for row in self.rows if row[0].startswith(prefix)]

    def delete(self, key, version):
        self.rows.remove((key, version))


def test_a_withdrawal_is_incomplete_until_its_backup_purge_receipt_exists(harness, tmp_path):
    from blueprint_pipeline import control_plane_state_backup as backup

    older = "g-20260101T000000000000Z-00000000"
    ledger = tmp_path / "backup/ledger.json"
    ledger.parent.mkdir()
    backup._write_ledger(ledger, [{"id": older, "started_at_epoch": harness.now - HOUR, "status": "sealed"}])
    harness.approve()
    summary = harness.run(backup_ledger=ledger)
    assert harness.state()["status"] == "applied"
    # Deleted on the host, but a backup older than the deletion still holds the site's records.
    assert summary["withdrawals"]["completed"] == 0 and summary["withdrawals"]["incomplete"] == 1
    row = summary["sites"][0]
    assert row["status"] == "incomplete" and row["waiting_on"] == ["backup_copies_not_purged"]
    assert row["backup_copies"]["status"] == "purge_pending"
    # The pass never deletes again for it; the backup unit purges.
    harness.run(offset=10 * HOUR, backup_ledger=ledger)
    assert harness.applies == ["walkthrough-req1"]

    fresh = {"id": "g-20990101T000000000000Z-00000001", "started_at_epoch": time.time() + 60}
    unknown = backup.purge_withdrawn(_BackupBucket(older, listable=False), site_roots=[harness.partition],
                                     ledger=ledger, fresh=fresh, now=time.time())
    assert unknown["outcome"] == "unknown"
    summary = harness.run(offset=11 * HOUR, backup_ledger=ledger)
    assert summary["withdrawals"]["completed"] == 0
    assert summary["sites"][0]["backup_copies"]["status"] == "unknown"

    bucket = _BackupBucket(older)
    purged = backup.purge_withdrawn(bucket, site_roots=[harness.partition], ledger=ledger, fresh=fresh,
                                    now=time.time())
    assert purged["outcome"] == "deleted" and bucket.rows == []
    summary = harness.run(offset=12 * HOUR, backup_ledger=ledger)
    assert summary["withdrawals"]["completed"] == 1 and summary["withdrawals"]["incomplete"] == 0
    assert summary["sites"][0]["backup_copies"] == "purged"
    assert summary["sites"][0]["status"] == "complete_provider_retention_remains"


def _older_than_the_site(harness: Harness) -> tuple[list[Path], list[str]]:
    """The host's shape: the site's first record days ago, and offloaded runs that left 14 hours before it."""

    first = float(int(harness.now) - 5 * 86400)
    capture = harness.captures["req1"]
    drill._write(capture / "pipeline_job_ledger.json", {
        "schema_version": "pipeline_job_ledger.v1", "revision": 9, "status": "completed",
        "started_at": _iso(first).replace("+00:00", "Z"), "attempt_history": []})
    launches = harness.world["other_run"].parent
    canaries = harness.world["site_runs"][1].parent
    pointers, uris = [], []
    for root, name, digit in ((launches, "launch-website-legacy-trial-0101", "1"),
                              (canaries, "team-scored-run-legacy-0103", "2")):
        uri = drill._uri("control-plane-evidence", digit, "evidence.tar")
        harness.world["store"].put(uri, b"an older run's archive")
        pointers.append(drill._write(root / f"{name}.offloaded.v1.json", drill._sealed({
            "schema_version": "control_plane_evidence_offload_pointer.v1", "status": "offloaded",
            "directory": name, "uri": uri, "members": [], "retained_receipt_bytes": {},
            "offloaded_at_epoch": first - 14 * HOUR}, "pointer_digest")))
        uris.append(uri)
    pointers.append(harness.world["unrelated_older_pointer"]["path"])
    uris.append(harness.world["unrelated_older_pointer"]["uri"])
    return pointers, uris


def test_offloaded_runs_older_than_the_site_wait_out_the_cool_off_and_the_apply_keeps_them(harness):
    pointers, uris = _older_than_the_site(harness)
    harness.approve(cool_off_hours=72)
    harness.run()
    state = harness.state()
    # Before the fix: unresolved, website_withdrawal_deletion_offloaded_run_binding_undetermined, for ever.
    assert state["status"] == "planned" and state["waiting_on"] == ["cool_off"], state
    assert state["unresolved_count"] == 0 and harness.applies == []
    plan = json.loads((harness.site() / "website_withdrawal" / automatic.PLAN_FILENAME).read_text())
    assert sorted(Path(row["path"]).name for row in plan["offloaded_runs_older_than_site"]["runs"]) == sorted(
        path.name[: -len(".offloaded.v1.json")] for path in pointers)
    harness.run(offset=71 * HOUR)
    assert harness.applies == []
    harness.run(offset=72 * HOUR + 60)
    state = harness.state()
    assert state["status"] == "applied", state
    receipt = _receipt(harness)
    # What was deleted: the site's runs, pointer, objects and files. What remains: the older runs, untouched.
    assert {Path(path).name for path in receipt["deleted"]["runs"]} >= {
        "launch-req1-construction-0001", "team-scored-run-drill-0001"}
    assert harness.site_files() == 0
    assert all(path.is_file() for path in pointers)
    assert all(harness.world["store"].versions_of(uri) == 1 for uri in uris)
    kept = next(row for row in receipt["remaining"] if row["holder"] == "offloaded_runs_older_than_site")
    assert kept["count"] == len(pointers)
    for row in receipt["offloaded_runs_older_than_site"]["runs"]:
        assert row["reason"] == "website_withdrawal_deletion_offloaded_run_predates_site"
        assert row["offloaded_at_epoch"] + deletion.PREDATES_SITE_MARGIN_SECONDS < row["site_earliest_record_epoch"]
    # Nothing is due once it is finished.
    assert harness.run(offset=73 * HOUR)["action"] is None


def test_without_a_source_bucket_one_receipt_names_it_and_the_pass_waits_until_one_is_set(harness):
    harness.resolution["cloud_storage"] = None
    harness.approve()
    unset = {"source_bucket_configured": lambda: False}
    harness.run(**unset)
    state = harness.state()
    assert state["status"] == "incomplete" and state["waiting_on"] == ["capture_source_bucket"]
    assert automatic.SOURCE_BUCKET_ENV in state["owner_action"]
    def receipts() -> list[Path]:
        return sorted((harness.site() / "website_withdrawal" / "deletion_receipts").glob("*.json"))

    assert len(receipts()) == 1
    first = json.loads(receipts()[0].read_text())
    assert first["deletion_status"] == deletion.INCOMPLETE
    assert "capture_source_bucket" in {row["holder"] for row in first["incomplete_reasons"]}
    assert "capture_source_bucket" in {row["holder"] for row in first["remaining"]}
    # Before: applied again every 6 hours, a second receipt, then a write-once conflict every hour after.
    for offset in (6 * HOUR + 60, 12 * HOUR + 60, 30 * HOUR):
        summary = harness.run(offset=offset, **unset)
        assert summary["action"] is None
    assert len(receipts()) == 1 and harness.state()["status"] == "incomplete"
    assert summary["sites"][0]["owner_action"] == state["owner_action"]
    # Blocked for 72 hours: it pages, naming the source bucket.
    harness.run(offset=73 * HOUR, **unset)
    alert = next(alert for report in harness.posts for alert in report["alerts"]
                 if alert["code"] == "website_withdrawal_deletion_unresolved")
    assert alert["blockers"] == ["capture_source_bucket"]
    # The owner names the bucket: the next pass applies and finishes.
    harness.resolution["cloud_storage"] = harness.world["gcs"]
    harness.run(offset=74 * HOUR, source_bucket_configured=lambda: True)
    assert harness.state()["status"] == "applied" and len(receipts()) == 2
    assert harness.world["gcs"].objects(f"scenes/{harness.site().name}/") == []


def test_the_production_resolution_gives_the_bucket_client_the_units_own_key(monkeypatch, tmp_path):
    """2026-11-27: the unit's shared key (the handoff listener's) may only list and read the capture bucket. The
    delete right sits on a key of the withdrawal unit's own, so no other unit holds it."""
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as provider_copies

    monkeypatch.setenv(automatic.REPORT_ROOT_ENV, str(tmp_path / "report"))
    monkeypatch.setenv(automatic.SOURCE_BUCKET_ENV, "capture-bucket")
    monkeypatch.setenv(automatic.SOURCE_CREDENTIALS_ENV, "/etc/blueprint/credentials/website-withdrawal-deletion.json")
    monkeypatch.setattr(deletion.B2ObjectVersions, "configured", classmethod(lambda cls: None))
    monkeypatch.setattr(provider_copies, "production_deleters", dict)
    made = []
    monkeypatch.setattr(withdrawal, "GoogleWebsiteCleanupStorage",
                        lambda bucket, credentials_file=None: made.append((bucket, credentials_file)) or "client")
    assert automatic._production_resolution()["cloud_storage"] == "client"
    assert made == [("capture-bucket", "/etc/blueprint/credentials/website-withdrawal-deletion.json")]
    monkeypatch.delenv(automatic.SOURCE_CREDENTIALS_ENV)
    automatic._production_resolution()
    assert made[-1] == ("capture-bucket", None)


def test_entries_older_than_the_site_another_sites_staging_and_a_link_do_not_keep_the_receipt_open(harness,
                                                                                                   monkeypatch):
    """What kept a real withdrawal's receipt incomplete: none of it is the site's, all of it stays, each is named."""
    import base64

    from blueprint_pipeline import website_withdrawal_site_index as site_index

    # The site's first record on the host, ten days ago.
    first = float(int(harness.now) - 10 * 86400)
    drill._write(harness.captures["req1"] / "pipeline_job_ledger.json", {
        "schema_version": "pipeline_job_ledger.v1", "revision": 1, "status": "completed",
        "started_at": _iso(first), "attempt_history": []})
    before = first - site_index.OLDER_THAN_SITE_MARGIN_SECONDS - HOUR
    old = harness.uncovered / time.strftime("scene-old-%Y%m%dt%H%M%Sz-preparation", time.gmtime(before - HOUR))
    old.mkdir()
    (old / ("0" * 64)).write_bytes(b"\x00 staged before the site came")
    os.utime(old / ("0" * 64), (before, before))
    os.utime(old, (before, before))
    # A change time cannot be set on disk: the entry and its file read as last changed when last modified.
    real = os.lstat

    def lstat(path, *args, **kwargs):
        info = real(path, *args, **kwargs)
        if os.fspath(path) not in (str(old), str(old / ("0" * 64))):
            return info
        return os.stat_result((*info[:9], int(before)), {"st_mtime": info.st_mtime, "st_ctime": before,
                                                         "st_mtime_ns": info.st_mtime_ns, "st_atime": info.st_atime})

    monkeypatch.setattr(site_index.os, "lstat", lstat)
    other = harness.uncovered / "website-other-preparation"
    other.mkdir()
    (other / ("1" * 64)).write_text(json.dumps({"scene_id": "site-itest-another"}))
    (other / ("2" * 64)).write_bytes(b"\x00 another site's frame")
    (harness.uncovered / "active-release").symlink_to(harness.uncovered / "releases" / "gone")
    launches = harness.world["other_run"].parent
    name = "website-run-of-another-site-activation-auto-launch"
    uri = drill._uri("control-plane-evidence", "6", "evidence.tar")
    harness.world["store"].put(uri, b"another site's archive")
    receipt_bytes = json.dumps({"scene_identity": {"id": "site-itest-another", "version": "v1"}}).encode()
    drill._write(launches / f"{name}.offloaded.v1.json", drill._sealed({
        "schema_version": "control_plane_evidence_offload_pointer.v1", "status": "offloaded", "directory": name,
        "terminal_receipt": "launch_receipt.json", "uri": uri, "digest": "sha256:" + "6" * 64, "size_bytes": 22,
        "member_count": 0, "members": [], "evidence_deleted": False, "offloaded_at_epoch": first + 3 * 86400,
        "retained_receipt_bytes": {"launch_receipt.json": base64.b64encode(receipt_bytes).decode()}},
        "pointer_digest"))
    harness.approve()
    harness.run()
    assert harness.state()["status"] == "applied", harness.state()
    receipt = _receipt(harness)
    assert receipt["incomplete_reasons"] == []
    assert receipt["deletion_status"] in deletion.FINISHED_STATUSES
    holders = {row["holder"]: row for row in receipt["remaining"]}
    assert holders["pipeline_root_entries_older_than_site"]["count"] == 1
    assert holders["pipeline_root_links"]["links"][0]["name"] == "active-release"
    # Nothing that is not the site's was touched.
    assert (old / ("0" * 64)).is_file() and (other / ("2" * 64)).is_file()
    assert (harness.uncovered / "active-release").is_symlink()
    assert (launches / f"{name}.offloaded.v1.json").is_file()
    assert any(uri.endswith(key) for key in harness.world["store"].objects) and harness.world["store"].deleted
    assert not any("6" * 64 in str(row) for row in harness.world["store"].deleted)
    assert not (harness.uncovered / "site-entry").exists()


def test_the_sites_own_staging_entry_with_records_under_their_digests_is_deleted(harness):
    """Staging keeps its records with no suffix and names the site's configured scene beside the site."""
    mine = harness.uncovered / "website-mine-preparation"
    mine.mkdir()
    (mine / ("3" * 64)).write_text(json.dumps({"scene_id": "site-req1", "status": "frozen"}))
    (mine / ("4" * 64)).write_text(json.dumps({"output_identity": {"id": "site-req1-configured", "version": "v1"}}))
    (mine / ("5" * 64)).write_bytes(b"\x00 a frame of the site's video")
    both = harness.uncovered / "website-both-preparation"
    both.mkdir()
    (both / ("6" * 64)).write_text(json.dumps({"scene_id": "site-req1", "also": "site-itest-another-configured"}))
    harness.approve()
    harness.run()
    receipt = _receipt(harness)
    assert str(mine) in receipt["deleted"]["indexed_root_entries"] and not mine.exists()
    # Another site's configured scene is another owner: kept, named, and the receipt stays open.
    holders = {row["holder"]: row for row in receipt["incomplete_reasons"]}
    assert holders["pipeline_root_shared_entries"]["entries"] == ["website-both-preparation"]
    assert (both / ("6" * 64)).is_file() and receipt["deletion_status"] == "incomplete"


def test_applying_a_plan_whose_receipt_stands_again_does_not_conflict(harness):
    """Once a withdrawal has been applied, the plan it leaves behind is the same on every later pass. Applying that
    plan again must not write its receipt again with a new time: the receipt that names the plan stands, and the
    pass is not a failure (production: lifecycle_artifact_conflict on the same plan digest, three times in a row)."""
    resolution = {key: value for key, value in harness.resolution.items() if key != "site_index_root"}
    capture = harness.captures["req1"]
    authorization = {"kind": "standing_owner_approval", "approval_path": "synthetic", "approval_source": "release",
                     "approval_digest": "sha256:" + "0" * 64, "unit": "test", "authorized_at_epoch": harness.now}

    def apply(plan):
        return deletion.apply_withdrawal_deletion(capture_root=capture, expected_plan_digest=plan["digest"],
                                                  authorize_complete_deletion=True, authorization=authorization,
                                                  **resolution)

    apply(deletion.plan_withdrawal_deletion(capture_root=capture, **resolution))
    steady = deletion.plan_withdrawal_deletion(capture_root=capture, **resolution)
    receipt = apply(steady)
    again = deletion.plan_withdrawal_deletion(capture_root=capture, **resolution)
    assert again["digest"] == steady["digest"]
    standing = apply(again)  # must not raise a conflict
    assert standing["digest"] == receipt["digest"]
