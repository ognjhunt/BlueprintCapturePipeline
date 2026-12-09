"""Stored Joint Agent spend records stay readable after the lane was removed.

The Joint Agent paid lane, its profile builder and its provider runtime are
gone, and the allocator no longer accepts its probe kind. Its past attempts
still sit in the same-goal spend ledger, and a published profile can still
carry their lineage. These tests keep the kept readers honest: the spend
reconciliation reopens a stored attempt through its sibling admission, and the
dispatcher and the launch catalog still refuse or demote a profile whose
lineage no longer matches the official billing evidence.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.paid_attempt_authority import (
    JOINT_AGENT_SAME_GOAL_SPEND_LINEAGE_SCHEMA,
    bind_lane_prior_spend,
)
from blueprint_pipeline.same_goal_spend_reconciliation import (
    materialize_same_goal_spend_reconciliation,
)
from blueprint_pipeline.task_evaluation_launch_dispatcher import validate_launch_profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_task_evaluation_launch_dispatcher import _profile, _write  # noqa: E402

COMMIT = "9" * 40
PROBE_KIND = "adp-usd-joint-agent"


@pytest.fixture()
def lane(tmp_path: Path) -> dict:
    result = tmp_path / "prior-launch" / "allocator" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "schema_version": "adp_joint_agent_vast_run.v1",
                "status": "blocked",
                "launch_id": "adp-joint-agent-840920-task-a-r1",
                "estimated_cost_usd": 0.140048,
                "continuing_spend_from_this_run": False,
                "bundle_sha256": "sha256:" + "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    allocation = {
        "program_id": "arm-decision-proof-v1",
        "probe_kind": "adp-usd-joint-agent",
        "orchestrator_source_commit": COMMIT,
        "expected_source_commit": COMMIT,
        "bundle_sha256": "sha256:" + "b" * 64,
    }
    admission = result.with_name("admission.json")
    admission.write_text(
        json.dumps(
            {
                "schema_version": "paid_lane_admission.v1",
                "status": "admitted",
                "resource_class": "vast_provider_adapter",
                "blockers": [],
                "provider_mutations_performed": 0,
                "program_id": "arm-decision-proof-v1",
                "probe_kind": "adp-usd-joint-agent",
                "authority": "user_authorized_bounded_joint_agent_gpu_compute",
                "allocation_binding": allocation,
                "allocation_binding_digest": canonical_digest(allocation),
                "control_plane_identity": {
                    "orchestrator_source_commit": COMMIT,
                },
            }
        ),
        encoding="utf-8",
    )
    teardown = tmp_path / "prior-launch" / "teardown.json"
    teardown.write_text(
        json.dumps(
            {
                "schema_version": "vast_teardown_manifest.v1",
                "status": "completed",
                "vast_instance_ids": [47958762],
                "continuing_spend_from_this_run": False,
            }
        ),
        encoding="utf-8",
    )
    zero = tmp_path / "prior-launch" / "provider-zero.json"
    zero_value = {
        "schema_version": "task_evaluation_post_teardown_provider_zero.v1",
        "status": "provider_zero_confirmed",
        "provider_zero_verified": True,
        "continuing_spend_from_this_run": False,
    }
    zero_value["provider_zero_receipt_digest"] = canonical_digest(
        zero_value, digest_field="provider_zero_receipt_digest"
    )
    zero.write_text(json.dumps(zero_value), encoding="utf-8")
    billing = tmp_path / "prior-launch" / "response-004-vast.json"
    billing.write_text(
        json.dumps({"results": [{"source": "instance-47958762", "amount": 0.169}]}),
        encoding="utf-8",
    )
    billing_source = tmp_path / "prior-launch" / "billing-source.json"
    billing_source_value = {
        "schema_version": "blueprint.provider_billing_source_receipt.v1",
        "status": "reconciled",
        "sources": [
            {
                "provider": "vast",
                "retained_path": str(billing.resolve()),
                "response_digest": "sha256:"
                + hashlib.sha256(billing.read_bytes()).hexdigest(),
                "response_size_bytes": billing.stat().st_size,
            }
        ],
    }
    billing_source_value["receipt_digest"] = canonical_digest(
        billing_source_value, digest_field="receipt_digest"
    )
    billing_source.write_text(json.dumps(billing_source_value), encoding="utf-8")
    reconciliation = tmp_path / "prior-launch" / "same-goal-spend.json"
    materialize_same_goal_spend_reconciliation(
        lane="joint_agent",
        terminal_result_paths=[result],
        teardown_manifest_paths=[teardown],
        provider_zero_paths=[zero],
        official_billing_response_paths=[billing],
        provider_billing_source_receipt_paths=[billing_source],
        output_path=reconciliation,
    )
    return {
        "prior_result": result,
        "prior_reconciliation": reconciliation,
        "billing": billing,
        "zero": zero,
    }


def _bind(lane) -> dict:
    return bind_lane_prior_spend(
        prior_result_paths=(lane["prior_result"],),
        reconciliation_path=lane["prior_reconciliation"],
        lane="joint_agent",
    )


def _profile_with_lineage(tmp_path: Path, lane) -> dict:
    """A published Joint Agent retry profile, shaped as the retired builder wrote it."""

    root = tmp_path / "joint-agent-profile"
    root.mkdir()
    profile = _profile(root)
    profile["profile_id"] = "adp-joint-agent-live-fixture"
    profile["allocator"]["argv"] += ["--probe-kind", PROBE_KIND]
    prior = _bind(lane)
    profile["same_goal_spend_lineage"] = {
        "schema_version": JOINT_AGENT_SAME_GOAL_SPEND_LINEAGE_SCHEMA,
        "attempt_ordinal": 2,
        "prior_terminal_attempts": prior["prior_terminal_attempts"],
        "prior_spend_reconciliation": prior["reconciliation"],
        "prior_actual_provider_spend_usd": prior["actual_total_usd"],
    }
    reconciliation = prior["reconciliation"]
    records = [("joint_agent_prior_spend_reconciliation", reconciliation)]
    document = json.loads(Path(reconciliation["path"]).read_text(encoding="utf-8"))
    for index, entry in enumerate(document["entries"]):
        for source in entry["source_receipts"]:
            records.append(
                (f"joint_agent_prior_spend_{index}_{source['role']}", source["record"])
            )
    seen = {item["path"] for item in profile["immutable_inputs"]}
    for name, record in records:
        path = str(Path(record["path"]).resolve())
        if path in seen:
            continue
        profile["immutable_inputs"].append(
            {"name": name, "path": path, "digest": record["sha256"]}
        )
        seen.add(path)
    profile["profile_digest"] = canonical_digest(profile, digest_field="profile_digest")
    return profile


def test_a_stored_attempt_reconciles_from_its_sibling_admission(lane) -> None:
    value = json.loads(lane["prior_reconciliation"].read_text(encoding="utf-8"))
    entry = value["entries"][0]
    roles = {source["role"] for source in entry["source_receipts"]}

    assert "admission" in roles
    assert entry["provider_instance_id"] == 47958762
    bound = _bind(lane)
    assert bound["actual_total_usd"] == 0.169
    assert bound["prior_terminal_attempts"][0]["provider_instance_id"] == 47958762


@pytest.mark.parametrize("mutation", ["wrong_instance", "billing", "zero"])
def test_a_stored_attempt_without_official_evidence_is_refused(
    lane, mutation: str
) -> None:
    if mutation == "wrong_instance":
        billing = json.loads(lane["billing"].read_text(encoding="utf-8"))
        billing["results"][0]["source"] = "instance-99999999"
        lane["billing"].write_text(json.dumps(billing), encoding="utf-8")
    elif mutation == "billing":
        billing = json.loads(lane["billing"].read_text(encoding="utf-8"))
        billing["results"][0]["amount"] = 0.0
        lane["billing"].write_text(json.dumps(billing), encoding="utf-8")
    else:
        zero = json.loads(lane["zero"].read_text(encoding="utf-8"))
        zero["provider_zero_verified"] = False
        zero["provider_zero_receipt_digest"] = canonical_digest(
            zero, digest_field="provider_zero_receipt_digest"
        )
        lane["zero"].write_text(json.dumps(zero), encoding="utf-8")

    with pytest.raises(ValueError, match="same_goal_spend_source_unbound"):
        _bind(lane)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("omit", "joint_agent_prior_spend_lineage_missing"),
        ("branch", "joint_agent_prior_spend_lineage_invalid"),
        ("estimate", "joint_agent_prior_spend_lineage_invalid"),
    ],
)
def test_dispatcher_refuses_a_retry_profile_without_exact_linear_official_lineage(
    lane, tmp_path: Path, mutation: str, expected: str
) -> None:
    profile = _profile_with_lineage(tmp_path, lane)
    if mutation == "omit":
        profile.pop("same_goal_spend_lineage")
    elif mutation == "branch":
        lineage = profile["same_goal_spend_lineage"]
        lineage["prior_terminal_attempts"].append(
            dict(lineage["prior_terminal_attempts"][0])
        )
    else:
        profile["same_goal_spend_lineage"]["prior_actual_provider_spend_usd"] = (
            profile["same_goal_spend_lineage"]["prior_terminal_attempts"][0][
                "estimated_cost_usd"
            ]
        )
    profile["profile_digest"] = canonical_digest(profile, digest_field="profile_digest")
    assert expected in validate_launch_profile(profile)


@pytest.mark.parametrize(
    ("mutation", "unavailable_blocker"),
    [
        (
            "deleted",
            "launch_profile_immutable_input_missing:"
            "joint_agent_prior_spend_0_official_billing_response",
        ),
        (
            "changed",
            "launch_profile_immutable_input_digest_mismatch:"
            "joint_agent_prior_spend_0_official_billing_response",
        ),
    ],
)
def test_catalog_demotes_a_joint_agent_profile_with_unavailable_billing_lineage(
    lane, tmp_path: Path, mutation: str, unavailable_blocker: str
) -> None:
    """One lost prior-spend file must not take every published lane offline."""

    from blueprint_pipeline.task_evaluation_launch_catalog import build_catalog_payload

    profile_dir = tmp_path / "profiles"
    joint_agent = _profile_with_lineage(tmp_path, lane)
    intact = _profile(tmp_path)
    _write(profile_dir / f"{joint_agent['profile_id']}.json", joint_agent)
    _write(profile_dir / f"{intact['profile_id']}.json", intact)

    if mutation == "deleted":
        lane["billing"].unlink()
    else:
        lane["billing"].write_text('{"results":[]}', encoding="utf-8")
    assert "joint_agent_prior_spend_lineage_invalid" in validate_launch_profile(joint_agent)
    catalog_payload = build_catalog_payload(profile_dir)
    rows = {
        row["profile_id"]: row for row in json.loads(catalog_payload.decode("utf-8"))
    }

    assert set(rows) == {joint_agent["profile_id"], intact["profile_id"]}
    assert rows[joint_agent["profile_id"]]["execution_admission"]["live_enabled"] is False
    assert unavailable_blocker in rows[joint_agent["profile_id"]]["execution_admission"][
        "blockers"
    ]
    assert rows[intact["profile_id"]]["execution_admission"]["live_enabled"] is True


def test_catalog_still_refuses_tampered_joint_agent_lineage_when_files_exist(
    lane, tmp_path: Path
) -> None:
    """Structural projection must not turn inconsistent evidence into availability."""

    from blueprint_pipeline.task_evaluation_launch_catalog import (
        LaunchCatalogError,
        build_catalog_payload,
    )

    joint_agent = _profile_with_lineage(tmp_path, lane)
    joint_agent["same_goal_spend_lineage"]["prior_actual_provider_spend_usd"] = 0.0
    joint_agent["profile_digest"] = canonical_digest(
        joint_agent, digest_field="profile_digest"
    )
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    (profile_dir / f"{joint_agent['profile_id']}.json").write_text(
        json.dumps(joint_agent), encoding="utf-8"
    )

    with pytest.raises(
        LaunchCatalogError,
        match=(
            "published_profile_invalid:.*:"
            "joint_agent_prior_spend_lineage_invalid"
        ),
    ):
        build_catalog_payload(profile_dir)


def test_output_zip_inspection_recognizes_joint_agent_runtime_result(
    tmp_path: Path,
) -> None:
    from blueprint_pipeline.wam_provider_output import (
        inspect_provider_runtime_output_zip,
    )

    output_zip = tmp_path / "vast_provider_runtime_output.zip"
    with zipfile.ZipFile(output_zip, "w") as archive:
        archive.writestr(
            "adp_joint_agent_result.json",
            json.dumps({"status": "completed", "blockers": []}),
        )

    inspection = inspect_provider_runtime_output_zip(output_zip)

    assert inspection["runtime_result_present"] is True
    assert inspection["runtime_result_status"] == "completed"
