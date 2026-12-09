"""Stored configured-controls progression plans (v2 and v3) stay readable and fail closed.

The plan writer is retired; these plans are built by hand in the stored shape.
"""

import json
import stat
from pathlib import Path

import pytest

from blueprint_pipeline.configured_controls_plan_validation import (
    TaskEvaluationConfiguredControlsProgressionWorkerError,
    read_configured_controls_plan,
)
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.validation_file_digests import sha256_file

COMMIT = "a" * 40
DIGEST = "sha256:" + "b" * 64


def _artifact(path: Path) -> dict:
    return {"path": str(path), "digest": sha256_file(path), "size_bytes": path.stat().st_size,
            "mode": f"{stat.S_IMODE(path.stat().st_mode):04o}"}


def _plan(tmp_path: Path, *, destination: bool, run_id: str | None = "one", authority: bool = True) -> Path:
    phases = ["destination", "construction", "controls"] if destination else ["construction", "controls"]
    profile = tmp_path / "profile"
    profile.mkdir(parents=True)
    plan_phases, inventory = {}, {}
    for index, phase in enumerate(phases):
        names = ["release_window_template_path", "authorization_path", "launch_authority_path"]
        if index == 0:
            names.append("lineage_path")
        plan_phases[phase] = {}
        for name in names:
            path = tmp_path / "inputs" / phase / (name + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"phase": phase, "name": name}))
            plan_phases[phase][name] = str(path)
            inventory[f"phases.{phase}.{name}"] = _artifact(path)
    plan = {
        "schema_version": "task_evaluation_configured_controls_progression_plan."
        + ("v3" if destination else "v2"),
        "enabled": True,
        "source_launch_id": "source-launch",
        "source_launch_receipt_digest": DIGEST,
        "source_configuration_commit": COMMIT,
        "expected_production_commit": COMMIT,
        "submitted_by": "robot-team-request",
        "profile_dir": str(profile),
        "phases": plan_phases,
        "artifact_inventory": inventory,
        "future_outputs": {phase: {"expected_activation_id": f"{run_id}-{phase}"} for phase in phases},
    }
    if run_id is not None:
        plan["evaluation_run_id"] = run_id
        if authority:
            plan["evaluation_authority"] = {
                "evaluation_run_id": run_id, "source_launch_id": "source-launch",
                "source_profile_digest": DIGEST, "configured_scene_revision_digest": DIGEST,
                "scene_intent_digest": DIGEST,
            }
    plan["plan_digest"] = canonical_digest(plan, digest_field="plan_digest")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def _reseal(path: Path, **changes) -> None:
    plan = json.loads(path.read_text())
    plan.update(changes)
    plan["plan_digest"] = canonical_digest(plan, digest_field="plan_digest")
    path.write_text(json.dumps(plan))


@pytest.mark.parametrize("destination", [False, True])
def test_stored_plan_reads_back_with_its_evaluation_run_and_authority(tmp_path, destination):
    plan = read_configured_controls_plan(_plan(tmp_path, destination=destination))
    assert plan["evaluation_run_id"] == "one"
    assert plan["evaluation_authority"]["evaluation_run_id"] == "one"
    assert set(plan["future_outputs"]) == ({"destination", "construction", "controls"} if destination
                                           else {"construction", "controls"})


def test_plan_without_evaluation_scope_still_reads(tmp_path):
    plan = read_configured_controls_plan(_plan(tmp_path, destination=False, run_id=None))
    assert "evaluation_run_id" not in plan


@pytest.mark.parametrize("defect, reason", [
    ("digest", "configured_controls_worker_plan_invalid"),
    ("schema", "configured_controls_worker_plan_invalid"),
    ("input_bytes", "configured_controls_worker_plan_inventory_invalid"),
    ("future_outputs", "configured_controls_worker_plan_future_outputs_invalid"),
    ("run_id", "configured_controls_evaluation_run_id_invalid"),
    ("authority", "authority_invalid"),
])
def test_altered_stored_plan_is_refused(tmp_path, defect, reason):
    path = _plan(tmp_path, destination=False)
    plan = json.loads(path.read_text())
    if defect == "digest":
        plan["submitted_by"] = "someone-else"
        path.write_text(json.dumps(plan))
    elif defect == "schema":
        _reseal(path, schema_version="task_evaluation_configured_controls_progression_plan.v1")
    elif defect == "input_bytes":
        Path(plan["phases"]["controls"]["authorization_path"]).write_text("{}")
    elif defect == "future_outputs":
        _reseal(path, future_outputs={"controls": {"expected_activation_id": "x"}})
    elif defect == "run_id":
        _reseal(path, evaluation_run_id="../other")
    else:
        _reseal(path, evaluation_authority={**plan["evaluation_authority"], "evaluation_run_id": "two"})
    with pytest.raises((TaskEvaluationConfiguredControlsProgressionWorkerError, ValueError), match=reason):
        read_configured_controls_plan(path)
