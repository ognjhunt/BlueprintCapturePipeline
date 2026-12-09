"""A deploy must not move the ground under a running paid attempt.

Activating the release symlink swaps the tree a running allocator was started
from, while that allocator is holding a rented GPU. That happened on
2026-08-13: a deploy repointed the link 20 minutes into another lane's paid
Content Agents run, which had passed admission under the previous commit and
was mid-heartbeat on a live instance.

It did no visible harm -- the process had already imported its modules -- but
"probably fine" is not a property worth relying on with an instance billing by
the second, and a lane that reads any file from that path afterwards reads bytes
from a commit it was never admitted under.

The lock already existed. `vast_provider_adapter` writes it before the launch
API call and records the holding pid; the deploy just never looked.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib.util
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from blueprint_pipeline import active_deployed_release_admission as admission
from blueprint_pipeline import control_plane_break_glass as break_glass

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "deploy_control_plane_commit", REPO_ROOT / "scripts" / "deploy_control_plane_commit.py"
)
deploy = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(deploy)


@pytest.fixture(autouse=True)
def _private_temporary_directory(tmp_path_factory, monkeypatch):
    """The deploy sweeps stale provision scratch in the temporary directory; never the host's."""
    scratch = tmp_path_factory.mktemp("temporary")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def test_retention_reader_repair_preserves_owner_and_private_file_modes(tmp_path):
    root = tmp_path / "release-retention"
    root.mkdir(mode=0o700)
    private = root / "plan.json"
    private.write_text("{}")
    private.chmod(0o600)
    owner = root.stat().st_uid
    receipt = deploy._install_retention_plan_reader_access(root, owner_gid=os.getgid())
    assert receipt["file_permissions_changed"] is False
    assert root.stat().st_uid == owner and root.stat().st_mode & 0o777 == 0o750
    assert private.stat().st_mode & 0o777 == 0o600
    linked = tmp_path / "linked"
    linked.symlink_to(root)
    with pytest.raises(deploy.ControlPlaneDeployError, match="root_unsafe"):
        deploy._install_retention_plan_reader_access(linked, owner_gid=os.getgid())


def test_script_bootstraps_repo_src_for_the_bare_host_interpreter() -> None:
    """The production host runs this script with python3, not an installed CLI."""

    probe = "\n".join(
        (
            "import importlib.util",
            "import json",
            "import sys",
            "from pathlib import Path",
            f"repo_root = Path({str(REPO_ROOT)!r})",
            "spec = importlib.util.spec_from_file_location(",
            "    'deploy_control_plane_commit_probe',",
            "    repo_root / 'scripts' / 'deploy_control_plane_commit.py',",
            ")",
            "module = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(module)",
            "print(json.dumps(sys.path))",
        )
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    isolated_path = json.loads(completed.stdout)

    assert isolated_path.index(str(REPO_ROOT / "src")) < isolated_path.index(
        str(REPO_ROOT / "scripts")
    )


def _lock(tmp_path: Path, **overrides) -> Path:
    record = {
        "acquired_at": "2026-08-13T12:49:36.475276+00:00",
        "job_dir": "/var/lib/blueprint/.../vast_provider_run",
        "pid": os.getpid(),
        "purpose": "vast_paid_instance_launch_single_flight_guard",
    }
    record.update(overrides)
    path = tmp_path / "vast_paid_launch.lock"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _provenance(tmp_path: Path, commit: str) -> Path:
    path = tmp_path / f"provenance-{commit[:8]}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "blueprint.deploy_release_provenance.v1",
                "status": "verified",
                "git_sha": commit,
                "run_id": 123,
                "run_url": "https://github.com/ognjhunt/BlueprintCapturePipeline/actions/runs/123",
                "workflow_name": "Full Test Lane",
                "workflow_path": ".github/workflows/full-test-lane.yml",
                "job_name": "Full pytest lane on CPU runner",
                "collection": {"test_count": 100},
                "claim_boundary": {"canonical_full_lane_verified": True},
            }
        ),
        encoding="utf-8",
    )
    return path


def _iteration_provenance(commit: str) -> tuple[bytes, dict[str, object]]:
    receipt: dict[str, object] = {
        "schema_version": "blueprint.deploy_release_provenance.v1",
        "status": "iteration",
        "git_sha": commit,
        "promotion_eligible": False,
        "claim_boundary": {
            "canonical_full_lane_verified": False,
            "promotion_eligible": False,
            "evidence_grade": "development_only",
        },
    }
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    return payload, receipt


def _verified_provenance(commit: str) -> tuple[bytes, dict[str, object]]:
    receipt: dict[str, object] = {
        "schema_version": "blueprint.deploy_release_provenance.v1",
        "status": "verified",
        "git_sha": commit,
        "promotion_eligible": True,
        "run_id": 123,
        "claim_boundary": {"canonical_full_lane_verified": True},
    }
    return json.dumps(receipt).encode(), receipt


@pytest.mark.parametrize("status", ["iteration", "canary"])
def test_verified_provenance_supersedes_same_commit_iteration_once(
    tmp_path: Path, status: str,
) -> None:
    commit = "a" * 40
    state_root = tmp_path / "state"
    iteration_payload, iteration_receipt = _iteration_provenance(commit)
    iteration_receipt["status"] = status
    iteration_payload = json.dumps(iteration_receipt).encode()
    verified_payload, verified_receipt = _verified_provenance(commit)

    deploy._install_release_provenance(
        payload=iteration_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=iteration_receipt,
    )
    installed = deploy._install_release_provenance(
        payload=verified_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=verified_receipt,
    )

    canonical = state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    superseded = (
        state_root / commit / deploy.SUPERSEDED_ITERATION_PROVENANCE_NAME
    )
    assert canonical.read_bytes() == verified_payload
    assert superseded.read_bytes() == iteration_payload
    assert canonical.stat().st_mode & 0o777 == 0o440
    assert superseded.stat().st_mode & 0o777 == 0o440
    assert installed["superseded_iteration_provenance"]["path"] == str(
        superseded
    )
    assert installed["superseded_iteration_provenance"]["status"] == status

    # A repeated promotion is idempotent and does not rewrite history.
    repeated = deploy._install_release_provenance(
        payload=verified_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=verified_receipt,
    )
    assert canonical.read_bytes() == verified_payload
    assert superseded.read_bytes() == iteration_payload
    assert "superseded_iteration_provenance" not in repeated


def test_merged_canary_provenance_upgrades_to_iteration_once(
    tmp_path: Path,
) -> None:
    commit = "e" * 40
    state_root = tmp_path / "state"
    canary_payload, canary_receipt = _iteration_provenance(commit)
    canary_receipt["status"] = "canary"
    canary_payload = json.dumps(canary_receipt, sort_keys=True).encode()
    iteration_payload, iteration_receipt = _iteration_provenance(commit)
    deploy._install_release_provenance(
        payload=canary_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=canary_receipt,
    )

    installed = deploy._install_release_provenance(
        payload=iteration_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=iteration_receipt,
    )
    canonical = state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    superseded = state_root / commit / deploy.SUPERSEDED_ITERATION_PROVENANCE_NAME
    assert canonical.read_bytes() == iteration_payload
    assert superseded.read_bytes() == canary_payload
    assert installed["superseded_iteration_provenance"]["status"] == "canary"
    assert canonical.stat().st_mode & 0o777 == 0o440
    assert superseded.stat().st_mode & 0o777 == 0o440

    repeated = deploy._install_release_provenance(
        payload=iteration_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=iteration_receipt,
    )
    assert "superseded_iteration_provenance" not in repeated
    assert superseded.read_bytes() == canary_payload


def test_canary_provenance_cannot_upgrade_to_changed_development_claim(
    tmp_path: Path,
) -> None:
    commit = "f" * 40
    state_root = tmp_path / "state"
    canary_payload, canary_receipt = _iteration_provenance(commit)
    canary_receipt["status"] = "canary"
    canary_payload = json.dumps(canary_receipt, sort_keys=True).encode()
    deploy._install_release_provenance(
        payload=canary_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=canary_receipt,
    )
    iteration_payload, iteration_receipt = _iteration_provenance(commit)
    iteration_receipt["claim_boundary"]["evidence_grade"] = "production_promoted"
    iteration_payload = json.dumps(iteration_receipt).encode()
    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_release_provenance_conflict"
    ):
        deploy._install_release_provenance(
            payload=iteration_payload,
            state_root=state_root,
            source_commit=commit,
            receipt=iteration_receipt,
        )
    canonical = state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    assert canonical.read_bytes() == canary_payload
    assert not (state_root / commit / deploy.SUPERSEDED_ITERATION_PROVENANCE_NAME).exists()


def test_release_provenance_never_downgrades_verified_to_iteration(
    tmp_path: Path,
) -> None:
    commit = "b" * 40
    state_root = tmp_path / "state"
    iteration_payload, iteration_receipt = _iteration_provenance(commit)
    verified_payload, verified_receipt = _verified_provenance(commit)
    deploy._install_release_provenance(
        payload=verified_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=verified_receipt,
    )

    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_release_provenance_conflict"
    ):
        deploy._install_release_provenance(
            payload=iteration_payload,
            state_root=state_root,
            source_commit=commit,
            receipt=iteration_receipt,
        )

    canonical = state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    assert canonical.read_bytes() == verified_payload
    assert not (
        state_root / commit / deploy.SUPERSEDED_ITERATION_PROVENANCE_NAME
    ).exists()


def test_release_provenance_does_not_upgrade_an_iteration_from_another_commit(
    tmp_path: Path,
) -> None:
    commit = "c" * 40
    state_root = tmp_path / "state"
    other_payload, _ = _iteration_provenance("d" * 40)
    verified_payload, verified_receipt = _verified_provenance(commit)
    destination = state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    destination.parent.mkdir(parents=True)
    destination.write_bytes(other_payload)

    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_release_provenance_conflict"
    ):
        deploy._install_release_provenance(
            payload=verified_payload,
            state_root=state_root,
            source_commit=commit,
            receipt=verified_receipt,
        )

    assert destination.read_bytes() == other_payload


def test_the_canonical_lock_is_checked_by_default() -> None:
    """An operator who forgets the flag still gets the guard."""

    assert deploy.DEFAULT_PAID_LAUNCH_LOCKS == (
        "/var/lib/blueprint/pipeline-control-plane/provider-locks/vast_paid_launch.lock",
    )


def test_the_real_intake_restart_cannot_be_omitted() -> None:
    assert deploy._required_restart_units(()) == (
        "blueprint-pipeline-intake.service",
    )
    assert deploy._required_restart_units(("another.service",)) == (
        "blueprint-pipeline-intake.service",
        "another.service",
    )


def test_restart_reloads_drop_ins_before_restarting_the_intake(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        stdout = "active\n" if argv[:2] == ["systemctl", "is-active"] else ""
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)

    restarted = deploy._restart_units(("blueprint-pipeline-intake.service",))

    assert calls == [
        ("systemctl", "daemon-reload"),
        ("systemctl", "restart", "blueprint-pipeline-intake.service"),
        ("systemctl", "is-active", "blueprint-pipeline-intake.service"),
    ]
    assert restarted == [
        {"unit": "blueprint-pipeline-intake.service", "state": "active"}
    ]


def test_deploy_installs_the_batch_slice_and_notifier_on_a_host_that_never_had_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slice and the notifier are only referenced (Slice=, OnFailure=), never enabled or started:
    their bytes must be on disk before the daemon-reload that precedes every restart."""

    release = tmp_path / "release"
    unit_dir = release / "deploy" / "systemd"
    unit_dir.mkdir(parents=True)
    for unit in deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS:
        (unit_dir / unit).write_bytes((REPO_ROOT / "deploy" / "systemd" / unit).read_bytes())
    installed_root = tmp_path / "never-had-the-slice"

    receipts = deploy._install_release_systemd_units(release_path=release, systemd_dir=installed_root)

    names = [row["unit"] for row in receipts]
    assert names[:2] == ["system-blueprintbatch.slice", "blueprint-unit-failure@.service"]
    for name in names[:2]:
        installed = installed_root / name
        assert installed.read_bytes() == (REPO_ROOT / "deploy" / "systemd" / name).read_bytes()
        assert installed.stat().st_mode & 0o777 == 0o644
    # Every installed unit that names the slice or the notifier finds its file beside it.
    for name in names:
        for line in (installed_root / name).read_text(encoding="utf-8").splitlines():
            if line.startswith("Slice="):
                assert (installed_root / line.split("=", 1)[1]).is_file(), name
            if line.startswith("OnFailure="):
                assert line == "OnFailure=blueprint-unit-failure@%n.service"
    # Neither is a trigger: a deploy never enables, starts, stops or restores it by name.
    calls: list[tuple[str, ...]] = []

    def systemctl(argv, **_kwargs):
        calls.append(tuple(argv))
        state = "disabled" if argv[1] == "is-enabled" else "inactive"
        return SimpleNamespace(returncode=0, stdout=state + "\n", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    states = deploy._installed_path_unit_states(receipts)
    assert not {"system-blueprintbatch.slice", "blueprint-unit-failure@.service"} & set(states)
    assert all(call[-1].endswith((".timer", ".path")) for call in calls)
    # Anything that is not a service, trigger or slice is still refused.
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_systemd_unit_name_invalid"):
        deploy._install_release_systemd_units(
            release_path=release, systemd_dir=installed_root, units=("blueprint-x.socket",)
        )


def test_deploy_installs_exact_queue_unit_bytes_atomically(tmp_path: Path) -> None:
    release = tmp_path / "release"
    unit_dir = release / "deploy/systemd"
    unit_dir.mkdir(parents=True)
    service = unit_dir / "blueprint-task-evaluation-launch-dispatcher.service"
    service.write_text("[Service]\nKillMode=process\n", encoding="utf-8")
    path_unit = unit_dir / "blueprint-task-evaluation-launch-dispatcher.path"
    path_unit.write_text(
        "[Path]\nPathChanged=/queue/pending\n"
        "PathExistsGlob=/queue/pending/*.json\n",
        encoding="utf-8",
    )
    preparation_service = (
        unit_dir / "blueprint-task-evaluation-launch-preparation.service"
    )
    preparation_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-prepare\n", encoding="utf-8"
    )
    preparation_path = unit_dir / "blueprint-task-evaluation-launch-preparation.path"
    preparation_path.write_text(
        "[Path]\nPathChanged=/preparations/pending\n"
        "PathExistsGlob=/preparations/pending/*.json\n",
        encoding="utf-8",
    )
    preparation_timer = unit_dir / "blueprint-task-evaluation-launch-preparation.timer"
    preparation_timer.write_text("[Timer]\nOnUnitInactiveSec=2min\n", encoding="utf-8")
    activation_service = (
        unit_dir / "blueprint-task-evaluation-launch-activation.service"
    )
    activation_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-activate\n", encoding="utf-8"
    )
    activation_path = unit_dir / "blueprint-task-evaluation-launch-activation.path"
    activation_path.write_text(
        "[Path]\nPathChanged=/activations/pending\n"
        "PathExistsGlob=/activations/pending/*.json\n",
        encoding="utf-8",
    )
    activation_timer = unit_dir / "blueprint-task-evaluation-launch-activation.timer"
    activation_timer.write_text("[Timer]\nOnUnitInactiveSec=1h\n", encoding="utf-8")
    probe_runner_service = unit_dir / "blueprint-rigid-robot-free-probe-runner.service"
    probe_runner_service.write_text(
        "[Service]\nKillMode=process\nExecStart=/usr/bin/blueprint-rigid-robot-free-probe-runner\n",
        encoding="utf-8")
    probe_runner_path = unit_dir / "blueprint-rigid-robot-free-probe-runner.path"
    probe_runner_path.write_text(
        "[Path]\nPathChanged=/rigid-robot-free-probes/pending\n", encoding="utf-8")
    probe_runner_timer = unit_dir / "blueprint-rigid-robot-free-probe-runner.timer"
    probe_runner_timer.write_text(
        "[Timer]\nOnUnitInactiveSec=5min\n", encoding="utf-8")
    team_scene_service = unit_dir / "blueprint-team-scene-packet.service"
    team_scene_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-team-scene-packet\n", encoding="utf-8"
    )
    team_scene_path = unit_dir / "blueprint-team-scene-packet.path"
    team_scene_path.write_text(
        "[Path]\nPathExistsGlob=/team-scene-packets/pending/*.json\n", encoding="utf-8"
    )
    team_remote_units = []
    for suffix, body in (
        (".service", "[Service]\nExecStart=/usr/bin/blueprint-collect-remote-team-scenes\n"),
        (".timer", "[Timer]\nOnUnitInactiveSec=60s\n"),
        (".path", "[Path]\nPathChanged=/remote-cpu-jobs/handoffs/team_scene_packet\n"),
    ):
        team_remote_unit = unit_dir / f"blueprint-team-scene-packet-remote{suffix}"
        team_remote_unit.write_text(body, encoding="utf-8")
        team_remote_units.append(team_remote_unit)
    scene_stage_units = []
    for suffix, body in ((".service", "[Service]\nExecStart=/usr/bin/blueprint-scene-stage-maintenance\n"),
                         (".timer", "[Timer]\nOnUnitInactiveSec=1min\n")):
        scene_stage_unit = unit_dir / f"blueprint-scene-stage-maintenance{suffix}"
        scene_stage_unit.write_text(body, encoding="utf-8")
        scene_stage_units.append(scene_stage_unit)
    storage_gc_service = unit_dir / "blueprint-control-plane-storage-gc.service"
    storage_gc_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-reclaim-storage\n",
        encoding="utf-8",
    )
    storage_gc_timer = unit_dir / "blueprint-control-plane-storage-gc.timer"
    storage_gc_timer.write_text(
        "[Timer]\nOnUnitInactiveSec=6h\n",
        encoding="utf-8",
    )
    withdrawal_deletion_units = []
    for suffix in ("service", "timer"):
        source = unit_dir / f"blueprint-website-withdrawal-deletion.{suffix}"
        source.write_text("[Unit]\nDescription=Exact withdrawal deletion fixture\n", encoding="utf-8")
        withdrawal_deletion_units.append(source)
    state_backup_units = []
    for suffix in ("service", "timer"):
        source = unit_dir / f"blueprint-control-plane-state-backup.{suffix}"
        source.write_text("[Unit]\nDescription=Exact state backup fixture\n", encoding="utf-8")
        state_backup_units.append(source)
    reaper_heartbeat_units = []
    for suffix in ("service", "timer"):
        source = unit_dir / f"blueprint-off-host-reaper-heartbeat.{suffix}"
        source.write_text("[Unit]\nDescription=Exact reaper heartbeat fixture\n", encoding="utf-8")
        reaper_heartbeat_units.append(source)
    release_lifecycle_units = []
    for suffix in ("service", "timer"):
        source = unit_dir / f"blueprint-control-plane-release-lifecycle.{suffix}"
        source.write_text("[Unit]\nDescription=Exact release lifecycle fixture\n", encoding="utf-8")
        release_lifecycle_units.append(source)
    owner_deletion_units = []
    for name in ("blueprint-owner-approved-deletion-plan.service", "blueprint-owner-approved-deletion.service"):
        source = unit_dir / name
        source.write_text("[Service]\nExecStart=/usr/bin/blueprint-owner-approved-deletion\n", encoding="utf-8")
        owner_deletion_units.append(source)
    capacity_service = unit_dir / "blueprint-control-plane-capacity.service"
    capacity_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-measure-capacity\n",
        encoding="utf-8",
    )
    capacity_timer = unit_dir / "blueprint-control-plane-capacity.timer"
    capacity_timer.write_text(
        "[Timer]\nOnUnitActiveSec=10min\n",
        encoding="utf-8",
    )
    preflight_service = unit_dir / "blueprint-control-plane-preflight.service"
    preflight_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-chain-preflight\n",
        encoding="utf-8",
    )
    preflight_timer = unit_dir / "blueprint-control-plane-preflight.timer"
    preflight_timer.write_text(
        "[Timer]\nOnUnitActiveSec=15min\n",
        encoding="utf-8",
    )
    intake_service = unit_dir / "blueprint-pipeline-intake.service"
    intake_service.write_text(
        "[Service]\nExecStart=/usr/bin/blueprint-live-pipeline-intake\n",
        encoding="utf-8",
    )
    preview_service = unit_dir / "blueprint-website-atlas-preview.service"
    preview_service.write_text("[Service]\nExecStart=/usr/bin/blueprint-website-atlas-preview\n", encoding="utf-8")
    preview_timer = unit_dir / "blueprint-website-atlas-preview.timer"
    preview_timer.write_text("[Timer]\nOnUnitInactiveSec=60s\n", encoding="utf-8")
    provider_poll_units = []
    for suffix in ("service", "timer", "path"):
        source = unit_dir / f"blueprint-website-atlas-provider-poll.{suffix}"
        source.write_text("[Unit]\nDescription=Exact provider poll fixture\n", encoding="utf-8")
        provider_poll_units.append(source)
    additional_sources = []
    for name in (
        "system-blueprintbatch.slice", "blueprint-unit-failure@.service",
        "blueprint-pubsub-handoff-listener.service", "blueprint-pubsub-handoff-listener.timer",
        "blueprint-task-evaluation-scene-progression.service", "blueprint-task-evaluation-scene-progression.timer",
        "blueprint-task-evaluation-launch-reconciler.service", "blueprint-task-evaluation-launch-reconciler.timer",
        "blueprint-provider-billing-reconciler.service", "blueprint-provider-billing-reconciler.timer",
        "blueprint-task-evaluation-terminal-resource-release.service", "blueprint-task-evaluation-terminal-resource-release.path",
        "blueprint-gpu-spend-guard.service", "blueprint-gpu-spend-guard.timer",
        "blueprint-completed-replay-cache-gc.service", "blueprint-completed-replay-cache-gc.timer",
        "blueprint-scene-project-spend-refresh.service",
    ):
        extra = unit_dir / name
        extra.write_text("[Unit]\nDescription=Exact fixture " + name + "\n")
        additional_sources.append(extra)
    systemd = tmp_path / "systemd"
    systemd.mkdir()
    (systemd / service.name).write_text(
        "[Service]\nKillMode=control-group\n", encoding="utf-8"
    )
    # The hand-copied watcher this deploy must replace byte-for-byte.
    (systemd / path_unit.name).write_text(
        "[Path]\nPathExistsGlob=/queue/pending/*.json\n", encoding="utf-8"
    )

    receipts = deploy._install_release_systemd_units(
        release_path=release,
        systemd_dir=systemd,
    )

    expected = []
    for source in (
        *additional_sources[:4],
        service,
        path_unit,
        preparation_service,
        preparation_path,
        preparation_timer,
        activation_service,
        activation_path,
        activation_timer,
        probe_runner_service,
        probe_runner_path,
        probe_runner_timer,
        team_scene_service,
        team_scene_path,
        *team_remote_units,
        *scene_stage_units,
        *additional_sources[4:],
        storage_gc_service,
        storage_gc_timer,
        *withdrawal_deletion_units,
        *state_backup_units,
        *reaper_heartbeat_units,
        *release_lifecycle_units,
        *owner_deletion_units,
        capacity_service,
        capacity_timer,
        preflight_service,
        preflight_timer,
        intake_service,
        preview_service,
        preview_timer,
        *provider_poll_units,
    ):
        destination = systemd / source.name
        assert destination.read_bytes() == source.read_bytes()
        assert destination.stat().st_mode & 0o777 == 0o644
        expected.append(
            {
                "unit": source.name,
                "source_path": str(source),
                "installed_path": str(destination),
                "sha256": deploy._sha256_bytes(source.read_bytes()),
                "size_bytes": len(source.read_bytes()),
                "mode": "0644",
            }
        )
    assert receipts == expected


def test_deployed_unit_set_contains_paid_and_no_spend_queue_pairs() -> None:
    """Deploying one half of the pair is how the watcher went stale.

    PR #1057 changed how the queue wakes the dispatcher (``PathChanged=``),
    and the canonical deploy would have installed only the ``.service`` --
    leaving the watcher on whatever bytes an operator once copied by hand.
    """

    assert deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS == (
        "system-blueprintbatch.slice",
        "blueprint-unit-failure@.service",
        "blueprint-pubsub-handoff-listener.service",
        "blueprint-pubsub-handoff-listener.timer",
        "blueprint-task-evaluation-launch-dispatcher.service",
        "blueprint-task-evaluation-launch-dispatcher.path",
        "blueprint-task-evaluation-launch-preparation.service",
        "blueprint-task-evaluation-launch-preparation.path",
        "blueprint-task-evaluation-launch-preparation.timer",
        "blueprint-task-evaluation-launch-activation.service",
        "blueprint-task-evaluation-launch-activation.path",
        "blueprint-task-evaluation-launch-activation.timer",
        "blueprint-rigid-robot-free-probe-runner.service",
        "blueprint-rigid-robot-free-probe-runner.path",
        "blueprint-rigid-robot-free-probe-runner.timer",
        "blueprint-team-scene-packet.service",
        "blueprint-team-scene-packet.path",
        "blueprint-team-scene-packet-remote.service",
        "blueprint-team-scene-packet-remote.timer",
        "blueprint-team-scene-packet-remote.path",
        "blueprint-scene-stage-maintenance.service",
        "blueprint-scene-stage-maintenance.timer",
        "blueprint-task-evaluation-scene-progression.service",
        "blueprint-task-evaluation-scene-progression.timer",
        "blueprint-task-evaluation-launch-reconciler.service",
        "blueprint-task-evaluation-launch-reconciler.timer",
        "blueprint-provider-billing-reconciler.service",
        "blueprint-provider-billing-reconciler.timer",
        "blueprint-task-evaluation-terminal-resource-release.service",
        "blueprint-task-evaluation-terminal-resource-release.path",
        "blueprint-gpu-spend-guard.service",
        "blueprint-gpu-spend-guard.timer",
        "blueprint-completed-replay-cache-gc.service",
        "blueprint-completed-replay-cache-gc.timer",
        "blueprint-scene-project-spend-refresh.service",
        "blueprint-control-plane-storage-gc.service",
        "blueprint-control-plane-storage-gc.timer",
        "blueprint-website-withdrawal-deletion.service",
        "blueprint-website-withdrawal-deletion.timer",
        "blueprint-control-plane-state-backup.service",
        "blueprint-control-plane-state-backup.timer",
        "blueprint-off-host-reaper-heartbeat.service",
        "blueprint-off-host-reaper-heartbeat.timer",
        "blueprint-control-plane-release-lifecycle.service",
        "blueprint-control-plane-release-lifecycle.timer",
        "blueprint-owner-approved-deletion-plan.service",
        "blueprint-owner-approved-deletion.service",
        "blueprint-control-plane-capacity.service",
        "blueprint-control-plane-capacity.timer",
        "blueprint-control-plane-preflight.service",
        "blueprint-control-plane-preflight.timer",
        "blueprint-pipeline-intake.service",
        "blueprint-website-atlas-preview.service",
        "blueprint-website-atlas-preview.timer",
        "blueprint-website-atlas-provider-poll.service",
        "blueprint-website-atlas-provider-poll.timer",
        "blueprint-website-atlas-provider-poll.path",
    )
    assert deploy.DEPLOY_EXEMPT_TRIGGER_UNITS == (
        "blueprint-website-atlas-provider-poll.timer",
        "blueprint-website-atlas-provider-poll.path",
        "blueprint-gpu-spend-guard.timer",
    )
    assert deploy.DEFAULT_ALWAYS_ARM_PATH_UNITS == (
        "blueprint-task-evaluation-launch-preparation.path",
        "blueprint-task-evaluation-launch-activation.path",
        "blueprint-task-evaluation-launch-activation.timer",
        "blueprint-team-scene-packet.path",
    )
    assert deploy.DEFAULT_ALWAYS_ARM_TIMER_UNITS == (
        "blueprint-rigid-robot-free-probe-runner.timer",
        "blueprint-task-evaluation-launch-preparation.timer",
        "blueprint-scene-stage-maintenance.timer",
        "blueprint-task-evaluation-scene-progression.timer",
        "blueprint-team-scene-packet-remote.timer",
        "blueprint-control-plane-storage-gc.timer",
        "blueprint-completed-replay-cache-gc.timer",
        "blueprint-website-withdrawal-deletion.timer",
        "blueprint-control-plane-state-backup.timer",
        "blueprint-off-host-reaper-heartbeat.timer",
        "blueprint-control-plane-release-lifecycle.timer",
        "blueprint-control-plane-capacity.timer",
        "blueprint-control-plane-preflight.timer",
        "blueprint-task-evaluation-launch-reconciler.timer",
        "blueprint-website-atlas-preview.timer",
    )
    assert deploy.DEFAULT_ALWAYS_ARM_AUTHORITY_GATED_PATH_UNITS == (
        "blueprint-rigid-robot-free-probe-runner.path",
        "blueprint-team-scene-packet-remote.path",
    )


@pytest.mark.parametrize(
    "unit",
    [
        "blueprint-task-evaluation-launch-dispatcher.socket",
        "blueprint-task-evaluation-launch-dispatcher.mount",
        "../blueprint-task-evaluation-launch-dispatcher.service",
        "dispatcher",
    ],
)
def test_only_service_path_and_timer_unit_suffixes_may_be_installed(
    tmp_path: Path, unit: str
) -> None:
    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_systemd_unit_name_invalid"
    ):
        deploy._install_release_systemd_units(
            release_path=tmp_path / "release",
            systemd_dir=tmp_path / "systemd",
            units=(unit,),
        )


# No lane is paused now: episode compilation, the last one, is retired (V-01). The
# mechanism stays, so the tests below drive it with a stand-in lane.
PAUSED_LANE_UNITS: tuple[str, ...] = ()
STAND_IN_PAUSED_LANE = ("blueprint-stand-in-paused-lane.path", "blueprint-stand-in-paused-lane.timer")


def test_paused_lanes_are_disarmed_and_never_armed_again_without_leaving_the_disarm_list() -> None:
    """The 2026-11-12 frame pauses these lanes. Re-arming one means moving its name back."""

    assert deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS == PAUSED_LANE_UNITS
    armed = {*deploy.DEFAULT_ALWAYS_ARM_PATH_UNITS, *deploy.DEFAULT_ALWAYS_ARM_AUTHORITY_GATED_PATH_UNITS,
             *deploy.DEFAULT_ALWAYS_ARM_TIMER_UNITS, *deploy.DEPLOY_EXEMPT_TRIGGER_UNITS}
    assert not armed & set(deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS)
    for unit in deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS:
        # The unit files stay installed; only their arming changes.
        assert unit in deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS
        assert (Path(__file__).resolve().parents[1] / "deploy" / "systemd" / unit).is_file()
    # A lane is wholly armed or wholly disarmed: every trigger of a paused service is paused too.
    systemd = Path(__file__).resolve().parents[1] / "deploy" / "systemd"
    for unit in deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS:
        service = next(line.split("=", 1)[1].strip() for line in (systemd / unit).read_text().splitlines()
                       if line.startswith("Unit="))
        siblings = {path.name for path in systemd.glob("*.path") if f"Unit={service}" in path.read_text()} | {
            path.name for path in systemd.glob("*.timer") if f"Unit={service}" in path.read_text()}
        assert siblings <= set(deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS), (unit, siblings)


@pytest.mark.parametrize("arm_list", ["always_arm_units", "always_arm_authority_gated_units", "always_arm_timer_units"])
def test_a_unit_both_armed_and_disarmed_refuses_before_any_host_action(monkeypatch, arm_list: str) -> None:
    unit = "blueprint-stand-in-paused-lane.timer"
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host action"))
    with pytest.raises(deploy.ControlPlaneDeployError, match="authority_ambiguous"):
        deploy._restore_installed_path_units(
            [{"unit": unit}], before={unit: {"enabled": "enabled", "state": "active"}},
            arm_path_units=False, disarm_units=(unit,), **{arm_list: (unit,)},
        )


@pytest.mark.parametrize(
    "case, before, returncode, final",
    [
        ("present_and_active", ("enabled", "active"), 0, ("disabled", "inactive")),
        ("already_stopped", ("disabled", "inactive"), 0, ("disabled", "inactive")),
        # systemctl refuses a unit file that is not there; its probe reads "not-found".
        ("absent", ("not-found", "inactive"), 5, ("not-found", "inactive")),
    ],
)
@pytest.mark.parametrize("preserve_controls", [False, True])
def test_release_disarms_a_paused_lane_unit_idempotently(
    monkeypatch, case: str, before: tuple[str, str], returncode: int, final: tuple[str, str],
    preserve_controls: bool,
) -> None:
    unit = "blueprint-stand-in-paused-lane.timer"
    state = {"is-enabled": before[0], "is-active": before[1]}
    calls: list[tuple[str, ...]] = []

    def completed(argv, **_kwargs):
        calls.append(tuple(argv))
        verb = argv[1]
        if verb in {"is-enabled", "is-active"}:
            return subprocess.CompletedProcess(argv, 0 if state[verb] in {"enabled", "active"} else 1,
                                               stdout=state[verb] + "\n", stderr="")
        if returncode == 0:
            if verb == "stop":
                state["is-active"] = final[1]
            elif verb == "disable":
                state["is-enabled"] = final[0]
        return subprocess.CompletedProcess(argv, returncode, stdout="", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    for _ in range(2):  # a second release finds it already disarmed
        calls.clear()
        restored = deploy._restore_installed_path_units(
            [{"unit": unit}], before={unit: {"enabled": before[0], "state": before[1]}},
            arm_path_units=False, always_arm_timer_units=deploy.DEFAULT_ALWAYS_ARM_TIMER_UNITS,
            preserve_configured_controls_state=preserve_controls,
            disarm_units=STAND_IN_PAUSED_LANE, defer_start_verification=True,
        )
        assert calls == [
            ("systemctl", "stop", unit), ("systemctl", "disable", unit),
            ("systemctl", "is-enabled", unit), ("systemctl", "is-active", unit),
        ]
        assert restored == [{
            "unit": unit, "before": {"enabled": before[0], "state": before[1]},
            "requested_intent": "disarm_paused_lane", "after": {"enabled": "disabled", "state": "inactive"},
            "operator_freeze_preserved": False, "disarmed": True,
        }]
        assert deploy._verify_deferred_path_unit_starts(restored, door_holds_dir="/nonexistent") is None


def test_disarm_reports_a_unit_it_cannot_stop_without_failing_the_release(monkeypatch) -> None:
    unit = "blueprint-stand-in-paused-lane.timer"

    def completed(argv, **_kwargs):
        if argv[1] in {"stop", "disable"}:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="busy")
        return subprocess.CompletedProcess(argv, 0, stdout={"is-enabled": "enabled", "is-active": "active"}[argv[1]] + "\n",
                                           stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}], before={unit: {"enabled": "enabled", "state": "active"}}, arm_path_units=True,
        disarm_units=(unit,),
    )
    assert restored[0]["disarmed"] is False
    assert restored[0]["disarm_failed"] == ["stop", "disable"]
    assert restored[0]["after"] == {"enabled": "enabled", "state": "active"}


def test_disarm_touches_no_unit_outside_its_list(monkeypatch) -> None:
    paused, other = "blueprint-stand-in-paused-lane.timer", "blueprint-task-evaluation-terminal-resource-release.path"
    calls: list[tuple[str, ...]] = []

    def completed(argv, **_kwargs):
        calls.append(tuple(argv))
        stdout = {"is-enabled": "enabled\n", "is-active": "active\n"}.get(argv[1], "")
        if argv[2] == paused and argv[1] in {"is-enabled", "is-active"}:
            stdout = {"is-enabled": "disabled\n", "is-active": "inactive\n"}[argv[1]]
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    restored = deploy._restore_installed_path_units(
        [{"unit": paused}, {"unit": other}],
        before={paused: {"enabled": "enabled", "state": "active"}, other: {"enabled": "enabled", "state": "active"}},
        arm_path_units=False, disarm_units=(paused,),
    )
    assert [row["requested_intent"] for row in restored] == ["disarm_paused_lane", "preserve"]
    assert ("systemctl", "enable", other) in calls and ("systemctl", "restart", other) in calls
    assert ("systemctl", "disable", other) not in calls and ("systemctl", "stop", other) not in calls


@pytest.mark.parametrize("stuck", [None, "blueprint-stand-in-paused-lane.path"])
def test_a_release_disarms_every_paused_lane_trigger_and_arms_every_armed_one(tmp_path, monkeypatch, stuck) -> None:
    """End to end through deploy_control_plane_commit with the real restore and a fake systemd."""

    restore = deploy._restore_installed_path_units
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    monkeypatch.setattr(deploy, "DEFAULT_PAUSED_LANE_DISARM_UNITS", STAND_IN_PAUSED_LANE)
    triggers = [*(unit for unit in deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS if unit.endswith((".path", ".timer"))),
                *STAND_IN_PAUSED_LANE]
    already_off = "blueprint-stand-in-paused-lane.timer"
    states = {unit: {"enabled": "enabled", "state": "active"} for unit in triggers}
    states[already_off] = {"enabled": "disabled", "state": "inactive"}
    before = {unit: dict(state) for unit, state in states.items()}

    def systemctl(argv, **_kwargs):
        verb, unit = [item for item in argv[1:] if not item.startswith("--")]
        if unit == stuck and verb in {"stop", "disable"}:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="busy")
        if verb in {"enable", "disable"}:
            states[unit]["enabled"] = verb + "d"
        elif verb in {"restart", "stop"}:
            states[unit]["state"] = "active" if verb == "restart" else "inactive"
        else:
            raise AssertionError(f"Unexpected host operation: {verb}")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(deploy, "_restore_installed_path_units", restore)
    monkeypatch.setattr(deploy, "_install_release_systemd_units", lambda **_kwargs: [{"unit": u} for u in triggers])
    monkeypatch.setattr(deploy, "_installed_path_unit_states", lambda _units: {u: dict(s) for u, s in before.items()})
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda unit, **_kwargs: dict(states[unit]))
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    receipt = deploy.deploy_control_plane_commit(**arguments, door_holds_dir=tmp_path / "holds")

    assert receipt["status"] == "deployed"
    rows = {row["unit"]: row for row in (*receipt["path_unit_states"], *receipt["timer_unit_states"])}
    paused = set(deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS)
    armed = {*deploy.DEFAULT_ALWAYS_ARM_PATH_UNITS, *deploy.DEFAULT_ALWAYS_ARM_AUTHORITY_GATED_PATH_UNITS,
             *deploy.DEFAULT_ALWAYS_ARM_TIMER_UNITS, *deploy.DEPLOY_EXEMPT_TRIGGER_UNITS}
    assert paused <= set(rows) and armed & set(triggers) <= set(rows)
    for unit in paused:
        assert rows[unit]["requested_intent"] == "disarm_paused_lane", unit
        if unit != stuck:
            assert states[unit] == {"enabled": "disabled", "state": "inactive"}, unit
    for unit in set(rows) - paused:
        assert rows[unit]["requested_intent"] != "disarm_paused_lane", unit
    for unit in armed & set(triggers):
        assert states[unit] == {"enabled": "enabled", "state": "active"}, unit
    summary = receipt["paused_lane_disarm"]
    assert summary["already_off"] == [already_off]
    assert summary["failed"] == ([stuck] if stuck else [])
    assert summary["status"] == ("failed" if stuck else "disarmed")
    assert set(summary["disarmed"]) == paused - {already_off} - {stuck}
    assert summary["held"] == []


def test_retired_triggers_match_the_door_and_are_never_shipped_or_armed() -> None:
    """The release retires exactly the triggers the door names as retired."""

    import ast

    door = Path(__file__).resolve().parents[1] / "deploy" / "operator-door" / "operator_door" / "requests.py"
    tree = ast.parse(door.read_text(encoding="utf-8"))
    names = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and any(getattr(target, "id", None) == "RETIRED_HOLD_UNITS" for target in node.targets))
    assert deploy.DEFAULT_RETIRED_TRIGGER_UNITS == names
    systemd = Path(__file__).resolve().parents[1] / "deploy" / "systemd"
    for unit in deploy.DEFAULT_RETIRED_TRIGGER_UNITS:
        assert unit not in deploy.DEFAULT_PAUSED_LANE_DISARM_UNITS
        assert unit not in deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS
        assert not (systemd / unit).exists()
    deploy._validate_retired_trigger_units()


@pytest.mark.parametrize("arm_list", ["DEFAULT_ALWAYS_ARM_PATH_UNITS", "DEFAULT_ALWAYS_ARM_AUTHORITY_GATED_PATH_UNITS",
                                      "DEFAULT_ALWAYS_ARM_TIMER_UNITS", "DEPLOY_EXEMPT_TRIGGER_UNITS",
                                      "DEFAULT_PAUSED_LANE_DISARM_UNITS", "DEFAULT_DEPLOYED_SYSTEMD_UNITS"])
def test_a_retired_trigger_still_shipped_or_armed_refuses_the_release(tmp_path, monkeypatch, arm_list: str) -> None:
    unit = "blueprint-pipeline-control-plane.timer"
    monkeypatch.setattr(deploy, arm_list, (*getattr(deploy, arm_list), unit))
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", lambda _units: pytest.fail("host action"))
    with pytest.raises(deploy.ControlPlaneDeployError, match=f"deploy_retired_trigger_still_shipped:{unit}"):
        deploy.deploy_control_plane_commit(**arguments, door_holds_dir=tmp_path / "holds")


def _fake_retired_systemd(states: dict[str, dict[str, str] | None], *, failing: set[str] = frozenset()):
    """A fake systemctl for retired triggers; None is a unit the host does not have."""

    calls: list[tuple[str, ...]] = []

    def systemctl(argv, **_kwargs):
        calls.append(tuple(argv))
        verb, unit = argv[1], argv[-1]
        state = states[unit]
        if verb == "show":
            return subprocess.CompletedProcess(argv, 0, stdout="not-found\n" if state is None else "loaded\n", stderr="")
        if state is None:
            return subprocess.CompletedProcess(argv, 5, stdout="", stderr="Unit not loaded.")
        if verb in {"is-enabled", "is-active"}:
            value = state["enabled" if verb == "is-enabled" else "state"]
            return subprocess.CompletedProcess(argv, 0, stdout=value + "\n", stderr="")
        if unit in failing:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="busy")
        if verb == "stop":
            state["state"] = "inactive"
        elif verb == "disable":
            state["enabled"] = "disabled"
        else:
            raise AssertionError(f"Unexpected host operation: {verb}")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    return systemctl, calls


def test_a_release_retires_unshipped_triggers_idempotently(tmp_path, monkeypatch) -> None:
    """End to end: enabled and active is turned off, off stays off, absent is success."""

    timer, path_on = deploy.DEFAULT_RETIRED_TRIGGER_UNITS[0], deploy.DEFAULT_RETIRED_TRIGGER_UNITS[2]
    states: dict[str, dict[str, str] | None] = {
        timer: {"enabled": "enabled", "state": "active"},
        "blueprint-capture-reconstruction-dispatcher.timer": None,
        path_on: {"enabled": "disabled", "state": "inactive"},
        **{unit: None for unit in deploy.DEFAULT_RETIRED_TRIGGER_UNITS[3:]},
    }
    retire = deploy._retire_unshipped_triggers
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    systemctl, calls = _fake_retired_systemd(states)
    staged = {"source_commit": "d" * 40, "release_path": str(tmp_path / "release"), "created_release_checkout": True}

    def stage(**kwargs):
        if kwargs["activate"]:
            calls.append(("release_switch",))
        return staged

    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", retire)
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *_args: calls.append(("source_checkout_moved",)))
    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release", stage)
    monkeypatch.setattr(deploy, "_restore_installed_path_units",
                        lambda _installed, **_kwargs: calls.append(("triggers_restored",)) or [])
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    receipt = deploy.deploy_control_plane_commit(**arguments, door_holds_dir=tmp_path / "holds")

    assert receipt["status"] == "deployed"
    # Retired before the source checkout moves and the release link switches, once, never at the end.
    order = [call[0] if len(call) == 1 else call[1] for call in calls]
    assert order.index("disable") < order.index("source_checkout_moved") < order.index("release_switch")
    assert max(i for i, verb in enumerate(order) if verb in {"stop", "disable"}) < order.index("release_switch")
    assert order.count("disable") == 2 and order[-1] == "triggers_restored"
    calls[:] = [call for call in calls if len(call) > 1]
    assert receipt["unshipped_trigger_retirement"] == {
        "status": "retired", "retired": [timer], "already_off": [path_on],
        "absent": ["blueprint-capture-reconstruction-dispatcher.timer", *deploy.DEFAULT_RETIRED_TRIGGER_UNITS[3:]],
        "failed": [],
    }
    assert states[timer] == {"enabled": "disabled", "state": "inactive"}
    rows = {row["unit"]: row for row in receipt["unshipped_trigger_states"]}
    assert rows[timer]["before"] == {"enabled": "enabled", "state": "active"}
    assert rows[timer]["requested_intent"] == "retire_unshipped_trigger"
    # Only the retired triggers, only stop/disable and state probes; never a service, never an absent unit.
    touched = {call[-1] for call in calls}
    assert touched == set(deploy.DEFAULT_RETIRED_TRIGGER_UNITS)
    assert {call[1] for call in calls} <= {"show", "is-enabled", "is-active", "stop", "disable"}
    assert [call for call in calls if call[-1] == "blueprint-capture-reconstruction-dispatcher.timer"] == [
        ("systemctl", "show", "--property=LoadState", "--value", "blueprint-capture-reconstruction-dispatcher.timer")]
    # A second release finds every one already off or absent.
    again = deploy._unshipped_trigger_retirement_summary(deploy._retire_unshipped_triggers())
    assert again["status"] == "retired" and again["retired"] == [] and again["failed"] == []
    assert again["already_off"] == [timer, path_on]


def test_a_release_refused_before_the_switch_leaves_retired_triggers_alone(tmp_path, monkeypatch) -> None:
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", lambda _units: pytest.fail("retired on a refusal"))

    def refuse(*_args, **_kwargs):
        raise deploy.ControlPlaneDeployError("deploy_agent_execution_drain_refused")

    monkeypatch.setattr(deploy, "_drain_agent_execution_before_release_switch", refuse)
    with pytest.raises(deploy.ControlPlaneDeployError, match="drain_refused") as raised:
        deploy.deploy_control_plane_commit(**arguments, door_holds_dir=tmp_path / "holds")
    assert deploy._unshipped_trigger_fields(raised.value) == {}


def test_a_release_failing_after_the_switch_keeps_the_retired_triggers_off_and_reports_them(tmp_path, monkeypatch) -> None:
    timer = deploy.DEFAULT_RETIRED_TRIGGER_UNITS[0]
    states = {unit: None for unit in deploy.DEFAULT_RETIRED_TRIGGER_UNITS}
    states[timer] = {"enabled": "enabled", "state": "active"}
    retire = deploy._retire_unshipped_triggers
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    systemctl, calls = _fake_retired_systemd(states)
    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", retire)
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)

    def unproven(*_args, **_kwargs):
        raise deploy.ControlPlaneDeployError("deploy_intake_runtime_unproven")

    monkeypatch.setattr(deploy, "_verify_intake_runtime", unproven)
    with pytest.raises(deploy.ControlPlaneDeployError, match="unproven") as raised:
        deploy.deploy_control_plane_commit(**arguments, door_holds_dir=tmp_path / "holds")
    fields = deploy._unshipped_trigger_fields(raised.value)
    assert fields["unshipped_trigger_retirement"]["retired"] == [timer]
    assert [row["unit"] for row in fields["unshipped_trigger_states"]] == list(deploy.DEFAULT_RETIRED_TRIGGER_UNITS)
    assert states[timer] == {"enabled": "disabled", "state": "inactive"}
    assert not [call for call in calls if call[1] in {"enable", "start", "restart"}]


def test_a_retired_trigger_systemctl_cannot_stop_is_reported_not_raised(monkeypatch) -> None:
    timer = deploy.DEFAULT_RETIRED_TRIGGER_UNITS[0]
    states = {unit: None for unit in deploy.DEFAULT_RETIRED_TRIGGER_UNITS}
    states[timer] = {"enabled": "enabled", "state": "active"}
    systemctl, _calls = _fake_retired_systemd(states, failing={timer})
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    rows = deploy._retire_unshipped_triggers()
    assert rows[0]["retired"] is False and rows[0]["retire_failed"] == ["stop", "disable"]
    summary = deploy._unshipped_trigger_retirement_summary(rows)
    assert summary["status"] == "failed" and summary["failed"] == [timer]

    def broken(argv, **_kwargs):
        raise OSError("systemctl missing")

    monkeypatch.setattr(deploy.subprocess, "run", broken)
    rows = deploy._retire_unshipped_triggers()
    assert all(row["outcome"] == "failed" for row in rows)
    assert rows[0]["after"] == {"enabled": "unknown", "state": "unknown"}


@pytest.mark.parametrize("explicit", [False, True])
def test_deploy_never_rearms_a_held_timer(tmp_path, monkeypatch, explicit) -> None:
    unit = "blueprint-agent-run-dispatcher.timer" if explicit else "blueprint-task-evaluation-scene-progression.timer"
    holds = tmp_path / "holds"
    holds.mkdir()
    (holds / f"{unit}.json").write_text(json.dumps({
        "schema": "blueprint_operator_door_hold.v1", "unit": unit, "owner": "alice",
        "reason": "inspect capture", "request_id": "20260927T000000Z-hold-0000abcd",
        "status": "active", "expires_at": "2099-01-01T00:00:00+00:00",
        "expires_at_epoch": 1 if explicit else 4070908800,
        **({"require_explicit_release": True} if explicit else {}),
    }), encoding="utf-8")
    active, warning = deploy._active_door_holds(holds)
    assert warning is None and active[unit]["owner"] == "alice"
    calls = []
    state = {"enabled": "enabled", "state": "inactive"}

    def completed(argv, **_kwargs):
        calls.append(tuple(argv))
        if argv[:2] == ["systemctl", "stop"]:
            state["state"] = "inactive"
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda _unit: dict(state))
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}], before={unit: {"enabled": "enabled", "state": "active"}},
        arm_path_units=False, always_arm_timer_units=deploy.DEFAULT_ALWAYS_ARM_TIMER_UNITS,
        held_units=active,
    )
    assert calls == [("systemctl", "stop", unit)]
    assert restored[0]["held"] is True
    if explicit:
        assert restored[0]["require_explicit_release"] is True
    assert {key: restored[0][key] for key in ("owner", "reason", "expires_at")} == {
        "owner": "alice", "reason": "inspect capture", "expires_at": "2099-01-01T00:00:00+00:00"}
    assert restored[0]["after"] == {"enabled": "enabled", "state": "inactive"}


def test_expired_door_hold_is_ignored_and_unreadable_holds_warn(tmp_path) -> None:
    unit = "blueprint-task-evaluation-scene-progression.timer"
    holds = tmp_path / "holds"
    holds.mkdir()
    (holds / f"{unit}.json").write_text(json.dumps({
        "schema": "blueprint_operator_door_hold.v1", "unit": unit, "owner": "alice", "reason": "inspect",
        "request_id": "20260927T000000Z-hold-0000abcd", "status": "active",
        "expires_at": "2026-01-01T00:00:00+00:00", "expires_at_epoch": 1767225600,
    }), encoding="utf-8")
    assert deploy._active_door_holds(holds) == ({}, None)
    bad = tmp_path / "not-a-directory"
    bad.write_text("", encoding="utf-8")
    assert deploy._active_door_holds(bad) == ({}, "door_holds_unreadable")


def test_failed_deploy_rechecks_a_hold_created_after_unit_snapshot(tmp_path, monkeypatch) -> None:
    unit = "blueprint-task-evaluation-scene-progression.timer"
    holds = tmp_path / "holds"
    holds.mkdir()
    restored = []
    monkeypatch.setattr(deploy, "_installed_path_unit_states", lambda _units: {
        unit: {"enabled": "enabled", "state": "active"}
    })
    monkeypatch.setattr(deploy, "_quiesce_active_path_units", lambda _before: [])
    monkeypatch.setattr(deploy, "_restore_installed_path_units",
                        lambda _units, **kwargs: restored.append(kwargs) or [])

    with pytest.raises(ValueError, match="deploy_failed"):
        with deploy._restore_path_unit_states_on_deploy_failure(
            [{"unit": unit}], door_holds_dir=holds,
        ):
            (holds / f"{unit}.json").write_text(json.dumps({
                "schema": "blueprint_operator_door_hold.v1", "unit": unit, "owner": "alice",
                "reason": "inspect", "request_id": "20260927T000000Z-hold-0000abcd",
                "status": "active", "expires_at": "2099-01-01T00:00:00+00:00",
                "expires_at_epoch": 4070908800,
            }), encoding="utf-8")
            raise ValueError("deploy_failed")

    assert restored[0]["held_units"][unit]["owner"] == "alice"


def test_conflicting_controls_intent_refuses_before_any_host_action(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host action"))
    with pytest.raises(deploy.ControlPlaneDeployError, match="conflicting_configured_controls_intent"):
        deploy.deploy_control_plane_commit(
            source_repo=tmp_path, source_commit="a" * 40,
            release_root=tmp_path / "releases", state_root=tmp_path / "state",
            active_link=tmp_path / "active", arm_path_units=True,
            preserve_configured_controls_state=True,
        )


def test_configured_controls_intent_staging_is_refused_before_any_step(tmp_path, monkeypatch, capsys):
    """Retired with control search (owner, 2026-12-09); the staging code stays until a later change."""
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host action"))
    monkeypatch.setattr(deploy, "_validate_retired_trigger_units", lambda: pytest.fail("deploy step"))
    with pytest.raises(deploy.ControlPlaneDeployError,
                       match="^deploy_configured_controls_autostart_intent_retired_2026_12_09$"):
        deploy.deploy_control_plane_commit(
            source_repo=tmp_path, source_commit="a" * 40,
            release_root=tmp_path / "releases", state_root=tmp_path / "state",
            active_link=tmp_path / "active",
            configured_controls_autostart_intent_sources=(str(tmp_path / "intent.json"),),
        )
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: pytest.fail("source check"))
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **kwargs: pytest.fail("deploy ran"))
    with pytest.raises(SystemExit) as refused:
        deploy.main([
            "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
            "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
            "--active-link", str(tmp_path / "active"),
            "--configured-controls-autostart-intent", str(tmp_path / "intent.json"),
        ])
    assert refused.value.code == 2
    assert "deploy_configured_controls_autostart_intent_retired_2026_12_09" in capsys.readouterr().err
    assert not (tmp_path / "releases").exists() and not (tmp_path / "state").exists()


def test_cli_forwards_explicit_controls_state_preservation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: True)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **kwargs: calls.append(kwargs) or {"status": "deployed"})
    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"), "--preserve-configured-controls-state",
    ]) == 0
    assert calls[0]["preserve_configured_controls_state"] is True
    assert calls[0]["arm_path_units"] is False


def _tree_state(root: Path) -> list[tuple[str, int, int, int, bytes, int]]:
    rows = []
    for path in sorted([root, *root.rglob("*")]):
        metadata = path.lstat()
        rows.append((str(path.relative_to(root)), metadata.st_mode, metadata.st_uid, metadata.st_gid,
                     path.read_bytes() if path.is_file() else b"", metadata.st_mtime_ns))
    return rows


def test_deploy_accepts_old_door_options_and_leaves_an_existing_intent_registry_untouched(tmp_path, monkeypatch):
    """Retired with control search (owner, 2026-12-09): the registry is neither installed nor repaired.

    An installed door script may pass ``--preserve-configured-controls-state`` and an
    older one ``--configured-controls-autostart-intent-root``; both stay accepted. The
    host's existing registry (old intent, adoption and lock files) keeps every byte,
    mode, owner and timestamp, even where a deploy used to re-permission it.
    """

    commit = "d" * 40
    unstubbed = dict(vars(deploy))
    arguments = _stub_host_deploy(monkeypatch, tmp_path, commit)
    # Let every configured-controls registry step that exists run for real.
    for name, value in unstubbed.items():
        if "configured_controls_autostart" in name and callable(value):
            monkeypatch.setattr(deploy, name, value)
    monkeypatch.setattr(deploy, "_service_account_ids", lambda _account: (os.getuid(), os.getgid()))
    registry = tmp_path / "etc" / "task-evaluation-configured-controls-intents"
    registry.mkdir(parents=True)
    registry.chmod(0o755)
    for name in (f"{'1' * 64}.json", f"adoption-{'2' * 64}.json", f".{'1' * 64}.json.lock"):
        (registry / name).write_text('{"schema_version":"old-intent.example"}\n', encoding="utf-8")
        (registry / name).chmod(0o644)
    stamp = time.time() - 70 * 86_400
    for path in (*registry.iterdir(), registry):
        os.utime(path, (stamp, stamp))
    before = _tree_state(registry)
    real = deploy.deploy_control_plane_commit
    forwarded = []

    def deploy_with_stubbed_host(**kwargs):
        forwarded.append(kwargs)
        passed = {key: kwargs[key] for key in (
            "configured_controls_autostart_intent_root", "configured_controls_autostart_intent_sources",
            "preserve_configured_controls_state", "arm_path_units") if key in kwargs}
        return real(**arguments, **passed)

    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: True)
    monkeypatch.setattr(deploy, "DEFAULT_BREAK_GLASS_NOTES_ROOT", tmp_path / "cleanup-receipts")
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", deploy_with_stubbed_host)
    receipt_out = tmp_path / "receipt.json"
    assert deploy.main([
        "--source-repo", str(arguments["source_repo"]), "--source-commit", commit,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"),
        "--configured-controls-autostart-intent-root", str(registry),
        "--preserve-configured-controls-state",
        "--receipt-out", str(receipt_out),
    ]) == 0
    assert _tree_state(registry) == before
    receipt = json.loads(receipt_out.read_text(encoding="utf-8"))
    assert receipt["status"] == "deployed"
    assert receipt["preserve_configured_controls_state"] is True
    assert "configured_controls_autostart_registry" not in receipt
    assert forwarded[0]["preserve_configured_controls_state"] is True


def test_cli_reads_the_builder_settings_the_door_cannot_pass(tmp_path, monkeypatch):
    """The operator door gives a deploy only DOOR_* values (2026-10-13 ARTISAN go-live).

    The deploy reads the four builder keys from the control-plane settings file every
    service loads, so the provisioned toolchain and new requests select one builder.
    """
    settings = tmp_path / "pipeline-control-plane.env"
    settings.write_text("OTHER_SETTING=1\nexport BLUEPRINT_TASK_OBJECT_AUTHORING_BACKEND='artisan_v1'\n"
                        'BLUEPRINT_ARTISAN_UPSTREAM_ROOT="/opt/artisan/source"\n'
                        "BLUEPRINT_ARTISAN_SITE_PACKAGES_ROOT=/opt/artisan/site-packages\n"
                        "BLUEPRINT_ARTISAN_BLENDER_ROOT=/opt/artisan/blender\n")
    for key in deploy.BUILDER_SETTING_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(deploy, "BUILDER_SETTINGS_FILE", settings)
    calls = []
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: True)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit",
                        lambda **kwargs: calls.append(kwargs) or {"status": "deployed"})
    arguments = ["--source-repo", str(tmp_path), "--source-commit", "a" * 40,
                 "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
                 "--active-link", str(tmp_path / "active")]
    keys = ("authoring_backend", "artisan_root", "artisan_site_packages_root", "artisan_blender_root")
    assert deploy.main(arguments) == 0
    assert {key: calls[0][key] for key in keys} == {
        "authoring_backend": "artisan_v1", "artisan_root": "/opt/artisan/source",
        "artisan_site_packages_root": "/opt/artisan/site-packages", "artisan_blender_root": "/opt/artisan/blender"}
    # A key the process environment names wins over the file.
    monkeypatch.setenv("BLUEPRINT_TASK_OBJECT_AUTHORING_BACKEND", "astra_cad_blender_v1")
    assert deploy.main(arguments) == 0 and calls[1]["authoring_backend"] == "astra_cad_blender_v1"
    monkeypatch.delenv("BLUEPRINT_TASK_OBJECT_AUTHORING_BACKEND")
    # A symlinked or absent file is not read: ARTISAN stays switched off.
    link = tmp_path / "linked.env"
    link.symlink_to(settings)
    monkeypatch.setattr(deploy, "BUILDER_SETTINGS_FILE", link)
    assert deploy.main(arguments) == 0
    assert calls[2]["authoring_backend"] == "astra_cad_blender_v1" and calls[2]["artisan_root"] is None
    monkeypatch.setattr(deploy, "BUILDER_SETTINGS_FILE", tmp_path / "absent.env")
    assert deploy.main(arguments) == 0 and calls[3]["authoring_backend"] == "astra_cad_blender_v1"


def test_cli_sigterm_unwinds_deploy_and_restores_signal_handler(tmp_path, monkeypatch, capsys):
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)

    def interrupted(**_kwargs):
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", interrupted)
    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"),
    ]) == 2
    assert "deploy_interrupted:SIGTERM" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) is original


def test_a_follow_up_signal_cannot_abort_deploy_rollback(tmp_path, monkeypatch, capsys):
    # Stopping a deploy unit sends SIGINT, then SIGTERM to whatever is left once
    # its main process exits; that second signal used to abort the watcher
    # rollback and left 15 production timers stopped (2026-10-25).
    original = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)
    rolled_back = []

    def interrupted(**_kwargs):
        try:
            signal.raise_signal(signal.SIGINT)
        finally:
            signal.raise_signal(signal.SIGTERM)
            rolled_back.append(True)

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", interrupted)
    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"),
    ]) == 2
    assert "deploy_interrupted:SIGINT" in capsys.readouterr().out
    assert rolled_back == [True]
    assert {number: signal.getsignal(number) for number in original} == original


def test_cli_defers_sigterm_during_active_release_transition(tmp_path, monkeypatch):
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)

    def transition(**_kwargs):
        deploy._DEPLOY_ACTIVE_TRANSITION = True
        signal.raise_signal(signal.SIGTERM)
        deploy._DEPLOY_ACTIVE_TRANSITION = False
        return {"status": "deployed"}

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", transition)
    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"),
    ]) == 0
    assert signal.getsignal(signal.SIGTERM) is original


def test_cli_defers_sigterm_until_success_receipt_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)
    def transition(**_kwargs):
        deploy._DEPLOY_ACTIVE_TRANSITION = True
        return {"status": "deployed"}

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", transition)
    real_write = deploy._write_receipt_and_return

    def interrupted_write(receipt, path):
        signal.raise_signal(signal.SIGTERM)
        return real_write(receipt, path)

    monkeypatch.setattr(deploy, "_write_receipt_and_return", interrupted_write)
    output = tmp_path / "receipt.json"
    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"), "--receipt-out", str(output),
    ]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "deployed"


def _cli_args(tmp_path: Path, source: Path, *extra: str) -> list[str]:
    return [
        "--source-repo", str(source), "--source-commit", "a" * 40,
        "--release-root", str(tmp_path / "releases"), "--state-root", str(tmp_path / "state"),
        "--active-link", str(tmp_path / "active"), "--iteration",
        "--receipt-out", str(tmp_path / "receipt.json"), *extra,
    ]


def _deploy_note(
    root: Path,
    *,
    age_seconds: int = 60,
    actions: tuple[str, ...] = (break_glass.DEPLOY_FROM_UNTRUSTED_SOURCE,),
) -> Path:
    created = time.time() - age_seconds
    return break_glass.record_note(
        root=root,
        operator="alice",
        reason="the door is down; deploying the fix from a scratch checkout",
        actions=list(actions),
        now=lambda: created,
        environ={},
    )


@pytest.mark.parametrize(
    ("note", "code"),
    [
        (None, "break_glass_note_missing"),
        ("stale", "break_glass_note_expired"),
        ("other_action", "break_glass_note_action_missing"),
        ("edited", "break_glass_note_digest_mismatch"),
        ("absent", "break_glass_note_unreadable"),
        ("outside", "break_glass_note_outside_notes_root"),
        ("outside_link", "break_glass_note_outside_notes_root"),
        ("inside_link", "break_glass_note_unsafe"),
    ],
)
def test_main_refuses_an_untrusted_source_without_a_note(
    tmp_path, monkeypatch, capsys, note, code
):
    """On 2026-09-26 a scratch-checkout deploy left GPU admission refusing for hours.

    The deploy itself succeeded; the release it produced was one GPU admission
    cannot verify, so every sponsored step refused until a later deploy
    replaced it. The CLI now refuses such a source before anything moves.
    """

    source = tmp_path / "control-plane-deploy-sources" / "scratch"
    source.mkdir(parents=True)
    asked = []
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: asked.append(path) or False)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **_kwargs: pytest.fail("deploy ran"))
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host action"))
    notes = tmp_path / "cleanup-receipts"
    monkeypatch.setattr(deploy, "DEFAULT_BREAK_GLASS_NOTES_ROOT", notes)
    extra: list[str] = []
    if note == "stale":
        extra = ["--break-glass-note", str(_deploy_note(notes, age_seconds=24 * 3600 + 60))]
    elif note == "other_action":
        extra = ["--break-glass-note", str(_deploy_note(notes, actions=("unit-restart",)))]
    elif note == "edited":
        path = _deploy_note(notes)
        document = json.loads(path.read_text(encoding="utf-8"))
        document["reason"] = "a reason nobody sealed"
        path.write_text(json.dumps(document), encoding="utf-8")
        extra = ["--break-glass-note", str(path)]
    elif note == "absent":
        extra = ["--break-glass-note", str(notes / "20260926T120000Z-0123456789ab.json")]
    elif note == "outside":
        extra = ["--break-glass-note", str(_deploy_note(tmp_path / "other-notes"))]
    elif note == "outside_link":
        original = _deploy_note(tmp_path / "other-notes")
        notes.mkdir()
        linked = notes / original.name
        linked.symlink_to(original)
        extra = ["--break-glass-note", str(linked)]
    elif note == "inside_link":
        original = _deploy_note(notes)
        linked = notes / "alias.json"
        linked.symlink_to(original.name)
        extra = ["--break-glass-note", str(linked)]

    assert deploy.main(_cli_args(tmp_path, source, *extra)) == 2

    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "blocked"
    [blocker] = blocked["blockers"]
    assert blocker == f"deploy_source_repo_untrusted:{code}"
    assert "GPU admission will still refuse" in blocked["remedy"]
    assert "deploy_control_plane_canary.sh" in blocked["remedy"]
    assert "deploy_control_plane_iteration.sh" in blocked["remedy"]
    assert "/" not in blocker, "a refusal names no host path"
    # The question asked is the one admission asks of the receipt's source path.
    assert asked == [source.resolve()]
    assert not (tmp_path / "receipt.json").exists()


def test_main_accepts_an_untrusted_source_with_a_fresh_deploy_note(tmp_path, monkeypatch, capsys):
    source = tmp_path / "scratch"
    source.mkdir()
    note = _deploy_note(tmp_path / "cleanup-receipts")
    monkeypatch.setattr(deploy, "DEFAULT_BREAK_GLASS_NOTES_ROOT", note.parent)
    calls = []
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: False)
    monkeypatch.setattr(
        deploy, "deploy_control_plane_commit", lambda **kwargs: calls.append(kwargs) or {"status": "deployed"}
    )

    assert deploy.main(_cli_args(tmp_path, source, "--break-glass-note", str(note))) == 0

    sealed = break_glass.verify_note(note)
    expected = {
        "name": note.name,
        "path": str(note.resolve()),
        "digest": sealed["note_digest"],
        "operator": "alice",
        "reason": "the door is down; deploying the fix from a scratch checkout",
        "created_at": sealed["created_at"],
        "actions": [break_glass.DEPLOY_FROM_UNTRUSTED_SOURCE],
    }
    assert json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))["break_glass_note"] == expected
    output = json.loads(capsys.readouterr().out)
    assert output["break_glass_note"] == expected
    assert "break_glass_deploy_from_untrusted_source" in output["alerts"]
    assert calls[0]["source_repo"] == str(source)
    # Every CLI deploy reports the notes the last one did not, this one included.
    assert calls[0]["break_glass_notes_root"] == note.parent


def test_main_needs_no_note_for_a_trusted_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda path: True)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **_kwargs: {"status": "deployed"})

    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 0

    assert json.loads(capsys.readouterr().out)["break_glass_note"] is None


def test_trusted_source_warns_when_a_break_glass_note_is_ignored(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **_kwargs: {"status": "deployed"})
    note = _deploy_note(tmp_path / "cleanup-receipts")
    assert deploy.main(_cli_args(tmp_path, tmp_path, "--break-glass-note", str(note))) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["break_glass_note"] is None
    assert "break_glass_note_ignored_trusted_source" in output["alerts"]


def test_untrusted_door_source_refusal_names_the_ownership_remedy(monkeypatch):
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: False)
    source = Path("/opt/blueprint/control-plane-config-tools/operator-door-source")
    with pytest.raises(deploy.UntrustedDeploySourceError) as error:
        deploy._require_trusted_deploy_source(source, None)
    assert "root:root 0755" in error.value.remedy


def test_door_and_iteration_wrappers_use_trusted_sources() -> None:
    """Every supported deploy path passes a source GPU admission trusts."""

    sys.path.insert(0, str(REPO_ROOT / "deploy" / "operator-door"))
    from operator_door.config import DoorConfig

    door = (REPO_ROOT / "deploy" / "operator-door" / "door-deploy.sh").read_text(encoding="utf-8")
    assert door.count("--source-repo") == 1
    assert '--source-repo "$DOOR_SOURCE_CLONE" ' in door
    assert Path(DoorConfig().source_clone).parent == admission.CONFIG_TOOLS_ROOT
    for wrapper in ("deploy_control_plane_iteration.sh", "deploy_control_plane_canary.sh"):
        text = (REPO_ROOT / "scripts" / wrapper).read_text(encoding="utf-8")
        assert f"\nCP={admission.SOURCE_CHECKOUT}\n" in text, wrapper
        assert text.count("--source-repo") == 1, wrapper
        assert "--source-repo $CP " in text, wrapper


@pytest.mark.parametrize("failure", [None, "install", "readback", "timeout", "interrupt"])
def test_shared_runtime_sync_uses_hashed_release_delta_as_service_user(tmp_path, monkeypatch, failure):
    manifest = tmp_path / "deploy/systemd/shared-control-plane-security-requirements.txt"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("certifi==2026.10.19 \\\n    --hash=sha256:" + "b" * 64 + "\npillow==13.0.0 \\\n    --hash=sha256:" + "a" * 64 + "\n")
    calls, killed, reaped = [], [], []

    def start(argv, **kwargs):
        calls.append(argv)
        assert argv[:4] == ["/usr/sbin/runuser", "-u", "blueprint", "--"]
        assert argv[4:6] == [str(Path(sys.executable).absolute()), "-I"]
        assert kwargs["cwd"] == "/"
        assert set(kwargs["env"]) == {"PATH", "HOME", "LC_ALL", "PIP_CONFIG_FILE"}
        assert kwargs["start_new_session"] is True

        def communicate(*, input, timeout):
            if "pip" in argv:
                assert "--require-hashes" in argv and "--no-deps" in argv
                assert "--only-binary=:all:" in argv
                assert argv[-1] == str(manifest)
                assert input is None and timeout == 180
                if failure == "timeout":
                    raise subprocess.TimeoutExpired(argv, timeout)
                if failure == "interrupt":
                    raise KeyboardInterrupt()
                return "", "private child details"
            assert json.loads(input) == ["certifi", "pillow"]
            return json.dumps({"certifi": "2026.10.19", "pillow": "12.3.0" if failure == "readback" else "13.0.0"}), ""

        return SimpleNamespace(pid=1000 + len(calls), returncode=1 if failure == "install" else 0,
            communicate=communicate, wait=lambda **_kwargs: reaped.append(len(calls)),
            stdout=io.StringIO(), stderr=io.StringIO())

    monkeypatch.setattr(deploy.subprocess, "Popen", start)
    monkeypatch.setattr(deploy.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    if failure:
        expected = KeyboardInterrupt if failure == "interrupt" else deploy.ControlPlaneDeployError
        with pytest.raises(expected):
            deploy._synchronize_shared_control_plane_dependencies(release_path=tmp_path)
    else:
        receipt = deploy._synchronize_shared_control_plane_dependencies(release_path=tmp_path)
        assert receipt["versions"] == {"certifi": "2026.10.19", "pillow": "13.0.0"}
        assert receipt["account"] == "blueprint"
    assert len(calls) == (1 if failure in {"install", "timeout", "interrupt"} else 2)
    assert killed == [(1001 + index, signal.SIGKILL) for index in range(len(calls))]
    assert len(reaped) == len(calls)


@pytest.mark.parametrize("extra", ["usd-core==26.5", "https://example.invalid/unrelated.whl"])
def test_shared_runtime_sync_refuses_unrelated_bootstrap_pin_before_install(tmp_path, monkeypatch, extra):
    manifest = tmp_path / "deploy/systemd/shared-control-plane-security-requirements.txt"
    manifest.parent.mkdir(parents=True)
    source = REPO_ROOT / "deploy/systemd/shared-control-plane-security-requirements.txt"
    manifest.write_text(source.read_text() + extra + " \\\n    --hash=sha256:" + "c" * 64 + "\n")
    monkeypatch.setattr(deploy.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("unrelated install started"))
    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_shared_runtime_dependency_sync_failed$"):
        deploy._synchronize_shared_control_plane_dependencies(release_path=tmp_path)


def _stub_host_deploy(monkeypatch, tmp_path: Path, commit: str) -> dict[str, object]:
    """Replace every host-touching deploy step with a no-op; return deploy arguments."""

    release = tmp_path / "release"
    release.mkdir()
    active = tmp_path / "active"
    active.symlink_to(release, target_is_directory=True)
    source = tmp_path / "source"
    source.mkdir()
    staged = {"source_commit": commit, "release_path": str(release), "created_release_checkout": True}
    runtime_sources = {"sources": [
        {"id": "text-to-cad", "path": "/runtime/text-to-cad"},
        {"id": "multi-agent-cad", "path": "/runtime/Multi-Agent-CAD"},
    ]}
    entrypoints = dict.fromkeys(("node", "browser_root", "browser", "node_modules"), "/runtime")
    stubs = {
        "_prepare_capture_transfer_from_source": lambda *_args: None,
        "_holding_paid_launch_gate": lambda _locks: contextlib.nullcontext([]),
        "_installed_path_unit_states": lambda _installed: {},
        "_quiesce_active_path_units": lambda _before: [],
        "stage_task_evaluation_control_plane_release": lambda **_kwargs: staged,
        "_install_unit_sandbox_paths": lambda **_kwargs: [],
        "_install_scene_retirement_stores": lambda: {"status": "test_host_step_stub",
            "authority_issued": False, "cleanup_enabled": False},
        "provision_production_cad_skill_sources": lambda _root: runtime_sources,
        "validate_splat_render_prerequisites": lambda **_kwargs: {"entrypoints": entrypoints},
        "_provision_scene_configuration_from_release": lambda **_kwargs: {"environment": {}},
        "_install_scene_configuration_environment": lambda *_args, **_kwargs: {},
        "_drain_agent_execution_before_release_switch": lambda **_kwargs: {},
        "_check_candidate_runtime_guard": lambda **_kwargs: {"status": "ready", "phases": []},
        "_move_source_checkout": lambda *_args: None,
        "_surface_commit": lambda *_args, **_kwargs: commit,
        "_install_release_systemd_units": lambda **_kwargs: [],
        "_install_scene_object_discovery_runtime_directories": lambda: [],
        "_install_episode_compilation_runtime_directories": lambda: [],
        "_install_storage_pins_runtime_root": lambda: {},
        # Orchestration isolation only: actual protected runtime acquisition is
        # covered separately; this receipt makes no enabled-runtime claim.
        "_prepare_scene_retirement_runtime": lambda **_kwargs: {
            "status": "test_host_step_stub", "authority_issued": False, "cleanup_enabled": False,
        },
        "_synchronize_shared_control_plane_dependencies": lambda **_kwargs: {"status": "test_host_step_stub"},
        "_install_configured_controls_runtime_prerequisites": lambda: {},
        "_install_intake_runtime_identity_drop_in": lambda *_args, **_kwargs: {},
        "_service_account_ids": lambda _account: None,
        "_restart_units": lambda _units: [],
        "_verify_intake_runtime": lambda *_args, **_kwargs: {"commit_proven": True},
        "_retire_agent_execution": lambda **_kwargs: {"status": "test_host_step_stub"},
        "_restore_installed_path_units": lambda _installed, **_kwargs: [],
        "_retire_unshipped_triggers": lambda _units: [],
        "_pause_triggers_across_switch": lambda _units, **_kwargs: [],
        "_resume_triggers_after_switch": lambda _units: [],
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(deploy, name, stub)
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host command"))
    return {
        "source_repo": source,
        "source_commit": commit,
        "release_root": tmp_path / "releases",
        "state_root": tmp_path / "state",
        "active_link": active,
        "release_provenance": _provenance(tmp_path, commit),
        "paid_launch_locks": (str(tmp_path / "vast_paid_launch.lock"),),
        "scene_configuration_runtime_root": tmp_path / "system-runtimes",
        "scene_preparation_bootstrap_file": tmp_path / "absent-bootstrap.json",
        "controls_autoprovision_bootstrap_file": tmp_path / "absent-controls-bootstrap.json",
    }


@pytest.mark.parametrize("fail_sync", [False, True])
def test_shared_dependency_sync_precedes_source_switch_and_restart(tmp_path, monkeypatch, fail_sync):
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    steps = []

    def sync(**_kwargs):
        steps.append("sync")
        if fail_sync:
            raise deploy.ControlPlaneDeployError("deploy_shared_runtime_dependency_sync_failed")
        return {"status": "synchronized"}

    monkeypatch.setattr(deploy, "_synchronize_shared_control_plane_dependencies", sync)
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *_args: steps.append("source"))
    monkeypatch.setattr(deploy, "_restart_units", lambda _units: steps.append("restart") or [])
    if fail_sync:
        with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_shared_runtime_dependency_sync_failed"):
            deploy.deploy_control_plane_commit(**arguments)
        assert steps == ["sync"]
    else:
        receipt = deploy.deploy_control_plane_commit(**arguments)
        assert steps == ["sync", "source", "restart"]
        assert receipt["shared_runtime_dependencies"]["status"] == "synchronized"


@pytest.mark.parametrize("failure", [None, "disk_admission", "paid_gate", "intake_identity"])
def test_deploy_preserves_superseded_and_interrupted_retirement_trees(
    tmp_path, monkeypatch, failure,
) -> None:
    """Deployment preserves old bytes even when deletion would free admission space."""

    commit = "d" * 40
    arguments = _stub_host_deploy(monkeypatch, tmp_path, commit)
    releases = arguments["release_root"]
    runtimes = arguments["scene_configuration_runtime_root"]
    current = releases / commit
    current.mkdir(parents=True)
    arguments["active_link"].unlink()
    arguments["active_link"].symlink_to(current, target_is_directory=True)
    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release", lambda **_kwargs: {
        "source_commit": commit, "release_path": str(current), "created_release_checkout": False,
    })
    retained = []
    for root in (releases, *(runtimes / name for name in deploy.RELEASE_RUNTIME_COMPONENTS)):
        for index, old in enumerate(("a" * 40, "b" * 40, "c" * 40, "e" * 40)):
            tree = root / old
            (tree / "generated").mkdir(parents=True)
            (tree / "generated/receipt.json").write_bytes(b'{"generated":"retained"}\n')
            (tree / "untracked.bin").write_bytes(b"untracked bytes\x00\xff")
            (tree / "untracked.bin").chmod(0o600)
            os.link(tree / "untracked.bin", tree / "hardlinked.bin")
            stamp = time.time() - (10 + index) * 86_400
            os.utime(tree, (stamp, stamp))
            retained.append(tree)
            if root != releases:
                publication = root / f"{old}.publication.v1.json"
                publication.write_bytes(b'{"publication":"retained"}\n')
                os.utime(publication, (stamp, stamp))
                retained.append(publication)
        leftover = root / ".retiring" / f"{'f' * 40}-0123456789ab"
        leftover.mkdir(parents=True)
        (leftover / "generated.bin").write_bytes(b"interrupted retirement bytes")
        retained.append(leftover.parent)

    sources = _protection_sources(tmp_path / "protection")
    arguments["release_protection_sources"] = sources
    plan = deploy.build_release_retirement_plan(
        release_root=releases, runtime_root=runtimes, active_link=arguments["active_link"],
        current_commit=commit,
        protections=deploy.collect_release_protections(sources, now=time.time(), migrate=False),
    )
    assert plan["status"] == "dry_run" and plan["candidates"]
    for candidate in plan["candidates"]:
        old = candidate["commit"]
        expected = {str(releases / old)}
        for component in deploy.RELEASE_RUNTIME_COMPONENTS:
            expected.update({str(runtimes / component / old),
                             str(runtimes / component / f"{old}.publication.v1.json")})
        assert set(candidate["paths"]) == expected
    summary = arguments["state_root"] / "release-retention/latest-deploy-retirement.json"
    summary.parent.mkdir(parents=True)
    summary.write_bytes(b'{"status":"blocked","alerts":["previous_retirement_failure"]}\n')
    retained.append(summary)

    def snapshot():
        result = {}
        for root in retained:
            for path in (root, *root.rglob("*")):
                info = path.lstat()
                result[str(path)] = (
                    info.st_ino, info.st_mode, info.st_uid, info.st_gid, info.st_nlink,
                    info.st_mtime_ns, path.read_bytes() if path.is_file() else None,
                )
        return result

    before = snapshot()
    for name in ("_sweep_retiring_trees", "_retire_superseded_release_trees", "_finish_release_retirement"):
        monkeypatch.setattr(deploy, name, lambda *args, **kwargs: pytest.fail("deployment requested retirement"))

    if failure == "disk_admission":
        arguments["disk_reservation_root"] = tmp_path / "disk-reservations"
        monkeypatch.setattr(deploy, "_install_disk_reservation_runtime_prerequisites", lambda _root: {})
        monkeypatch.setattr(deploy, "_release_footprint_estimate", lambda *_args, **_kwargs: {
            "bytes": 4096, "basis": "test_estimate",
        })

        def refuse_disk(*_args, **_kwargs):
            raise deploy.ControlPlaneDiskBudgetError("insufficient_headroom")

        monkeypatch.setattr(deploy, "reserve_control_plane_disk", refuse_disk)
    elif failure:
        def refuse(*_args, **_kwargs):
            raise deploy.ControlPlaneDeployError(f"test_{failure}_refused")

        monkeypatch.setattr(deploy, "_holding_paid_launch_gate" if failure == "paid_gate"
                            else "_verify_intake_runtime", refuse)

    if failure:
        code = "deploy_disk_budget_exceeded:insufficient_headroom" if failure == "disk_admission" else f"test_{failure}_refused"
        with pytest.raises(deploy.ControlPlaneDeployError, match=code):
            deploy.deploy_control_plane_commit(**arguments)
    else:
        receipt = deploy.deploy_control_plane_commit(**arguments)
        retirement = receipt["release_retirement"]
        assert receipt["status"] == "deployed"
        assert retirement["status"] == "not_requested"
        assert retirement["reason"] == "requires_separate_action"
        assert retirement["retired_bytes"] == 0
        for key in ("retired_commits", "renamed", "deleted", "direct_delete_fallback", "swept", "startup_swept"):
            assert retirement[key] == []
        assert retirement["worktree_prune"]["status"] == "not_requested"
    assert snapshot() == before
    assert arguments["active_link"].resolve() == current


def test_deploy_reports_and_marks_break_glass_notes(tmp_path, monkeypatch) -> None:
    """The deploy function reports notes but never marks them before receipt output."""

    commit = "d" * 40
    notes = tmp_path / "cleanup-receipts"
    earlier = _deploy_note(notes, age_seconds=7200, actions=("unit-restart",))
    break_glass.mark_reported(notes, break_glass.unreported_notes(notes), deploy_commit="e" * 40)
    first = _deploy_note(notes, age_seconds=3600, actions=("unit-stop",))
    second = _deploy_note(notes, age_seconds=60)
    arguments = _stub_host_deploy(monkeypatch, tmp_path, commit)

    receipt = deploy.deploy_control_plane_commit(**arguments, break_glass_notes_root=notes)

    assert receipt["status"] == "deployed"
    sealed = [break_glass.verify_note(path) for path in (first, second)]
    assert receipt["break_glass_notes"] == [
        {
            "name": path.name,
            "digest": note["note_digest"],
            "operator": "alice",
            "reason": note["reason"],
            "created_at": note["created_at"],
        }
        for path, note in zip((first, second), sealed)
    ]
    assert receipt["alerts"] == ["break_glass_notes_reported:2"]
    assert "break_glass_notes_error" not in receipt
    ledger = (notes / break_glass.REPORTED_LEDGER).read_text(encoding="utf-8").splitlines()
    assert [(row["name"], row["deploy_commit"]) for row in map(json.loads, ledger)] == [
        (earlier.name, "e" * 40),
    ]

    # Without a saved CLI receipt, the same notes are still unreported.
    again = deploy.deploy_control_plane_commit(**arguments, break_glass_notes_root=notes)
    assert len(again["break_glass_notes"]) == 2
    # A direct caller that names no notes root reports nothing and reads nothing.
    assert "break_glass_notes" not in deploy.deploy_control_plane_commit(**arguments)


def test_deploy_reads_held_units_at_restore_and_warns_on_unreadable_records(tmp_path, monkeypatch) -> None:
    commit = "d" * 40
    args = _stub_host_deploy(monkeypatch, tmp_path, commit)
    unit = "blueprint-task-evaluation-scene-progression.timer"
    holds = tmp_path / "holds"
    holds.mkdir()
    (holds / f"{unit}.json").write_text(json.dumps({
        "schema": "blueprint_operator_door_hold.v1", "unit": unit, "owner": "alice",
        "reason": "inspect", "request_id": "20260927T000000Z-hold-0000abcd", "status": "active",
        "expires_at": "2099-01-01T00:00:00+00:00", "expires_at_epoch": 4070908800,
    }), encoding="utf-8")
    passed = []
    monkeypatch.setattr(deploy, "_restore_installed_path_units",
                        lambda _installed, **kwargs: passed.append(kwargs["held_units"]) or [])
    receipt = deploy.deploy_control_plane_commit(**args, door_holds_dir=holds)
    assert receipt["status"] == "deployed" and passed[0][unit]["owner"] == "alice"
    bad = tmp_path / "bad-holds"
    bad.write_text("", encoding="utf-8")
    receipt = deploy.deploy_control_plane_commit(**args, door_holds_dir=bad)
    assert "door_holds_unreadable" in receipt["alerts"]


@pytest.mark.parametrize("rollback", [False, True])
def test_timer_restore_allows_hold_sweep_to_take_its_lock(tmp_path, monkeypatch, rollback):
    """A real flock must not be held while systemd waits for the sweep dependency."""
    import fcntl

    sys.path.insert(0, str(REPO_ROOT / "deploy" / "operator-door"))
    from operator_door import holds as door_holds

    restore = deploy._restore_installed_path_units
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    timer = "blueprint-pubsub-handoff-listener.timer"
    held = "blueprint-task-evaluation-scene-progression.timer"
    root = tmp_path / "holds"
    root.mkdir()
    record = {
        "schema": door_holds.SCHEMA, "unit": held, "owner": "release-owner",
        "reason": "compatibility review", "request_id": "20260927T000000Z-hold-0000abcd",
        "requested_by": "cloud", "status": "active", "enabled_before": True,
        "expires_at": "2099-01-01T00:00:00+00:00", "expires_at_epoch": 4070908800,
    }
    record_path = root / f"{held}.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    original_record = record_path.read_bytes()
    states = {
        timer: {"enabled": "enabled", "state": "inactive"},
        held: {"enabled": "disabled", "state": "inactive"},
    }
    queued = []
    sweep_calls = []
    commands = []
    paid_lock = tmp_path / "vast_paid_launch.lock"
    paid_lock.touch()

    @contextlib.contextmanager
    def paid_gate(_locks):
        with deploy._holding_paid_launch_locks([str(paid_lock)]):
            yield []

    def sweep_dependency():
        with paid_lock.open("r") as paid_contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(paid_contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Independent open descriptions exercise the kernel lock, even in one PID.
        with (root / ".lock").open("a") as contender:
            try:
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise subprocess.TimeoutExpired("hold-sweep dependency waiting for deploy lock", 0.1)
        assert door_holds.sweep(root) == 0
        sweep_calls.append(True)

    def systemctl(argv, **_kwargs):
        commands.append(tuple(argv))
        assert argv[0] == "systemctl", "No real host command is allowed"
        verb, unit = [item for item in argv[1:] if not item.startswith("--")]
        if verb == "restart":
            if "--no-block" in argv:
                queued.append(unit)
            else:
                sweep_dependency()
                states[unit]["state"] = "active"
        elif verb in {"enable", "disable"}:
            states[unit]["enabled"] = "enabled" if verb == "enable" else "disabled"
        elif verb == "stop":
            states[unit]["state"] = "inactive"
        else:
            raise AssertionError(f"Unexpected host operation: {verb}")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def complete_jobs(_seconds):
        if queued:
            sweep_dependency()
            for unit in queued:
                states[unit]["state"] = "active"
            queued.clear()

    monkeypatch.setattr(deploy, "DEFAULT_DEPLOYED_SYSTEMD_UNITS", (timer, held))
    monkeypatch.setattr(deploy, "_holding_paid_launch_gate", paid_gate)
    monkeypatch.setattr(deploy, "_restore_installed_path_units", restore)
    monkeypatch.setattr(deploy, "_install_release_systemd_units",
                        lambda **_kwargs: [{"unit": timer}, {"unit": held}])
    monkeypatch.setattr(deploy, "_installed_path_unit_states", lambda _units: {
        timer: {"enabled": "enabled", "state": "active"},
        held: {"enabled": "disabled", "state": "inactive"},
    })
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda unit, **_kwargs: dict(states[unit]))
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    monkeypatch.setattr(deploy.time, "sleep", complete_jobs)
    if rollback:
        def fail_runtime(*_args, **_kwargs):
            raise ValueError("runtime_identity_refused")
        monkeypatch.setattr(deploy, "_verify_intake_runtime", fail_runtime)
        with pytest.raises(ValueError, match="^runtime_identity_refused$"):
            deploy.deploy_control_plane_commit(**arguments, door_holds_dir=root)
    else:
        receipt = deploy.deploy_control_plane_commit(**arguments, door_holds_dir=root)
        assert receipt["status"] == "deployed"
        restored = next(row for row in receipt["timer_unit_states"] if row["unit"] == held)
        assert restored["held"] and restored["owner"] == record["owner"]
    assert sweep_calls == [True]
    assert states[timer] == {"enabled": "enabled", "state": "active"}
    assert states[held] == {"enabled": "disabled", "state": "inactive"}
    assert record_path.read_bytes() == original_record
    assert not any(command[-1] == held and "restart" in command for command in commands)
    with paid_lock.open("r") as paid_contender:
        fcntl.flock(paid_contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_owner_hold_cancels_a_queued_timer_restore(tmp_path, monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    root = tmp_path / "holds"
    root.mkdir()
    state = {"enabled": "enabled", "state": "inactive"}
    commands = []

    def systemctl(argv, **_kwargs):
        commands.append(tuple(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda _unit, **_kwargs: dict(state))
    with deploy._locked_door_holds(root) as (held_units, warning):
        assert warning is None
        restored = deploy._restore_installed_path_units(
            [{"unit": unit}], before={unit: {"enabled": "enabled", "state": "active"}},
            arm_path_units=False, held_units=held_units, defer_start_verification=True,
        )
    assert commands == [("systemctl", "enable", unit),
                        ("systemctl", "--no-block", "restart", unit)]
    # An owner can obtain the lock between enqueue and completion and cancel the job.
    record = {
        "schema": "blueprint_operator_door_hold.v1", "unit": unit, "owner": "new-owner",
        "reason": "inspect", "request_id": "20260927T000000Z-hold-0000abcd",
        "status": "active", "expires_at": "2099-01-01T00:00:00+00:00",
        "expires_at_epoch": 4070908800,
    }
    path = root / f"{unit}.json"
    with deploy._locked_door_holds(root):
        state.update(enabled="disabled", state="inactive")
        path.write_text(json.dumps(record), encoding="utf-8")
    original = path.read_bytes()
    assert deploy._verify_deferred_path_unit_starts(restored, door_holds_dir=root) is None
    assert restored[0]["held"] and restored[0]["owner"] == "new-owner"
    assert restored[0]["after"] == state
    assert "_start_pending" not in restored[0]
    assert len(commands) == 2 and path.read_bytes() == original


def test_queued_timer_start_has_a_bounded_verification_timeout(tmp_path, monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    state = {"enabled": "enabled", "state": "inactive"}
    restored = [{"unit": unit, "after": state, "_start_pending": True}]
    clock = iter([0.0, *([1.0] * 10)])
    monkeypatch.setattr(deploy.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda _unit, **_kwargs: dict(state))
    monkeypatch.setattr(deploy.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("host mutation"))
    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_path_unit_start_timeout:"):
        deploy._verify_deferred_path_unit_starts(
            restored, door_holds_dir=tmp_path / "absent", timeout_seconds=0.5,
        )


def test_timer_verification_preserves_boot_policy_check(tmp_path, monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    restored = [{"unit": unit, "after": {"enabled": "enabled"}, "_start_pending": True}]
    monkeypatch.setattr(deploy, "_systemd_unit_state",
                        lambda _unit, **_kwargs: {"enabled": "disabled", "state": "active"})
    with pytest.raises(deploy.ControlPlaneDeployError, match="enabled_state_mismatch"):
        deploy._verify_deferred_path_unit_starts(restored, door_holds_dir=tmp_path / "absent")


def test_timer_verification_state_probe_is_bounded(monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"

    def timeout(argv, **kwargs):
        assert kwargs["timeout"] == 15
        raise subprocess.TimeoutExpired(argv, 15)

    monkeypatch.setattr(deploy.subprocess, "run", timeout)
    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_systemd_state_probe_failed:"):
        deploy._systemd_unit_state(unit)


def test_timer_verification_bounds_contended_hold_lock(tmp_path, monkeypatch):
    import fcntl

    root = tmp_path / "holds"
    root.mkdir()
    unit = "blueprint-pubsub-handoff-listener.timer"
    restored = [{"unit": unit, "after": {"enabled": "enabled"}, "_start_pending": True}]
    clock = [0.0]
    monkeypatch.setattr(deploy.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(deploy.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda *_args, **_kwargs: pytest.fail("probe under contended lock"))
    with (root / ".lock").open("a") as contender:
        fcntl.flock(contender.fileno(), fcntl.LOCK_EX)
        with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_door_holds_lock_timeout$"):
            deploy._verify_deferred_path_unit_starts(restored, door_holds_dir=root, timeout_seconds=0.2)
    # The timed-out reader closes its descriptor rather than retaining the lock.
    with deploy._locked_door_holds(root):
        pass
    assert restored[0]["_start_pending"]


def test_timer_verification_rejects_late_final_active_probe(tmp_path, monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    restored = [{"unit": unit, "after": {"enabled": "enabled"}, "_start_pending": True}]
    clock = [0.0]
    monkeypatch.setattr(deploy.time, "monotonic", lambda: clock[0])

    def late_probe(_unit, *, deadline):
        clock[0] = deadline
        return {"enabled": "enabled", "state": "active"}

    monkeypatch.setattr(deploy, "_systemd_unit_state", late_probe)
    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_path_unit_start_timeout:"):
        deploy._verify_deferred_path_unit_starts(restored, door_holds_dir=tmp_path / "absent", timeout_seconds=0.2)
    assert restored[0]["_start_pending"]


def test_timer_verification_probes_share_the_remaining_budget(monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    clock = [0.0]
    timeouts = []
    monkeypatch.setattr(deploy.time, "monotonic", lambda: clock[0])

    def probe(argv, *, timeout, **_kwargs):
        timeouts.append(timeout)
        clock[0] += 0.1
        return subprocess.CompletedProcess(argv, 0, stdout="enabled" if argv[1] == "is-enabled" else "active")

    monkeypatch.setattr(deploy.subprocess, "run", probe)
    assert deploy._systemd_unit_state(unit, deadline=0.3) == {"enabled": "enabled", "state": "active"}
    assert timeouts == pytest.approx([0.3, 0.2])


def test_timer_verification_probe_deadline_prevents_late_success(monkeypatch):
    unit = "blueprint-pubsub-handoff-listener.timer"
    clock = [0.0]
    monkeypatch.setattr(deploy.time, "monotonic", lambda: clock[0])

    def late_probe(argv, **_kwargs):
        clock[0] = 0.3
        return subprocess.CompletedProcess(argv, 0, stdout="enabled")

    monkeypatch.setattr(deploy.subprocess, "run", late_probe)
    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_systemd_state_probe_failed:"):
        deploy._systemd_unit_state(unit, deadline=0.3)


def test_unreadable_break_glass_notes_never_fail_a_finished_deploy(tmp_path, monkeypatch) -> None:
    notes = tmp_path / "cleanup-receipts"
    _deploy_note(notes)
    receipt: dict[str, object] = {"status": "deployed", "alerts": ["earlier_alert"]}
    notes_root = tmp_path / "not-a-directory"
    notes_root.write_text("", encoding="utf-8")

    deploy._report_break_glass_notes(receipt, root=notes_root, deploy_commit="d" * 40)

    assert receipt["break_glass_notes"] is None
    assert receipt["break_glass_notes_error"] == "break_glass_notes_root_unsafe"
    assert receipt["alerts"] == [
        "earlier_alert",
        "break_glass_notes_unreadable:break_glass_notes_root_unsafe",
    ]
    assert str(tmp_path) not in json.dumps(receipt)


def _stub_main_break_glass_notes(monkeypatch, tmp_path):
    notes = tmp_path / "cleanup-receipts"
    note = _deploy_note(notes)
    monkeypatch.setattr(deploy, "DEFAULT_BREAK_GLASS_NOTES_ROOT", notes)
    monkeypatch.setattr(deploy, "trusted_deploy_source", lambda _path: True)

    def deployed(**_kwargs):
        receipt = {"status": "deployed", "source_commit": "a" * 40}
        deploy._report_break_glass_notes(receipt, root=notes, deploy_commit="a" * 40)
        return receipt

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", deployed)
    return notes, note


def test_main_marks_break_glass_notes_only_after_atomic_receipt_write(tmp_path, monkeypatch, capsys):
    notes, note = _stub_main_break_glass_notes(monkeypatch, tmp_path)
    real_mark = deploy.mark_break_glass_notes_reported

    def mark(root, rows, **kwargs):
        written = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))
        assert written["break_glass_notes"][0]["name"] == note.name
        real_mark(root, rows, **kwargs)

    monkeypatch.setattr(deploy, "mark_break_glass_notes_reported", mark)
    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "deployed"
    assert break_glass.unreported_notes(notes) == []


def test_receipt_replacement_keeps_prior_file_if_rename_fails(tmp_path, monkeypatch):
    output = tmp_path / "receipt.json"
    output.write_text('{"previous": true}\n', encoding="utf-8")

    def fail_replace(_source, _target):
        raise OSError(errno.EIO, "rename failed")

    monkeypatch.setattr(deploy.os, "replace", fail_replace)
    with pytest.raises(OSError, match="rename failed"):
        deploy._write_receipt_and_return({"status": "deployed"}, str(output))
    assert output.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert list(tmp_path.glob(".receipt.json.*.tmp")) == []


def test_atomic_deploy_receipt_is_readable_by_the_operator_door(tmp_path):
    output = tmp_path / "receipt.json"
    deploy._write_receipt_and_return({"status": "deployed"}, str(output))
    assert output.stat().st_mode & 0o777 == 0o644


def test_receipt_rename_is_synced_before_notes_can_be_marked(tmp_path, monkeypatch):
    output = tmp_path / "receipt.json"
    events = []
    real_fsync = os.fsync
    real_replace = os.replace

    def fsync(fd):
        events.append("directory_fsync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file_fsync")
        real_fsync(fd)

    def replace(source, target):
        events.append("replace")
        real_replace(source, target)

    monkeypatch.setattr(deploy.os, "fsync", fsync)
    monkeypatch.setattr(deploy.os, "replace", replace)
    deploy._write_receipt_and_return({"status": "deployed"}, str(output))
    assert events == ["file_fsync", "replace", "directory_fsync"]


def test_failed_receipt_write_prints_deployed_receipt_and_keeps_notes_unreported(tmp_path, monkeypatch, capsys):
    notes, note = _stub_main_break_glass_notes(monkeypatch, tmp_path)

    def fail_write(_receipt, _path):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(deploy, "_write_receipt_and_return", fail_write)
    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "deployed"
    assert printed["blockers"] == ["deploy_receipt_write_failed:ENOSPC"]
    assert printed["break_glass_notes"][0]["name"] == note.name
    assert [row["name"] for row in break_glass.unreported_notes(notes)] == [note.name]


def test_failed_note_mark_rewrites_receipt_with_alert(tmp_path, monkeypatch, capsys):
    notes, note = _stub_main_break_glass_notes(monkeypatch, tmp_path)

    def fail_mark(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(deploy, "mark_break_glass_notes_reported", fail_mark)
    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "break_glass_notes_not_marked:break_glass_io_error:ENOSPC" in printed["alerts"]
    assert json.loads((tmp_path / "receipt.json").read_text()) == printed
    assert [row["name"] for row in break_glass.unreported_notes(notes)] == [note.name]


def test_no_receipt_path_never_marks_break_glass_notes(tmp_path, monkeypatch, capsys):
    notes, note = _stub_main_break_glass_notes(monkeypatch, tmp_path)
    args = _cli_args(tmp_path, tmp_path)
    args = args[:args.index("--receipt-out")]
    assert deploy.main(args) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "break_glass_notes_not_marked:no_receipt_out" in printed["alerts"]
    assert [row["name"] for row in break_glass.unreported_notes(notes)] == [note.name]


def test_authority_gated_paid_dispatch_watcher_is_armed_by_default(
    monkeypatch,
) -> None:
    calls: list[tuple[str, ...]] = []
    unit = "blueprint-rigid-robot-free-probe-runner.path"
    enabled = "enabled"
    active = "inactive"

    def completed(argv, **kwargs):
        nonlocal enabled, active
        calls.append(tuple(argv))
        if argv[:2] == ["systemctl", "enable"]:
            enabled = "enabled"
        elif argv[:2] == ["systemctl", "restart"]:
            active = "active"
        stdout = ""
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = enabled + "\n"
        elif argv[:2] == ["systemctl", "is-active"]:
            stdout = active + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)

    observed = deploy._installed_path_unit_states([{"unit": unit}])
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}],
        before=observed,
        arm_path_units=False,
        always_arm_authority_gated_units=(
            deploy.DEFAULT_ALWAYS_ARM_AUTHORITY_GATED_PATH_UNITS
        ),
    )

    assert observed == {unit: {"enabled": "enabled", "state": "inactive"}}
    assert calls == [
        ("systemctl", "is-enabled", unit),
        ("systemctl", "is-active", unit),
        ("systemctl", "enable", unit),
        ("systemctl", "restart", unit),
        ("systemctl", "is-enabled", unit),
        ("systemctl", "is-active", unit),
    ]
    assert restored == [
        {
            "unit": unit,
            "before": {"enabled": "enabled", "state": "inactive"},
            "requested_intent": "arm_authority_gated_paid_dispatch",
            "after": {"enabled": "enabled", "state": "active"},
            "operator_freeze_preserved": False,
        }
    ]
def test_path_unit_state_restore_preserves_an_active_enabled_watcher(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        stdout = ""
        if argv[:2] == ["systemctl", "is-active"]:
            stdout = "active\n"
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = "enabled\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)

    restored = deploy._restore_installed_path_units(
        [
            {"unit": "blueprint-task-evaluation-launch-dispatcher.service"},
            {"unit": "blueprint-task-evaluation-launch-dispatcher.path"},
        ],
        before={
            "blueprint-task-evaluation-launch-dispatcher.path": {
                "enabled": "enabled",
                "state": "active",
            }
        },
        arm_path_units=False,
    )

    path_unit = "blueprint-task-evaluation-launch-dispatcher.path"
    assert calls == [
        ("systemctl", "enable", path_unit),
        ("systemctl", "restart", path_unit),
        ("systemctl", "is-enabled", path_unit),
        ("systemctl", "is-active", path_unit),
    ], "the oneshot service must never be started by the deploy itself"
    assert restored == [
        {
            "unit": path_unit,
            "before": {"enabled": "enabled", "state": "active"},
            "requested_intent": "preserve",
            "after": {"enabled": "enabled", "state": "active"},
            "operator_freeze_preserved": False,
        }
    ]


def test_path_unit_state_restore_failure_names_the_unit_and_verb(monkeypatch) -> None:
    def completed(argv, **kwargs):
        code = 1 if argv[:2] == ["systemctl", "restart"] else 0
        return subprocess.CompletedProcess(argv, code, stdout="", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)

    with pytest.raises(
        deploy.ControlPlaneDeployError,
        match="deploy_path_unit_state_restore_failed:"
        "blueprint-task-evaluation-launch-dispatcher.path:restart",
    ):
        deploy._restore_installed_path_units(
            [{"unit": "blueprint-task-evaluation-launch-dispatcher.path"}],
            before={
                "blueprint-task-evaluation-launch-dispatcher.path": {
                    "enabled": "enabled",
                    "state": "active",
                }
            },
            arm_path_units=False,
        )


def test_missing_fresh_path_is_already_restored_when_disable_and_stop_fail(
    monkeypatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        if argv[:2] in (["systemctl", "disable"], ["systemctl", "stop"]):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="not found")
        stdout = "not-found\n" if argv[:2] == ["systemctl", "is-enabled"] else "inactive\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    unit = "blueprint-task-evaluation-policy-canary-dispatcher.path"

    restored = deploy._restore_installed_path_units(
        [{"unit": unit}], before={}, arm_path_units=False
    )

    assert restored[0]["after"] == {"enabled": "disabled", "state": "inactive"}
    assert restored[0]["operator_freeze_preserved"] is True
    assert calls[:4] == [
        ("systemctl", "disable", unit),
        ("systemctl", "is-enabled", unit),
        ("systemctl", "is-active", unit),
        ("systemctl", "stop", unit),
    ]


def test_a_watcher_that_is_not_waiting_after_requested_arm_blocks_the_deploy(
    monkeypatch,
) -> None:
    def completed(argv, **kwargs):
        stdout = ""
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = "enabled\n"
        if argv[:2] == ["systemctl", "is-active"]:
            stdout = "failed\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)

    with pytest.raises(
        deploy.ControlPlaneDeployError,
        match="deploy_path_unit_active_state_mismatch:"
        "blueprint-task-evaluation-launch-dispatcher.path:failed:active",
    ):
        deploy._restore_installed_path_units(
            [{"unit": "blueprint-task-evaluation-launch-dispatcher.path"}],
            before={},
            arm_path_units=True,
        )


def test_path_unit_state_restore_preserves_an_enabled_operator_freeze(
    monkeypatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        stdout = ""
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = "enabled\n"
        if argv[:2] == ["systemctl", "is-active"]:
            stdout = "inactive\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    unit = "blueprint-task-evaluation-launch-dispatcher.path"
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}],
        before={unit: {"enabled": "enabled", "state": "inactive"}},
        arm_path_units=False,
    )

    assert calls == [
        ("systemctl", "enable", unit),
        ("systemctl", "stop", unit),
        ("systemctl", "is-enabled", unit),
        ("systemctl", "is-active", unit),
    ]
    assert restored[0]["after"] == {"enabled": "enabled", "state": "inactive"}
    assert restored[0]["operator_freeze_preserved"] is True


def test_fresh_path_unit_stays_disabled_until_explicit_arm(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        stdout = ""
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = "disabled\n"
        if argv[:2] == ["systemctl", "is-active"]:
            stdout = "inactive\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    unit = "blueprint-task-evaluation-launch-dispatcher.path"
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}], before={}, arm_path_units=False
    )

    assert calls[:2] == [
        ("systemctl", "disable", unit),
        ("systemctl", "stop", unit),
    ]
    assert restored[0]["before"] == {"enabled": "disabled", "state": "inactive"}
    assert restored[0]["operator_freeze_preserved"] is True


def test_no_spend_preparation_watcher_arms_without_paid_dispatcher(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []
    enabled: dict[str, str] = {
        "blueprint-task-evaluation-launch-dispatcher.path": "disabled",
        "blueprint-task-evaluation-launch-preparation.path": "enabled",
    }
    active: dict[str, str] = {
        "blueprint-task-evaluation-launch-dispatcher.path": "inactive",
        "blueprint-task-evaluation-launch-preparation.path": "active",
    }

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        unit = argv[-1]
        stdout = ""
        if argv[:2] == ["systemctl", "is-enabled"]:
            stdout = enabled[unit] + "\n"
        elif argv[:2] == ["systemctl", "is-active"]:
            stdout = active[unit] + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    paid = "blueprint-task-evaluation-launch-dispatcher.path"
    preparation = "blueprint-task-evaluation-launch-preparation.path"
    restored = deploy._restore_installed_path_units(
        [{"unit": paid}, {"unit": preparation}],
        before={},
        arm_path_units=False,
        always_arm_units=(preparation,),
    )

    assert calls[:2] == [
        ("systemctl", "disable", paid),
        ("systemctl", "stop", paid),
    ]
    assert calls[4:6] == [
        ("systemctl", "enable", preparation),
        ("systemctl", "restart", preparation),
    ]
    assert restored == [
        {
            "unit": paid,
            "before": {"enabled": "disabled", "state": "inactive"},
            "requested_intent": "preserve",
            "after": {"enabled": "disabled", "state": "inactive"},
            "operator_freeze_preserved": True,
        },
        {
            "unit": preparation,
            "before": {"enabled": "disabled", "state": "inactive"},
            "requested_intent": "arm_no_spend",
            "after": {"enabled": "enabled", "state": "active"},
            "operator_freeze_preserved": False,
        },
    ]


def test_active_watcher_is_quiesced_before_release_surfaces_move(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        stdout = "inactive\n" if argv[1] == "is-active" else "enabled\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    unit = "blueprint-task-evaluation-launch-dispatcher.path"
    result = deploy._quiesce_active_path_units(
        {unit: {"enabled": "enabled", "state": "active"}}
    )

    assert calls == [
        ("systemctl", "stop", unit),
        ("systemctl", "is-enabled", unit),
        ("systemctl", "is-active", unit),
    ]
    assert result == [{"unit": unit, "state": "inactive"}]


def test_the_deploy_holds_the_lock_for_its_whole_duration(tmp_path: Path) -> None:
    """Not a check-then-deploy: a launch can start between the two.

    That is not hypothetical. On 2026-08-13 the check passed and the parallel
    lane acquired the lock 20 seconds later, mid-deploy.
    """

    import fcntl

    lock = _lock(tmp_path)
    observed: list[bool] = []

    with deploy._holding_paid_launch_locks([str(lock)]):
        # A launch trying to start now must be refused, which is what the
        # adapter's own non-blocking flock does.
        with lock.open("r", encoding="utf-8") as probe:
            try:
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                observed.append(True)
                fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                observed.append(False)

    assert observed == [False], "a launch could start while the deploy held the lock"

    # And released afterwards, or the next launch could never start.
    with lock.open("r", encoding="utf-8") as probe:
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)


def test_a_lock_held_by_a_launch_refuses_the_deploy_by_name(tmp_path: Path) -> None:
    import fcntl

    lock = _lock(tmp_path)
    with lock.open("r", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(deploy.ControlPlaneDeployError) as excinfo:
            with deploy._holding_paid_launch_locks([str(lock)]):
                pass
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # Names the run, not the file.
    assert str(excinfo.value).startswith("deploy_refused_paid_launch_in_flight:")
    assert "vast_provider_run" in str(excinfo.value)


def test_an_absent_lock_is_not_created_by_the_deploy(tmp_path: Path) -> None:
    """The adapter creates it as the service account at 0600.

    A deploy running as root that created it first would leave a file the
    service can never open again, taking every paid lane down.
    """

    absent = tmp_path / "never-launched" / "vast_paid_launch.lock"

    with deploy._holding_paid_launch_locks([str(absent)]):
        pass

    assert not absent.exists()
    assert not absent.parent.exists()


def test_the_deploy_does_not_move_a_surface_while_refusing(tmp_path: Path, monkeypatch) -> None:
    """A launch caught taking its slot holds the gate; the deploy refuses, moving nothing."""
    import fcntl

    from blueprint_pipeline.vast_provider_adapter import vast_launch_gate_path

    real_gate = deploy._holding_paid_launch_gate
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "a" * 40)
    monkeypatch.setattr(deploy, "_holding_paid_launch_gate", real_gate)
    moved: list[str] = []
    monkeypatch.setattr(
        deploy, "_move_source_checkout", lambda repo, commit: moved.append(commit)
    )
    live_steps = (
        "_install_release_provenance", "_prepare_scene_retirement_runtime",
        "_synchronize_shared_control_plane_dependencies", "_install_scene_configuration_environment",
    )
    for name in live_steps:
        monkeypatch.setattr(deploy, name, lambda *_a, _name=name, **_k: moved.append(_name))
    monkeypatch.setattr(deploy, "PAID_LAUNCH_GATE_WAIT_SECONDS", 0)
    lock = _lock(tmp_path)
    gate = vast_launch_gate_path(lock)
    gate.touch()

    with gate.open("r", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_refused_paid_launch_gate_busy"):
            deploy.deploy_control_plane_commit(**{**arguments, "paid_launch_locks": (str(lock),)})
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # Nothing a launch reads moved: not the provenance, interpreter, runtime,
    # environment, source or release link.
    assert moved == []


def test_runtime_identity_drop_in_is_atomic_and_contains_no_credentials(
    tmp_path: Path,
) -> None:
    drop_in = tmp_path / "intake.service.d" / "90-deploy-identity.conf"

    receipt = deploy._install_intake_runtime_identity_drop_in(
        drop_in,
        source_repo=tmp_path / "repo",
        source_commit="b" * 40,
    )

    content = drop_in.read_text(encoding="utf-8")
    identity_env = drop_in.with_suffix(".env")
    env_content = identity_env.read_text(encoding="utf-8")
    assert content == (
        "# Managed by scripts/deploy_control_plane_commit.py.\n"
        "# Loaded after the base unit credential EnvironmentFile.\n"
        "[Service]\n"
        f"EnvironmentFile={identity_env}\n"
        "TimeoutStartSec=300s\n"
    )
    assert f"BLUEPRINT_SOURCE_COMMIT={'b' * 40}" in env_content
    assert f"BLUEPRINT_PIPELINE_REPO={tmp_path / 'repo'}" in env_content
    assert f"BLUEPRINT_PIPELINE_PYTHON={Path(sys.executable).absolute()}" in env_content
    assert f"PYTHONPATH={tmp_path / 'repo' / 'src'}" in env_content
    # Environment= loses to the base unit's EnvironmentFile= regardless of
    # drop-in order.  The regression is specifically that this must be a later
    # EnvironmentFile, not merely a later Environment directive.
    assert "\nEnvironment=" not in content
    assert "TOKEN" not in content + env_content
    assert "SECRET" not in content + env_content
    assert drop_in.stat().st_mode & 0o777 == 0o644
    assert identity_env.stat().st_mode & 0o777 == 0o644
    assert receipt["identity_environment_file"] == str(identity_env)
    assert receipt["pythonpath"] == str(tmp_path / "repo" / "src")
    assert receipt["timeout_start_seconds"] == 300
    assert receipt["credential_environment_file_opened"] is False
    assert receipt["credential_values_recorded"] is False


def test_intake_version_probe_rejects_a_stale_running_process(monkeypatch) -> None:
    monkeypatch.setattr(
        deploy.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            json.dumps(
                {"commit_proven": True, "source_commit": "stale-runtime"}
            ).encode("utf-8")
        ),
    )

    with pytest.raises(
        deploy.ControlPlaneDeployError,
        match="deploy_intake_runtime_commit_mismatch:stale-runtime",
    ):
        deploy._verify_intake_runtime(
            "http://127.0.0.1:8765/api/live-pipeline/version",
            expected_commit="c" * 40,
        )


def test_intake_version_probe_is_loopback_only() -> None:
    with pytest.raises(
        deploy.ControlPlaneDeployError,
        match="deploy_intake_version_url_not_loopback_http",
    ):
        deploy._verify_intake_runtime(
            "https://production.example/api/live-pipeline/version",
            expected_commit="c" * 40,
        )


def test_intake_version_probe_retries_while_the_restarted_server_binds(
    monkeypatch,
) -> None:
    calls = 0

    def delayed_server(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("not listening yet")
        return io.BytesIO(
            json.dumps(
                {"commit_proven": True, "source_commit": "c" * 40}
            ).encode("utf-8")
        )

    monkeypatch.setattr(deploy.urllib.request, "urlopen", delayed_server)

    result = deploy._verify_intake_runtime(
        "http://127.0.0.1:8765/api/live-pipeline/version",
        expected_commit="c" * 40,
        attempts=2,
        retry_delay_seconds=0,
    )

    assert calls == 2
    assert result["source_commit"] == "c" * 40


def test_deploy_holds_paid_slot_through_restart_and_runtime_probe(
    tmp_path: Path, monkeypatch
) -> None:
    """A second launch cannot enter during the newly added runtime checks."""

    import fcntl

    commit = "d" * 40
    source = tmp_path / "source"
    source.mkdir()
    active = tmp_path / "active"
    release = tmp_path / "release"
    release.mkdir()
    active.symlink_to(release, target_is_directory=True)
    lock = _lock(tmp_path)
    observed: list[str] = []

    # The agent worker's retirement reads and changes systemd; covered by its own tests.
    monkeypatch.setattr(deploy, "_retire_agent_execution", lambda **_kwargs: {"status": "test_host_step_stub"})
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *args: None)
    monkeypatch.setattr(deploy, "_check_candidate_runtime_guard", lambda **_kwargs: {"status": "ready"})
    monkeypatch.setattr(
        deploy,
        "stage_task_evaluation_control_plane_release",
        lambda **kwargs: {
            "source_commit": commit,
            "release_path": str(release),
            "created_release_checkout": True,
        },
    )
    monkeypatch.setattr(deploy, "_surface_commit", lambda *args, **kwargs: commit)
    monkeypatch.setattr(
        deploy,
        "_install_intake_runtime_identity_drop_in",
        lambda *args, **kwargs: {"source_commit": commit},
    )
    monkeypatch.setattr(
        deploy,
        "_install_release_systemd_units",
        lambda **kwargs: [
            {"unit": "blueprint-task-evaluation-launch-dispatcher.service"},
            {"unit": "blueprint-task-evaluation-launch-dispatcher.path"},
        ],
    )
    monkeypatch.setattr(
        deploy,
        "_install_scene_object_discovery_runtime_directories",
        lambda: [{"path": "/runtime/scene-object-discoveries"}],
    )
    monkeypatch.setattr(
        deploy,
        "_install_episode_compilation_runtime_directories",
        lambda: [{"path": "/runtime/episode-compilations/pending"}],
    )
    monkeypatch.setattr(
        deploy,
        "_install_configured_controls_runtime_prerequisites",
        lambda: {"plan_root": "/etc/blueprint/configured-controls"},
    )
    monkeypatch.setattr(
        deploy,
        "validate_splat_render_prerequisites",
        lambda **kwargs: {
            "entrypoints": {
                "node": "/runtime/node",
                "browser_root": "/runtime/browser",
                "browser": "/runtime/browser/chrome",
                "node_modules": "/runtime/node_modules",
            }
        },
    )
    monkeypatch.setattr(
        deploy,
        "_provision_scene_configuration_from_release",
        lambda **kwargs: {
            "status": "ready",
            "environment": {
                "BLUEPRINT_TASK_EVALUATION_SPLAT_RENDER_RUNTIME_ROOT": "/runtime/splat",
                "BLUEPRINT_TASK_EVALUATION_SCENE_CONFIGURATION_TOOLCHAIN_ROOT": "/runtime/toolchain",
                "BLUEPRINT_TASK_EVALUATION_LAUNCH_ACTIVATION_RELEASE_WINDOW_PREFIX": "s3://blueprint-production-inputs/coordinator-release-windows/",
                "BLUEPRINT_TASK_EVALUATION_LAUNCH_ACTIVATION_DESTINATION_PREFIX": "s3://blueprint-production-inputs/task-evaluation-activations",
                "BLUEPRINT_ARTISAN_AUTHORING_MAX_COST_USD": "12",
            },
        },
    )
    monkeypatch.setattr(
        deploy,
        "provision_production_cad_skill_sources",
        lambda _root: {
            "status": "ready",
            "sources": [
                {"id": "text-to-cad", "path": "/runtime/text-to-cad"},
                {"id": "multi-agent-cad", "path": "/runtime/Multi-Agent-CAD"},
            ],
        },
    )
    disk_runtime_receipt = {
        "status": "ready",
        "account": "blueprint",
        "repaired_paths": [str(tmp_path / "disk-reservations/.lock")],
    }

    reserve_calls: list[dict] = []
    observed_bytes: list[int] = []

    released: list[str] = []

    class Reservation:
        def receipt(self):
            return {"reservation_token": "deploy-test"}

        def observe(self, _bytes):
            observed_bytes.append(_bytes)

        def release(self, *, outcome="completed"):
            released.append(outcome)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

    monkeypatch.setattr(
        deploy,
        "_install_disk_reservation_runtime_prerequisites",
        lambda root: disk_runtime_receipt,
    )
    monkeypatch.setattr(
        deploy,
        "reserve_control_plane_disk",
        lambda *args, **kwargs: reserve_calls.append(kwargs) or Reservation(),
    )
    storage_pins_receipt = {
        "status": "ready",
        "path": "/var/lib/blueprint/pipeline-control-plane/storage-pins",
    }
    monkeypatch.setattr(
        deploy,
        "_install_storage_pins_runtime_root",
        lambda: storage_pins_receipt,
    )

    def assert_lock_held(stage: str):
        with lock.open("r", encoding="utf-8") as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        observed.append(stage)

    def assert_lock_free(stage: str):
        with lock.open("r", encoding="utf-8") as probe:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        observed.append(stage)

    # Intake's capture-transfer runtime is prepared with the build, before the
    # pause: launches stay open while it runs, and nothing they read moves.
    monkeypatch.setattr(deploy, "_prepare_capture_transfer_from_source",
        lambda *_args: (assert_lock_free("capture_prerequisites_launches_open") or None))
    monkeypatch.setattr(
        deploy, "_prepare_scene_retirement_runtime",
        lambda **_kwargs: (assert_lock_held("scene_retirement_runtime_prepare") or {
            "status": "test_host_step_stub", "authority_issued": False, "cleanup_enabled": False,
        }),
    )
    monkeypatch.setattr(deploy, "_install_scene_retirement_stores",
        lambda: (assert_lock_held("scene_retirement_disabled_stores") or {
            "status": "test_host_step_stub", "authority_issued": False, "cleanup_enabled": False}))
    monkeypatch.setattr(deploy, "_synchronize_shared_control_plane_dependencies",
        lambda **_kwargs: (assert_lock_held("shared_runtime_dependencies") or {"status": "test_host_step_stub"}))
    monkeypatch.setattr(
        deploy,
        "_restart_units",
        lambda units: (assert_lock_held("restart") or [{"unit": units[0]}]),
    )
    monkeypatch.setattr(
        deploy,
        "_verify_intake_runtime",
        lambda *args, **kwargs: (
            assert_lock_held("runtime_probe")
            or {"commit_proven": True, "source_commit": commit}
        ),
    )
    monkeypatch.setattr(
        deploy,
        "_installed_path_unit_states",
        lambda installed: {
            "blueprint-task-evaluation-launch-dispatcher.path": {
                "enabled": "enabled",
                "state": "active",
            }
        },
    )
    monkeypatch.setattr(
        deploy,
        "_quiesce_active_path_units",
        lambda before: (
            assert_lock_held("path_quiesce")
            or [
                {
                    "unit": "blueprint-task-evaluation-launch-dispatcher.path",
                    "state": "inactive",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        deploy,
        "_restore_installed_path_units",
        lambda installed, **kwargs: (
            assert_lock_held("path_activation")
            or [
                {
                    "unit": entry["unit"],
                    "before": {"enabled": "enabled", "state": "active"},
                    "requested_intent": "preserve",
                    "after": {"enabled": "enabled", "state": "active"},
                    "operator_freeze_preserved": False,
                }
                for entry in installed
                if str(entry["unit"]).endswith(".path")
            ]
        ),
    )

    receipt = deploy.deploy_control_plane_commit(
        source_repo=source,
        source_commit=commit,
        release_root=tmp_path / "releases",
        state_root=tmp_path / "state",
        active_link=active,
        release_provenance=_provenance(tmp_path, commit),
        paid_launch_locks=(str(lock),),
        intake_runtime_drop_in=tmp_path / "drop-in",
        scene_configuration_environment_file=tmp_path / "scene-runtime.env",
        scene_configuration_runtime_root=tmp_path / "system-runtimes",
        scene_preparation_bootstrap_file=tmp_path / "absent-bootstrap.json",
        controls_autoprovision_bootstrap_file=tmp_path / "absent-controls-bootstrap.json",
        disk_reservation_root=tmp_path / "disk-reservations",
    )

    assert observed == [
        "capture_prerequisites_launches_open",
        "path_quiesce",
        "scene_retirement_runtime_prepare",
        "shared_runtime_dependencies",
        "scene_retirement_disabled_stores",
        "restart",
        "runtime_probe",
        "path_activation",
    ]
    assert receipt["intake_runtime"]["source_commit"] == commit
    assert receipt["disk_reservation_runtime"] == disk_runtime_receipt
    assert receipt["disk_reservation"] == {"reservation_token": "deploy-test"}
    # The source is not a git checkout here, so the estimate falls back to the
    # role's footprint; the staged release checkout is what the deploy observed.
    assert receipt["disk_reservation_estimate"]["basis"] == "declared_default"
    assert reserve_calls[0]["expected_bytes"] == receipt["disk_reservation_estimate"]["bytes"]
    assert reserve_calls[0]["workload"] == "control_plane_release"
    # No toolchain is published for this commit, so its rebuild under the
    # temporary directory is admitted too, and freed once provisioning ends.
    staging = receipt["disk_reservation_estimate"]["scene_configuration_staging"]
    assert staging["basis"] == "declared_default"
    assert reserve_calls[1]["workload"] == "scene_configuration_staging"
    assert reserve_calls[1]["expected_bytes"] == deploy.SCENE_CONFIGURATION_STAGING_DECLARED_BYTES
    assert released == ["completed"]
    assert len(observed_bytes) == 1 and observed_bytes[0] > 0
    assert receipt["storage_pins_runtime"] == storage_pins_receipt
    assert receipt["restarted_units"][0]["unit"] == deploy.DEFAULT_RESTART_UNITS[0]
    assert receipt["installed_systemd_units"][0]["unit"] == (
        "blueprint-task-evaluation-launch-dispatcher.service"
    )
    assert receipt["episode_compilation_runtime_directories"] == [
        {"path": "/runtime/episode-compilations/pending"}
    ]
    assert receipt["configured_controls_runtime"] == {
        "plan_root": "/etc/blueprint/configured-controls"
    }
    assert "configured_controls_autostart_registry" not in receipt
    assert receipt["activated_path_units"] == [
        {
            "unit": "blueprint-task-evaluation-launch-dispatcher.path",
            "enabled": "enabled",
            "state": "active",
        }
    ]
    assert receipt["release_provenance"]["git_sha"] == commit
    assert Path(receipt["release_provenance"]["path"]).stat().st_mode & 0o777 == 0o440
    assert receipt["release_retirement"]["status"] == "not_requested"
    assert receipt["release_retirement"]["retired_bytes"] == 0
    assert not (tmp_path / "state/release-retention/latest-deploy-retirement.json").exists()


def test_disk_reservation_runtime_repairs_root_owned_ledger_and_reports_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "disk-reservations"
    root.mkdir(mode=0o755)
    lock = root / ".lock"
    lock.write_bytes(b"")
    lock.chmod(0o644)
    blueprint_gid = 2401
    ownership = {
        str(root): (0, 0),
        str(lock): (0, 0),
    }
    chowns: list[tuple[str, int, int]] = []

    def chown(path: Path, uid: int, gid: int) -> None:
        chowns.append((str(path), uid, gid))
        ownership[str(path)] = (uid, gid)

    def stat_reader(path: Path) -> SimpleNamespace:
        metadata = path.stat()
        # Inodes the installer creates itself start root:root, as on the host.
        uid, gid = ownership.get(str(path), (0, 0))
        return SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=metadata.st_mode)

    monkeypatch.setattr(
        deploy,
        "_service_account_ids",
        lambda account: (3101, blueprint_gid) if account == "blueprint" else None,
    )

    receipt = deploy._install_disk_reservation_runtime_prerequisites(
        root,
        chown=chown,
        stat_reader=stat_reader,
    )

    history = root / "history"
    assert chowns == [
        (str(root), 0, blueprint_gid),
        (str(lock), 0, blueprint_gid),
        (str(history), 0, blueprint_gid),
    ]
    assert root.stat().st_mode & 0o7777 == 0o2770
    assert lock.stat().st_mode & 0o777 == 0o660
    assert receipt == {
        "status": "ready",
        "account": "blueprint",
        "repaired_paths": [str(root), str(lock), str(history)],
        "installed": [
            {
                "kind": "directory",
                "path": str(root),
                "owner": "root",
                "group": "blueprint",
                "owner_uid": 0,
                "owner_gid": blueprint_gid,
                "mode": "2770",
            },
            {
                "kind": "lock",
                "path": str(lock),
                "owner": "root",
                "group": "blueprint",
                "owner_uid": 0,
                "owner_gid": blueprint_gid,
                "mode": "0660",
            },
            {
                "kind": "history_directory",
                "path": str(history),
                "owner": "root",
                "group": "blueprint",
                "owner_uid": 0,
                "owner_gid": blueprint_gid,
                "mode": "2770",
            },
        ],
    }

    repeated = deploy._install_disk_reservation_runtime_prerequisites(
        root,
        chown=chown,
        stat_reader=stat_reader,
    )
    assert repeated["repaired_paths"] == []
    assert len(chowns) == 3


def test_deploy_installs_the_footprint_history_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root (deploy) and the runtime account both append footprint samples, so the
    history directory is installed and verified like the ledger itself."""

    root = tmp_path / "disk-reservations"
    history = root / "history"
    history.mkdir(parents=True, mode=0o700)
    ownership: dict[str, tuple[int, int]] = {}
    chowns: list[tuple[str, int, int]] = []

    def chown(path: Path, uid: int, gid: int) -> None:
        chowns.append((str(path), uid, gid))
        ownership[str(path)] = (uid, gid)

    def stat_reader(path: Path) -> SimpleNamespace:
        uid, gid = ownership.get(str(path), (0, 0))
        return SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=path.stat().st_mode)

    monkeypatch.setattr(deploy, "_service_account_ids", lambda account: (3101, 2401))

    receipt = deploy._install_disk_reservation_runtime_prerequisites(
        root, chown=chown, stat_reader=stat_reader
    )

    assert history.stat().st_mode & 0o7777 == 0o2770
    assert (str(history), 0, 2401) in chowns and str(history) in receipt["repaired_paths"]
    assert receipt["installed"][-1] == {
        "kind": "history_directory", "path": str(history), "owner": "root", "group": "blueprint",
        "owner_uid": 0, "owner_gid": 2401, "mode": "2770",
    }
    history.rmdir()
    history.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(deploy.ControlPlaneDeployError) as refused:
        deploy._install_disk_reservation_runtime_prerequisites(root, chown=chown, stat_reader=stat_reader)
    assert str(refused.value) == "deploy_disk_reservation_runtime_symlink:history"


def test_disk_ledger_refusals_name_the_item_never_its_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal is a typed code: it names the ledger item, not where it lives."""

    monkeypatch.setattr(deploy, "_service_account_ids", lambda account: (3101, 2401))

    def installed_as(chown, stat_reader, *, root: Path) -> str:
        with pytest.raises(deploy.ControlPlaneDeployError) as refused:
            deploy._install_disk_reservation_runtime_prerequisites(
                root, chown=chown, stat_reader=stat_reader
            )
        assert str(tmp_path) not in str(refused.value)
        return str(refused.value)

    def root_owned(path: Path) -> SimpleNamespace:
        return SimpleNamespace(st_uid=0, st_gid=0, st_mode=path.stat().st_mode)

    symlinked = tmp_path / "symlinked-lock"
    symlinked.mkdir()
    (symlinked / ".lock").symlink_to(tmp_path / "elsewhere")
    assert installed_as(lambda *_a: None, root_owned, root=symlinked) == (
        "deploy_disk_reservation_runtime_symlink:lock"
    )
    # The group repair does not take: the readback names the first item it checks.
    assert installed_as(lambda *_a: None, root_owned, root=tmp_path / "unrepaired") == (
        "deploy_disk_reservation_runtime_readback_mismatch:directory"
    )

    def refuse_history(path: Path, _uid: int, _gid: int) -> None:
        if path.name == "history":
            raise PermissionError(1, "Operation not permitted", str(path))

    assert installed_as(refuse_history, root_owned, root=tmp_path / "unwritable") == (
        "deploy_disk_reservation_runtime_install_failed:history"
    )


def test_a_redeploy_that_creates_nothing_records_no_release_footprint(tmp_path: Path) -> None:
    commit = "a" * 40
    runtime_root = tmp_path / "system-runtimes"
    (runtime_root / "splat-render" / commit).mkdir(parents=True)  # an earlier deploy's tree
    release = tmp_path / "release"
    release.mkdir()
    (release / "module.py").write_bytes(b"m" * 4096)
    before = deploy._release_runtime_trees(runtime_root, commit)

    def created(checkout: bool):
        return deploy._created_release_usage(
            created_release_checkout=checkout, release_path=release, runtime_root=runtime_root,
            commit=commit, runtime_trees_before=before)

    # Nothing new on disk: no sample, rather than a zero that drags the p95 down.
    assert created(False) is None
    tree = runtime_root / "scene-configuration" / commit
    tree.mkdir(parents=True)
    (tree / "toolchain.bin").write_bytes(b"t" * 4096)
    assert created(False).allocated_bytes >= 4096
    assert created(True).allocated_bytes >= created(False).allocated_bytes + 4096


def test_unreadable_created_release_is_an_incomplete_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blueprint_pipeline.control_plane_disk_usage import TreeUsage

    release = tmp_path / "release"
    release.mkdir()
    monkeypatch.setattr(
        deploy, "tree_usage",
        lambda _path: TreeUsage(allocated_bytes=4096, unreadable=1),
    )
    usage = deploy._created_release_usage(
        created_release_checkout=True, release_path=release,
        runtime_root=tmp_path / "runtime", commit="a" * 40,
        runtime_trees_before=set(),
    )
    assert usage is not None and usage.unreadable == 1
    observed = []
    reservation = SimpleNamespace(observe=observed.append, measurement_incomplete=False)
    deploy._observe_created_release_usage(reservation, usage)
    assert observed == [4096]
    assert reservation.measurement_incomplete is True


def _git_repo_with_commit(tmp_path: Path) -> Path:
    source = tmp_path / "estimate-source"
    (source / "nested").mkdir(parents=True)
    (source / "module.py").write_bytes(b"x" * 10_000)
    (source / "nested" / "data.json").write_bytes(b"{}\n")
    for argv in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "add", "-A"],
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", "commit", "-q", "-m", "fixture"],
    ):
        subprocess.run(argv, cwd=source, check=True, capture_output=True)
    return source


def _head(source: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_deploy_reserves_a_git_tree_estimate_not_a_flat_two_gib(tmp_path: Path) -> None:
    source = _git_repo_with_commit(tmp_path)
    estimate = deploy._release_footprint_estimate(source, _head(source))
    assert estimate["basis"] == "git_tree_estimate"
    assert estimate["bytes"] >= estimate["tree_bytes"]
    assert estimate["bytes"] < 2 * 1024**3
    assert (estimate["tree_bytes"], estimate["file_count"]) == (10_003, 2)
    # Blob bytes plus a quarter for block rounding, a block per file, and 256 MiB
    # for the index and the runtime trees staged beside the release.
    assert estimate["bytes"] == -(-10_003 * 5 // 4) + 2 * 4096 + 256 * 1024**2


def test_release_estimate_falls_back_to_the_role_footprint_without_a_git_tree(
    tmp_path: Path,
) -> None:
    estimate = deploy._release_footprint_estimate(
        tmp_path / "not-a-checkout", "a" * 40, reservation_root=tmp_path / "ledger"
    )
    assert estimate["basis"] == "declared_default"
    assert estimate["bytes"] == 2 * 1024**3
    assert estimate["tree_bytes"] is None and estimate["file_count"] is None


def _published_toolchain(runtimes: Path, commit: str, sizes: list[int], *, mtime: float) -> None:
    root = runtimes / "scene-configuration" / commit
    root.mkdir(parents=True)
    manifest = root / deploy.SCENE_CONFIGURATION_TOOLCHAIN_MANIFEST
    manifest.write_text(json.dumps({"files": [{"size_bytes": size} for size in sizes]}))
    os.utime(manifest, (mtime, mtime))


def test_staging_estimate_is_the_newest_published_toolchain(tmp_path: Path) -> None:
    import math
    import tempfile

    runtimes = tmp_path / "system-runtimes"
    _published_toolchain(runtimes, "a" * 40, [1, 2], mtime=1_000)
    _published_toolchain(runtimes, "b" * 40, [6_000, 4_000], mtime=2_000)
    estimate = deploy._scene_configuration_staging_estimate(runtimes, "c" * 40)
    assert estimate == {
        "bytes": math.ceil(10_000 * deploy.SCENE_CONFIGURATION_STAGING_HEADROOM) + 2 * 4096,
        "basis": "published_toolchain:" + "b" * 40,
        "file_count": 2,
        "target_root": tempfile.gettempdir(),
    }
    # A published commit's toolchain is reused, so nothing is staged for it.
    assert deploy._scene_configuration_staging_estimate(runtimes, "b" * 40) is None


def test_staging_estimate_declares_a_full_build_without_a_toolchain(tmp_path: Path) -> None:
    estimate = deploy._scene_configuration_staging_estimate(tmp_path / "absent", "c" * 40)
    assert estimate["basis"] == "declared_default"
    assert estimate["bytes"] == deploy.SCENE_CONFIGURATION_STAGING_DECLARED_BYTES


def test_deploy_refuses_before_staging_a_toolchain_the_disk_cannot_hold(tmp_path, monkeypatch) -> None:
    """2026-10-23: a 10.4 GB provision copy started with 11.7 GB free on root."""

    commit = "d" * 40
    arguments = _stub_host_deploy(monkeypatch, tmp_path, commit)
    arguments["disk_reservation_root"] = tmp_path / "disk-reservations"
    _published_toolchain(arguments["scene_configuration_runtime_root"], "a" * 40, [10_000], mtime=1_000)
    monkeypatch.setattr(deploy, "_install_disk_reservation_runtime_prerequisites", lambda _root: {})
    monkeypatch.setattr(deploy, "_release_footprint_estimate", lambda *_args, **_kwargs: {
        "bytes": 4096, "basis": "test_estimate",
    })
    monkeypatch.setattr(deploy, "_provision_scene_configuration_from_release",
                        lambda **_kwargs: pytest.fail("staged without admission"))
    calls: list[tuple[str, int]] = []
    released: list[tuple[str, str]] = []

    class Reservation:
        def __init__(self, workload: str) -> None:
            self.workload = workload

        def release(self, *, outcome="completed"):
            released.append((self.workload, outcome))

    def reserve(role, **kwargs):
        assert role == "control_plane_deploy"
        calls.append((kwargs["workload"], kwargs["expected_bytes"]))
        if kwargs["workload"] == "scene_configuration_staging":
            raise deploy.ControlPlaneDiskBudgetError("insufficient_headroom")
        return Reservation(kwargs["workload"])

    monkeypatch.setattr(deploy, "reserve_control_plane_disk", reserve)
    # A stopped deploy's scratch from hours ago is reclaimed before admission.
    old = time.time() - 7 * 3600
    dead = [Path(tempfile.gettempdir()) / "scene-configuration-components-dead",
            arguments["scene_configuration_runtime_root"] / "scene-configuration" / f".{'e' * 40}.8ouxnrg0"]
    for path in dead:
        path.mkdir(parents=True)
        os.utime(path, (old, old))
    with pytest.raises(deploy.ControlPlaneDeployError,
                       match="deploy_disk_budget_exceeded:insufficient_headroom"):
        deploy.deploy_control_plane_commit(**arguments)
    assert not any(path.exists() for path in dead)
    staged = deploy._scene_configuration_staging_estimate(arguments["scene_configuration_runtime_root"], commit)
    assert calls == [("control_plane_release", 4096), ("scene_configuration_staging", staged["bytes"])]
    # The release's own reservation does not outlive the refusal.
    assert released == [("control_plane_release", "blocked")]


def test_storage_pins_runtime_repairs_root_owned_directory_and_reports_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "storage-pins"
    root.mkdir(mode=0o700)
    blueprint_uid = 3101
    blueprint_gid = 3102
    ownership = {str(root): (0, 0)}
    chowns: list[tuple[str, int, int]] = []

    def chown(path: Path, uid: int, gid: int) -> None:
        chowns.append((str(path), uid, gid))
        ownership[str(path)] = (uid, gid)

    def stat_reader(path: Path) -> SimpleNamespace:
        metadata = path.stat()
        uid, gid = ownership[str(path)]
        return SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=metadata.st_mode)

    monkeypatch.setattr(
        deploy,
        "_service_account_ids",
        lambda account: (
            (blueprint_uid, blueprint_gid) if account == "blueprint" else None
        ),
    )

    receipt = deploy._install_storage_pins_runtime_root(
        pins_root=root,
        chown=chown,
        stat_reader=stat_reader,
    )

    assert chowns == [(str(root), blueprint_uid, blueprint_gid)]
    assert root.stat().st_mode & 0o777 == 0o750
    assert receipt == {
        "status": "ready",
        "path": str(root),
        "account": "blueprint",
        "owner_uid": blueprint_uid,
        "owner_gid": blueprint_gid,
        "mode": "0750",
        "repaired": True,
    }

    repeated = deploy._install_storage_pins_runtime_root(
        pins_root=root,
        chown=chown,
        stat_reader=stat_reader,
    )
    assert repeated["repaired"] is False
    assert len(chowns) == 1


def test_episode_compilation_directory_retry_skips_correct_privileged_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "episode-compilations"
    directories = (root, *(root / state for state in ("pending", "processing", "completed", "blocked")))
    for path in directories:
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o750)
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (os.getuid(), os.getgid())
    )

    def unexpected_mutation(*_args, **_kwargs):
        raise AssertionError("already-correct directory must not be mutated")

    monkeypatch.setattr(deploy.os, "chown", unexpected_mutation)
    monkeypatch.setattr(Path, "chmod", unexpected_mutation)

    receipts = deploy._install_episode_compilation_runtime_directories(
        directories=tuple(str(path) for path in directories), account="test-service"
    )

    assert [row["path"] for row in receipts] == [str(path) for path in directories]
    assert all(row["mode"] == "0750" for row in receipts)


def test_deploy_restores_dispatcher_access_to_old_gc_stranded_queue(tmp_path, monkeypatch):
    queue = "/var/lib/blueprint/pipeline-control-plane/task-evaluation-policy-canary-dispatches"
    expected = {queue, *(f"{queue}/{state}" for state in
        ("pending", "processing", "completed", "blocked", "stranded"))}
    assert expected <= set(deploy.DEFAULT_EPISODE_COMPILATION_RUNTIME_DIRECTORIES)
    stranded = tmp_path / "stranded"
    stranded.mkdir(mode=0o700)
    envelope = stranded / "retained.json"
    envelope.write_bytes(b"immutable queue envelope")
    envelope.chmod(0o440)
    monkeypatch.setattr(deploy, "_service_account_ids", lambda _: (os.getuid(), os.getgid()))
    deploy._install_episode_compilation_runtime_directories(directories=(str(stranded),))
    assert stranded.stat().st_mode & 0o777 == 0o750
    assert envelope.read_bytes() == b"immutable queue envelope"
    assert envelope.stat().st_mode & 0o777 == 0o440


def test_configured_controls_prerequisites_skip_correct_cross_owner_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "plans"
    root.mkdir()
    secret = tmp_path / "submit-secret"
    secret.write_bytes(b"not-read-by-installer")
    service_uid = 1234
    service_gid = 2345
    root_uid = 0
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (service_uid, service_gid)
    )

    class Metadata:
        def __init__(self, uid: int, gid: int, mode: int) -> None:
            self.st_uid = uid
            self.st_gid = gid
            self.st_mode = mode

    def metadata(path: Path) -> Metadata:
        return (
            Metadata(service_uid, service_gid, 0o40750)
            if path == root
            else Metadata(root_uid, service_gid, 0o100440)
        )

    def unexpected(*_args: object) -> None:
        raise AssertionError("already-correct cross-owner state must not mutate")

    receipt = deploy._install_configured_controls_runtime_prerequisites(
        plan_root=str(root),
        webapp_secret=str(secret),
        account="blueprint",
        root_uid=root_uid,
        chown=unexpected,
        stat_reader=metadata,
    )
    assert receipt["secret_bytes_read"] is False


def test_configured_controls_prerequisites_repair_wrong_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "plans"
    root.mkdir()
    secret = tmp_path / "submit-secret"
    secret.write_bytes(b"not-read-by-installer")
    service_uid, service_gid, root_uid = 1234, 2345, 0
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (service_uid, service_gid)
    )
    calls: list[tuple[str, int, int]] = []
    reads = {root: 0, secret: 0}

    class Metadata:
        def __init__(self, uid: int, gid: int, mode: int) -> None:
            self.st_uid = uid
            self.st_gid = gid
            self.st_mode = mode

    def metadata(path: Path) -> Metadata:
        reads[path] += 1
        if reads[path] == 1:
            return Metadata(999, 999, 0o40777 if path == root else 0o100400)
        return (
            Metadata(service_uid, service_gid, 0o40750)
            if path == root
            else Metadata(root_uid, service_gid, 0o100440)
        )

    monkeypatch.setattr(Path, "chmod", lambda path, mode: calls.append((str(path), mode, -1)))
    receipt = deploy._install_configured_controls_runtime_prerequisites(
        plan_root=str(root),
        webapp_secret=str(secret),
        account="blueprint",
        root_uid=root_uid,
        chown=lambda path, uid, gid: calls.append((str(path), uid, gid)),
        stat_reader=metadata,
    )
    assert (str(root), service_uid, service_gid) in calls
    assert (str(secret), root_uid, service_gid) in calls
    assert (str(root), 0o750, -1) in calls
    assert (str(secret), 0o440, -1) in calls
    assert receipt["secret_bytes_read"] is False


def test_deploy_refuses_mismatched_promotion_before_moving_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved: list[str] = []
    monkeypatch.setattr(
        deploy, "_move_source_checkout", lambda repo, commit: moved.append(commit)
    )
    source = tmp_path / "source"
    source.mkdir()

    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_release_provenance_mismatch"
    ):
        deploy.deploy_control_plane_commit(
            source_repo=source,
            source_commit="a" * 40,
            release_root=tmp_path / "releases",
            state_root=tmp_path / "state",
            active_link=tmp_path / "active",
            release_provenance=_provenance(tmp_path, "b" * 40),
            paid_launch_locks=(),
        )

    assert moved == []


def test_scene_runtime_failure_blocks_before_source_or_active_release_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = "d" * 40
    source = tmp_path / "source"
    source.mkdir()
    original = tmp_path / "original-release"
    original.mkdir()
    active = tmp_path / "active"
    active.symlink_to(original)
    staged = tmp_path / "staged-release"
    staged.mkdir()
    moved: list[str] = []
    monkeypatch.setattr(deploy, "_prepare_capture_transfer_from_source", lambda *_args: None)
    # Isolate the preceding host step so this test reaches its intended splat
    # prerequisite refusal. This is not proof of an installed or enabled SDK.
    monkeypatch.setattr(deploy, "_prepare_scene_retirement_runtime", lambda **_kwargs: {
        "status": "test_host_step_stub", "authority_issued": False, "cleanup_enabled": False,
    })
    monkeypatch.setattr(deploy, "_install_scene_retirement_stores", lambda: {
        "status": "test_host_step_stub", "authority_issued": False, "cleanup_enabled": False})
    monkeypatch.setattr(deploy, "_synchronize_shared_control_plane_dependencies",
        lambda **_kwargs: {"status": "test_host_step_stub"})
    watcher = "blueprint-scene-object-discovery.path"
    restored: list[dict[str, object]] = []
    monkeypatch.setattr(
        deploy,
        "_install_release_provenance",
        lambda **kwargs: {"git_sha": commit},
    )
    monkeypatch.setattr(
        deploy,
        "provision_production_cad_skill_sources",
        lambda *_args, **_kwargs: {
            "sources": [
                {"id": "text-to-cad", "path": str(tmp_path / "text-to-cad")},
                {
                    "id": "multi-agent-cad",
                    "path": str(tmp_path / "Multi-Agent-CAD"),
                },
            ]
        },
    )
    monkeypatch.setattr(
        deploy,
        "_installed_path_unit_states",
        lambda _units: {watcher: {"enabled": "enabled", "state": "active"}},
    )
    quiesced: list[object] = []
    monkeypatch.setattr(
        deploy,
        "_quiesce_active_path_units",
        lambda before: quiesced.append(dict(before)) or [{"unit": watcher, "state": "inactive"}],
    )
    monkeypatch.setattr(
        deploy,
        "_restore_installed_path_units",
        lambda installed, **kwargs: restored.append(
            {"installed": installed, **kwargs}
        ) or [],
    )
    monkeypatch.setattr(
        deploy,
        "stage_task_evaluation_control_plane_release",
        lambda **kwargs: {
            "source_commit": commit,
            "release_path": str(staged),
            "created_release_checkout": True,
        },
    )
    monkeypatch.setattr(
        deploy,
        "validate_splat_render_prerequisites",
        lambda **kwargs: (_ for _ in ()).throw(
            ValueError("splat_render_prerequisite_manifest_invalid")
        ),
    )
    paused: list[str] = []
    monkeypatch.setattr(
        deploy, "_holding_paid_launch_gate",
        lambda _locks: paused.append("gate") or contextlib.nullcontext([]),
    )
    monkeypatch.setattr(
        deploy,
        "_move_source_checkout",
        lambda *_args, **_kwargs: moved.append("source"),
    )

    with pytest.raises(
        deploy.ControlPlaneDeployError,
        match=(
            "deploy_scene_configuration_runtime_invalid:"
            "splat_render_prerequisite_manifest_invalid"
        ),
    ):
        deploy.deploy_control_plane_commit(
            source_repo=source,
            source_commit=commit,
            release_root=tmp_path / "releases",
            state_root=tmp_path / "state",
            active_link=active,
            release_provenance=_provenance(tmp_path, commit),
            paid_launch_locks=(),
        )

    assert moved == []
    assert active.resolve() == original
    # The runtime trees are built before anything pauses, so this refusal left
    # every watcher and the paid-launch gate exactly as they were: nothing was
    # stopped and nothing needs restoring.
    assert quiesced == [] and paused == [] and restored == []


def test_the_receipt_records_every_slot_it_was_exclusive_with(tmp_path: Path) -> None:
    """A receipt that under-reports its own guarantee misleads its reader.

    The lock is an N-slot semaphore; recording the single base path the caller
    named would say "1 lock checked" for a deploy that actually held three.
    """

    from blueprint_pipeline.vast_provider_adapter import vast_launch_lock_paths

    base = tmp_path / "locks" / "vast_paid_launch.lock"
    held = deploy._expanded_slots([str(base)])

    assert held == vast_launch_lock_paths(base)
    assert len(held) > 1, "the semaphore should expand to more than the base path"
    assert held[0] == base


def test_a_deploy_receipt_never_claims_a_lane_that_did_not_run(tmp_path) -> None:
    """The receipt summary must report the claim it actually installed.

    An iteration release is deployed without the canonical Full Test Lane and
    its provenance file says so. The deploy receipt that summarises that file
    hardcoded canonical_full_lane_verified=True, so every reader of a receipt
    -- including anyone deciding whether a release may carry a promotion-grade
    claim -- was told the lane had verified a release it never saw.
    """

    commit = "d" * 40
    state_root = tmp_path / "state"
    iteration_payload, iteration_receipt = _iteration_provenance(commit)

    installed = deploy._install_release_provenance(
        payload=iteration_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=iteration_receipt,
    )

    assert installed["canonical_full_lane_verified"] is False
    assert installed["promotion_eligible"] is False
    assert installed["provenance_status"] == "iteration"
    # The summary agrees with the bytes it summarises.
    written = json.loads(
        (state_root / commit / deploy.DEPLOY_RELEASE_PROVENANCE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert (
        installed["canonical_full_lane_verified"]
        is written["claim_boundary"]["canonical_full_lane_verified"]
    )

    verified_payload, verified_receipt = _verified_provenance(commit)
    promoted = deploy._install_release_provenance(
        payload=verified_payload,
        state_root=state_root,
        source_commit=commit,
        receipt=verified_receipt,
    )
    assert promoted["canonical_full_lane_verified"] is True
    assert promoted["promotion_eligible"] is True
    assert promoted["provenance_status"] == "verified"


# --- promotion proof the service account can actually read -------------------
#
# Deploy runs as root; every service that consumes the promotion proof runs as
# `blueprint`. The installer set mode 0440 but never set ownership, so on the
# live control plane on 2026-08-29 every `deploy-release-provenance.json` was
# `root:root 0440` and `sudo -u blueprint cat` returned Permission denied --
# alongside 304 root-owned directories with no `o+x`, which hide readable files
# beneath them. Nothing failed: the deploy passed, and the reader's side was
# simply never asserted.


def _provenance_tree(tmp_path: Path) -> tuple[Path, Path]:
    commit_dir = tmp_path / "state" / ("c" * 40)
    commit_dir.mkdir(parents=True)
    destination = commit_dir / deploy.DEPLOY_RELEASE_PROVENANCE_NAME
    destination.write_bytes(b"{}")
    destination.chmod(0o440)
    return commit_dir, destination


def test_provenance_access_gate_passes_when_the_service_account_can_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit_dir, destination = _provenance_tree(tmp_path)
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (os.getuid(), os.getgid())
    )

    receipt = deploy._install_release_provenance_access(destination, None)

    assert receipt["status"] == "readable"
    assert str(destination) in receipt["verified_paths"]


def test_provenance_access_gate_fails_closed_when_the_grant_does_not_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant that silently no-ops must fail the deploy, not pass it.

    This is the regression that matters: the gate re-derives readability from
    the installed inode instead of trusting that the chown happened, so the
    installer cannot quietly return to writing proof nobody can open.
    """

    _commit_dir, destination = _provenance_tree(tmp_path)
    foreign_uid, foreign_gid = os.getuid() + 4242, os.getgid() + 4242
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (foreign_uid, foreign_gid)
    )

    with pytest.raises(deploy.ControlPlaneDeployError) as excinfo:
        deploy._install_release_provenance_access(
            destination, None, chown=lambda *_args, **_kwargs: None
        )

    assert str(excinfo.value).startswith(
        "deploy_release_provenance_unreadable_by_service_account:"
    )


def test_untraversable_parent_directory_is_reported_as_a_blocker(
    tmp_path: Path,
) -> None:
    """The 304-directory shape: a readable file nobody can reach."""

    commit_dir, destination = _provenance_tree(tmp_path)
    commit_dir.chmod(0o600)  # readable, but not traversable
    try:
        blocker = deploy._service_account_read_blocker(
            destination, owner_uid=os.getuid(), owner_gid=os.getgid()
        )
    finally:
        commit_dir.chmod(0o750)

    assert blocker == f"untraversable_directory:{commit_dir}"


def test_unreadable_provenance_file_is_reported_as_a_blocker(
    tmp_path: Path,
) -> None:
    _commit_dir, destination = _provenance_tree(tmp_path)
    destination.chmod(0o000)
    try:
        blocker = deploy._service_account_read_blocker(
            destination, owner_uid=os.getuid(), owner_gid=os.getgid()
        )
    finally:
        destination.chmod(0o440)

    assert blocker == f"unreadable_file:{destination}"


def test_readable_provenance_reports_no_blocker(tmp_path: Path) -> None:
    _commit_dir, destination = _provenance_tree(tmp_path)

    assert (
        deploy._service_account_read_blocker(
            destination, owner_uid=os.getuid(), owner_gid=os.getgid()
        )
        is None
    )


def test_grant_moves_the_group_and_never_the_owning_uid(tmp_path: Path) -> None:
    """0440 root:blueprint keeps the reader unable to rewrite its own proof.

    Chowning the receipt to the service account would let the consumer chmod
    the file that authorises it, so the grant must only ever move the group.
    """

    _commit_dir, destination = _provenance_tree(tmp_path)
    calls: list[tuple[str, int, int]] = []

    def _record(path: object, uid: int, gid: int) -> None:
        calls.append((str(path), uid, gid))

    deploy._grant_service_account_read(
        [destination], owner_gid=os.getgid() + 4242, chown=_record
    )

    assert calls, "expected the group to be moved"
    assert all(uid == -1 for _path, uid, _gid in calls)


def test_missing_service_account_is_not_applicable_rather_than_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Developer and CI hosts have no `blueprint` user; deploy must still run."""

    _commit_dir, destination = _provenance_tree(tmp_path)
    monkeypatch.setattr(deploy, "_service_account_ids", lambda _account: None)

    receipt = deploy._install_release_provenance_access(destination, None)

    assert receipt["status"] == "not_applicable_no_service_account"


def test_installer_records_the_service_account_access_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate runs inside the installer, so no call site can skip it."""

    commit = "d" * 40
    payload, receipt = _verified_provenance(commit)
    monkeypatch.setattr(
        deploy, "_service_account_ids", lambda _account: (os.getuid(), os.getgid())
    )

    installed = deploy._install_release_provenance(
        payload=payload,
        state_root=tmp_path / "state",
        source_commit=commit,
        receipt=receipt,
    )

    assert installed["service_account_access"]["status"] == "readable"


def _protection_sources(tmp_path: Path, **overrides: object):
    """Typed protection sources laid out like the host, under ``tmp_path``."""

    from blueprint_pipeline.control_plane_release_leases import LIVE_QUEUE_STATES

    control_plane = tmp_path / "var/lib/blueprint/pipeline-control-plane"
    for queue, states in LIVE_QUEUE_STATES.items():
        for state in states:
            (control_plane / queue / state).mkdir(parents=True, exist_ok=True)
    for name in ("standing-authorizations", "task-evaluation-release-retention-bindings"):
        (control_plane / name).mkdir(parents=True, exist_ok=True)
    profiles = tmp_path / "etc/blueprint/task-evaluation-launch-profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    values: dict[str, object] = {
        "control_plane_root": control_plane,
        "profile_dir": profiles,
        "standing_authorization_dir": control_plane / "standing-authorizations",
        "binding_root": control_plane / "task-evaluation-release-retention-bindings",
        "lease_root": control_plane / "release-leases",
        "config_files": (),
        "intent_root": control_plane / "task-evaluation-scene-intents",
        "launch_run_root": control_plane / "task-evaluation-launch-runs",
    }
    values.update(overrides)
    return deploy.ProtectionSources(**values)


def _release_trees(releases: Path, ages: dict[str, float], *, now: float) -> None:
    for commit, age in ages.items():
        directory = releases / commit
        directory.mkdir(parents=True)
        (directory / "renderer").write_bytes(b"retained renderer")
        stamp = now - age
        os.utime(directory / "renderer", (stamp, stamp))
        os.utime(directory, (stamp, stamp))


def test_release_retirement_is_skipped_without_protection_sources_and_applied_with_them(
    tmp_path: Path,
) -> None:
    """The explicit compatibility helper retires only provably unused trees."""

    import time as _time

    releases = tmp_path / "releases"
    runtimes = tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=_time.time())
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)

    def retire(sources):
        return deploy._retire_superseded_release_trees(
            release_root=releases,
            runtime_root=runtimes,
            active_link=active,
            current_commit=current,
            protection_sources=sources,
            keep_last=1,
            proc_root=no_processes,
        )

    # A live launch names a profile this host cannot read: nothing is provable.
    unreadable = _protection_sources(tmp_path / "unreadable")
    (unreadable.control_plane_root / "task-evaluation-launches/pending/launch.json").write_text(
        json.dumps({"launch_profile_id": "never-published"}), encoding="utf-8"
    )
    skipped = retire(unreadable)
    assert skipped["status"] == "skipped"
    assert skipped["blockers"] == ["release_protection_profile_missing:never-published"]
    assert skipped["alerts"] == [
        "release_retirement_blocked:release_protection_profile_missing:never-published"
    ]
    assert (releases / superseded).is_dir()

    # Without the publishers' lock root the deploy cannot exclude a publisher.
    unlocked = retire(
        _protection_sources(tmp_path / "unlocked", control_plane_root=tmp_path / "absent")
    )
    assert unlocked["status"] == "blocked"
    assert unlocked["blockers"] == ["release_reference_lock_root_unavailable"]
    assert (releases / superseded).is_dir()

    applied = retire(_protection_sources(tmp_path / "readable"))
    assert applied["status"] == "applied"
    assert applied["retired_commits"] == [superseded]
    assert applied["skipped"] == []
    assert applied["alerts"] == []
    assert not (releases / superseded).exists()
    assert (releases / current).is_dir()


def test_deploy_retirement_honors_required_historical_evidence_binding(tmp_path: Path) -> None:
    """A legacy binding gets a lease on the first deploy and protects until it lapses."""
    import time

    releases, runtimes = tmp_path / "releases", tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    now = time.time()
    current, retained = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, retained: 10 * 86_400}, now=now)
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    sources = _protection_sources(tmp_path)
    binding = sources.binding_root / "sam-prefix.json"
    binding.write_text(json.dumps({
        "schema_version": "task_evaluation_release_retention_binding.v1",
        "status": "required", "source_commit": retained,
        "reason": "Completed prefix replay reopens the original renderer release.",
    }))
    before = binding.read_bytes()

    def deploy_at(moment: float) -> dict:
        return deploy._retire_superseded_release_trees(
            release_root=releases, runtime_root=runtimes, active_link=active,
            current_commit=current, protection_sources=sources, keep_last=1,
            now=lambda: moment, proc_root=no_processes,
        )

    first = deploy_at(now)
    assert first["status"] == "applied"
    assert first["retired_commits"] == []
    assert first["migrated_binding_count"] == 1
    assert first["protected_by_kind"] == {
        "active_release": 1, "current_deploy": 1, "keep_last": 1, "retention_binding": 1,
    }
    assert first["lease_protected_tree_count"] == 1
    assert (releases / retained / "renderer").read_bytes() == b"retained renderer"
    lease_root = sources.lease_root / "bindings"
    assert (lease_root / "sam-prefix.json.lease.v1.json").is_file()
    assert stat.S_IMODE(lease_root.stat().st_mode) == 0o750

    later = deploy_at(now + 15 * 86_400)
    assert later["status"] == "applied"
    assert later["retired_commits"] == [retained]
    assert later["lapsed_count"] == 1 and later["migrated_binding_count"] == 0
    assert not (releases / retained).exists()
    assert binding.read_bytes() == before


def test_deploy_retirement_creates_missing_protection_roots_on_a_fresh_host(tmp_path: Path) -> None:
    """A fresh host has no authorizations or bindings yet; that must not read as unreadable."""
    import time

    releases, runtimes = tmp_path / "releases", tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=time.time())
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    sources = _protection_sources(tmp_path)
    sources.standing_authorization_dir.rmdir()
    sources.binding_root.rmdir()

    def retire() -> dict:
        return deploy._retire_superseded_release_trees(
            release_root=releases, runtime_root=runtimes, active_link=active,
            current_commit=current, protection_sources=sources, keep_last=1,
            proc_root=no_processes,
        )

    # A root that had to be created proves nothing about what used to be in
    # it, so the deploy that creates one retires nothing and says so.
    created = retire()
    assert created["status"] == "skipped" and created["reason"] == "protection_root_created"
    assert created["alerts"] == [
        "release_protection_root_created:standing-authorizations",
        "release_protection_root_created:task-evaluation-release-retention-bindings",
    ]
    assert created["created_protection_roots"] == [
        str(sources.standing_authorization_dir), str(sources.binding_root),
    ]
    assert (releases / superseded).is_dir()
    for root in (sources.standing_authorization_dir, sources.binding_root):
        assert root.is_dir() and list(root.iterdir()) == []
        assert stat.S_IMODE(root.stat().st_mode) == 0o750

    # The next deploy finds them present (and empty) and retires normally.
    applied = retire()
    assert applied["status"] == "applied" and applied["retired_commits"] == [superseded]
    assert applied["created_protection_roots"] == []


def test_deploy_retirement_holds_publisher_locks_and_writes_its_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishers take the reference lock shared; retirement takes every root exclusively."""
    import contextlib
    import time

    releases, runtimes = tmp_path / "releases", tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    now = time.time()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=now)
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    sources = _protection_sources(tmp_path)
    state = tmp_path / "deploy-state"
    state.mkdir()
    events: list[tuple] = []

    @contextlib.contextmanager
    def recorder(root, *, exclusive, **bounded):
        assert bounded["timeout_seconds"] == deploy.DEFAULT_RELEASE_LOCK_TIMEOUT_SECONDS
        events.append(("lock", Path(root), exclusive))
        try:
            yield
        finally:
            events.append(("unlock", Path(root)))

    collect, apply = deploy.collect_release_protections, deploy.apply_release_retirement_plan
    delete = deploy.delete_retiring_trees
    monkeypatch.setattr(deploy, "release_reference_lock", recorder)
    monkeypatch.setattr(
        deploy, "delete_retiring_trees",
        lambda roots: events.append(("delete",)) or delete(roots),
    )
    monkeypatch.setattr(
        deploy, "collect_release_protections",
        lambda *args, **kwargs: events.append(("collect", kwargs["migrate"])) or collect(*args, **kwargs),
    )
    monkeypatch.setattr(
        deploy, "apply_release_retirement_plan",
        lambda plan, **kwargs: events.append(("apply",)) or apply(plan, **kwargs),
    )
    summary_path = state / "release-retention" / "latest-deploy-retirement.json"

    result = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=runtimes, active_link=active,
        current_commit=current, protection_sources=sources, keep_last=1, state_root=state,
        now=lambda: now, proc_root=no_processes, summary_path=summary_path,
    )

    roots = sorted([state.resolve(), sources.control_plane_root.resolve()])
    # Leftovers are swept and this run's trees deleted only while no lock is held;
    # under the lock the deploy only collects, plans and renames.
    assert events == [
        ("delete",),
        ("lock", roots[0], True),
        ("lock", roots[1], True),
        ("collect", True),
        ("apply",),
        ("unlock", roots[1]),
        ("unlock", roots[0]),
        ("delete",),
    ]
    assert result["status"] == "applied" and result["retired_commits"] == [superseded]
    assert result["lock_roots"] == [str(root) for root in roots]
    assert result["summary"] == {"status": "written", "path": str(summary_path), "mode": "0644"}
    assert stat.S_IMODE(summary_path.stat().st_mode) == 0o644
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == "control_plane_release_retirement_summary.v1"
    assert summary["generated_at_epoch"] == now
    assert summary["source_commit"] == current
    assert summary["retired_commits"] == [superseded]
    assert summary["alerts"] == [] and summary["lease_protected_tree_count"] == 0


def test_deploy_retirement_reports_what_it_moved_deleted_and_swept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Receipts list every rename and deletion, even when apply stops halfway."""
    import time

    releases, runtimes = tmp_path / "releases", tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    now = time.time()
    current, superseded, older = "a" * 40, "b" * 40, "c" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400, older: 11 * 86_400}, now=now)
    for component in ("splat-render", "scene-configuration"):
        _release_trees(runtimes / component, {superseded: 10 * 86_400}, now=now)
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    # A previous deploy stopped after moving a tree aside and before deleting it.
    leftover = releases / ".retiring" / f"{'d' * 40}-0123456789ab"
    leftover.mkdir(parents=True)
    (leftover / "payload").write_bytes(b"x" * 64)
    sources = _protection_sources(tmp_path)

    import blueprint_pipeline.control_plane_release_retirement as retirement

    stage = retirement._stage_aside
    moved: list[Path] = []

    def stop_after_two(path: Path, token: str) -> Path:
        if len(moved) == 2:
            raise RuntimeError("interrupted")
        moved.append(stage(path, token))
        return moved[-1]

    monkeypatch.setattr(retirement, "_stage_aside", stop_after_two)
    result = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=runtimes, active_link=active,
        current_commit=current, protection_sources=sources, keep_last=1, proc_root=no_processes,
    )

    assert result["status"] == "blocked"
    assert result["blockers"] == ["deploy_release_retirement_failed:RuntimeError"]
    assert result["swept"] == [{"path": str(leftover), "bytes": 64, "shared_bytes": 0}]
    assert [row["staged_path"] for row in result["renamed"]] == [str(path) for path in moved]
    assert sorted(row["path"] for row in result["deleted"]) == sorted(str(path) for path in moved)
    assert result["retired_bytes"] == sum(row["bytes"] for row in result["deleted"]) > 0
    for root in (releases, runtimes / "splat-render", runtimes / "scene-configuration"):
        assert not (root / ".retiring").exists()
    # What was not moved stays; the next deploy retires it normally.
    monkeypatch.setattr(retirement, "_stage_aside", stage)
    again = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=runtimes, active_link=active,
        current_commit=current, protection_sources=sources, keep_last=1, proc_root=no_processes,
    )
    assert again["status"] == "applied" and again["swept"] == [] and again["deletion_failures"] == []
    assert sorted(path.name for path in releases.iterdir()) == [current]


def test_deploy_retirement_locks_the_control_plane_root_once_when_it_is_the_state_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the host the deploy state root is the control-plane root; one descriptor only."""
    import contextlib
    import time

    releases = tmp_path / "releases"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=time.time())
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    sources = _protection_sources(tmp_path)
    locked: list[Path] = []

    @contextlib.contextmanager
    def recorder(root, *, exclusive, **_bounded):
        locked.append(Path(root))
        yield

    monkeypatch.setattr(deploy, "release_reference_lock", recorder)
    result = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=tmp_path / "runtimes", active_link=active,
        current_commit=current, protection_sources=sources, keep_last=1,
        state_root=sources.control_plane_root, proc_root=no_processes,
    )

    assert result["status"] == "applied" and result["retired_commits"] == [superseded]
    assert locked == [sources.control_plane_root.resolve()]
    assert result["lock_roots"] == [str(sources.control_plane_root.resolve())]


def test_deploy_retirement_alerts_when_a_rename_or_a_deletion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import time

    import blueprint_pipeline.control_plane_release_retirement as retirement

    releases, runtimes = tmp_path / "releases", tmp_path / "runtimes"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    now = time.time()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=now)
    for component in ("splat-render", "scene-configuration"):
        _release_trees(runtimes / component, {superseded: 10 * 86_400}, now=now)
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    stage, remove_tree = retirement._stage_aside, retirement._remove_tree

    def refuse_first_rename(path: Path, token: str) -> Path:
        if path == releases / superseded:
            raise OSError(errno.EACCES, "Permission denied")
        return stage(path, token)

    def refuse_splat_render_removal(path: Path) -> None:
        if path.parent.parent.name == "splat-render":
            raise OSError(errno.EBUSY, "Device or resource busy")
        remove_tree(path)

    monkeypatch.setattr(retirement, "_stage_aside", refuse_first_rename)
    monkeypatch.setattr(retirement, "_remove_tree", refuse_splat_render_removal)
    result = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=runtimes, active_link=active,
        current_commit=current, protection_sources=_protection_sources(tmp_path), keep_last=1,
        proc_root=no_processes,
    )

    assert result["status"] == "applied"
    assert result["skipped"] == [{"commit": superseded, "reason": "rename_failed:PermissionError"}]
    assert [row["reason"] for row in result["deletion_failures"]] == ["removal_failed:OSError"]
    assert result["alerts"] == [
        "release_retirement_rename_failed:1",
        "release_retirement_deletion_failed:1",
    ]


def test_a_retired_release_can_be_deployed_again_for_a_rollback(tmp_path: Path) -> None:
    """Retirement deletes a real worktree; Git must forget it so the commit can return."""
    import time

    from tests.test_task_evaluation_control_plane_release import _git, _source_repo

    repo, first, second = _source_repo(tmp_path)
    releases, state, active = tmp_path / "releases", tmp_path / "state", tmp_path / "active"
    for commit in (first, second):
        deploy.stage_task_evaluation_control_plane_release(
            source_repo=repo, source_commit=commit, release_root=releases, state_root=state,
            active_link=active, activate=commit == second,
        )
    old = time.time() - 10 * 86_400
    os.utime(releases / first, (old, old))
    no_processes = tmp_path / "proc"
    no_processes.mkdir()

    result = deploy._retire_superseded_release_trees(
        release_root=releases, runtime_root=tmp_path / "runtimes", active_link=active,
        current_commit=second, protection_sources=_protection_sources(tmp_path), keep_last=1,
        proc_root=no_processes, source_repo=repo,
    )

    assert result["status"] == "applied" and result["retired_commits"] == [first]
    assert result["worktree_prune"] == {"status": "pruned"}
    assert not (releases / first).exists()
    assert str((releases / first).resolve()) not in _git(repo, "worktree", "list", "--porcelain")
    # Rolling back to the retired commit stages and activates it again.
    rollback = deploy.stage_task_evaluation_control_plane_release(
        source_repo=repo, source_commit=first, release_root=releases, state_root=state,
        active_link=active, activate=True,
    )
    assert rollback["created_release_checkout"] is True and rollback["activated"] is True
    assert _git(releases / first, "rev-parse", "HEAD") == first


def test_deploy_retirement_gives_up_when_a_publisher_holds_the_lock(tmp_path: Path) -> None:
    """A stuck publisher costs this deploy its retirement, never the deploy itself."""
    import time

    from blueprint_pipeline.task_evaluation_release_reference_lock import release_reference_lock

    releases = tmp_path / "releases"
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    current, superseded = "a" * 40, "b" * 40
    _release_trees(releases, {current: 3_600, superseded: 10 * 86_400}, now=time.time())
    active = tmp_path / "active"
    active.symlink_to(releases / current, target_is_directory=True)
    sources = _protection_sources(tmp_path)

    with release_reference_lock(sources.control_plane_root, exclusive=False):
        result = deploy._retire_superseded_release_trees(
            release_root=releases, runtime_root=tmp_path / "runtimes", active_link=active,
            current_commit=current, protection_sources=sources, keep_last=1,
            proc_root=no_processes, lock_timeout_seconds=0.2,
        )

    assert result["status"] == "blocked"
    assert result["blockers"] == ["release_reference_lock_busy"]
    assert result["alerts"] == ["release_retirement_blocked:release_reference_lock_busy"]
    assert (releases / superseded).is_dir()


def _stage_real_units(tmp_path: Path) -> Path:
    """A fake release carrying the repository's real unit files."""

    release = tmp_path / "release"
    unit_dir = release / "deploy" / "systemd"
    unit_dir.mkdir(parents=True)
    for source in (REPO_ROOT / "deploy" / "systemd").glob("blueprint-*"):
        (unit_dir / source.name).write_bytes(source.read_bytes())
    return release


def test_unit_sandbox_paths_are_provisioned_from_the_staged_units(tmp_path: Path) -> None:
    """The class that killed the preparation worker twice: a sandbox path no deploy created."""

    release = _stage_real_units(tmp_path)
    host = tmp_path / "host"
    ids = (os.getuid(), os.getgid())

    # Nothing exists yet: every path the deploy may not create is a blocker,
    # and every one of them lives outside the service state tree.
    with pytest.raises(deploy.ControlPlaneDeployError) as refused:
        deploy._install_unit_sandbox_paths(release_path=release, root_prefix=host, owner_ids=ids)
    blockers = str(refused.value).split(",")
    assert blockers and all(row.startswith("deploy_unit_sandbox_path_missing:") for row in blockers)
    missing_paths = {row.split(":", 2)[2] for row in blockers}
    assert missing_paths and not any(
        path.startswith("/var/lib/blueprint/") and not path.endswith((".json", ".lock", ".env", ".sqlite", ".log"))
        for path in missing_paths
    )
    assert not (host / "var/lib/blueprint").exists()

    for path in missing_paths:
        target = host / path.lstrip("/")
        if Path(path).suffix:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("{}", encoding="utf-8")
        else:
            target.mkdir(parents=True, exist_ok=True)
    # A directory that already exists keeps its owner and mode.
    preexisting = host / "var/lib/blueprint/pipeline-control-plane/gpu_spend_guard"
    preexisting.mkdir(parents=True)
    preexisting.chmod(0o755)

    receipt = deploy._install_unit_sandbox_paths(release_path=release, root_prefix=host, owner_ids=ids)

    assert receipt["status"] == "ready"
    assert receipt["created_count"] == len(receipt["created"]) > 0
    created = {row["path"] for row in receipt["created"]}
    for expected in (
        "/var/lib/blueprint/pipeline-control-plane/disk-reservations",
        "/var/lib/blueprint/pipeline-control-plane/storage-pins",
        "/var/lib/blueprint/task-evaluation-inputs/compiled-episodes",
        "/var/lib/blueprint/task-evaluation-inputs/launch-activations",
    ):
        assert expected in created, expected
        assert (host / expected.lstrip("/")).is_dir()
        assert (host / expected.lstrip("/")).stat().st_mode & 0o777 == 0o750
    assert all(row["mode"] == "0750" and row["owner_uid"] == ids[0] for row in receipt["created"])
    assert preexisting.stat().st_mode & 0o777 == 0o755
    assert "/var/lib/blueprint/pipeline-control-plane/gpu_spend_guard" not in created
    # The optional catalog file is never created and never a blocker.
    assert not (host / "var/lib/blueprint/pipeline-control-plane/task-evaluation-launch-profile-catalog.json").exists()

    # Idempotent: a second deploy verifies and creates nothing.
    again = deploy._install_unit_sandbox_paths(release_path=release, root_prefix=host, owner_ids=ids)
    assert again["created"] == [] and again["verified_count"] >= receipt["created_count"]


def test_unit_sandbox_paths_are_classified_and_provisioned_before_the_release_moves() -> None:
    from blueprint_pipeline.control_plane_storage_roots import classify_path

    seen: set[str] = set()
    for unit in sorted((REPO_ROOT / "deploy" / "systemd").glob("blueprint-*.service")):
        for path, _optional, _directive in deploy._unit_sandbox_entries(
            unit.read_text(encoding="utf-8")
        ):
            if path.startswith("/var/lib/blueprint/") or path.startswith("/opt/blueprint"):
                root = classify_path(path)
                assert root is not None, (unit.name, path)
                seen.add(path)
    assert seen

    source = Path(deploy.__file__).read_text(encoding="utf-8")
    assert source.index("unit_sandbox_paths = _install_unit_sandbox_paths(") < source.index(
        "_move_source_checkout(source, source_commit)"
    )
    assert '"unit_sandbox_paths": unit_sandbox_paths,' in source
    assert '"stage_timings_seconds": stage_timings,' in source


def test_unit_sandbox_entries_parse_optional_and_multi_path_directives() -> None:
    text = (
        "[Service]\n"
        "ReadWritePaths=/var/lib/blueprint /var/lib/blueprint/pipeline-control-plane/x/\n"
        "ReadOnlyPaths=-/var/lib/blueprint/pipeline-control-plane/catalog.json /etc/blueprint/profiles\n"
        "ExecStart=/bin/true\n"
    )
    assert deploy._unit_sandbox_entries(text) == [
        ("/var/lib/blueprint", False, "ReadWritePaths"),
        ("/var/lib/blueprint/pipeline-control-plane/x", False, "ReadWritePaths"),
        ("/var/lib/blueprint/pipeline-control-plane/catalog.json", True, "ReadOnlyPaths"),
        ("/etc/blueprint/profiles", False, "ReadOnlyPaths"),
    ]


def test_unit_sandbox_provisioning_skips_absent_release_units_and_needs_an_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "release"
    (empty / "deploy" / "systemd").mkdir(parents=True)
    receipt = deploy._install_unit_sandbox_paths(release_path=empty, root_prefix=tmp_path / "host")
    assert receipt == {
        "status": "ready",
        "unit_count": len(deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS),
        "verified_count": 0,
        "created_count": 0,
        "created": [],
    }

    release = tmp_path / "one-unit"
    unit_dir = release / "deploy" / "systemd"
    unit_dir.mkdir(parents=True)
    (unit_dir / deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS[0]).write_text(
        "[Service]\nReadWritePaths=/var/lib/blueprint/pipeline-control-plane/new-ledger\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(deploy, "_service_account_ids", lambda _account: None)
    with pytest.raises(
        deploy.ControlPlaneDeployError, match="deploy_unit_sandbox_account_missing:blueprint"
    ):
        deploy._install_unit_sandbox_paths(release_path=release, root_prefix=tmp_path / "host2")


def _fake_agent_worker_systemd(load_state="loaded"):
    state = {"enabled": "enabled", "active": "active"}
    calls = []

    def systemctl(argv, **_kwargs):
        calls.append(tuple(argv))
        verb = argv[1]
        if verb == "show":
            out = load_state
        elif verb == "is-enabled":
            out = state["enabled"]
        elif verb == "is-active":
            out = state["active"]
        elif verb == "stop":
            state["active"] = "inactive"
            out = ""
        elif verb == "disable":
            state["enabled"] = "disabled"
            out = ""
        else:
            pytest.fail(f"unexpected systemctl call: {argv}")
        return SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")

    return systemctl, calls, state


def test_drained_agent_worker_is_stopped_disabled_and_recorded_retired(tmp_path, monkeypatch):
    from tests.test_agent_production_service import fixture
    from blueprint_pipeline.agent_execution import release

    service, task, _, config_path = fixture(tmp_path)
    service.enqueue(task.task_id, "fixture-client")
    service.journal.set_state(task.task_id, "completed", result={"output": {"summary": "retained"}})
    monkeypatch.setattr(release.time, "sleep", lambda seconds: service.service.tick())
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda unit: {"state": "active"})
    drained = deploy._drain_agent_execution_before_release_switch(expected_commit="b" * 40, config_path=config_path)
    assert drained["status"] == "drained" and drained["remaining_task_ids"] == []
    monkeypatch.undo()
    systemctl, calls, state = _fake_agent_worker_systemd()
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    result = deploy._retire_agent_execution(pre_activation_drain=drained, config_path=config_path)
    unit = "blueprint-agent-execution.service"
    assert result["status"] == "retired"
    assert result["worker"]["outcome"] == "retired"
    assert result["worker"]["after"] == {"enabled": "disabled", "state": "inactive"}
    assert result["pre_activation_drain"]["status"] == "drained"
    assert ("systemctl", "stop", unit) in calls and ("systemctl", "disable", unit) in calls
    assert not any(call[1] in {"start", "restart", "enable"} for call in calls)
    assert state == {"enabled": "disabled", "active": "inactive"}
    # The worker is retired, not rebound: the config keeps the commit it was drained from.
    assert json.loads(config_path.read_text())["source_commit"] == "a" * 40


@pytest.mark.parametrize("drain_status", ["drained", "reconciliation_pending"])
def test_pending_agent_cleanup_refuses_the_release_and_leaves_the_worker_running(tmp_path, monkeypatch, drain_status):
    from tests.test_agent_production_service import fixture

    service, task, _, config_path = fixture(tmp_path)
    service.enqueue(task.task_id, "fixture-client")  # an open task whose session still needs cleanup
    systemctl, calls, state = _fake_agent_worker_systemd()
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_agent_cleanup_reconciliation_pending"):
        deploy._retire_agent_execution(pre_activation_drain={"status": drain_status}, config_path=config_path)
    assert calls == []
    assert state == {"enabled": "enabled", "active": "active"}


@pytest.mark.parametrize("load_state", ["loaded", "not-found"])
def test_absent_agent_config_is_not_configured_and_an_installed_worker_is_still_disabled(tmp_path, monkeypatch, load_state):
    systemctl, calls, state = _fake_agent_worker_systemd(load_state)
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    result = deploy._retire_agent_execution(pre_activation_drain={"status": "not_configured"},
                                            config_path=tmp_path / "absent.json")
    assert result["status"] == "not_configured"
    unit = "blueprint-agent-execution.service"
    if load_state == "not-found":
        assert result["worker"]["outcome"] == "absent"
        assert calls == [("systemctl", "show", "--property=LoadState", "--value", unit)]
    else:
        assert result["worker"]["outcome"] == "retired"
        assert state == {"enabled": "disabled", "active": "inactive"}


def test_deploy_drains_agent_before_switching_away_from_its_worker(tmp_path, monkeypatch):
    from tests.test_agent_production_service import fixture
    from blueprint_pipeline.agent_execution import release

    service, task, _, config_path = fixture(tmp_path)
    service.enqueue(task.task_id, "fixture-client")
    service.journal.set_state(task.task_id, "completed", result={"output": {"summary": "retained"}})
    monkeypatch.setattr(deploy, "_systemd_unit_state", lambda unit: {"state": "active"})
    monkeypatch.setattr(release.time, "sleep", lambda seconds: service.service.tick())
    result = deploy._drain_agent_execution_before_release_switch(
        expected_commit="b" * 40, config_path=config_path,
    )
    assert result["status"] == "drained"
    assert service.journal.task(task.task_id)["cleanup_state"] == "deleted"
    assert json.loads(config_path.read_text())["source_commit"] == "a" * 40
    assert (service.journal.root / release.MARKER).is_file()


@pytest.mark.slow
def test_runtime_provision_uses_target_release_imports(tmp_path, monkeypatch):
    """An old deployer's imported module must not define the new bundle inventory."""
    import types
    target = tmp_path / 'new-release'
    (target / 'scripts').mkdir(parents=True)
    package = target / 'src/blueprint_pipeline'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'runtime_inventory.py').write_text("REQUIRED = ['artifixer_metric_state.py']\n")
    stale = types.ModuleType('blueprint_pipeline.runtime_inventory')
    stale.REQUIRED = []
    monkeypatch.setitem(sys.modules, 'blueprint_pipeline.runtime_inventory', stale)
    monkeypatch.setenv('PYTHONPATH', '/stale-release/src')
    script = target / 'scripts/provision_task_evaluation_scene_configuration_release.py'
    script.write_text("""import json,sys
from blueprint_pipeline.runtime_inventory import REQUIRED
assert REQUIRED == ['artifixer_metric_state.py']
assert sys.argv[sys.argv.index('--readback-user')+1] == 'blueprint'
assert sys.argv[sys.argv.index('--astra-blender-archive')+1] == '/runtime/blender.tar.xz'
print(json.dumps({'status':'ready','source_commit':sys.argv[sys.argv.index('--source-commit')+1],
                  'environment':{'required_module':REQUIRED[0]}}))
""")
    result = deploy._provision_scene_configuration_from_release(
        repository_root=target, source_commit='a'*40, readback_user='blueprint',
        runtime_root=tmp_path/'runtimes', astra_blender_archive_path='/runtime/blender.tar.xz')
    assert result['environment']['required_module'] == 'artifixer_metric_state.py'
    assert stale.REQUIRED == []


@pytest.mark.parametrize('stdout', ['not-json', '', '[]',
    '{"status":"ready","source_commit":"wrong","environment":{}}'])
def test_runtime_provision_refuses_invalid_target_receipt(tmp_path, monkeypatch, stdout):
    monkeypatch.setattr(deploy.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=stdout))
    with pytest.raises(ValueError, match='scene_configuration_target_release_provision'):
        deploy._provision_scene_configuration_from_release(
            repository_root=tmp_path, source_commit='a'*40, readback_user='blueprint')


def test_runtime_provision_failure_does_not_fall_back_to_old_builder(tmp_path, monkeypatch):
    def fail(*a, **kw):
        raise subprocess.CalledProcessError(1, a[0], stderr='target runtime invalid')
    monkeypatch.setattr(deploy.subprocess, 'run', fail)
    with pytest.raises(ValueError, match='scene_configuration_target_release_provision_failed'):
        deploy._provision_scene_configuration_from_release(
            repository_root=tmp_path, source_commit='a'*40, readback_user='blueprint')


def test_main_runtime_failure_retains_static_diagnostic_without_changing_blocker(tmp_path, monkeypatch, capsys):
    _stub_main_break_glass_notes(monkeypatch, tmp_path)
    def refused(**kwargs):
        error = deploy.ControlPlaneDeployError("deploy_scene_retirement_runtime_unproven")
        error.runtime_diagnostic = {"phase": "build_sdk", "reason": "deadline",
                                    "private": "private-canary-credential"}
        raise error
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", refused)
    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 2
    text = capsys.readouterr().out
    blocked = json.loads(text)
    assert blocked["blockers"] == ["deploy_scene_retirement_runtime_unproven"]
    assert blocked["runtime_diagnostic"] == {"phase": "build_sdk", "reason": "deadline"}
    assert blocked["provider_mutation_performed"] is False
    assert "private-canary" not in text


def test_failed_capture_preflight_writes_the_advertised_deployment_receipt(tmp_path, monkeypatch, capsys):
    _stub_main_break_glass_notes(monkeypatch, tmp_path)

    def refused(**kwargs):
        raise deploy.ControlPlaneDeployError("deploy_capture_transfer_store_unavailable")

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", refused)
    receipt = tmp_path / "receipts" / "blocked.json"
    assert deploy.main([*_cli_args(tmp_path, tmp_path), "--receipt-out", str(receipt)]) == 2
    emitted = json.loads(capsys.readouterr().out)
    assert json.loads(receipt.read_text()) == emitted
    assert emitted["blockers"] == ["deploy_capture_transfer_store_unavailable"]
    assert emitted["provider_mutation_performed"] is False


def test_capture_prerequisites_fail_before_release_staging(tmp_path, monkeypatch):
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    def refuse(*_args):
        raise deploy.ControlPlaneDeployError("deploy_capture_transfer_scanner_definitions_not_ready")
    monkeypatch.setattr(deploy, "_prepare_capture_transfer_from_source", refuse)
    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release",
                        lambda **kw: pytest.fail("staged release before prerequisite controls"))
    with pytest.raises(deploy.ControlPlaneDeployError, match="scanner_definitions_not_ready"):
        deploy.deploy_control_plane_commit(**arguments)


@pytest.mark.parametrize("available", [False, True])
def test_capture_prerequisites_use_the_exact_target_unit(tmp_path, monkeypatch, available):
    commit = "a" * 40
    text = "[Service]\nEnvironment=fixture\n"
    def git(source, *argv):
        assert source == tmp_path
        assert argv == ("show", commit + ":deploy/systemd/blueprint-pipeline-intake.service")
        return (0, text) if available else (1, "private git diagnostic")
    calls = []
    monkeypatch.setattr(deploy, "_git", git)
    monkeypatch.setattr(deploy, "_prepare_capture_transfer_runtime",
                        lambda **kw: calls.append(kw) or {"controls": "fixture"})
    if available:
        assert deploy._prepare_capture_transfer_from_source(tmp_path, commit) == {"controls": "fixture"}
        assert calls[0]["unit_text"] == text
        assert calls[0]["account"] == "blueprint"
    else:
        with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_capture_transfer_unit_unavailable$"):
            deploy._prepare_capture_transfer_from_source(tmp_path, commit)
        assert calls == []


@pytest.mark.parametrize('invalid_field', [None, 'store', 'phase', 'reason'])
def test_main_store_failure_projects_only_bounded_diagnostic(tmp_path, monkeypatch, capsys, invalid_field):
    _stub_main_break_glass_notes(monkeypatch, tmp_path)
    diagnostic = {'phase': 'verify_existing', 'store': 'generations', 'reason': 'metadata_mismatch',
                  'expected': {'uid': 1001, 'gid': 1002, 'mode': '0700', 'private': 'private-canary'},
                  'observed': {'uid': 0, 'gid': 1002, 'mode': '0755'}, 'private': 'private-canary'}
    if invalid_field:
        diagnostic[invalid_field] = 'private-canary'
    def refused(**kwargs):
        error = deploy.ControlPlaneDeployError('deploy_scene_retirement_store_unsafe')
        error.store_diagnostic = diagnostic
        raise error
    monkeypatch.setattr(deploy, 'deploy_control_plane_commit', refused)
    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 2
    text = capsys.readouterr().out
    blocked = json.loads(text)
    assert blocked['blockers'] == ['deploy_scene_retirement_store_unsafe']
    assert blocked['provider_mutation_performed'] is False
    assert 'private-canary' not in text
    if invalid_field:
        assert 'store_diagnostic' not in blocked
    else:
        assert blocked['store_diagnostic'] == {
            'phase': 'verify_existing', 'store': 'generations', 'reason': 'metadata_mismatch',
            'expected': {'uid': 1001, 'gid': 1002, 'mode': '0700'},
            'observed': {'uid': 0, 'gid': 1002, 'mode': '0755'}}


def _disabled_store_fixture(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    # Some cloud sandboxes map the real / and sticky /tmp owner to nobody.
    # Model these two host ancestors as root-owned without changing any inode,
    # mode or descriptor check, or normalizing the store paths under test.
    ancestors = {(path.stat().st_dev, path.stat().st_ino) for path in (Path('/'), Path('/tmp'))}
    original_open = access._open_owned
    def opened(*args, **kwargs):
        fd, info = original_open(*args, **kwargs)
        if (info.st_dev, info.st_ino) in ancestors:
            fields = list(info)
            fields[4] = 0
            info = os.stat_result(fields)
        return fd, info
    monkeypatch.setattr(access, '_open_owned', opened)
    host = tmp_path / 'host'
    (host / 'var/lib/blueprint').mkdir(parents=True)
    monkeypatch.setattr(access, '_POLICY_UID', os.getuid())
    monkeypatch.setattr(deploy, '_SCENE_RUNTIME_OWNER', os.getuid())
    monkeypatch.setattr(deploy, '_service_account_ids', lambda _: (os.getuid(), os.getgid()))
    return host, host / 'var/lib/blueprint/scene-retirement'


def test_canonical_deploy_provisions_only_declared_disabled_stores_and_preserves_records(tmp_path, monkeypatch):
    host, root = _disabled_store_fixture(tmp_path, monkeypatch)
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    (root / 'journals').mkdir(mode=0o700)
    (root / 'journals/processes').mkdir(mode=0o700)
    record = root / 'journals/processes/existing.json'
    record.write_bytes(b'{"retained":"original"}')
    before = record.stat()
    receipt = deploy._install_scene_retirement_stores(root_prefix=host)
    assert receipt['created_count'] == 5 and receipt['verified_count'] == 8
    assert receipt['authority_issued'] is False and receipt['cleanup_enabled'] is False
    expected = {'': 0o755, 'coordinator': 0o755, 'generations': 0o700, 'journals': 0o700,
        'journals/processes': 0o700, 'journals/retired': 0o700, 'journals.metadata': 0o750, 'consents': 0o700}
    for relative, mode in expected.items():
        info = (root / relative).stat()
        assert (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (os.getuid(), os.getgid(), mode)
    assert not list((root / 'generations').iterdir()) and not list((root / 'consents').iterdir())
    assert record.read_bytes() == b'{"retained":"original"}'
    assert (record.stat().st_dev, record.stat().st_ino, record.stat().st_mtime_ns) == (
        before.st_dev, before.st_ino, before.st_mtime_ns)
    again = deploy._install_scene_retirement_stores(root_prefix=host)
    assert again['created_count'] == 0 and again['verified_count'] == 8
    assert not list(host.rglob('*policy*'))


@pytest.mark.parametrize('fault', ['mode', 'link', 'file', 'ancestor'])
def test_disabled_store_complete_preflight_refuses_unsafe_existing_paths_before_writes(tmp_path, monkeypatch, fault):
    host, root = _disabled_store_fixture(tmp_path, monkeypatch)
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    store = root / 'generations'
    if fault == 'link':
        outside = tmp_path / 'retained'
        outside.mkdir()
        (outside / 'record').write_bytes(b'retained')
        store.symlink_to(outside, target_is_directory=True)
    elif fault == 'file':
        store.write_bytes(b'retained')
    else:
        store.mkdir(mode=0o777 if fault == 'mode' else 0o700)
        store.chmod(0o777 if fault == 'mode' else 0o700)
        (store / 'record').write_bytes(b'retained')
    if fault == 'ancestor':
        root.parent.chmod(0o777)
    with pytest.raises(deploy.ControlPlaneDeployError, match='deploy_scene_retirement_store_unsafe') as refusal:
        deploy._install_scene_retirement_stores(root_prefix=host)
    diagnostic = refusal.value.store_diagnostic
    assert diagnostic['store'] == ('parent' if fault == 'ancestor' else 'generations')
    assert diagnostic['phase'] == ('preflight_parent' if fault == 'ancestor' else 'verify_existing')
    assert diagnostic['reason'] == ('metadata_mismatch' if fault == 'mode' else 'path_access_validation')
    if fault == 'mode':
        assert diagnostic['expected'] == {'uid': os.getuid(), 'gid': os.getgid(), 'mode': '0700'}
        assert diagnostic['observed'] == {'uid': os.getuid(), 'gid': os.getgid(),
                                         'mode': f'{stat.S_IMODE(store.stat().st_mode):04o}'}
    assert str(host) not in json.dumps(diagnostic)
    assert not (root / 'coordinator').exists() and not (root / 'journals').exists()
    assert store.read_bytes() == b'retained' if fault == 'file' else (store / 'record').read_bytes() == b'retained'


def test_disabled_store_io_diagnostic_omits_private_error_path_and_preserves_denial(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    host, root = _disabled_store_fixture(tmp_path, monkeypatch)
    def denied(*args, **kwargs):
        raise PermissionError(errno.EACCES, 'private-canary-error', '/private-canary-path')
    monkeypatch.setattr(access, '_opened', denied)
    with pytest.raises(deploy.ControlPlaneDeployError, match='deploy_scene_retirement_store_unsafe') as refusal:
        deploy._install_scene_retirement_stores(root_prefix=host)
    assert refusal.value.store_diagnostic == {
        'phase': 'preflight_parent', 'store': 'parent', 'reason': 'io', 'errno': errno.EACCES}
    assert not root.exists()
    assert 'private-canary' not in json.dumps(refusal.value.store_diagnostic)


@pytest.mark.parametrize('field,index', [('uid', 4), ('gid', 5)])
def test_disabled_store_reports_exact_acquired_owner_mismatch_before_writes(tmp_path, monkeypatch, field, index):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    host, root = _disabled_store_fixture(tmp_path, monkeypatch)
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    store = root / 'generations'
    store.mkdir(mode=0o700)
    original_opened = access._opened
    @contextlib.contextmanager
    def observed(path, **kwargs):
        with original_opened(path, **kwargs) as (fd, info):
            if path == store:
                fields = list(info)
                fields[index] += 1
                info = os.stat_result(fields)
            yield fd, info
    monkeypatch.setattr(access, '_opened', observed)
    with pytest.raises(deploy.ControlPlaneDeployError, match='deploy_scene_retirement_store_unsafe') as refusal:
        deploy._install_scene_retirement_stores(root_prefix=host)
    expected = {'uid': os.getuid(), 'gid': os.getgid(), 'mode': '0700'}
    assert refusal.value.store_diagnostic == {
        'phase': 'verify_existing', 'store': 'generations', 'reason': 'metadata_mismatch',
        'expected': expected, 'observed': {**expected, field: expected[field] + 1}}
    assert not (root / 'coordinator').exists() and not (root / 'journals').exists()


def test_disabled_store_provision_never_closes_or_mutates_foreign_first_open_token(tmp_path, monkeypatch):
    host, root = _disabled_store_fixture(tmp_path, monkeypatch)
    foreign = tmp_path / 'retained-directory'
    foreign.mkdir(mode=0o755)
    original_open, original_close = os.open, os.close
    foreign_fd = original_open(foreign, os.O_RDONLY | os.O_DIRECTORY)
    before = os.fstat(foreign_fd)
    adopted = []
    def redirected(name, flags, *args, **kwargs):
        if name == 'coordinator' and (root / 'coordinator').exists():
            adopted.append(name)
            return foreign_fd
        return original_open(name, flags, *args, **kwargs)
    monkeypatch.setattr(os, 'open', redirected)
    try:
        with pytest.raises(deploy.ControlPlaneDeployError, match='deploy_scene_retirement_store_unsafe'):
            deploy._install_scene_retirement_stores(root_prefix=host)
        after = os.fstat(foreign_fd)
        assert adopted == ['coordinator']
        assert (before.st_dev, before.st_ino, before.st_mode, before.st_uid, before.st_gid) == (
            after.st_dev, after.st_ino, after.st_mode, after.st_uid, after.st_gid)
        assert not (root / 'generations').exists()
    finally:
        original_close(foreign_fd)


class _FakeSystemd:
    """``systemctl show`` answers for drain tests; every other host command fails."""

    def __init__(self, unit_states: list[dict[str, str]], trigger_state: str = "inactive") -> None:
        self.unit_states = list(unit_states)
        self.trigger_state = trigger_state
        self.calls: list[list[str]] = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(list(argv))
        if argv[:2] != ["systemctl", "show"]:
            pytest.fail(f"host command {argv}")
        if argv[2].endswith(".timer"):
            fields = {"ActiveState": self.trigger_state}
        else:
            fields = self.unit_states[0] if len(self.unit_states) == 1 else self.unit_states.pop(0)
        stdout = "".join(f"{name}={value}\n" for name, value in fields.items())
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def _unit(state: str, pid: str = "0", load: str = "loaded") -> dict[str, str]:
    return {"LoadState": load, "ActiveState": state, "MainPID": pid,
            "TriggeredBy": "blueprint-task-evaluation-scene-progression.timer"}


def test_drain_waits_only_for_the_run_already_in_flight(monkeypatch) -> None:
    systemd = _FakeSystemd([_unit("activating", "4242"), _unit("activating", "4242"), _unit("inactive")])
    monkeypatch.setattr(deploy.subprocess, "run", systemd)
    monkeypatch.setattr(deploy.time, "sleep", lambda _seconds: None)

    drained = deploy._drain_service_units(
        ("blueprint-task-evaluation-scene-progression.service",), wait_seconds=1800
    )

    assert list(drained) == ["blueprint-task-evaluation-scene-progression.service"]
    assert sum(call[2].endswith(".service") for call in systemd.calls) == 3


def test_drain_refuses_while_a_trigger_could_start_another_run(monkeypatch) -> None:
    monkeypatch.setattr(deploy.subprocess, "run", _FakeSystemd([_unit("inactive")], trigger_state="active"))

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_drain_trigger_active"):
        deploy._drain_service_units(
            ("blueprint-task-evaluation-scene-progression.service",), wait_seconds=1800
        )


def test_drain_times_out_instead_of_waiting_forever(monkeypatch) -> None:
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(deploy.time, "monotonic", lambda: float(next(clock)))
    monkeypatch.setattr(deploy.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(deploy.subprocess, "run", _FakeSystemd([_unit("activating", "4242")]))

    with pytest.raises(deploy.ControlPlaneDeployError,
                       match="deploy_drain_timeout:blueprint-task-evaluation-scene-progression.service"):
        deploy._drain_service_units(
            ("blueprint-task-evaluation-scene-progression.service",), wait_seconds=300
        )


def test_drain_accepts_an_uninstalled_unit_and_refuses_a_foreign_name(monkeypatch) -> None:
    monkeypatch.setattr(deploy.subprocess, "run", _FakeSystemd([_unit("inactive", load="not-found")]))
    assert list(deploy._drain_service_units(("blueprint-absent.service",), wait_seconds=0)) == [
        "blueprint-absent.service"
    ]
    for name in ("sshd.service", "blueprint-x.timer", "blueprint-$(id).service"):
        with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_drain_unit_invalid"):
            deploy._drain_service_units((name,), wait_seconds=0)


PROGRESSION = "blueprint-task-evaluation-scene-progression.service"
PROGRESSION_TIMER = "blueprint-task-evaluation-scene-progression.timer"


def _drain_harness(monkeypatch, tmp_path, *, trigger=PROGRESSION_TIMER, drain=None):
    """A deploy whose only live watcher is the progression timer; records each host step."""
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    order: list[object] = []
    timer_state = {"state": "active"}

    def unit_states(installed):
        return {
            entry["unit"]: {"enabled": "enabled", **timer_state}
            for entry in installed
            if entry["unit"] == PROGRESSION_TIMER
        }

    def quiesce(before):
        active = sorted(unit for unit, state in before.items() if state.get("state") == "active")
        order.append(("quiesce", tuple(active)))
        timer_state["state"] = "inactive"
        return [{"unit": unit, "state": "inactive"} for unit in active]

    @contextlib.contextmanager
    def gate(_locks):
        order.append("gate")
        yield []

    def restore(installed, *, before, **_kwargs):
        order.append(("restore", tuple(entry["unit"] for entry in installed),
                      tuple(sorted(unit for unit, state in before.items() if state.get("state") == "active"))))
        timer_state["state"] = "active"
        return []

    monkeypatch.setattr(deploy, "_installed_path_unit_states", unit_states)
    monkeypatch.setattr(deploy, "_quiesce_active_path_units", quiesce)
    monkeypatch.setattr(deploy, "_holding_paid_launch_gate", gate)
    monkeypatch.setattr(deploy, "_restore_installed_path_units", restore)
    monkeypatch.setattr(deploy, "_verify_deferred_path_unit_starts", lambda *_a, **_k: None)
    monkeypatch.setattr(deploy, "_systemd_show", lambda unit, *_props: {"TriggeredBy": trigger})
    monkeypatch.setattr(
        deploy,
        "_drain_service_units",
        drain or (lambda units, *, wait_seconds: order.append(("drain", tuple(units), wait_seconds))
                  or dict.fromkeys(units, 12.5)),
    )
    stage = deploy.stage_task_evaluation_control_plane_release
    monkeypatch.setattr(
        deploy, "stage_task_evaluation_control_plane_release",
        lambda **stage_kwargs: order.append("stage") or stage(**stage_kwargs),
    )
    return kwargs, order


def test_drain_stops_only_its_triggers_before_the_paid_gate_and_full_quiesce(
    tmp_path, monkeypatch
) -> None:
    kwargs, order = _drain_harness(monkeypatch, tmp_path)

    receipt = deploy.deploy_control_plane_commit(
        **kwargs, drain_units=(PROGRESSION,), drain_seconds=1800,
    )

    # The release is built before anything pauses. Then the spend guard and
    # every other watcher stay live while runs finish: only the drained
    # service's own trigger stops before the gate is taken.
    assert order[:6] == [
        "stage",
        ("quiesce", (PROGRESSION_TIMER,)),
        ("drain", (PROGRESSION,), 1800),
        "gate",
        # The full quiesce still records the trigger's true prior intent ...
        ("quiesce", (PROGRESSION_TIMER,)),
        "stage",  # the activation, which moves the release link
    ]
    # ... so the deploy's own restore re-arms it at the end.
    assert any(step[0] == "restore" and PROGRESSION_TIMER in step[2]
               for step in order if isinstance(step, tuple))
    assert receipt["drained_units"] == {PROGRESSION: 12.5}


def test_a_failed_drain_restarts_its_triggers_and_never_takes_the_gate(
    tmp_path, monkeypatch
) -> None:
    def timeout(units, *, wait_seconds):
        raise deploy.ControlPlaneDeployError(f"deploy_drain_timeout:{units[0]}")

    kwargs, order = _drain_harness(monkeypatch, tmp_path, drain=timeout)

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_drain_timeout"):
        deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    assert "gate" not in order
    assert order[-1] == ("restore", (PROGRESSION_TIMER,), (PROGRESSION_TIMER,))


def test_a_later_deploy_failure_rearms_drained_triggers(tmp_path, monkeypatch) -> None:
    kwargs, order = _drain_harness(monkeypatch, tmp_path)

    def failing_scene_runtime(**_kwargs):
        order.append("scene_runtime")
        raise deploy.ControlPlaneDeployError("deploy_scene_retirement_runtime_unproven")

    monkeypatch.setattr(deploy, "_prepare_scene_retirement_runtime", failing_scene_runtime)

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_scene_retirement_runtime_unproven"):
        deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    assert order.index("gate") < order.index("scene_runtime")
    restores = [step for step in order if isinstance(step, tuple) and step[0] == "restore"]
    assert restores and all(PROGRESSION_TIMER in step[2] for step in restores)


def test_a_failed_release_build_never_pauses_a_trigger_or_a_launch(tmp_path, monkeypatch) -> None:
    """The build writes only this commit's own trees: its failure has nothing to restore."""
    kwargs, order = _drain_harness(monkeypatch, tmp_path)

    def failing_stage(**_kwargs):
        order.append("stage")
        raise deploy.ControlPlaneDeployError("deploy_release_stage_failed")

    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release", failing_stage)

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_release_stage_failed"):
        deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    assert order == ["stage"]


def test_drain_refuses_a_trigger_the_deploy_does_not_restore(tmp_path, monkeypatch) -> None:
    kwargs, order = _drain_harness(monkeypatch, tmp_path, trigger="blueprint-unmanaged.timer")

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_drain_trigger_unmanaged"):
        deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    # Refused before the build, not after it: no trigger, gate or release moved.
    assert order == []


def test_the_atlas_provider_poll_keeps_running_through_a_deploy(tmp_path, monkeypatch) -> None:
    """Polling an operation already bought cannot spend, so no deploy stops it (2026-10-30)."""
    kwargs, _order = _drain_harness(monkeypatch, tmp_path)
    snapshot = deploy._installed_path_unit_states
    quiesce_candidates: list[str] = []
    rearmed: list[tuple[str, ...]] = []

    def observed(installed):
        quiesce_candidates.extend(entry["unit"] for entry in installed)
        return snapshot(installed)

    def restore(installed, *, before, always_arm_units=(), **_kwargs):
        rearmed.append(tuple(always_arm_units))
        return []

    monkeypatch.setattr(deploy, "_installed_path_unit_states", observed)
    monkeypatch.setattr(deploy, "_restore_installed_path_units", restore)

    deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    exempt = set(deploy.DEPLOY_EXEMPT_TRIGGER_UNITS)
    assert exempt == {"blueprint-website-atlas-provider-poll.timer", "blueprint-website-atlas-provider-poll.path",
                      "blueprint-gpu-spend-guard.timer"}
    # Every watcher the drain and the full quiesce may stop is snapshotted first; the poll never is.
    assert PROGRESSION_TIMER in quiesce_candidates and not exempt & set(quiesce_candidates)
    assert "blueprint-website-atlas-preview.timer" in quiesce_candidates
    # The deploy still installs the units and re-arms the triggers as no-spend watchers.
    assert exempt <= set(deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS) and rearmed and exempt <= set(rearmed[-1])


def test_two_releases_in_a_row_never_stop_the_spend_guard_that_keeps_the_budget_report_fresh(
        tmp_path, monkeypatch) -> None:
    """Paid admissions need a budget report at most 5 min old; only the guard writes it (2026-11-16)."""
    guard = "blueprint-gpu-spend-guard.timer"
    snapshotted: list[str] = []
    stopped: list[str] = []
    rearmed: list[set[str]] = []
    for name, commit in (("first", "a" * 40), ("second", "b" * 40)):
        (tmp_path / name).mkdir()
        kwargs = _stub_host_deploy(monkeypatch, tmp_path / name, commit)

        def states(installed):
            snapshotted.extend(entry["unit"] for entry in installed)
            return {entry["unit"]: {"enabled": "enabled", "state": "active"} for entry in installed}

        def restore(installed, *, before, always_arm_units=(), **_kwargs):
            rearmed.append(set(always_arm_units))
            return []

        monkeypatch.setattr(deploy, "_installed_path_unit_states", states)
        monkeypatch.setattr(deploy, "_quiesce_active_path_units",
                            lambda before: stopped.extend(before) or [])
        monkeypatch.setattr(deploy, "_restore_installed_path_units", restore)
        monkeypatch.setattr(deploy, "_verify_deferred_path_unit_starts", lambda *_a, **_k: None)
        deploy.deploy_control_plane_commit(**kwargs)

    assert "blueprint-website-atlas-preview.timer" in stopped
    assert guard not in snapshotted and guard not in stopped
    assert len(rearmed) == 2 and all(guard in units for units in rearmed)


GUARD = "blueprint-gpu-spend-guard.timer"


def _switch_order(monkeypatch, tmp_path, *, fail_install: bool = False):
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, "c" * 40)
    order: list[object] = []

    def recorded(name, result=None, error=None):
        def step(*args, **kwargs):
            order.append(name)
            if error is not None:
                raise error
            return result(*args) if callable(result) else result
        return step
    def paused(units, attempted=None):
        attempted = [] if attempted is None else attempted
        attempted.extend(units)
        return attempted
    monkeypatch.setattr(deploy, "_pause_triggers_across_switch", lambda units, **kw: recorded("pause")() or paused(
        units, kw.get("attempted")))
    monkeypatch.setattr(deploy, "_resume_triggers_after_switch",
                        recorded("resume", lambda units: [{"unit": unit} for unit in units]))
    monkeypatch.setattr(deploy, "_move_source_checkout", recorded("move"))
    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", recorded("retire_unshipped", []))
    monkeypatch.setattr(deploy, "_install_release_systemd_units", recorded(
        "install_units", [], deploy.ControlPlaneDeployError("deploy_systemd_unit_install_failed:x")
        if fail_install else None))
    monkeypatch.setattr(deploy, "_install_scene_object_discovery_runtime_directories", recorded("after_units", []))
    monkeypatch.setattr(deploy, "_restart_units", recorded("restart_intake", []))
    monkeypatch.setattr(deploy, "_restore_installed_path_units", recorded("rearm_all", []))
    return kwargs, order


def test_the_spend_guard_is_stopped_only_across_the_switch_and_started_first_after_it(tmp_path, monkeypatch):
    """The budget report never goes stale: the guard misses one switch (~30 s), not the whole 6-7 min pause."""
    kwargs, order = _switch_order(monkeypatch, tmp_path)
    receipt = deploy.deploy_control_plane_commit(**kwargs)
    assert order == ["retire_unshipped", "pause", "move", "install_units", "resume", "after_units",
                     "restart_intake", "rearm_all"]
    assert deploy.SWITCH_PAUSED_TRIGGER_UNITS == (GUARD,) and GUARD in deploy.DEPLOY_EXEMPT_TRIGGER_UNITS
    assert receipt["switch_pause"]["units"] == [GUARD] and receipt["switch_pause"]["resumed"] == [{"unit": GUARD}]
    assert 0 <= receipt["switch_pause"]["seconds"] < 60
    # Its timer fires again 15-25 s after the restart, and a run writes the report within seconds of starting.
    timer = (Path(deploy.__file__).resolve().parents[1] / "deploy/systemd" / GUARD).read_text().splitlines()
    assert {"OnActiveSec=15s", "RandomizedDelaySec=10s", "OnUnitInactiveSec=1min"} <= set(timer)


@pytest.mark.parametrize("returning", ["returned", "raises", "guard_will_not_stop"])
def test_the_spend_guard_is_stopped_across_the_return_to_the_previous_release_and_always_started_again(
        tmp_path, monkeypatch, returning):
    """Probe PA1: an intake that will not start sends the link and unit files back; the guard is stopped meanwhile."""
    kwargs, order = _switch_order(monkeypatch, tmp_path)

    def restart(_units):
        order.append("restart_intake")
        raise deploy.ControlPlaneDeployError("deploy_unit_restart_failed:blueprint-pipeline-intake.service")

    def back(**_kwargs):
        order.append("return_link_and_units")
        if returning == "raises":
            raise RuntimeError("an unexpected fault on the way back")
        return {"status": "returned"}

    def pause(units, attempted=None, **_kwargs):
        order.append("pause")
        attempted = [] if attempted is None else attempted
        attempted.extend(units)
        if returning == "guard_will_not_stop" and order.count("pause") == 2:
            raise deploy.ControlPlaneDeployError(f"deploy_switch_pause_failed:{GUARD}")
        return attempted
    monkeypatch.setattr(deploy, "_restart_units", restart)
    monkeypatch.setattr(deploy, "_return_to_previous_release", back)
    monkeypatch.setattr(deploy, "_pause_triggers_across_switch", pause)
    with pytest.raises((deploy.ControlPlaneDeployError, RuntimeError)):
        deploy.deploy_control_plane_commit(**kwargs)
    at = order.index("return_link_and_units")
    assert order[at - 2:at] == ["restart_intake", "pause"]  # stopped first (or tried: a stuck guard never blocks)
    assert order[at + 1] == "resume"  # started again whatever the return did
    assert order.count("resume") == 2


def _guard_host(monkeypatch, *, stop=None, probes=("active", "inactive")):
    """The real pause and resume over a fake systemctl: the timer's state, and what was asked."""
    timer, calls, answers = {"state": "active"}, [], iter(probes)

    def unit_state(unit, **_kwargs):
        answer = next(answers, None)
        if answer is None:
            raise deploy.ControlPlaneDeployError(f"deploy_systemd_state_probe_failed:{unit}:is-active")
        return {"enabled": "enabled", "state": answer}

    def verb(name, unit, *, timeout=None):
        calls.append((name, unit, timeout))
        if stop is not None:
            raise stop
        timer["state"] = "inactive"

    def systemctl(argv, **_kwargs):
        calls.append(tuple(argv[1:]))
        if argv[1] == "start":
            timer["state"] = "active"
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
    monkeypatch.setattr(deploy, "_systemd_unit_state", unit_state)
    monkeypatch.setattr(deploy, "_systemctl_verb", verb)
    monkeypatch.setattr(deploy, "_active_door_holds", lambda _root: ({}, None))
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    return timer, calls


def _restart_then_return(monkeypatch, tmp_path, *, on_return_pause):
    """The forward switch as stubbed; then intake fails and the return's pause meets ``on_return_pause``."""
    real_pause, real_resume = deploy._pause_triggers_across_switch, deploy._resume_triggers_after_switch
    kwargs, order = _switch_order(monkeypatch, tmp_path)
    state = {}

    def pause(units, **kw):
        order.append("pause")
        if order.count("pause") == 1:
            return kw["attempted"]
        state["timer"], state["calls"] = _guard_host(monkeypatch, **on_return_pause)
        return real_pause(units, **kw)

    def resume(units):
        order.append(("resume", tuple(units)))
        return real_resume(units) if "timer" in state else []

    def restart(_units):
        order.append("restart_intake")
        raise deploy.ControlPlaneDeployError("deploy_unit_restart_failed:blueprint-pipeline-intake.service")
    monkeypatch.setattr(deploy, "_pause_triggers_across_switch", pause)
    monkeypatch.setattr(deploy, "_resume_triggers_after_switch", resume)
    monkeypatch.setattr(deploy, "_restart_units", restart)
    monkeypatch.setattr(deploy, "_return_to_previous_release",
                        lambda **_k: order.append("return_link_and_units")
                        or {"status": "returned", "source_commit": "a" * 40})
    return kwargs, order, state


def test_a_stop_that_worked_before_its_state_check_failed_is_still_started_again_after_the_return(
        tmp_path, monkeypatch):
    """Probe PA3: the stop takes effect, the state probe after it fails; the guard must not stay stopped."""
    kwargs, order, state = _restart_then_return(monkeypatch, tmp_path, on_return_pause={"probes": ("active",)})
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_unit_restart_failed") as caught:
        deploy.deploy_control_plane_commit(**kwargs)
    assert "return_link_and_units" in order and state["timer"]["state"] == "active"
    assert ("resume", (GUARD,)) in order and ("start", GUARD) in state["calls"]
    assert caught.value.switch_pause_error.startswith("ControlPlaneDeployError:deploy_systemd_state_probe_failed")


@pytest.mark.parametrize("stop", [OSError("systemctl not runnable"),
                                  subprocess.TimeoutExpired(["systemctl", "stop", GUARD], 30)])
def test_a_stop_that_raises_or_hangs_never_keeps_the_release_from_going_back_or_masks_its_error(
        tmp_path, monkeypatch, stop):
    """Probe PA4: the original restart error is the one reported, the release goes back, the guard starts again."""
    kwargs, order, state = _restart_then_return(monkeypatch, tmp_path, on_return_pause={"stop": stop})
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_unit_restart_failed") as caught:
        deploy.deploy_control_plane_commit(**kwargs)
    assert "return_link_and_units" in order and state["timer"]["state"] == "active"
    assert ("stop", GUARD, deploy.SWITCH_PAUSE_STOP_TIMEOUT_SECONDS) in state["calls"]
    assert caught.value.switch_pause_error.startswith(type(stop).__name__)
    assert deploy._release_return_fields(caught.value)["switch_pause_error"] == caught.value.switch_pause_error


def test_a_forward_pause_that_fails_after_its_stop_starts_the_guard_again_on_the_way_out(tmp_path, monkeypatch):
    """The same shape before the switch: the deploy stops there, and the guard is not left stopped."""
    real_pause, real_resume = deploy._pause_triggers_across_switch, deploy._resume_triggers_after_switch
    kwargs, order = _switch_order(monkeypatch, tmp_path)
    timer, calls = _guard_host(monkeypatch, probes=("active",))
    monkeypatch.setattr(deploy, "_pause_triggers_across_switch", real_pause)
    monkeypatch.setattr(deploy, "_resume_triggers_after_switch", real_resume)
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_systemd_state_probe_failed"):
        deploy.deploy_control_plane_commit(**kwargs)
    assert "move" not in order and timer["state"] == "active" and ("start", GUARD) in calls


def test_starting_the_guard_again_never_raises_on_the_way_out(monkeypatch):
    """It runs while a failure unwinds: a systemctl that cannot run or hangs is recorded, never raised over it."""
    def broken(argv, **kwargs):
        assert kwargs.get("timeout") == deploy.SWITCH_PAUSE_STOP_TIMEOUT_SECONDS
        raise OSError("systemctl not runnable") if argv[1] == "daemon-reload" else subprocess.TimeoutExpired(argv, 30)
    monkeypatch.setattr(deploy.subprocess, "run", broken)
    assert deploy._resume_triggers_after_switch([GUARD]) == [{"unit": GUARD, "reloaded": False, "started": False}]


def test_a_failure_inside_the_switch_starts_the_spend_guard_again(tmp_path, monkeypatch):
    kwargs, order = _switch_order(monkeypatch, tmp_path, fail_install=True)
    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_systemd_unit_install_failed"):
        deploy.deploy_control_plane_commit(**kwargs)
    assert order[:4] == ["retire_unshipped", "pause", "move", "install_units"] and "resume" in order[4:]


def test_the_switch_pause_stops_only_an_active_unheld_guard_and_restarts_it_after_a_reload(tmp_path, monkeypatch):
    calls, state = [], {"active": "active"}

    def systemctl(argv, **_kwargs):
        calls.append(tuple(argv[1:]))
        if argv[1] == "stop":
            state["active"] = "inactive"
        stdout = {"is-enabled": "enabled", "is-active": state["active"]}.get(argv[1], "")
        return subprocess.CompletedProcess(argv, 0, stdout=stdout + "\n", stderr="")
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    holds = tmp_path / "holds"
    assert deploy._pause_triggers_across_switch((GUARD,), door_holds_dir=holds) == [GUARD]
    assert ("stop", GUARD) in calls
    calls.clear()
    assert deploy._resume_triggers_after_switch([GUARD]) == [{"unit": GUARD, "reloaded": True, "started": True}]
    assert calls == [("daemon-reload",), ("start", GUARD)]
    calls.clear()
    assert deploy._pause_triggers_across_switch((GUARD,), door_holds_dir=holds) == []  # already stopped: left alone
    assert ("stop", GUARD) not in calls
    monkeypatch.setattr(deploy, "_active_door_holds", lambda _root: ({GUARD: {"owner": "o"}}, None))
    state["active"] = "active"
    calls.clear()
    assert deploy._pause_triggers_across_switch((GUARD,), door_holds_dir=holds) == []  # an owner's hold stands
    assert calls == []


def test_a_deploy_arms_a_newly_installed_provider_poll_trigger_as_no_spend(monkeypatch) -> None:
    unit, calls, state = "blueprint-website-atlas-provider-poll.path", [], {"enabled": "disabled", "active": "inactive"}

    def completed(argv, **kwargs):
        calls.append(tuple(argv))
        if argv[1:2] == ["enable"]:
            state["enabled"] = "enabled"
        elif argv[1:2] == ["restart"]:
            state["active"] = "active"
        stdout = {"is-enabled": state["enabled"], "is-active": state["active"]}.get(argv[1], "")
        return subprocess.CompletedProcess(argv, 0, stdout=stdout + "\n", stderr="")

    monkeypatch.setattr(deploy.subprocess, "run", completed)
    restored = deploy._restore_installed_path_units(
        [{"unit": unit}], before={}, arm_path_units=False,
        always_arm_units=(*deploy.DEFAULT_ALWAYS_ARM_PATH_UNITS, *deploy.DEPLOY_EXEMPT_TRIGGER_UNITS))

    assert ("systemctl", "enable", unit) in calls and ("systemctl", "restart", unit) in calls
    assert restored[0]["requested_intent"] == "arm_no_spend"
    assert restored[0]["after"] == {"enabled": "enabled", "state": "active"}


def test_deploy_without_drain_units_never_waits(tmp_path, monkeypatch) -> None:
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, "e" * 40)
    monkeypatch.setattr(deploy, "_drain_service_units", lambda *_a, **_k: pytest.fail("drained"))

    receipt = deploy.deploy_control_plane_commit(**kwargs)

    assert receipt["drained_units"] == {}


def test_cli_passes_drain_units_and_budget(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(deploy, "_require_trusted_deploy_source", lambda *_args: None)
    monkeypatch.setattr(
        deploy, "deploy_control_plane_commit",
        lambda **kwargs: captured.update(kwargs) or {"status": "deployed", "blockers": []},
    )
    monkeypatch.setattr(deploy, "_finalize_deploy_receipt", lambda receipt, **_kwargs: receipt)
    monkeypatch.setattr(deploy, "_run_deploy_with_signal_cleanup", lambda run: run())

    assert deploy.main([
        "--source-repo", str(tmp_path), "--source-commit", "f" * 40,
        "--release-root", str(tmp_path / "r"), "--state-root", str(tmp_path / "s"),
        "--active-link", str(tmp_path / "a"), "--iteration",
        "--drain-unit", "blueprint-a.service", "--drain-unit", "blueprint-b.service",
        "--drain-seconds", "1800",
    ]) == 0
    assert captured["drain_units"] == ("blueprint-a.service", "blueprint-b.service")
    assert captured["drain_seconds"] == 1800.0


def test_cli_waits_an_hour_for_the_attestation_unless_told_otherwise(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(deploy, "_require_trusted_deploy_source", lambda *_args: None)
    monkeypatch.setattr(
        deploy, "deploy_control_plane_commit",
        lambda **kwargs: captured.update(kwargs) or {"status": "deployed", "blockers": []},
    )
    monkeypatch.setattr(deploy, "_finalize_deploy_receipt", lambda receipt, **_kwargs: receipt)
    monkeypatch.setattr(deploy, "_run_deploy_with_signal_cleanup", lambda run: run())
    arguments = [
        "--source-repo", str(tmp_path), "--source-commit", "f" * 40,
        "--release-root", str(tmp_path / "r"), "--state-root", str(tmp_path / "s"),
        "--active-link", str(tmp_path / "a"), "--iteration",
    ]

    assert deploy.main(arguments) == 0
    assert captured["attestation_wait_seconds"] == 3600.0

    assert deploy.main([*arguments, "--attestation-wait-seconds", "120"]) == 0
    assert captured["attestation_wait_seconds"] == 120.0


def test_the_attestation_wait_follows_the_build_and_precedes_every_pause(tmp_path, monkeypatch) -> None:
    kwargs, order = _recording_deploy(monkeypatch, tmp_path)
    monkeypatch.setattr(
        deploy, "_await_scene_source_attestation",
        lambda commit, *, max_seconds: order.append(("await", commit, max_seconds))
        or {"status": "listed", "polls": 3, "wait_seconds": 61.5},
    )

    receipt = deploy.deploy_control_plane_commit(
        **kwargs, drain_units=(PROGRESSION,), drain_seconds=1800, attestation_wait_seconds=900,
    )

    labels = [step if isinstance(step, str) else step[0] for step in order]
    assert labels[:4] == ["capture", "stage", "provision", "await"]
    assert ("await", "d" * 40, 900) in order
    # The trusted verification stays where it was, after every pause.
    assert labels.index("await") < labels.index("quiesce") < labels.index("gate") < labels.index("scene_runtime")
    assert receipt["attestation_wait_seconds"] == 61.5
    assert receipt["attestation_wait"]["status"] == "listed"
    assert "scene_source_attestation_listed" in receipt["stage_timings_seconds"]


def test_the_receipt_reports_whether_this_deploy_created_the_release_checkout(tmp_path, monkeypatch) -> None:
    """It read the activating call, which always finds the checkout, so it always said False."""
    commit = "d" * 40
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, commit)
    calls: list[bool] = []

    def staged(**stage_kwargs):
        calls.append(stage_kwargs["activate"])
        return {"source_commit": commit, "release_path": str(tmp_path / "release"),
                "created_release_checkout": not stage_kwargs["activate"]}

    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release", staged)

    receipt = deploy.deploy_control_plane_commit(**kwargs)

    assert calls == [False, True]
    assert receipt["created_release_checkout"] is True


def test_a_commit_without_an_attestation_fails_with_nothing_paused(tmp_path, monkeypatch) -> None:
    """Before the wait, this failed at the same check with every trigger already stopped."""
    kwargs, order = _recording_deploy(monkeypatch, tmp_path)

    def expired(_commit, *, max_seconds):
        order.append("await")
        raise deploy._scene_source_attestation_wait_failure("deadline")

    monkeypatch.setattr(deploy, "_await_scene_source_attestation", expired)

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_scene_retirement_runtime_unproven") as failure:
        deploy.deploy_control_plane_commit(
            **kwargs, drain_units=(PROGRESSION,), drain_seconds=1800, attestation_wait_seconds=900,
        )

    assert order == ["capture", "stage", "provision", "await"]
    assert failure.value.runtime_diagnostic == {"phase": "await_attestation", "reason": "deadline"}


def test_a_listed_attestation_never_replaces_the_trusted_verification(tmp_path, monkeypatch) -> None:
    kwargs, order = _recording_deploy(monkeypatch, tmp_path)
    monkeypatch.setattr(
        deploy, "_await_scene_source_attestation",
        lambda _commit, *, max_seconds: {"status": "listed", "polls": 1, "wait_seconds": 0.0},
    )

    def refuses(**_kwargs):
        order.append("scene_runtime")
        raise deploy.ControlPlaneDeployError("deploy_scene_retirement_runtime_unproven")

    monkeypatch.setattr(deploy, "_prepare_scene_retirement_runtime", refuses)

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_scene_retirement_runtime_unproven"):
        deploy.deploy_control_plane_commit(
            **kwargs, drain_units=(PROGRESSION,), drain_seconds=1800, attestation_wait_seconds=900,
        )

    labels = [step if isinstance(step, str) else step[0] for step in order]
    assert "scene_runtime" in labels
    assert "source" not in labels and "activate" not in labels and "restart" not in labels


def test_an_unmerged_canary_never_waits_for_main_ci(tmp_path, monkeypatch) -> None:
    commit = "d" * 40
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, commit)
    waited: list[float] = []
    monkeypatch.setattr(
        deploy, "_await_scene_source_attestation",
        lambda _commit, *, max_seconds: waited.append(max_seconds)
        or {"status": "not_requested", "polls": 0, "wait_seconds": 0.0},
    )
    kwargs["release_provenance"] = None
    monkeypatch.setattr(deploy, "_git", lambda *_args, **_kwargs: (0, "origin/feature"))

    deploy.deploy_control_plane_commit(**kwargs, iteration=True, canary=True, attestation_wait_seconds=3600)

    assert waited == [0]


class _AttestationPollWorld:
    """A fake clock and a scripted GitHub. Sleeping is the only thing that moves time."""

    def __init__(self, monkeypatch, tmp_path, *, listing=(), runs=None, remaining=None):
        self.now = 1000.0
        self.epoch = 1_793_000_000.0
        self.reset = self.epoch + 3600
        self.reads: list[str] = []
        self.sleeps: list[float] = []
        self.listing = list(listing)
        self.runs = runs
        self.remaining = remaining
        monkeypatch.setattr(deploy.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(deploy.time, "time", lambda: self.epoch + (self.now - 1000.0))
        monkeypatch.setattr(deploy.time, "sleep", self.sleep)
        monkeypatch.setattr(deploy, "_scene_source_public_read", self.read)
        monkeypatch.setattr(deploy, "_SCENE_SOURCE_ATTESTATIONS", tmp_path / "held")
        for name in ("_scene_source_delivery", "_scene_source_attestation"):
            monkeypatch.setattr(deploy, name, lambda *_a, **_k: pytest.fail("the wait must not acquire or verify proof"))

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def headers(self):
        if self.remaining is None:
            return {}
        if self.epoch + (self.now - 1000.0) >= self.reset:
            self.remaining, self.reset = 60, self.reset + 3600
        self.remaining -= 1
        assert self.remaining >= 0, "the wait spent every request GitHub allows this host"
        return {"x-ratelimit-remaining": str(self.remaining), "x-ratelimit-reset": str(self.reset)}

    def read(self, url, *, deadline, cap):
        self.reads.append(url)
        headers = self.headers()
        if "/actions/runs?" in url:
            return 200, self.runs if self.runs is not None else {"workflow_runs": []}, headers
        status, body = self.listing.pop(0) if self.listing else (404, None)
        return status, body, headers


LISTED = (200, {"attestations": [{"bundle": {}}]})
COMMIT = "d" * 40


def test_the_wait_polls_the_digest_addressed_endpoint_until_listed(monkeypatch, tmp_path) -> None:
    world = _AttestationPollWorld(monkeypatch, tmp_path, listing=[(404, None), (404, None), LISTED])

    outcome = deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)

    selector = hashlib.sha256(deploy._scene_source_selector_bytes(COMMIT)).hexdigest()
    listings = [url for url in world.reads if "/attestations/" in url]
    assert listings == [
        f"https://api.github.com/repos/ognjhunt/BlueprintCapturePipeline/attestations/sha256:{selector}?per_page=1"
    ] * 3
    assert outcome == {"status": "listed", "polls": 3, "wait_seconds": 60.0}
    assert world.sleeps == [30.0, 30.0]


@pytest.mark.parametrize("not_yet", [
    (0, None), (403, None), (429, None), (500, None), (502, None),
    (200, None), (200, {}), (200, {"attestations": []}), (200, []),
])
def test_every_read_that_lists_nothing_only_means_not_yet(monkeypatch, tmp_path, not_yet) -> None:
    _AttestationPollWorld(monkeypatch, tmp_path, listing=[not_yet, LISTED])

    assert deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)["status"] == "listed"


def test_the_wait_fails_at_its_bound_with_the_existing_error(monkeypatch, tmp_path) -> None:
    world = _AttestationPollWorld(monkeypatch, tmp_path)

    with pytest.raises(deploy.ControlPlaneDeployError, match="^deploy_scene_retirement_runtime_unproven$") as failure:
        deploy._await_scene_source_attestation(COMMIT, max_seconds=100)

    assert failure.value.runtime_diagnostic == {"phase": "await_attestation", "reason": "deadline"}
    assert world.now == 1100.0


def _run(status="completed", conclusion="failure", path=".github/workflows/ci.yml", sha=COMMIT):
    return {"path": path, "head_sha": sha, "status": status, "conclusion": conclusion}


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
def test_the_wait_stops_once_main_ci_finished_without_an_attestation(monkeypatch, tmp_path, conclusion) -> None:
    """7 of 41 main runs ended red on 2026-10-31: none of them would ever have attested."""
    world = _AttestationPollWorld(
        monkeypatch, tmp_path, runs={"workflow_runs": [_run(conclusion=conclusion)]},
    )

    with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_scene_retirement_runtime_unproven") as failure:
        deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)

    assert failure.value.runtime_diagnostic == {
        "phase": "await_attestation", "reason": "ci_finished_without_attestation"}
    assert world.sleeps == []


@pytest.mark.parametrize("runs", [
    {"workflow_runs": []},
    {"workflow_runs": [_run(status="queued", conclusion=None)]},
    {"workflow_runs": [_run(status="in_progress", conclusion=None)]},
    {"workflow_runs": [_run(conclusion="success")]},
    {"workflow_runs": [_run(path=".github/workflows/codeql.yml")]},
    {"workflow_runs": [_run(sha="e" * 40)]},
    {"workflow_runs": [_run(), _run(status="in_progress", conclusion=None)]},
    {"message": "API rate limit exceeded"},
    None,
])
def test_the_wait_keeps_waiting_while_ci_could_still_attest(monkeypatch, tmp_path, runs) -> None:
    _AttestationPollWorld(
        monkeypatch, tmp_path, listing=[(404, None), (404, None), LISTED], runs=runs or {"message": "x"},
    )

    assert deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)["status"] == "listed"


def test_a_listing_is_read_before_a_finished_run_can_stop_the_wait(monkeypatch, tmp_path) -> None:
    """A run can attest the source and then fail a later step: that proof is still usable."""
    _AttestationPollWorld(monkeypatch, tmp_path, listing=[LISTED], runs={"workflow_runs": [_run()]})

    assert deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)["status"] == "listed"


def test_a_long_wait_never_spends_the_requests_the_proof_itself_needs(monkeypatch, tmp_path) -> None:
    """This host has 60 unauthenticated requests an hour, measured from the API's own headers."""
    world = _AttestationPollWorld(monkeypatch, tmp_path, remaining=60)
    hour_one: list[int] = []
    sleep = world.sleep

    def observe(seconds):
        sleep(seconds)
        if world.epoch + (world.now - 1000.0) < world.reset and world.reset == world.epoch + 3600:
            hour_one.append(world.remaining)

    monkeypatch.setattr(deploy.time, "sleep", observe)

    with pytest.raises(deploy.ControlPlaneDeployError):
        deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)

    assert min(hour_one) >= deploy._SCENE_SOURCE_ATTESTATION_RATE_RESERVE - 1
    # Spreading the budget still finds the attestation within about a minute and a half.
    assert max(world.sleeps[:10]) < 120


@pytest.mark.parametrize(("headers", "pause"), [
    ({}, 30.0),
    ({"x-ratelimit-remaining": "bad", "x-ratelimit-reset": "1793000100"}, 30.0),
    ({"x-ratelimit-remaining": "60"}, 30.0),
    # 45 spendable requests over the hour: one every 80 seconds, not 30.
    ({"x-ratelimit-remaining": "60", "x-ratelimit-reset": "1793003600"}, 80.0),
    # A nearly spent hour waits for the reset instead of touching the reserve.
    ({"x-ratelimit-remaining": "15", "x-ratelimit-reset": "1793000600"}, 601.0),
    ({"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1793000600"}, 601.0),
    # A reset already past never polls faster than the base interval.
    ({"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1792999000"}, 30.0),
])
def test_polls_spread_the_hours_requests_and_keep_a_reserve(monkeypatch, headers, pause) -> None:
    monkeypatch.setattr(deploy.time, "time", lambda: 1_793_000_000.0)

    assert deploy._scene_source_poll_pause(headers) == pause


def test_proof_already_on_the_host_needs_no_wait(monkeypatch, tmp_path) -> None:
    world = _AttestationPollWorld(monkeypatch, tmp_path)
    held = tmp_path / "held" / COMMIT
    held.mkdir(parents=True)
    for name in ("source-sha256-manifest.json", "source-provenance.sigstore.json"):
        (held / name).write_text("{}")

    outcome = deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)

    assert outcome["status"] == "proof_already_held"
    assert world.reads == []


@pytest.mark.parametrize("missing", ["source-sha256-manifest.json", "source-provenance.sigstore.json"])
def test_half_a_held_proof_still_waits(monkeypatch, tmp_path, missing) -> None:
    world = _AttestationPollWorld(monkeypatch, tmp_path, listing=[LISTED])
    held = tmp_path / "held" / COMMIT
    held.mkdir(parents=True)
    for name in ("source-sha256-manifest.json", "source-provenance.sigstore.json"):
        if name != missing:
            (held / name).write_text("{}")

    assert deploy._await_scene_source_attestation(COMMIT, max_seconds=3600)["status"] == "listed"
    assert world.reads


def test_zero_seconds_keeps_the_old_immediate_behaviour(monkeypatch, tmp_path) -> None:
    world = _AttestationPollWorld(monkeypatch, tmp_path)

    assert deploy._await_scene_source_attestation(COMMIT, max_seconds=0) == {
        "status": "not_requested", "polls": 0, "wait_seconds": 0.0}
    assert world.reads == []


def test_public_read_reports_failure_as_data_and_never_raises(monkeypatch) -> None:
    import io
    import urllib.error

    class Opener:
        def __init__(self, outcome):
            self.outcome = outcome

        def open(self, request, timeout):
            assert request.get_header("Authorization") is None
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    class Response(io.BytesIO):
        status = 200
        headers = {"x-ratelimit-remaining": "9"}

    def read_with(outcome, cap=64):
        monkeypatch.setattr(deploy, "_source_response_opener", lambda *_a, **_k: Opener(outcome))
        return deploy._scene_source_public_read("https://api.github.com/x", deadline=1e12, cap=cap)

    not_found = urllib.error.HTTPError("https://api.github.com/x", 404, "Not Found", {"x-ratelimit-remaining": "8"}, None)
    assert read_with(not_found) == (404, None, {"x-ratelimit-remaining": "8"})
    assert read_with(urllib.error.URLError("down")) == (0, None, {})
    assert read_with(TimeoutError("slow")) == (0, None, {})
    assert read_with(ValueError("past deadline")) == (0, None, {})
    assert read_with(deploy.http.client.IncompleteRead(b"")) == (0, None, {})
    assert read_with(Response(b"not json")) == (0, None, {})
    assert read_with(Response(b'{"attestations": [1]}')) == (200, {"attestations": [1]}, Response.headers)
    assert read_with(Response(b'{"too": "large"}'), cap=4) == (200, None, Response.headers)


def test_blocked_receipt_names_the_wait_as_the_failed_phase(tmp_path, monkeypatch, capsys) -> None:
    _stub_main_break_glass_notes(monkeypatch, tmp_path)

    def expired(**_kwargs):
        raise deploy._scene_source_attestation_wait_failure("ci_finished_without_attestation")

    monkeypatch.setattr(deploy, "deploy_control_plane_commit", expired)

    assert deploy.main(_cli_args(tmp_path, tmp_path)) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["blockers"] == ["deploy_scene_retirement_runtime_unproven"]
    assert blocked["runtime_diagnostic"] == {
        "phase": "await_attestation", "reason": "ci_finished_without_attestation"}


def _try_lock(path: Path) -> bool:
    import fcntl

    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)


def test_a_concurrent_deploy_refuses_before_touching_any_watcher(tmp_path, monkeypatch) -> None:
    """The drain moves watchers before the paid gate, so deploys need their own lock."""
    import fcntl

    kwargs, order = _drain_harness(monkeypatch, tmp_path)
    monkeypatch.setattr(deploy, "DEPLOY_LOCK_WAIT_SECONDS", 0)
    lock = Path(kwargs["state_root"]) / deploy.DEPLOY_LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        with pytest.raises(deploy.ControlPlaneDeployError, match="deploy_refused_another_deploy_running"):
            deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)
    finally:
        os.close(holder)

    assert order == []


def test_the_deploy_lock_spans_drain_through_release_switch(tmp_path, monkeypatch) -> None:
    kwargs, order = _drain_harness(monkeypatch, tmp_path)
    lock = Path(kwargs["state_root"]) / deploy.DEPLOY_LOCK_NAME
    seen: list[bool] = []
    drain = deploy._drain_service_units
    monkeypatch.setattr(
        deploy, "_drain_service_units",
        lambda units, *, wait_seconds: seen.append(_try_lock(lock)) or drain(units, wait_seconds=wait_seconds),
    )
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *_args: seen.append(_try_lock(lock)))

    deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    assert seen == [False, False]  # held while draining and while the release moves
    assert _try_lock(lock)  # released afterwards


def test_an_inactive_drain_snapshot_never_overrides_a_live_trigger(monkeypatch) -> None:
    """Only "it was active before I stopped it" is information a drain adds."""
    monkeypatch.setattr(
        deploy, "_installed_path_unit_states",
        lambda _installed: {PROGRESSION_TIMER: {"enabled": "enabled", "state": "active"}},
    )
    stopped: list[str] = []
    monkeypatch.setattr(
        deploy, "_quiesce_active_path_units",
        lambda before: stopped.extend(u for u, s in before.items() if s["state"] == "active") or [],
    )

    with deploy._restore_path_unit_states_on_deploy_failure(
        [{"unit": PROGRESSION_TIMER}],
        prior_states={PROGRESSION_TIMER: {"enabled": "enabled", "state": "inactive"}},
    ) as (before, _quiesced):
        pass

    assert before[PROGRESSION_TIMER]["state"] == "active"
    assert stopped == [PROGRESSION_TIMER]


def _recording_deploy(monkeypatch, tmp_path):
    """A stubbed deploy whose every build, pause and live-surface step records itself."""
    kwargs, order = _drain_harness(monkeypatch, tmp_path)
    steps = {
        "_prepare_capture_transfer_from_source": ("capture", None),
        "_provision_scene_configuration_from_release": ("provision", {"environment": {}}),
        "_install_release_provenance": ("provenance", {}),
        "_prepare_scene_retirement_runtime": ("scene_runtime", {"status": "test_host_step_stub"}),
        "_synchronize_shared_control_plane_dependencies": ("shared_interpreter", {"status": "test_host_step_stub"}),
        "_install_scene_retirement_stores": ("retirement_stores", {"status": "test_host_step_stub"}),
        "_install_unit_sandbox_paths": ("sandbox_paths", []),
        "_install_scene_configuration_environment": ("scene_environment", {}),
        "_move_source_checkout": ("source", None),
        "_restart_units": ("restart", []),
    }
    for name, (label, value) in steps.items():
        monkeypatch.setattr(deploy, name, lambda *_a, _label=label, _value=value, **_k: order.append(_label) or _value)
    staged = {"source_commit": "d" * 40, "release_path": str(tmp_path / "release"),
              "created_release_checkout": True}
    monkeypatch.setattr(
        deploy, "stage_task_evaluation_control_plane_release",
        lambda **stage_kwargs: order.append("activate" if stage_kwargs["activate"] else "stage")
        or dict(staged),
    )
    return kwargs, order


def test_the_release_is_built_while_every_trigger_and_launch_stays_live(tmp_path, monkeypatch) -> None:
    """2026-10-30: every timer stood still ~33 minutes per deploy, ~21 of them for this build."""
    kwargs, order = _recording_deploy(monkeypatch, tmp_path)

    deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    labels = [step if isinstance(step, str) else step[0] for step in order]
    first_pause = labels.index("quiesce")
    # Only this commit's own trees are written while triggers and launches run ...
    assert labels[:first_pause] == ["capture", "stage", "provision"]
    assert labels.index("gate") > labels.index("provision")
    # ... and every step that changes what a running unit or a new launch reads
    # happens with the drained triggers stopped, the gate held and every
    # watcher quiesced, in the order it always had.
    paused = labels.index("quiesce", labels.index("gate"))
    live = ["provenance", "scene_runtime", "shared_interpreter", "retirement_stores",
            "sandbox_paths", "scene_environment", "source", "activate", "restart", "restore"]
    assert [label for label in labels if label in live] == live
    assert all(labels.index(label) > paused for label in live)


def test_a_paid_run_in_a_restarted_unit_refuses_before_anything_moves(tmp_path, monkeypatch) -> None:
    """Launches stay open during the build, so the restart check runs as soon as the gate is held."""
    kwargs, order = _recording_deploy(monkeypatch, tmp_path)
    pid = 424242
    proc = tmp_path / "proc"
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "cgroup").write_text(
        "0::/system.slice/blueprint-pipeline-intake.service\n", encoding="utf-8")
    in_flight = [{"slot": "vast_paid_launch.lock", "holder": "/run/job", "pid": pid}]

    @contextlib.contextmanager
    def gate(_locks):
        order.append("gate")
        yield in_flight

    check = deploy._require_in_flight_runs_outside_units
    monkeypatch.setattr(deploy, "_holding_paid_launch_gate", gate)
    monkeypatch.setattr(deploy, "_require_in_flight_runs_outside_units",
                        lambda runs, units: check(runs, units, proc_root=proc))

    with pytest.raises(deploy.ControlPlaneDeployError,
                       match="deploy_refused_paid_launch_in_restarted_unit:blueprint-pipeline-intake.service"):
        deploy.deploy_control_plane_commit(**kwargs, drain_units=(PROGRESSION,), drain_seconds=1800)

    labels = [step if isinstance(step, str) else step[0] for step in order]
    # Refused before the full quiesce and before any live surface; the drain's
    # own trigger is armed again.
    assert labels[:5] == ["capture", "stage", "provision", "quiesce", "drain"]
    assert labels[5:7] == ["gate", "restore"] and len(labels) == 7
    assert order[-1] == ("restore", (PROGRESSION_TIMER,), (PROGRESSION_TIMER,))


def test_a_failure_inside_the_pause_restores_the_exact_watcher_state(tmp_path, monkeypatch) -> None:
    commit = "d" * 40
    kwargs = _stub_host_deploy(monkeypatch, tmp_path, commit)
    watcher = "blueprint-scene-object-discovery.path"
    restored: list[dict[str, object]] = []
    moved: list[str] = []
    monkeypatch.setattr(deploy, "_installed_path_unit_states",
                        lambda _units: {watcher: {"enabled": "enabled", "state": "active"}})
    monkeypatch.setattr(deploy, "_quiesce_active_path_units",
                        lambda _before: [{"unit": watcher, "state": "inactive"}])
    monkeypatch.setattr(deploy, "_restore_installed_path_units",
                        lambda installed, **kw: restored.append({"installed": installed, **kw}) or [])
    monkeypatch.setattr(deploy, "_verify_deferred_path_unit_starts", lambda *_a, **_k: None)
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *_args: moved.append("source"))

    def unwritable(*_args, **_kwargs):
        raise deploy.ControlPlaneDeployError("deploy_scene_configuration_environment_unwritable")

    monkeypatch.setattr(deploy, "_install_scene_configuration_environment", unwritable)

    with pytest.raises(deploy.ControlPlaneDeployError, match="environment_unwritable"):
        deploy.deploy_control_plane_commit(**kwargs)

    assert moved == []
    assert restored == [{
        "installed": [
            {"unit": unit}
            for unit in deploy.DEFAULT_DEPLOYED_SYSTEMD_UNITS
            # The provider poll was never quiesced, so a failure has nothing of it to restore.
            if unit.endswith((".path", ".timer")) and unit not in deploy.DEPLOY_EXEMPT_TRIGGER_UNITS
        ],
        "before": {watcher: {"enabled": "enabled", "state": "active"}},
        "arm_path_units": False,
        "always_arm_units": (),
        "held_units": {},
        "defer_start_verification": True,
    }]


def test_the_receipt_measures_how_long_jobs_stood_still(tmp_path, monkeypatch) -> None:
    """Stage times alone hid that the pause spanned the build; the receipt now says both."""
    kwargs, _order = _recording_deploy(monkeypatch, tmp_path)

    class Clock:
        now = 1000.0

        def monotonic(self):
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    clock = Clock()

    def costs(name, seconds, value):
        def step(*_args, **_kwargs):
            clock.now += seconds
            return value
        monkeypatch.setattr(deploy, name, step)

    # Shaped like the 18:03 deploy of 2026-10-30, in whole seconds.
    costs("_provision_scene_configuration_from_release", 1255, {"environment": {}})
    costs("_prepare_scene_retirement_runtime", 227, {"status": "test_host_step_stub"})
    costs("_verify_intake_runtime", 60, {"commit_proven": True})
    costs("_await_scene_source_attestation", 600, {"status": "listed", "polls": 8, "wait_seconds": 600.0})
    monkeypatch.setattr(deploy, "time", clock)

    receipt = deploy.deploy_control_plane_commit(
        **kwargs, drain_units=(PROGRESSION,), drain_seconds=1800, attestation_wait_seconds=3600,
    )

    stages = receipt["stage_timings_seconds"]
    assert list(stages) == [
        "admission_and_deploy_lock", "capture_transfer_prerequisites", "release_checkout_staged",
        "runtime_trees_provisioned", "scene_source_attestation_listed", "triggers_paused",
        "scene_retirement_runtime_and_shared_dependencies",
        "unit_sandbox_paths", "scene_configuration_environment_installed", "candidate_runtime_guard",
        "release_activated",
        "controls_autoprovision_installed", "units_and_directories_installed",
        "intake_restarted_and_proven", "agent_activated_and_triggers_rearmed",
    ]
    assert stages["runtime_trees_provisioned"] == 1255
    assert stages["scene_source_attestation_listed"] == 600
    assert receipt["attestation_wait_seconds"] == 600.0
    # Neither the build nor the attestation wait is part of the pause; the switch-side steps are.
    assert receipt["trigger_pause_seconds"] == {
        "drained_triggers": 287, "all_triggers": 287, "paid_launch_gate": 287,
    }


def test_a_failed_release_provisioning_prints_its_own_error(tmp_path, capsys):
    """2026-10-13: the deploy receipt kept only the code and the builder's error was lost."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "provision_task_evaluation_scene_configuration_release.py").write_text(
        "import sys\nprint('builder exploded: service readback ran out of memory', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(ValueError, match="scene_configuration_target_release_provision_failed"):
        deploy._provision_scene_configuration_from_release(
            repository_root=tmp_path, source_commit="a" * 40, readback_user="blueprint")
    error = capsys.readouterr().err
    assert "scene_configuration_target_release_provision_failed: CalledProcessError" in error
    assert "builder exploded: service readback ran out of memory" in error


def test_release_provisioning_has_room_for_the_artisan_runtime(tmp_path, monkeypatch):
    """2026-10-13: provisioning ARTISAN's 10.8 GB runtime ran past the old 30 min limit."""
    import re

    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(stdout=json.dumps({"status": "ready", "source_commit": "a" * 40,
                                                  "environment": {}}))
    monkeypatch.setattr(deploy.subprocess, "run", run)
    deploy._provision_scene_configuration_from_release(
        repository_root=tmp_path, source_commit="a" * 40, readback_user="blueprint")
    door = (REPO_ROOT / "deploy/operator-door/operator_door/spool_runner.py").read_text()
    door_hours = int(re.search(
        r'"deploy": _LaunchSpec\("blueprint-operator-door-deploy", "door-deploy.sh", "(\d+)h"', door).group(1))
    assert seen["timeout"] == deploy.SCENE_CONFIGURATION_PROVISION_TIMEOUT_SECONDS
    # Room for the runtime, and still inside the door's whole-deploy limit with the
    # remaining steps' share left over.
    assert 2 * 3600 <= seen["timeout"] <= door_hours * 3600 - 30 * 60


def test_the_source_checkout_is_given_back_before_git_runs_as_its_owner(tmp_path, monkeypatch):
    steps = []
    monkeypatch.setattr(deploy, "checkout_owner", lambda repo: (995, 986))
    monkeypatch.setattr(deploy, "repair_checkout_ownership",
                        lambda repo, owner_uid, owner_gid: steps.append(("repair", owner_uid, owner_gid)))
    monkeypatch.setattr(deploy, "_git", lambda repo, *arguments: steps.append(arguments[0]) or (0, ""))
    deploy._move_source_checkout(tmp_path, "a" * 40)
    assert steps == [("repair", 995, 986), "status", "fetch", "checkout"]
    steps.clear()
    monkeypatch.setattr(deploy, "checkout_owner", lambda repo: None)
    deploy._move_source_checkout(tmp_path, "a" * 40)
    assert steps == ["status", "fetch", "checkout"]


def test_deploy_git_runs_with_the_checkout_owners_identity(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(deploy, "git_run_options", lambda repo: {"user": 995, "group": 986})
    monkeypatch.setattr(deploy.subprocess, "run", lambda argv, **kwargs: seen.update(kwargs) or
                        subprocess.CompletedProcess(argv, 0, stdout="head\n", stderr=""))
    assert deploy._git(tmp_path, "rev-parse", "HEAD") == (0, "head")
    assert (seen["user"], seen["group"]) == (995, 986)


def _controls_lane_installed(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_intake as intake
    from tests.test_task_evaluation_controls_autoprovision import _configured_scene
    from tests.test_task_evaluation_controls_autoprovision_installation import _install
    monkeypatch.setenv(intake.CLIENTS_ENV, "webapp")
    kwargs = _configured_scene(tmp_path)
    config_root = tmp_path / "etc"
    config_root.mkdir()
    previous = _install(tmp_path, kwargs, config_root)
    assert previous["status"] == "installed"
    return kwargs, config_root, previous


def test_controls_lane_with_a_cleared_robot_asset_does_not_block_the_release(tmp_path, monkeypatch):
    """2026-11-12: a cleared development folder held a bootstrap binding's robot
    USD; the release activated, then refused at this step and stayed half-switched."""
    kwargs, config_root, previous = _controls_lane_installed(tmp_path, monkeypatch)
    armed = {name: Path(previous[name]["path"]).read_bytes() for name in ("config", "catalog", "environment")}
    Path(kwargs["catalog"]["bindings"]["franka-droid"]["robot_asset_usd"]["path"]).unlink()

    installation = deploy._install_controls_autoprovision_lane(
        bootstrap=config_root / "controls-autoprovision-bootstrap.json")
    assert installation["status"] == "blocked"
    assert installation["blocker"] == "controls_autoprovision_asset_invalid"
    assert installation["configuration_written"] is False
    # Nothing new is armed: the last installed configuration is left exactly as it was.
    assert {name: Path(previous[name]["path"]).read_bytes() for name in armed} == armed


def test_blocked_lane_receipt_says_whether_the_installer_wrote_before_it_failed(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_controls_autoprovision_installation as installer
    _kwargs, config_root, previous = _controls_lane_installed(tmp_path, monkeypatch)
    bootstrap = config_root / "controls-autoprovision-bootstrap.json"

    def fails_after_writing_the_catalog(*, bootstrap_path):
        Path(previous["catalog"]["path"]).write_text("{}")
        raise ValueError("controls_autoprovision_unmanaged_file")

    monkeypatch.setattr(installer, "install_controls_autoprovision", fails_after_writing_the_catalog)
    installation = deploy._install_controls_autoprovision_lane(bootstrap=bootstrap)
    assert installation["blocker"] == "controls_autoprovision_unmanaged_file"
    assert installation["configuration_written"] is True
    unreadable = tmp_path / "unreadable-bootstrap.json"
    unreadable.write_text("not json")
    monkeypatch.setattr(installer, "install_controls_autoprovision",
                        lambda *, bootstrap_path: (_ for _ in ()).throw(ValueError("controls_autoprovision_bootstrap_scope_invalid")))
    installation = deploy._install_controls_autoprovision_lane(bootstrap=unreadable)
    assert installation["configuration_written"] == "not_determined"


def test_release_installs_the_controls_lane_through_the_non_blocking_step():
    source = (REPO_ROOT / "scripts" / "deploy_control_plane_commit.py").read_text()
    body = source[source.index("def deploy_control_plane_commit("):]
    assert "install_controls_autoprovision(" not in body
    assert "_install_controls_autoprovision_lane(" in body


# A failed release is harmless (2026-11-15): a release whose own runtime guard
# would keep intake from starting is refused before the switch, and a release
# whose units do not come back returns to the previous release.
_REAL_SUBPROCESS_RUN = subprocess.run


def _candidate_release(release: Path, tmp_path: Path, profiles: dict[str, str] | None) -> Path:
    """A candidate checkout with the repository's own code and an intake unit naming a profile directory."""
    (release / "deploy" / "systemd").mkdir(parents=True, exist_ok=True)
    if not (release / "src").exists():
        (release / "src").symlink_to(REPO_ROOT / "src", target_is_directory=True)
    profile_dir = tmp_path / "profiles"
    catalog = tmp_path / "served" / "catalog.json"
    lines = ["[Service]", "Environment=BLUEPRINT_LAUNCH_PROOF_MODE=production"]
    if profiles is not None:
        profile_dir.mkdir(exist_ok=True)
        for name, text in profiles.items():
            (profile_dir / name).write_text(text, encoding="utf-8")
        env_file = tmp_path / "pipeline-control-plane.env"
        env_file.write_text(f"BLUEPRINT_TASK_EVALUATION_LAUNCH_PROFILE_DIR={profile_dir}\n", encoding="utf-8")
        lines += [f"Environment=BLUEPRINT_TASK_EVALUATION_LAUNCH_PUBLIC_CATALOG_PATH={catalog}",
                  f"EnvironmentFile=-{env_file}", f"EnvironmentFile=-{tmp_path / 'absent.env'}"]
    (release / "deploy" / "systemd" / "blueprint-pipeline-intake.service").write_text("\n".join(lines) + "\n")
    return catalog


def _only_the_candidate_probe(argv, *args, **kwargs):
    if argv[:2] != [sys.executable, "-c"]:
        pytest.fail(f"host command {argv}")
    return _REAL_SUBPROCESS_RUN(argv, *args, **kwargs)


@pytest.mark.parametrize("profiles, status", [(None, "ready"), ({}, "ready"),
                                              ({"retired.json": "{}"}, "blocked")])
def test_the_candidate_guard_projects_the_catalog_read_only(tmp_path, profiles, status) -> None:
    release = tmp_path / "candidate"
    catalog = _candidate_release(release, tmp_path, profiles)
    drop_in = tmp_path / "dropin" / "90-identity.conf"
    if status == "ready":
        receipt = deploy._check_candidate_runtime_guard(release_path=release, intake_runtime_drop_in=drop_in)
        assert receipt["status"] == "ready" and receipt["catalog_rewritten"] is False
        expected = "not_configured" if profiles is None else "projected"
        assert receipt["phases"][0]["phase"] == "launch_profile_catalog"
        assert receipt["phases"][0]["status"] == expected
    else:
        with pytest.raises(deploy.ControlPlaneDeployError,
                           match="^deploy_candidate_runtime_guard_blocked:launch_profile_catalog$") as raised:
            deploy._check_candidate_runtime_guard(release_path=release, intake_runtime_drop_in=drop_in)
        row = raised.value.candidate_runtime_guard
        assert row["phase"] == "launch_profile_catalog"
        assert any("published_profile_invalid:retired.json" in blocker for blocker in row["blockers"])
    # The served catalog is never written before the switch.
    assert not catalog.exists()


def _deploy_through_main(monkeypatch, tmp_path, arguments) -> dict:
    """Run the stubbed deploy through the CLI, which writes the receipt the door reads."""
    real = deploy.deploy_control_plane_commit
    _stub_main_break_glass_notes(monkeypatch, tmp_path)
    monkeypatch.setattr(deploy, "deploy_control_plane_commit", lambda **_kwargs: real(**arguments))
    code = deploy.main(_cli_args(tmp_path, tmp_path))
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert code == (0 if receipt["status"] == "deployed" else 2)
    return receipt


def test_a_blocked_candidate_guard_refuses_before_the_switch(tmp_path, monkeypatch) -> None:
    real_guard = deploy._check_candidate_runtime_guard
    arguments = _stub_host_deploy(monkeypatch, tmp_path, "d" * 40)
    release = Path(os.readlink(arguments["active_link"]))
    _candidate_release(release, tmp_path, {"broken.json": "{}"})
    monkeypatch.setattr(deploy, "_check_candidate_runtime_guard", real_guard)
    monkeypatch.setattr(deploy.subprocess, "run", _only_the_candidate_probe)
    steps: list[str] = []
    monkeypatch.setattr(deploy, "_move_source_checkout", lambda *_args: steps.append("source"))
    monkeypatch.setattr(deploy, "_retire_unshipped_triggers", lambda _units: steps.append("retire") or [])
    monkeypatch.setattr(deploy, "_restart_units", lambda _units: steps.append("restart") or [])
    monkeypatch.setattr(deploy, "_drain_agent_execution_before_release_switch",
                        lambda **_kwargs: steps.append("agent_drain") or {})
    restored: list[str] = []
    real_restore = deploy._restore_path_unit_states_on_deploy_failure

    @contextlib.contextmanager
    def restore(*args, **kwargs):
        try:
            with real_restore(*args, **kwargs) as value:
                yield value
        except BaseException:
            restored.append("restored")
            raise

    monkeypatch.setattr(deploy, "_restore_path_unit_states_on_deploy_failure", restore)
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert blocked["status"] == "blocked"
    assert blocked["blockers"] == ["deploy_candidate_runtime_guard_blocked:launch_profile_catalog"]
    assert blocked["candidate_runtime_guard"]["phase"] == "launch_profile_catalog"
    assert "release_return" not in blocked
    # Nothing switched, nothing restarted, the agent was not drained, triggers were restored.
    assert steps == []
    assert restored == ["restored"]
    assert Path(os.readlink(arguments["active_link"])) == release


def _switching_deploy(monkeypatch, tmp_path, *, restarts: list[object]) -> tuple[dict, Path, Path, list]:
    """The stubbed deploy with a real release link that moves, and a scripted unit restart."""
    commit, previous_commit = "d" * 40, "c" * 40
    arguments = _stub_host_deploy(monkeypatch, tmp_path, commit)
    active = arguments["active_link"]
    release = Path(os.readlink(active))
    previous = tmp_path / "previous"
    (previous / "deploy" / "systemd").mkdir(parents=True)
    (previous / "deploy" / "systemd" / "blueprint-pipeline-intake.service").write_text("[Service]\n")
    active.unlink()
    active.symlink_to(previous, target_is_directory=True)
    steps: list = []
    staged = {"source_commit": commit, "release_path": str(release), "created_release_checkout": True}

    def stage(**kwargs):
        if kwargs["activate"]:
            deploy._activate_release(active_link=active, release_path=release)
        return dict(staged)

    def restart(units):
        steps.append(("restart", os.readlink(active), tuple(units)))
        outcome = restarts.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(deploy, "stage_task_evaluation_control_plane_release", stage)
    monkeypatch.setattr(deploy, "_restart_units", restart)
    monkeypatch.setattr(deploy, "_surface_commit",
                        lambda path, name: previous_commit if name == "previous_release" else commit)
    monkeypatch.setattr(deploy, "_git", lambda repo, *args: steps.append(("git", *args)) or (0, ""))
    monkeypatch.setattr(deploy, "_install_release_systemd_units",
                        lambda **kwargs: steps.append(("units", str(kwargs["release_path"]),
                                                       tuple(kwargs.get("units") or ()))) or [])
    monkeypatch.setattr(deploy, "_install_intake_runtime_identity_drop_in",
                        lambda _path, **kwargs: steps.append(("identity", kwargs["source_commit"])) or {})
    monkeypatch.setattr(deploy, "_unit_states",
                        lambda units: [{"unit": unit, "state": "failed"} for unit in units])

    def installed_runtime(*, source_repo, source_commit):
        steps.append(("runtime", source_commit))
        return {"status": "refreshed", "source_commit": source_commit, "runtime_root": f"/generations/{source_commit[:4]}",
                "current": {"sha256": "sha256:" + "0" * 64, "size_bytes": 1},
                "authority_issued": False, "cleanup_enabled": False}

    def intake_proof(_url, *, expected_commit):
        steps.append(("proof", expected_commit))
        return {"commit_proven": True, "source_commit": expected_commit}

    monkeypatch.setattr(deploy, "_prepare_scene_retirement_runtime", installed_runtime)
    monkeypatch.setattr(deploy, "_verify_intake_runtime", intake_proof)
    return arguments, release, previous, steps


INTAKE = "blueprint-pipeline-intake.service"


def test_a_release_whose_intake_does_not_restart_returns_to_the_previous_release(tmp_path, monkeypatch) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        deploy.ControlPlaneDeployError(f"deploy_unit_restart_failed:{INTAKE}"),
        [{"unit": INTAKE, "state": "active"}],
    ])
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert blocked["status"] == "blocked"
    assert blocked["blockers"] == [f"deploy_unit_restart_failed:{INTAKE}"]
    assert blocked["returned_to_previous_release"] == "c" * 40
    assert blocked["release_return"] == {
        "status": "returned", "source_commit": "c" * 40, "release_path": str(previous),
        "unit_states": [{"unit": INTAKE, "state": "active"}],
        "intake_runtime": {"commit_proven": True, "source_commit": "c" * 40},
        "installed_runtime": {"status": "refreshed", "source_commit": "c" * 40, "runtime_root": "/generations/cccc",
                              "current": {"sha256": "sha256:" + "0" * 64, "size_bytes": 1}},
    }
    # The link is back on the previous release; intake's installed runtime
    # (CURRENT.json, which the deploy had pointed at the candidate) is the
    # previous commit's again; the same units restarted there, and the
    # restarted intake proved the previous commit.
    assert Path(os.readlink(arguments["active_link"])) == previous
    assert [step for step in steps if step[0] == "restart"] == [
        ("restart", str(release), (INTAKE,)), ("restart", str(previous), (INTAKE,)),
    ]
    assert [step for step in steps if step[0] == "runtime"] == [("runtime", "d" * 40), ("runtime", "c" * 40)]
    returned = steps[steps.index(("restart", str(release), (INTAKE,))) + 1:]
    assert returned == [
        ("git", "checkout", "--quiet", "c" * 40), ("runtime", "c" * 40),
        ("units", str(previous), (INTAKE,)), ("identity", "c" * 40),
        ("restart", str(previous), (INTAKE,)), ("proof", "c" * 40),
    ]


@pytest.mark.parametrize("step", ["installed_runtime", "intake_commit_proof"])
def test_a_return_whose_runtime_or_intake_proof_fails_is_a_failed_return(tmp_path, monkeypatch, step) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        deploy.ControlPlaneDeployError(f"deploy_unit_restart_failed:{INTAKE}"),
        [{"unit": INTAKE, "state": "active"}],
    ])
    if step == "installed_runtime":
        def refused(*, source_repo, source_commit):
            steps.append(("runtime", source_commit))
            if source_commit == "c" * 40:
                raise deploy.ControlPlaneDeployError("deploy_scene_retirement_runtime_unproven")
            return {"status": "refreshed", "source_commit": source_commit}
        monkeypatch.setattr(deploy, "_prepare_scene_retirement_runtime", refused)
    else:
        def mismatch(_url, *, expected_commit):
            steps.append(("proof", expected_commit))
            raise deploy.ControlPlaneDeployError("deploy_intake_runtime_commit_mismatch:" + "d" * 40)
        monkeypatch.setattr(deploy, "_verify_intake_runtime", mismatch)
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert "returned_to_previous_release" not in blocked
    assert blocked["release_return"]["status"] == "failed"
    assert blocked["release_return"]["failed_step"] == step
    assert blocked["release_return"]["unit_states"] == [{"unit": INTAKE, "state": "failed"}]
    assert blocked["blockers"] == [f"deploy_unit_restart_failed:{INTAKE}",
                                   f"deploy_return_to_previous_release_failed:{step}"]
    # Never retried: one restart on the previous release at most, and none when its runtime refused.
    restarts_there = [s for s in steps if s == ("restart", str(previous), (INTAKE,))]
    assert len(restarts_there) == (0 if step == "installed_runtime" else 1)
    assert len([s for s in steps if s == ("runtime", "c" * 40)]) == 1


def test_a_failed_return_is_reported_once_and_never_retried(tmp_path, monkeypatch) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        deploy.ControlPlaneDeployError(f"deploy_unit_not_active:{INTAKE}:activating"),
        deploy.ControlPlaneDeployError(f"deploy_unit_restart_failed:{INTAKE}"),
    ])
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert blocked["blockers"] == [f"deploy_unit_not_active:{INTAKE}:activating",
                                   "deploy_return_to_previous_release_failed:unit_restart"]
    assert "returned_to_previous_release" not in blocked
    assert blocked["release_return"]["status"] == "failed"
    assert blocked["release_return"]["failed_step"] == "unit_restart"
    assert blocked["release_return"]["unit_states"] == [{"unit": INTAKE, "state": "failed"}]
    assert len([step for step in steps if step[0] == "restart"]) == 2


def test_a_paid_run_in_flight_stops_the_return_before_any_restart(tmp_path, monkeypatch) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        deploy.ControlPlaneDeployError(f"deploy_unit_restart_failed:{INTAKE}"),
    ])
    checks: list[int] = []

    def in_flight(_runs, _units):
        checks.append(1)
        if len(checks) > 2:  # the two checks before the first restart pass; a run appeared after
            raise deploy.ControlPlaneDeployError(f"deploy_refused_paid_launch_in_restarted_unit:{INTAKE}")

    monkeypatch.setattr(deploy, "_require_in_flight_runs_outside_units", in_flight)
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert blocked["release_return"]["failed_step"] == "paid_runs_in_flight"
    assert len([step for step in steps if step[0] == "restart"]) == 1


def test_a_fresh_host_has_no_previous_release_to_return_to(tmp_path, monkeypatch) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        deploy.ControlPlaneDeployError(f"deploy_unit_restart_failed:{INTAKE}"),
    ])
    arguments["active_link"].unlink()
    blocked = _deploy_through_main(monkeypatch, tmp_path, arguments)
    assert blocked["release_return"] == {"status": "not_possible", "reason": "no_previous_release"}
    assert blocked["blockers"] == [f"deploy_unit_restart_failed:{INTAKE}"]


def test_a_release_that_starts_records_the_candidate_guard_and_never_returns(tmp_path, monkeypatch) -> None:
    arguments, release, previous, steps = _switching_deploy(monkeypatch, tmp_path, restarts=[
        [{"unit": INTAKE, "state": "active"}],
    ])
    receipt = deploy.deploy_control_plane_commit(**arguments)
    assert receipt["status"] == "deployed"
    assert receipt["candidate_runtime_guard"] == {"status": "ready", "phases": []}
    assert receipt["restarted_units"] == [{"unit": INTAKE, "state": "active"}]
    assert "release_return" not in receipt
    assert Path(os.readlink(arguments["active_link"])) == release
    assert ("git", "checkout", "--quiet", "c" * 40) not in steps
    assert [step for step in steps if step[0] in {"runtime", "proof"}] == [("runtime", "d" * 40), ("proof", "d" * 40)]
