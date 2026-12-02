"""Hermetic tests for ``scripts/gpu_spend_guard.py``.

No network, no real secrets: RunPod/Vast API JSON is supplied as canned dicts and
the terminate path is monkeypatched so a paid call is never made. Covers the three
required reap scenarios — healthy booted pod (kept), stuck dud past the boot
threshold (reaped with ``--reap``), and an owned pod with a live owning process
(kept) — plus the file-based-secret and no-secret-in-output conventions.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import gpu_spend_guard as guard


UTC = timezone.utc


@pytest.mark.parametrize("prefix", ["blueprint-task-evaluation-scene-config-fixture-",
                                  "blueprint-adp009d-20261024t195756351225000-",
                                  "blueprint-adp009d-policy-smoke-20261024t195756351225000-",
                                  "blueprint-native-task-policy-canary-",
                                  "blueprint-native-task-policy-canary-runtime-cdeae8e82d16498eb07369fc4d300a11"])
@pytest.mark.parametrize("fault", [None, "expired", "dead_owner", "wrong_deadline", "cancelled", "terminal",
    "missing_deadline", "boolean_deadline", "string_deadline", "invalid_deadline", "unrecognized_prefix", "malformed_policy_name"])
def test_task_evaluation_watchdog_protects_only_its_live_bounded_owner(tmp_path, fault, prefix):
    root = tmp_path / "task-evaluation-launch-runs/run/allocator/scene-configuration-job/independent_vast_watchdog"
    root.mkdir(parents=True)
    deadline = 4600.0
    if fault == "unrecognized_prefix":
        prefix = "blueprint-unrelated-policy-runtime-cdeae8e82d16498eb07369fc4d300a11"
    elif fault == "malformed_policy_name":
        prefix = "blueprint-native-task-policy-canary-runtime-not-a-nonce"
    record = {
        "schema_version": "groot_oscar_runpod_canary_watchdog.v1",
        "status": "armed", "provider": "vast", "independent_process": True,
        "pre_deadline_provider_mutation_allowed": False,
        "provider_mutation_trigger": "hard_deadline_only",
        "watchdog_out_dir": str(root.resolve()), "deadline_epoch": deadline,
        "pod_name_prefix": prefix, "name_prefix": prefix,
    }
    (root / "started_vast_instance_id.txt").write_text("50204295\n")
    command = (f"python -m blueprint_pipeline.groot_oscar_runpod_watchdog --provider vast "
               f"--out-dir {root} --pod-name-prefix {prefix} --deadline-epoch {deadline}")
    now = 1000.0
    if fault == "expired":
        now = deadline + 1
    elif fault == "dead_owner":
        command = "unrelated-worker"
    elif fault == "wrong_deadline":
        command = command.replace(str(deadline), "4700.0")
    elif fault == "cancelled":
        (root / "groot_oscar_runpod_canary_watchdog_cancel.json").write_text("{}")
    elif fault == "terminal":
        record["status"] = "provider_terminal"
    elif fault == "missing_deadline":
        record.pop("deadline_epoch")
    elif fault == "boolean_deadline":
        record["deadline_epoch"] = True
    elif fault == "string_deadline":
        record["deadline_epoch"] = str(deadline)
    elif fault == "invalid_deadline":
        record["deadline_epoch"] = None
    (root / "groot_oscar_runpod_canary_watchdog.json").write_text(json.dumps(record))
    protected = guard.find_protected_pod_ids([tmp_path], process_cmdlines=[command], now=now)
    assert protected == ({"50204295"} if fault is None else set())
    loading = guard.GpuInstance(
        provider="vast", id="50204295", name=prefix + "1792871882",
        state="loading", booted=False, live=True, age_seconds=588,
    )
    assert guard.is_reapable(loading, max_boot_seconds=480, protected_ids=protected) is (fault is not None)


def _epoch(*args: int) -> float:
    return datetime(*args, tzinfo=UTC).timestamp()


# --------------------------- file-based secrets ---------------------------


def test_read_secret_reads_file_and_strips(tmp_path: Path) -> None:
    (tmp_path / "runpod_api_key").write_text("  rp-secret-value\n")
    assert guard._read_secret("runpod_api_key", secrets_dir=tmp_path) == "rp-secret-value"


def test_read_secret_missing_returns_none(tmp_path: Path) -> None:
    assert guard._read_secret("vast_api_key", secrets_dir=tmp_path) is None


# --------------------------- RunPod parsing ---------------------------


def test_parse_runpod_booted_pod_is_live_and_booted() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    pod = {
        "id": "pod-healthy",
        "name": "blueprint-render-healthy",
        "desiredStatus": "RUNNING",
        "runtime": {"uptimeInSeconds": 3600},
        "costPerHr": 0.79,
        "lastStartedAt": "2026-06-27T00:00:00Z",
    }
    inst = guard._parse_runpod_pod(pod, now=now)
    assert inst.provider == "runpod"
    assert inst.id == "pod-healthy"
    assert inst.booted is True
    assert inst.live is True
    assert inst.cost_per_hr == pytest.approx(0.79)
    assert inst.age_seconds == pytest.approx(3600)


def test_parse_runpod_stuck_dud_is_live_but_not_booted() -> None:
    started = "2026-06-27T00:00:00Z"
    now = _epoch(2026, 6, 27, 0, 10, 0)  # 600s after start
    pod = {
        "id": "pod-dud",
        "name": "blueprint-render-dud",
        "desiredStatus": "RUNNING",
        "runtime": None,
        "costPerHr": 0.79,
        "lastStartedAt": started,
    }
    inst = guard._parse_runpod_pod(pod, now=now)
    assert inst.booted is False
    assert inst.live is True
    assert inst.age_seconds == pytest.approx(600)


def test_parse_runpod_exited_pod_is_not_live() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    pod = {"id": "pod-old", "name": "x", "desiredStatus": "EXITED", "runtime": None}
    inst = guard._parse_runpod_pod(pod, now=now)
    assert inst.live is False


def test_parse_runpod_stopped_warm_pod_is_not_live_or_reapable() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    pod = {
        "id": "pwbu7wxsvxpr0x",
        "name": "blueprint-warm-pool",
        "desiredStatus": "STOPPED",
        "runtime": None,
        "costPerHr": 0.79,
        "createdAt": "2026-01-01T00:00:00Z",
    }
    inst = guard._parse_runpod_pod(pod, now=now)
    assert inst.state == "stopped"
    assert inst.live is False
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is False


@pytest.mark.parametrize("provider", ["gcp", "aws"])
def test_parse_cloud_vm_is_visible_to_burn_and_orphan_logic(provider: str) -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    inst = guard._parse_cloud_vm(
        {
            "instance_id": "blueprint-vm" if provider == "gcp" else "i-0123456789abcdef0",
            "name": "blueprint-render",
            "status": "RUNNING" if provider == "gcp" else "running",
            "created_at": "2026-06-27T00:00:00Z",
            "cost_per_hour": 1.25,
        },
        provider=provider,
        now=now,
    )
    assert inst.live is True
    assert inst.booted is True
    assert inst.cost_per_hr == pytest.approx(1.25)
    assert inst.age_seconds == pytest.approx(3600)


def test_cpu_only_project_is_monitored_without_gpu_launch_config(monkeypatch) -> None:
    from blueprint_pipeline.cloud_vm_render_providers import GCPRenderProvider
    from blueprint_pipeline import gpu_render_providers

    provider = GCPRenderProvider()
    monkeypatch.setenv('BLUEPRINT_GCP_INVENTORY_PROJECTS', 'project-one')
    monkeypatch.setattr(provider, '_credentials', lambda: (object(), None))
    monkeypatch.setattr(gpu_render_providers, 'get_render_provider', lambda _: provider)
    monkeypatch.setattr(provider, '_call', lambda *a, **kw: (200, {'items': {
        'zones/us-central1-a': {'instances': [{'name': 'policy-sandbox',
            'machineType': 't2a-standard-2', 'status': 'RUNNING',
            'creationTimestamp': '2026-09-29T00:00:00Z', 'disks': [{}]},
            {'name': 'stopped-worker', 'status': 'TERMINATED', 'disks': [{}]}]}}}))
    assert guard.cloud_provider_configured('gcp')
    rows = guard.fetch_cloud_vm_instances('gcp')
    assert len(rows) == 2
    instance = guard._parse_cloud_vm(rows[0], provider='gcp', now=_epoch(2026, 10, 23))
    assert instance.live and not instance.cleanup_authorized and not instance.cost_rate_known
    assert not guard.is_reapable(instance, max_boot_seconds=480, protected_ids=set())
    assert 'fleet_live_resource_cost_rate_unknown' in guard.build_fleet_budget_guard([instance])['blockers']
    stopped = guard._parse_cloud_vm(rows[1], provider='gcp', now=_epoch(2026, 10, 23))
    assert stopped.live and not stopped.booted and not stopped.cleanup_authorized
    monkeypatch.setattr(provider, '_credentials', lambda: (None, 'unavailable'))
    assert guard.cloud_provider_configured('gcp'), 'Missing credentials must not silently remove the project scope'


def test_collect_instances_includes_gcp_and_aws() -> None:
    rows = [{"instance_id": "vm", "name": "blueprint", "status": "running"}]
    instances = guard.collect_instances(
        now=0,
        gcp_instances=rows,
        aws_instances=rows,
    )
    assert [item.provider for item in instances] == ["gcp", "aws"]


# --------------------------- Vast parsing ---------------------------


def test_parse_vast_running_instance_is_booted() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    inst = guard._parse_vast_instance(
        {
            "id": 998877,
            "label": "blueprint-vast-run",
            "actual_status": "running",
            "cur_state": "running",
            "dph_total": 0.42,
            "start_date": _epoch(2026, 6, 27, 0, 0, 0),
        },
        now=now,
    )
    assert inst.provider == "vast"
    assert inst.id == "998877"
    assert inst.booted is True
    assert inst.live is True
    assert inst.cost_per_hr == pytest.approx(0.42)


def test_parse_vast_loading_instance_is_live_but_not_booted() -> None:
    now = _epoch(2026, 6, 27, 0, 10, 0)
    inst = guard._parse_vast_instance(
        {
            "id": 12345,
            "label": "stuck",
            "actual_status": "loading",
            "cur_state": "loading",
            "dph_total": 0.42,
            "start_date": _epoch(2026, 6, 27, 0, 0, 0),
        },
        now=now,
    )
    assert inst.booted is False
    assert inst.live is True
    assert inst.age_seconds == pytest.approx(600)


def test_parse_vast_stopped_instance_is_not_live() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    inst = guard._parse_vast_instance(
        {"id": 1, "label": "s", "actual_status": "exited", "cur_state": "exited"},
        now=now,
    )
    assert inst.live is False


# --------------------------- reap rules ---------------------------


def _runpod_inst(**over: object) -> "guard.GpuInstance":
    base = dict(
        provider="runpod",
        id="pod-x",
        name="x",
        state="booting",
        booted=False,
        live=True,
        cost_per_hr=0.79,
        age_seconds=600.0,
    )
    base.update(over)
    return guard.GpuInstance(**base)  # type: ignore[arg-type]


def test_booted_pod_is_not_reapable() -> None:
    inst = _runpod_inst(booted=True, state="running")
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is False


def test_booted_orphan_past_hard_ttl_is_reapable() -> None:
    inst = _runpod_inst(booted=True, state="running", age_seconds=18_000.0)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is True
    assert guard.reap_candidate_reason(
        inst,
        max_boot_seconds=480,
        protected_ids=set(),
    ) == "booted_orphan_past_hard_ttl"


def test_booted_owned_pod_past_hard_ttl_is_not_reapable() -> None:
    inst = _runpod_inst(id="pod-owned", booted=True, state="running", age_seconds=18_000.0)
    assert guard.is_reapable(
        inst,
        max_boot_seconds=480,
        protected_ids={"pod-owned"},
    ) is False


def test_unbooted_dud_past_threshold_is_reapable() -> None:
    inst = _runpod_inst(booted=False, age_seconds=600.0)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is True


def test_unbooted_pod_within_threshold_is_not_reapable() -> None:
    inst = _runpod_inst(booted=False, age_seconds=120.0)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is False


def test_unbooted_pod_with_unknown_age_is_not_reapable() -> None:
    inst = _runpod_inst(booted=False, age_seconds=None)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is False


def test_dead_pod_is_not_reapable() -> None:
    inst = _runpod_inst(live=False, booted=False, age_seconds=99999.0)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is False


def test_protected_dud_is_never_reapable() -> None:
    inst = _runpod_inst(id="pod-owned", booted=False, age_seconds=600.0)
    assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids={"pod-owned"}) is False


def test_historical_warm_candidate_ids_do_not_bypass_dynamic_protection() -> None:
    for pod_id in guard.DEFAULT_WARM_CANDIDATE_IDS:
        inst = _runpod_inst(id=pod_id, booted=False, age_seconds=99999.0)
        assert guard.is_reapable(inst, max_boot_seconds=480, protected_ids=set()) is True
        assert guard.is_reapable(
            inst,
            max_boot_seconds=480,
            protected_ids={pod_id},
        ) is False


# --------------------------- ownership / live owner ---------------------------


def _make_started_pod_id_file(root: Path, pod_id: str) -> Path:
    out_dir = root / "site-7" / "pipeline" / "render-job" / "isaac_particlefield_render"
    job_dir = out_dir / "object_store_real_run"
    job_dir.mkdir(parents=True)
    f = job_dir / "started_pod_id.txt"
    f.write_text(pod_id)
    return out_dir


def _write_qualification_owner(
    attempt: Path,
    instance_id: str,
    *,
    continuing_spend: bool = True,
    manifest_name: str = "qualification_session.json",
    deadline_epoch: float = 2_000_000_000,
) -> Path:
    attempt.mkdir(parents=True, exist_ok=True)
    (attempt / "started_vast_instance_id.txt").write_text(instance_id)
    digest = "b" * 64
    image_ref = f"registry.example/blueprint-eval@sha256:{digest}"
    image_digest = f"sha256:{digest}"
    source_commit = "a" * 40
    release_binding = {
        "schema_version": "single_g1_kitchen_qualification_release_binding.v1",
        "image_ref": image_ref,
        "image_digest": image_digest,
        "source_commit": source_commit,
        "source_patch_sha256": hashlib.sha256(b"").hexdigest(),
        "runnable_platform": "linux/amd64",
        "required_cuda_version": "12.8",
        "required_cuda_version_source": "image_config_env:test",
        "models_externalized": True,
        "release_evidence_status": "completed",
        "thin_release_contract_status": "passed",
    }
    prefix = "blueprint-groot-oscar-canary-qualification-test-owner"
    nonce = "single-g1-kitchen-qualification-test-owner"
    manifest = {
        "schema_version": "single_g1_kitchen_qualification_session.v2",
        "status": "allocated_ready_continuing_spend",
        "provider": "vast",
        "instance_id": instance_id,
        "resource_name": prefix + "-instance",
        "resource_name_prefix": prefix,
        "job_dir": str(attempt),
        "image_ref": image_ref,
        "image_digest": image_digest,
        "source_commit": source_commit,
        "image_source_commit": source_commit,
        "orchestrator_source_commit": source_commit,
        "runtime_identity": {},
        "release_binding_status": "bound",
        "release_binding": release_binding,
        "bundle_sha256": "c" * 64,
        "launch_session_id": nonce,
        "launch_session_nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "bootstrap": {
            "provider_bootstrap_sha256": "1" * 64,
            "episode_bootstrap_sha256": "2" * 64,
            "control_script_sha256": "3" * 64,
            "refresh_installer_sha256": "4" * 64,
            "component_script_sha256s": {},
            "overlay_revision": 1,
            "control_contract_version": "fixed_qualification_control_script.v7",
            "arbitrary_remote_command_allowed": False,
            "episode_auto_run": False,
        },
        "watchdog_deadline_epoch": float(deadline_epoch),
        "continuing_spend": continuing_spend,
        "raw_secret_values_recorded": False,
    }
    manifest_path = attempt / manifest_name
    _private_write_json(manifest_path, manifest)
    return manifest_path


def _private_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def test_owned_pod_with_live_owner_is_protected(tmp_path: Path) -> None:
    out_dir = _make_started_pod_id_file(tmp_path, "pod-owned")
    cmdlines = [
        f"python -m blueprint_pipeline.isaac_particlefield_render_job "
        f"--out-dir {out_dir} --allow-paid --provider runpod",
    ]
    protected = guard.find_protected_pod_ids([tmp_path], process_cmdlines=cmdlines)
    assert protected == {"pod-owned"}


def test_owner_match_by_relative_out_dir_path(tmp_path: Path) -> None:
    # The render job may be launched with a *relative* --out-dir while the guard
    # discovers the run via an absolute path; the absolute path ends with the
    # relative one, so ownership must still be detected (fail-safe toward keep).
    out_dir = _make_started_pod_id_file(tmp_path, "pod-rel")
    rel = "site-7/pipeline/render-job/isaac_particlefield_render"
    assert str(out_dir).endswith(rel)  # guards the fixture's path shape
    protected = guard.find_protected_pod_ids(
        [tmp_path], process_cmdlines=[f"render --out-dir {rel} --allow-paid"]
    )
    assert protected == {"pod-rel"}


def test_started_pod_id_with_dead_owner_is_not_protected(tmp_path: Path) -> None:
    _make_started_pod_id_file(tmp_path, "pod-leaked")
    # No live process references this run -> the owning run died -> orphan.
    protected = guard.find_protected_pod_ids([tmp_path], process_cmdlines=["bash -lc echo hi"])
    assert protected == set()


def test_owner_match_by_pod_id_in_cmdline(tmp_path: Path) -> None:
    _make_started_pod_id_file(tmp_path, "pod-byid")
    protected = guard.find_protected_pod_ids(
        [tmp_path], process_cmdlines=["watcher --pod pod-byid"]
    )
    assert protected == {"pod-byid"}


def test_owned_vast_instance_with_live_owner_is_protected(tmp_path: Path) -> None:
    out_dir = tmp_path / "site-9" / "pipeline" / "render-job" / "isaac_particlefield_render"
    job_dir = out_dir / "object_store_real_run"
    job_dir.mkdir(parents=True)
    (job_dir / "started_vast_instance_id.txt").write_text("778899")
    cmdlines = [
        f"python -m blueprint_pipeline.isaac_particlefield_render_job "
        f"--out-dir {out_dir} --provider vast",
    ]
    protected = guard.find_protected_pod_ids([tmp_path], process_cmdlines=cmdlines)
    assert protected == {"778899"}


def test_live_persistent_qualification_vast_instance_is_protected(
    tmp_path: Path,
) -> None:
    attempt = tmp_path / "custom_qualification_output"
    manifest_path = _write_qualification_owner(
        attempt, "45483300", manifest_name="arbitrary_session_name.json"
    )
    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )
    assert protected == {"45483300"}


def test_relative_qualification_manifest_path_is_protected(tmp_path: Path) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    relative_manifest = manifest_path.relative_to(tmp_path)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {relative_manifest}"
        ],
    )

    assert protected == {"45483300"}


@pytest.mark.parametrize(
    "relative_manifest",
    [
        "qualification_session.json",
        "attempt_047_qualification/qualification_session.json",
    ],
)
def test_unique_short_relative_qualification_manifest_path_is_protected(
    tmp_path: Path,
    relative_manifest: str,
) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    _write_qualification_owner(attempt, "45483300")

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {relative_manifest}"
        ],
    )

    assert protected == {"45483300"}


def test_ambiguous_short_relative_qualification_manifest_protects_neither(
    tmp_path: Path,
) -> None:
    _write_qualification_owner(tmp_path / "attempt_a", "45483300")
    _write_qualification_owner(tmp_path / "attempt_b", "45483301")

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            "--qualification-session-manifest qualification_session.json"
        ],
    )

    assert protected == set()


def test_qualification_hard_ttl_watchdog_is_a_bound_live_owner(tmp_path: Path) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.groot_oscar_runpod_watchdog "
            f"--out-dir {attempt} "
            f"--pod-name-prefix {manifest['resource_name_prefix']} "
            f"--deadline-epoch {manifest['watchdog_deadline_epoch']} --provider vast"
        ],
    )

    assert protected == {"45483300"}


@pytest.mark.parametrize("observed_at", [100.0, 101.0])
def test_expired_qualification_watchdog_is_not_a_live_owner(
    tmp_path: Path,
    observed_at: float,
) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(
        attempt,
        "45483300",
        deadline_epoch=100.0,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.groot_oscar_runpod_watchdog "
            f"--out-dir {attempt} "
            f"--pod-name-prefix {manifest['resource_name_prefix']} "
            f"--deadline-epoch {manifest['watchdog_deadline_epoch']} --provider vast"
        ],
        now=observed_at,
    )

    assert protected == set()


@pytest.mark.parametrize("observed_at", [100.0, 101.0])
def test_expired_qualification_allocator_is_not_a_live_owner(
    tmp_path: Path,
    observed_at: float,
) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(
        attempt,
        "45483300",
        deadline_epoch=100.0,
    )

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
        now=observed_at,
    )

    assert protected == set()


def test_relative_symlinked_qualification_watchdog_is_a_bound_owner(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "capture_volume"
    attempt = real_root / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    linked_root = tmp_path / "output"
    linked_root.symlink_to(real_root, target_is_directory=True)
    relative_out_dir = Path("output") / attempt.relative_to(real_root)

    protected = guard.find_protected_pod_ids(
        [linked_root],
        process_cmdlines=[
            "python -m blueprint_pipeline.groot_oscar_runpod_watchdog "
            f"--out-dir {relative_out_dir} "
            f"--pod-name-prefix {manifest['resource_name_prefix']} "
            f"--deadline-epoch {manifest['watchdog_deadline_epoch']} --provider vast"
        ],
    )

    assert protected == {"45483300"}


def test_ambiguous_relative_qualification_watchdog_protects_neither_tree(
    tmp_path: Path,
) -> None:
    suffix = Path("output/episode/attempt_047_qualification")
    first_manifest = _write_qualification_owner(
        tmp_path / "capture_a" / suffix, "45483300"
    )
    _write_qualification_owner(tmp_path / "capture_b" / suffix, "45483301")
    manifest = json.loads(first_manifest.read_text(encoding="utf-8"))

    protected = guard.find_protected_pod_ids(
        [tmp_path / "capture_a", tmp_path / "capture_b"],
        process_cmdlines=[
            "python -m blueprint_pipeline.groot_oscar_runpod_watchdog "
            f"--out-dir {suffix} "
            f"--pod-name-prefix {manifest['resource_name_prefix']} "
            f"--deadline-epoch {manifest['watchdog_deadline_epoch']} --provider vast"
        ],
    )

    assert protected == set()


@pytest.mark.parametrize(
    ("module", "out_dir_suffix", "prefix_suffix", "provider", "deadline_delta"),
    [
        ("blueprint_pipeline.unrelated_watchdog", "", "", "vast", 0.0),
        (
            "blueprint_pipeline.groot_oscar_runpod_watchdog",
            "_retry",
            "",
            "vast",
            0.0,
        ),
        (
            "blueprint_pipeline.groot_oscar_runpod_watchdog",
            "",
            "-other",
            "vast",
            0.0,
        ),
        ("blueprint_pipeline.groot_oscar_runpod_watchdog", "", "", "runpod", 0.0),
        ("blueprint_pipeline.groot_oscar_runpod_watchdog", "", "", "vast", 1.0),
    ],
)
def test_qualification_watchdog_owner_requires_exact_bound_identity(
    tmp_path: Path,
    module: str,
    out_dir_suffix: str,
    prefix_suffix: str,
    provider: str,
    deadline_delta: float,
) -> None:
    attempt = tmp_path / "output" / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    deadline = float(manifest["watchdog_deadline_epoch"]) + deadline_delta

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            f"python -m {module} --out-dir {attempt}{out_dir_suffix} "
            f"--pod-name-prefix {manifest['resource_name_prefix']}{prefix_suffix} "
            f"--deadline-epoch {deadline} "
            f"--provider {provider}"
        ],
    )

    assert protected == set()


def test_ambiguous_relative_qualification_path_protects_neither_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suffix = Path("output/episode/attempt_047_qualification")
    first_root = tmp_path / "capture_a"
    second_root = tmp_path / "capture_b"
    first_manifest = _write_qualification_owner(first_root / suffix, "45483300")
    _write_qualification_owner(second_root / suffix, "45483301")
    relative_manifest = first_manifest.relative_to(first_root)
    monkeypatch.chdir(first_root)

    protected = guard.find_protected_pod_ids(
        [first_root, second_root],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {relative_manifest}"
        ],
    )

    assert protected == set()


def test_symlinked_manifest_directory_argument_is_protected(tmp_path: Path) -> None:
    real_root = tmp_path / "capture_volume"
    attempt = real_root / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    linked_root = tmp_path / "output"
    linked_root.symlink_to(real_root, target_is_directory=True)
    linked_manifest = linked_root / manifest_path.relative_to(real_root)

    protected = guard.find_protected_pod_ids(
        [linked_root],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {linked_manifest}"
        ],
    )

    assert protected == {"45483300"}


def test_relative_symlinked_manifest_directory_argument_is_protected(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "capture_volume"
    attempt = real_root / "episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(attempt, "45483300")
    linked_root = tmp_path / "output"
    linked_root.symlink_to(real_root, target_is_directory=True)
    relative_manifest = Path("output") / manifest_path.relative_to(real_root)

    protected = guard.find_protected_pod_ids(
        [linked_root],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {relative_manifest}"
        ],
    )

    assert protected == {"45483300"}


def test_terminal_persistent_qualification_is_not_protected(tmp_path: Path) -> None:
    attempt = tmp_path / "single_g1_kitchen_episode" / "attempt_047_qualification"
    manifest_path = _write_qualification_owner(
        attempt,
        "45483300",
        continuing_spend=False,
    )
    protected = guard.find_protected_pod_ids(
        [tmp_path], process_cmdlines=[f"watcher {manifest_path}"]
    )
    assert protected == set()


def test_different_live_qualification_attempt_does_not_protect_stale_instance(
    tmp_path: Path,
) -> None:
    episode = tmp_path / "single_g1_kitchen_episode"
    stale_attempt = episode / "attempt_047_qualification"
    live_attempt = episode / "attempt_048_qualification"
    live_attempt.mkdir(parents=True)
    _write_qualification_owner(stale_attempt, "45483300")

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {live_attempt / 'qualification_session.json'}"
        ],
    )

    assert protected == set()


def test_qualification_prefix_alias_does_not_protect_stale_instance(
    tmp_path: Path,
) -> None:
    stale_attempt = tmp_path / "attempt_047"
    retry_attempt = tmp_path / "attempt_047_retry"
    _write_qualification_owner(stale_attempt, "45483300")
    retry_manifest = retry_attempt / "qualification_session.json"

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {retry_manifest}"
        ],
    )

    assert protected == set()


def test_qualification_requires_manifest_option_not_incidental_path(
    tmp_path: Path,
) -> None:
    manifest_path = _write_qualification_owner(tmp_path / "qualification", "45483300")

    protected = guard.find_protected_pod_ids(
        [tmp_path], process_cmdlines=[f"diagnostic --input {manifest_path}"]
    )

    assert protected == set()


def test_qualification_owner_id_file_must_be_small_regular_file(
    tmp_path: Path,
) -> None:
    symlink_attempt = tmp_path / "symlink_owner"
    symlink_attempt.mkdir()
    target = tmp_path / "target_id.txt"
    target.write_text("45483300")
    (symlink_attempt / "started_vast_instance_id.txt").symlink_to(target)
    oversized_attempt = tmp_path / "oversized_owner"
    oversized_attempt.mkdir()
    (oversized_attempt / "started_vast_instance_id.txt").write_text("1" * 1025)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            f"worker {symlink_attempt / 'qualification_session.json'}",
            f"worker {oversized_attempt / 'qualification_session.json'}",
        ],
    )

    assert protected == set()


def test_qualification_import_failure_does_not_disable_spend_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = tmp_path / "qualification"
    attempt.mkdir()
    (attempt / "started_vast_instance_id.txt").write_text("45483300")
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {attempt / 'qualification_session.json'}"
        ],
    )

    assert protected == set()


def test_qualification_import_failure_preserves_bound_allocator_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_qualification_owner(
        tmp_path / "qualification", "45483300"
    )
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert protected == {"45483300"}


def test_qualification_import_failure_preserves_v2_runtime_identity_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_qualification_owner(
        tmp_path / "qualification", "45483300"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    release = manifest["release_binding"]
    release.update(
        {
            "schema_version": "single_g1_kitchen_qualification_release_binding.v2",
            "image_source_commit": manifest["source_commit"],
            "orchestrator_source_commit": "c" * 40,
            "release_evidence_sha256": "5" * 64,
            "thin_release_contract_sha256": "6" * 64,
            "serverless_worker_contract_sha256": "7" * 64,
            "model_assets_mode": "external",
            "models_embedded_in_foundation": False,
        }
    )
    identity_inputs = {"release_image_ref": manifest["image_ref"]}
    manifest.update(
        {
            "image_source_commit": manifest["source_commit"],
            "orchestrator_source_commit": "c" * 40,
            "runtime_identity": {
                "schema_version": (
                    "single_g1_kitchen_qualification_runtime_identity.v1"
                ),
                "status": "bound",
                "image_source_commit": manifest["source_commit"],
                "orchestrator_source_commit": "c" * 40,
                "runtime_identity_sha256": hashlib.sha256(
                    json.dumps(
                        identity_inputs, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                ).hexdigest(),
                "identity_inputs": identity_inputs,
                "runtime_and_control_plane_commits_may_differ": True,
                "raw_secret_values_recorded": False,
            },
        }
    )
    _private_write_json(manifest_path, manifest)
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert protected == {"45483300"}


def test_qualification_import_failure_preserves_live_bound_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = tmp_path / "qualification"
    manifest_path = _write_qualification_owner(
        attempt,
        "45483300",
        deadline_epoch=2_000_000_000,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.groot_oscar_runpod_watchdog "
            f"--out-dir {attempt} --provider vast "
            f"--pod-name-prefix {manifest['resource_name_prefix']} "
            f"--deadline-epoch {float(manifest['watchdog_deadline_epoch'])}"
        ],
        now=1_900_000_000,
    )

    assert protected == {"45483300"}


def test_qualification_import_failure_does_not_protect_spoofed_partial_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = tmp_path / "qualification"
    attempt.mkdir()
    (attempt / "started_vast_instance_id.txt").write_text("45483300")
    manifest_path = attempt / "qualification_session.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "single_g1_kitchen_qualification_session.v1",
                "provider": "vast",
                "instance_id": "45483300",
                "continuing_spend": True,
            }
        )
    )
    manifest_path.chmod(0o600)
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert protected == set()


@pytest.mark.parametrize(
    ("release_field", "invalid_value"),
    [
        ("source_patch_sha256", "f" * 64),
        ("required_cuda_version", ""),
        ("required_cuda_version_source", ""),
        ("required_cuda_version_source", "review_only"),
    ],
)
def test_qualification_import_failure_requires_canonical_release_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    release_field: str,
    invalid_value: str,
) -> None:
    manifest_path = _write_qualification_owner(
        tmp_path / "qualification", "45483300"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["release_binding"][release_field] = invalid_value
    manifest_path.write_text(json.dumps(manifest))
    real_import = __import__

    def _fail_qualification_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == "blueprint_pipeline.single_g1_kitchen_qualification_session":
            raise ImportError("qualification runtime unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _fail_qualification_import)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert protected == set()


def test_spoofed_partial_qualification_manifest_is_not_protected(
    tmp_path: Path,
) -> None:
    attempt = tmp_path / "spoofed_qualification"
    attempt.mkdir()
    (attempt / "started_vast_instance_id.txt").write_text("45483300")
    manifest_path = attempt / "qualification_session.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "single_g1_kitchen_qualification_session.v1",
                "provider": "vast",
                "instance_id": "45483300",
                "continuing_spend": True,
            }
        )
    )
    manifest_path.chmod(0o600)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest={manifest_path}"
        ],
    )

    assert protected == set()


def test_legacy_unbound_qualification_manifest_is_not_protected(
    tmp_path: Path,
) -> None:
    manifest_path = _write_qualification_owner(
        tmp_path / "legacy_qualification", "45483300"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("release_binding_status")
    _private_write_json(manifest_path, manifest)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert protected == set()


def test_symlinked_qualification_manifest_is_not_protected(tmp_path: Path) -> None:
    source_manifest = _write_qualification_owner(
        tmp_path / "source_qualification", "45483300"
    )
    symlink_attempt = tmp_path / "symlink_qualification"
    symlink_attempt.mkdir()
    (symlink_attempt / "started_vast_instance_id.txt").write_text("45483300")
    symlink_manifest = symlink_attempt / "qualification_session.json"
    symlink_manifest.symlink_to(source_manifest)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {symlink_manifest}"
        ],
    )

    assert protected == set()


def test_swapped_qualification_manifest_inode_is_not_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_qualification_owner(
        tmp_path / "race_qualification", "45483300"
    )
    replacement = _write_qualification_owner(
        tmp_path / "replacement_qualification", "45483300"
    )
    real_open = guard.os.open
    swapped = False

    def _swap_before_open(path: object, flags: int, mode: int = 0o600) -> int:
        nonlocal swapped
        if Path(path) == manifest_path and not swapped:
            swapped = True
            manifest_path.unlink()
            manifest_path.symlink_to(replacement)
        if flags & guard.os.O_CREAT:
            return real_open(path, flags, mode)
        return real_open(path, flags)

    monkeypatch.setattr(guard.os, "open", _swap_before_open)

    protected = guard.find_protected_pod_ids(
        [tmp_path],
        process_cmdlines=[
            "python -m blueprint_pipeline.paid_resource_allocator "
            f"--qualification-session-manifest {manifest_path}"
        ],
    )

    assert swapped is True
    assert protected == set()


def test_started_pod_id_outside_pipeline_dir_is_ignored(tmp_path: Path) -> None:
    job_dir = tmp_path / "scratch" / "object_store_real_run"
    job_dir.mkdir(parents=True)
    (job_dir / "started_pod_id.txt").write_text("pod-nopipeline")
    protected = guard.find_protected_pod_ids(
        [tmp_path], process_cmdlines=[f"x --out-dir {job_dir.parent}"]
    )
    assert protected == set()


# --------------------------- collect + burn estimate ---------------------------


def test_collect_instances_and_total_burn() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    runpod_pods = [
        {"id": "a", "name": "a", "desiredStatus": "RUNNING",
         "runtime": {"uptimeInSeconds": 10}, "costPerHr": 1.00,
         "lastStartedAt": "2026-06-27T00:00:00Z"},
        {"id": "b", "name": "b", "desiredStatus": "EXITED", "runtime": None,
         "costPerHr": 5.00},  # not live -> excluded from burn
    ]
    vast_instances = [
        {"id": 7, "label": "v", "actual_status": "running", "cur_state": "running",
         "dph_total": 0.50, "start_date": _epoch(2026, 6, 27, 0, 0, 0)},
    ]
    instances = guard.collect_instances(
        now=now, runpod_pods=runpod_pods, vast_instances=vast_instances
    )
    live = [i for i in instances if i.live]
    assert {i.id for i in live} == {"a", "7"}
    assert guard.total_burn_per_hour(instances) == pytest.approx(1.50)


def test_fleet_budget_guard_blocks_live_count_and_burn() -> None:
    instances = [
        guard.GpuInstance(
            provider="runpod",
            id="pod-a",
            name="a",
            state="running",
            booted=True,
            live=True,
            cost_per_hr=1.25,
            age_seconds=10.0,
        ),
        guard.GpuInstance(
            provider="vast",
            id="vast-b",
            name="b",
            state="running",
            booted=True,
            live=True,
            cost_per_hr=0.75,
            age_seconds=10.0,
        ),
    ]

    budget = guard.build_fleet_budget_guard(
        instances,
        max_live_instances=1,
        max_burn_usd_per_hour=1.0,
    )

    assert budget["status"] == "blocked"
    assert budget["live_instance_count"] == 2
    assert budget["total_burn_per_hour_usd"] == pytest.approx(2.0)
    assert budget["blockers"] == [
        "fleet_live_gpu_instance_limit_exceeded",
        "fleet_burn_rate_limit_exceeded",
    ]


def test_spend_ledger_accumulates_daily_total_and_blocks_budget(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    ledger_path = tmp_path / "gpu_spend_ledger.json"
    instances = [
        guard.GpuInstance(
            provider="runpod",
            id="pod-a",
            name="a",
            state="running",
            booted=True,
            live=True,
            cost_per_hr=2.0,
            age_seconds=3600.0,
        )
    ]

    first = guard.update_spend_ledger(
        instances,
        ledger_path=ledger_path,
        now=now,
    )
    assert first["schema_version"] == guard.SPEND_LEDGER_SCHEMA_VERSION
    assert first["daily_spend_usd"] == pytest.approx(2.0)
    assert first["total_spend_usd"] == pytest.approx(2.0)

    second = guard.update_spend_ledger(
        instances,
        ledger_path=ledger_path,
        now=now + 1800,
    )
    assert second["daily_spend_usd"] == pytest.approx(3.0)
    assert second["total_spend_usd"] == pytest.approx(3.0)

    budget = guard.build_fleet_budget_guard(
        instances,
        spend_ledger=second,
        max_daily_spend_usd=2.5,
        max_total_spend_usd=2.5,
    )
    assert budget["status"] == "blocked"
    assert budget["daily_spend_usd"] == pytest.approx(3.0)
    assert budget["total_spend_usd"] == pytest.approx(3.0)
    assert "fleet_daily_spend_limit_exceeded" in budget["blockers"]
    assert "fleet_total_spend_limit_exceeded" in budget["blockers"]


def test_fleet_budget_guard_requires_ledger_for_cumulative_limits() -> None:
    budget = guard.build_fleet_budget_guard(
        [],
        max_daily_spend_usd=1.0,
    )

    assert budget["status"] == "blocked"
    assert budget["blockers"] == ["fleet_cumulative_spend_ledger_missing"]


# --------------------------- no secret in output ---------------------------


def test_report_never_contains_secret_values() -> None:
    now = _epoch(2026, 6, 27, 1, 0, 0)
    instances = guard.collect_instances(
        now=now,
        runpod_pods=[{"id": "a", "name": "a", "desiredStatus": "RUNNING",
                      "runtime": {"uptimeInSeconds": 10}, "costPerHr": 1.0,
                      "lastStartedAt": "2026-06-27T00:00:00Z"}],
        vast_instances=[],
    )
    report = guard.build_report(instances, protected_ids=set(), max_boot_seconds=480)
    assert "rp-super-secret" not in report
    assert "va-super-secret" not in report


# --------------------------- main() integration: the 3 scenarios ---------------------------


@pytest.fixture()
def patched_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Wire main() to canned API JSON, a fixed clock, a fake owner process, and a
    recording terminate path so the three reap scenarios run without any network."""
    now = _epoch(2026, 6, 27, 0, 10, 0)  # 600s after the pods' start
    started = "2026-06-27T00:00:00Z"
    booted_orphan_started = "2026-06-26T19:00:00Z"

    out_dir = _make_started_pod_id_file(tmp_path, "pod-owned")

    runpod_pods = [
        # 1) healthy booted pod -> kept
        {"id": "pod-healthy", "name": "healthy", "desiredStatus": "RUNNING",
         "runtime": {"uptimeInSeconds": 600}, "costPerHr": 0.79, "lastStartedAt": started},
        # 2) stuck dud past threshold, unowned -> reaped with --reap
        {"id": "pod-dud", "name": "dud", "desiredStatus": "RUNNING",
         "runtime": None, "costPerHr": 0.79, "lastStartedAt": started},
        # 3) stuck dud past threshold BUT owned by a live process -> kept
        {"id": "pod-owned", "name": "owned", "desiredStatus": "RUNNING",
         "runtime": None, "costPerHr": 0.79, "lastStartedAt": started},
        # 4) booted orphan past hard TTL -> reaped with --reap
        {"id": "pod-booted-orphan", "name": "booted-orphan",
         "desiredStatus": "RUNNING", "runtime": {"uptimeInSeconds": 18_000},
         "costPerHr": 0.79, "lastStartedAt": booted_orphan_started},
    ]

    monkeypatch.setattr(guard, "_now", lambda: now)
    monkeypatch.setattr(guard, "_read_secret",
                        lambda name, **_kw: {"runpod_api_key": "rp-super-secret",
                                             "vast_api_key": "va-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_runpod_pods", lambda key, **_kw: list(runpod_pods))
    monkeypatch.setattr(guard, "fetch_vast_instances", lambda key, **_kw: [])
    monkeypatch.setattr(
        guard, "list_process_cmdlines",
        lambda: [f"python -m blueprint_pipeline.isaac_particlefield_render_job "
                 f"--out-dir {out_dir} --allow-paid"],
    )

    terminated: list[str] = []

    def fake_http_request(method, url, *, key=None, body=None, timeout=30):
        if method == "DELETE":
            terminated.append(url)
        return 200, {}

    monkeypatch.setattr(guard, "_http_request", fake_http_request)
    return tmp_path, terminated


def test_main_with_no_credentials_is_a_noop(monkeypatch, capsys) -> None:
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: None)
    called: list[str] = []
    monkeypatch.setattr(guard, "fetch_runpod_pods", lambda *a, **k: called.append("rp") or [])
    monkeypatch.setattr(guard, "fetch_vast_instances", lambda *a, **k: called.append("v") or [])
    rc = guard.main([])
    captured = capsys.readouterr()
    assert rc == 2
    assert called == []  # never queries a provider without its key
    assert "No file-based GPU credentials" in captured.err


def test_main_dry_run_reports_but_never_terminates(patched_guard, capsys) -> None:
    tmp_path, terminated = patched_guard
    rc = guard.main(["--output-root", str(tmp_path), "--max-boot-seconds", "480"])
    out = capsys.readouterr().out
    assert rc == 0
    assert terminated == []  # dry-run by default
    assert "pod-healthy" in out and "pod-dud" in out
    assert "rp-super-secret" not in out and "va-super-secret" not in out


def test_main_reap_terminates_only_unowned_orphans(patched_guard, capsys) -> None:
    tmp_path, terminated = patched_guard
    rc = guard.main(["--reap", "--output-root", str(tmp_path), "--max-boot-seconds", "480"])
    out = capsys.readouterr().out
    assert rc == 0
    # The unbooted dud and the booted hard-TTL orphan are deleted.
    assert len(terminated) == 2
    assert any("pod-dud" in url for url in terminated)
    assert any("pod-booted-orphan" in url for url in terminated)
    # Healthy booted pod and owned dud are never deleted.
    assert all("pod-healthy" not in u for u in terminated)
    assert all("pod-owned" not in u for u in terminated)
    assert "rp-super-secret" not in out


def test_main_failed_reap_remains_red(
    patched_guard,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_root, _terminated = patched_guard
    report_path = tmp_path / "failed-reap.json"
    monkeypatch.setattr(guard, "_http_request", lambda *_args, **_kwargs: (500, {}))
    assert guard.main(
        [
            "--reap",
            "--output-root",
            str(output_root),
            "--max-boot-seconds",
            "480",
            "--json-report",
            str(report_path),
        ]
    ) == 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    assert all(row["status"] == "terminate_failed" for row in report["reap_results"])
    assert any(blocker.startswith("reap_failed:runpod") for blocker in report["blockers"])


def test_parse_digitalocean_droplet_counts_as_live_spend() -> None:
    """GPU droplets bill until DESTROYED (even powered off) — the guard must list
    them or a leaked droplet is invisible (the 2026-07-02 WAM-pod leak lesson,
    provider-generalized)."""
    from scripts.gpu_spend_guard import _parse_do_droplet, collect_instances

    droplet = {
        "id": 4242,
        "name": "blueprint-isaac-render",
        "status": "active",
        "created_at": "2026-07-02T17:00:00Z",
        "size": {"slug": "gpu-6000adax1-48gb", "price_hourly": 1.57},
    }
    inst = _parse_do_droplet(droplet, now=1_800_000_000.0)
    assert inst.provider == "digitalocean"
    assert inst.id == "4242"
    assert inst.live is True
    assert inst.cost_per_hr == 1.57

    off = dict(droplet, status="off")
    inst_off = _parse_do_droplet(off, now=1_800_000_000.0)
    assert inst_off.live is True  # off still bills!
    assert inst_off.state == "off"

    listed = collect_instances(now=1_800_000_000.0, do_droplets=[droplet])
    assert [i.provider for i in listed] == ["digitalocean"]


def test_main_json_report_persists_snapshot_on_dry_run(patched_guard, capsys) -> None:
    import json as _json

    tmp_path, terminated = patched_guard
    report_path = tmp_path / "ops" / "spend_snapshot.json"
    rc = guard.main([
        "--output-root", str(tmp_path),
        "--max-boot-seconds", "480",
        "--json-report", str(report_path),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert terminated == []
    snapshot = _json.loads(report_path.read_text())
    assert snapshot["schema_version"] == guard.SCHEMA_VERSION
    assert snapshot["reap_mode"] is False
    assert snapshot["reap_results"] == []
    ids = {i["id"]: i for i in snapshot["instances"]}
    assert ids["pod-dud"]["reap_candidate"] is True
    assert ids["pod-dud"]["reap_candidate_reason"] == "unbooted_dud_past_boot_ttl"
    assert ids["pod-booted-orphan"]["reap_candidate"] is True
    assert ids["pod-booted-orphan"]["reap_candidate_reason"] == (
        "booted_orphan_past_hard_ttl"
    )
    assert ids["pod-healthy"]["reap_candidate"] is False
    assert ids["pod-owned"]["protected"] is True
    assert snapshot["total_burn_per_hour_usd"] > 0
    assert snapshot["status"] == "passed"  # fleet health is not provider-zero
    assert snapshot["provider_zero_verified"] is False
    assert "provider_zero_live_instances_observed" in snapshot["provider_zero"]["blockers"]
    assert "provider_zero_nonzero_burn_observed" in snapshot["provider_zero"]["blockers"]
    # File-based secrets never leak into the persisted snapshot.
    assert "rp-super-secret" not in report_path.read_text()
    assert "va-super-secret" not in out


def test_provider_zero_nonempty_inventory_is_not_mislabeled_live() -> None:
    """A retained stopped resource blocks provider-zero without inventing live spend."""
    snapshot = guard.build_json_report(
        [],
        protected_ids=set(),
        max_boot_seconds=480,
        inventory_results=[
            {
                "provider": "vast",
                "required": True,
                "status": "succeeded",
                "row_count": 1,
                "blockers": [],
            }
        ],
    )

    assert snapshot["live_instance_count"] == 0
    assert snapshot["total_burn_per_hour_usd"] == 0.0
    assert snapshot["provider_zero_verified"] is False
    assert snapshot["provider_zero"]["blockers"] == [
        "provider_zero_inventory_nonzero:vast"
    ]


def test_main_json_report_records_reap_results(patched_guard) -> None:
    import json as _json

    tmp_path, terminated = patched_guard
    report_path = tmp_path / "spend_snapshot.json"
    rc = guard.main([
        "--reap",
        "--output-root", str(tmp_path),
        "--max-boot-seconds", "480",
        "--json-report", str(report_path),
    ])
    assert rc == 0
    assert len(terminated) == 2
    snapshot = _json.loads(report_path.read_text())
    assert snapshot["reap_mode"] is True
    assert snapshot["reap_results"] == [
        {"provider": "runpod", "id": "pod-dud", "status": "terminated", "http": 200},
        {
            "provider": "runpod",
            "id": "pod-booted-orphan",
            "status": "terminated",
            "http": 200,
        },
    ]


def test_main_returns_exit_2_when_fleet_budget_is_blocked(patched_guard) -> None:
    import json as _json

    tmp_path, terminated = patched_guard
    report_path = tmp_path / "budget_snapshot.json"
    rc = guard.main([
        "--output-root", str(tmp_path),
        "--max-boot-seconds", "480",
        "--max-live-instances", "1",
        "--max-burn-usd-per-hour", "1.0",
        "--json-report", str(report_path),
    ])

    assert rc == 2
    assert terminated == []
    snapshot = _json.loads(report_path.read_text())
    assert snapshot["fleet_budget"]["status"] == "blocked"
    assert "fleet_live_gpu_instance_limit_exceeded" in snapshot["fleet_budget"]["blockers"]
    assert "fleet_burn_rate_limit_exceeded" in snapshot["fleet_budget"]["blockers"]


def test_inventory_http_failure_is_blocked_not_green_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A live provider (Vast), since a retired one's failed query no longer blocks (2026-12-02).
    report_path = tmp_path / "inventory-failed.json"
    monkeypatch.setattr(
        guard,
        "_read_secret",
        lambda name, **_kwargs: "vast-secret" if name == "vast_api_key" else None,
    )
    monkeypatch.setattr(
        guard,
        "fetch_vast_instances",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            guard.ProviderInventoryError("vast", 401)
        ),
    )

    assert guard.main(["--json-report", str(report_path)]) == 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    vast = next(
        row for row in report["inventory_results"] if row["provider"] == "vast"
    )
    assert vast["status"] == "failed"
    assert vast["blockers"] == ["vast_inventory_query_failed"]
    assert report["live_instance_count"] == 0


def test_digitalocean_reap_requires_verified_absence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = guard.GpuInstance(
        provider="digitalocean",
        id="4242",
        name="orphan",
        state="active",
        booted=True,
        live=True,
        age_seconds=20_000,
    )
    calls: list[tuple[str, str]] = []

    def verified_request(method: str, url: str, **_kwargs: object) -> tuple[int, dict]:
        calls.append((method, url))
        return (204, {}) if method == "DELETE" else (404, {})

    monkeypatch.setattr(guard, "_http_request", verified_request)
    verified = guard.terminate_instance(
        instance,
        runpod_key=None,
        vast_key=None,
        do_token="do-secret",
        verification_delay_seconds=0,
    )
    assert verified["status"] == "terminated"
    assert verified["absence_verified"] is True
    assert calls == [
        ("DELETE", f"{guard.DO_API}/droplets/4242"),
        ("GET", f"{guard.DO_API}/droplets/4242"),
    ]

    monkeypatch.setattr(
        guard,
        "_http_request",
        lambda method, _url, **_kwargs: (204, {}) if method == "DELETE" else (200, {}),
    )
    unverified = guard.terminate_instance(
        instance,
        runpod_key=None,
        vast_key=None,
        do_token="do-secret",
        verification_attempts=2,
        verification_delay_seconds=0,
    )
    assert unverified["status"] == "terminate_unverified"
    assert unverified["absence_verified"] is False


def test_main_reaps_owned_scope_digitalocean_orphan_and_verifies_absence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    monkeypatch.setattr(guard, "_now", lambda: now)
    monkeypatch.setattr(
        guard,
        "_read_secret",
        lambda name, **_kwargs: "do-secret"
        if name == "digitalocean_api_token"
        else None,
    )
    monkeypatch.setattr(
        guard,
        "fetch_do_droplets",
        lambda *_args, **_kwargs: [
            {
                "id": 4242,
                "name": "blueprint-orphan",
                "status": "active",
                "created_at": datetime.fromtimestamp(
                    now - 20_000, timezone.utc
                ).isoformat(),
                "size": {"slug": "gpu-6000adax1-48gb", "price_hourly": 1.57},
            }
        ],
    )
    monkeypatch.setattr(guard, "list_process_cmdlines", lambda: [])
    calls: list[str] = []

    def request(method: str, url: str, **_kwargs: object) -> tuple[int, dict]:
        calls.append(f"{method}:{url}")
        return (204, {}) if method == "DELETE" else (404, {})

    monkeypatch.setattr(guard, "_http_request", request)
    report_path = tmp_path / "do-reap.json"
    assert guard.main(
        [
            "--reap",
            "--output-root",
            str(tmp_path),
            "--json-report",
            str(report_path),
        ]
    ) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["reap_results"] == [
        {
            "provider": "digitalocean",
            "id": "4242",
            "status": "terminated",
            "http": 204,
        }
    ]
    assert calls == [
        f"DELETE:{guard.DO_API}/droplets/4242",
        f"GET:{guard.DO_API}/droplets/4242",
    ]


def test_stale_warm_marker_does_not_protect_orphan(tmp_path: Path) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    marker = tmp_path / "site" / "pipeline" / "warm_serve_pod.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                "status": "serving",
                "pod_id": "pod-stale",
                "heartbeat_at": datetime.fromtimestamp(
                    now - 3600, timezone.utc
                ).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    assert guard.find_expected_serve_pod_ids([tmp_path], now=now) == set()

    marker.write_text(
        json.dumps(
            {
                "status": "serving",
                "pod_id": "pod-fresh",
                "lease_expires_at": datetime.fromtimestamp(
                    now + 60, timezone.utc
                ).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    assert guard.find_expected_serve_pod_ids([tmp_path], now=now) == {"pod-fresh"}


def test_spend_ledger_concurrent_updates_are_revisioned_and_atomic(tmp_path: Path) -> None:
    ledger_path = tmp_path / "spend.json"
    instance = guard.GpuInstance(
        provider="runpod",
        id="pod-one",
        name="one",
        state="running",
        booted=True,
        live=True,
        cost_per_hr=1.0,
        age_seconds=3600,
    )
    now = _epoch(2026, 7, 9, 12, 0, 0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: guard.update_spend_ledger(
                    [instance], ledger_path=ledger_path, now=now
                ),
                range(2),
            )
        )
    persisted = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert sorted(result["revision"] for result in results) == [1, 2]
    assert persisted["revision"] == 2
    assert persisted["status"] == "updated"


def test_corrupt_spend_ledger_is_preserved_and_blocks_update(tmp_path: Path) -> None:
    ledger_path = tmp_path / "spend.json"
    corrupt = b'{"status":"updated"'
    ledger_path.write_bytes(corrupt)
    result = guard.update_spend_ledger([], ledger_path=ledger_path, now=1_800_000_000)
    assert result["status"] == "blocked"
    assert result["blockers"] == ["spend_ledger_existing_state_invalid"]
    assert result["prior_state_preserved"] is True
    assert ledger_path.read_bytes() == corrupt


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root bypasses the permission bits this test relies on"
)
def test_unreadable_spend_ledger_blocks_with_its_own_cause(tmp_path: Path) -> None:
    """An intact ledger the guard cannot read must not be reported as corrupt.

    Production regression: an atomic rewrite by a different account left
    ``spend_ledger.json`` unreadable to the service account. The read fault was
    swallowed and reported as invalid existing state, so the blocker pointed at
    content corruption while the bytes were perfectly valid.
    """

    ledger_path = tmp_path / "spend.json"
    intact = json.dumps(
        {
            "schema_version": guard.SPEND_LEDGER_SCHEMA_VERSION,
            "status": "updated",
            "total_spend_usd": 16.8586,
        }
    ).encode("utf-8")
    ledger_path.write_bytes(intact)
    ledger_path.chmod(0o000)
    try:
        result = guard.update_spend_ledger(
            [], ledger_path=ledger_path, now=1_800_000_000
        )
    finally:
        ledger_path.chmod(0o600)

    assert result["status"] == "blocked"
    assert result["blockers"] == ["spend_ledger_unreadable"]
    assert result["prior_state_preserved"] is True
    assert ledger_path.read_bytes() == intact

    # The cause has to survive into the fleet gate an operator actually reads.
    fleet = guard.build_fleet_budget_guard(
        [], spend_ledger=result, max_daily_spend_usd=25.0, max_total_spend_usd=25.0
    )
    assert fleet["status"] == "blocked"
    assert "spend_ledger:spend_ledger_unreadable" in fleet["blockers"]


def test_required_billing_reconciliation_rejects_stale_or_incomplete_export(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "generated_at": datetime.fromtimestamp(
                    now - 2 * 86400, timezone.utc
                ).isoformat(),
                "provider_totals_usd": {},
            }
        ),
        encoding="utf-8",
    )
    instance = guard.GpuInstance(
        provider="runpod",
        id="pod-one",
        name="one",
        state="running",
        booted=True,
        live=True,
    )
    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[instance],
        now=now,
        required=True,
    )
    assert result["status"] == "blocked"
    assert "provider_billing_export_stale_or_invalid_time" in result["blockers"]
    assert "provider_billing_export_missing:runpod" in result["blockers"]


def test_provider_http_boundary_rejects_unpinned_or_non_https_origins() -> None:
    for url in (
        "http://rest.runpod.io/v1/pods",
        "https://rest.runpod.io.evil.example/v1/pods",
        "file:///etc/passwd",
        "https://user:secret@rest.runpod.io/v1/pods",
    ):
        status, payload = guard._http_request("GET", url, key="never-sent")
        assert status == 0
        assert "pinned HTTPS origins" in payload["error"]

    assert (
        guard._validated_provider_api_url("https://rest.runpod.io/v1/pods")
        == "https://rest.runpod.io/v1/pods"
    )


def test_required_billing_reconciliation_accepts_current_complete_usd_export(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 125.0,
                    "vast": 25.0,
                    "digitalocean": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[],
        now=now,
        required=True,
    )

    assert result["status"] == "reconciled"
    assert result["blockers"] == []
    assert result["billing_export_artifact_name"] == "billing.json"
    assert result["billing_export_sha256"].startswith("sha256:")
    assert str(tmp_path) not in json.dumps(result)


def test_required_billing_reconciliation_accepts_partial_export_when_uncovered_provider_is_idle(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 125.0,
                    "vast": 25.0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[],
        now=now,
        required=True,
    )

    assert result["status"] == "reconciled"
    assert result["blockers"] == []


def test_required_billing_reconciliation_rejects_partial_export_for_live_provider(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 125.0,
                    "vast": 25.0,
                },
            }
        ),
        encoding="utf-8",
    )
    instance = guard.GpuInstance(
        provider="digitalocean",
        id="droplet-one",
        name="one",
        state="active",
        booted=True,
        live=True,
    )

    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[instance],
        now=now,
        required=True,
    )

    assert result["status"] == "blocked"
    assert "provider_billing_export_missing:digitalocean" in result["blockers"]


def test_required_billing_reconciliation_rejects_foreign_owner_even_with_service_trust(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 0.0,
                    "vast": 0.0,
                    "digitalocean": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(guard.os, "geteuid", lambda: export.stat().st_uid + 10_000)
    monkeypatch.setattr(
        guard.pwd,
        "getpwnam",
        lambda _account: SimpleNamespace(pw_uid=export.stat().st_uid + 20_000),
    )

    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[],
        now=now,
        required=True,
    )

    assert result["status"] == "blocked"
    assert "provider_billing_export_owner_untrusted" in result["blockers"]


def test_required_billing_reconciliation_rejects_unsafe_bounded_inputs(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b"{" + b" " * guard.MAX_BILLING_EXPORT_BYTES + b"}")
    symlink = tmp_path / "billing-link.json"
    symlink.symlink_to(oversized)

    oversized_result = guard.reconcile_billing_export(
        billing_export_path=oversized,
        instances=[],
        now=now,
        required=True,
    )
    symlink_result = guard.reconcile_billing_export(
        billing_export_path=symlink,
        instances=[],
        now=now,
        required=True,
    )

    assert "provider_billing_export_too_large" in oversized_result["blockers"]
    assert oversized_result["billing_export_sha256"] is None
    assert "provider_billing_export_symlink" in symlink_result["blockers"]
    assert symlink_result["billing_export_sha256"] is None


def test_required_billing_reconciliation_rejects_unexpected_provider(
    tmp_path: Path,
) -> None:
    now = _epoch(2026, 7, 9, 12, 0, 0)
    export = tmp_path / "billing.json"
    export.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 0.0,
                    "vast": 0.0,
                    "digitalocean": 0.0,
                    "unapproved-provider": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = guard.reconcile_billing_export(
        billing_export_path=export,
        instances=[],
        now=now,
        required=True,
    )

    assert result["status"] == "blocked"
    assert (
        "provider_billing_export_unexpected:unapproved-provider"
        in result["blockers"]
    )


def test_main_exact_5000_threshold_locks_admission_and_emits_page_event(
    patched_guard,
    tmp_path: Path,
) -> None:
    output_root, terminated = patched_guard
    now = guard._now()
    billing = tmp_path / "provider-billing.json"
    billing.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 5000.0,
                    "vast": 0.0,
                    "digitalocean": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    admission_path = tmp_path / "paid-spend-admission.json"
    report_path = tmp_path / "spend-guard.json"

    rc = guard.main(
        [
            "--output-root",
            str(output_root),
            "--spend-ledger",
            str(tmp_path / "ledger.json"),
            "--max-total-spend-usd",
            "5000",
            "--billing-export",
            str(billing),
            "--admission-lock-report",
            str(admission_path),
            "--json-report",
            str(report_path),
        ]
    )

    assert rc == 2
    assert terminated == []
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    assert admission["status"] == "blocked"
    assert admission["admission_allowed"] is False
    assert admission["effective_spend_usd"] == 5000.0
    assert admission["page_event"]["required"] is True
    assert admission["controlled_drain"]["new_paid_work_stopped"] is True
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    assert report["spend_admission_lock"]["admission_allowed"] is False


def test_main_valid_override_only_waives_total_hard_stop(
    patched_guard,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root, terminated = patched_guard
    now = guard._now()
    monkeypatch.setattr(
        guard,
        "_read_secret",
        lambda name, **_kwargs: {
            "runpod_api_key": "rp-secret",
            "vast_api_key": "vast-secret",
            "digitalocean_api_token": "do-secret",
        }.get(name),
    )
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_args, **_kwargs: [])
    billing = tmp_path / "provider-billing.json"
    billing.write_text(
        json.dumps(
            {
                "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
                "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "currency": "USD",
                "scope": guard.BILLING_EXPORT_SCOPE,
                "provider_totals_usd": {
                    "runpod": 5001.0,
                    "vast": 0.0,
                    "digitalocean": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps(
            {
                "schema_version": guard.SPEND_LEDGER_SCHEMA_VERSION,
                "revision": 1,
                "daily_budget_day": "2026-06-27",
                "daily_spend_usd": 0.0,
                "total_spend_usd": 5001.0,
                "instances": {},
            }
        ),
        encoding="utf-8",
    )
    override = tmp_path / "override.json"
    issued_at = datetime.fromtimestamp(now, timezone.utc)
    override.write_text(
        json.dumps(
            {
                "schema_version": "blueprint.paid_spend_override.v1",
                "status": "approved",
                "scope": "paid_spend_hard_stop",
                "override_id": "override-20260627-001",
                "hard_stop_usd": 5000.0,
                "allow_new_paid_work": True,
                "requested_by": "oncall-operator",
                "approved_by": "finance-approver",
                "reason": "Time-bounded customer recovery approved after cost review.",
                "ticket_uri": "https://tickets.example.invalid/INC-4321",
                "issued_at": issued_at.isoformat(),
                "expires_at": (issued_at + timedelta(hours=2)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    override.chmod(0o600)
    admission_path = tmp_path / "paid-spend-admission.json"

    rc = guard.main(
        [
            "--output-root",
            str(output_root),
            "--spend-ledger",
            str(ledger),
            "--max-total-spend-usd",
            "5000",
            "--billing-export",
            str(billing),
            "--admission-lock-report",
            str(admission_path),
            "--admission-override",
            str(override),
        ]
    )

    assert rc == 0
    assert terminated == []
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    assert admission["status"] == "override_open"
    assert admission["admission_allowed"] is True
    assert admission["override"]["override_id"] == "override-20260627-001"


@pytest.mark.parametrize("status", [200, 403])
def test_provider_inventory_identifies_client_without_weakening_refusal(monkeypatch, status):
    import io

    class Response(io.BytesIO):
        status = 200

    def open_request(request, *, timeout):
        assert request.full_url == "https://rest.runpod.io/v1/pods"
        assert request.get_header("User-agent") == "BlueprintGpuSpendGuard/1.0"
        assert request.get_header("Accept") == "application/json"
        assert request.get_header("Authorization") == "Bearer fixture-key"
        if status == 403:
            raise guard.urllib.error.HTTPError(
                request.full_url, 403, "Forbidden", {}, io.BytesIO(b"error code: 1010")
            )
        return Response(b"[]")

    def build_opener(handler):
        assert handler is guard._RejectRedirects
        return SimpleNamespace(open=open_request)

    monkeypatch.setattr(guard.urllib.request, "build_opener", build_opener)
    if status == 200:
        assert guard.fetch_runpod_pods("fixture-key") == []
    else:
        with pytest.raises(guard.ProviderInventoryError) as failure:
            guard.fetch_runpod_pods("fixture-key")
        assert failure.value.status == 403


def test_main_never_queries_retired_aws_even_when_old_credentials_are_configured(patched_guard, monkeypatch, capsys):
    from scripts import gpu_spend_guard as guard
    queried = []
    def cloud_inventory(provider, **kwargs):
        assert provider != "aws"
        queried.append(provider)
        return []
    monkeypatch.setattr(guard, "cloud_provider_configured", lambda provider: True)
    monkeypatch.setattr(guard, "fetch_cloud_vm_instances", cloud_inventory)
    output = patched_guard[0] / "no-aws.json"
    guard.main(["--json-report", str(output)])
    import json
    report = json.loads(output.read_text())
    aws = next(row for row in report["inventory_results"] if row["provider"] == "aws")
    assert aws["status"] == "unavailable"
    assert aws["required"] is False
    assert aws["row_count"] is None
    assert aws["api_confirmed"] is False
    assert "aws" not in queried
    assert guard.main(["--require-provider", "aws", "--json-report", str(output)]) == 2


def test_unknown_cpu_vm_cost_is_not_zero_or_a_ledger_update(tmp_path):
    vm = guard._parse_cloud_vm({
        'instance_id': 'cpu-sandbox', 'status': 'RUNNING',
        'cost_per_hour': None, 'cleanup_authorized': False,
    }, provider='gcp', now=1_000)
    ledger = tmp_path / 'ledger.json'
    ledger.write_text('{"prior_accounting": "preserve"}')
    previous = ledger.read_bytes()
    result = guard.update_spend_ledger([vm], ledger_path=ledger, now=1_000)
    assert result['status'] == 'blocked'
    assert ledger.read_bytes() == previous
    budget = guard.build_fleet_budget_guard([vm])
    assert budget['status'] == 'blocked'
    assert budget['total_burn_per_hour_usd'] is None
    report = guard.build_json_report([vm], protected_ids=set(), max_boot_seconds=30)
    assert report['status'] == 'blocked'
    assert report['total_burn_per_hour_usd'] is None
    assert report['instances'][0]['cost_per_hr_usd'] is None
    assert 'Total burn estimate: unknown' in guard.build_report(
        [vm], protected_ids=set(), max_boot_seconds=30)


# ----------------------- RunPod retired (2026-11-05) -----------------------


def _keyed_billing(tmp_path: Path, now: float) -> Path:
    billing = tmp_path / "provider-billing-retired.json"
    billing.write_text(json.dumps({
        "schema_version": guard.BILLING_EXPORT_SCHEMA_VERSION,
        "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "currency": "USD", "scope": guard.BILLING_EXPORT_SCOPE,
        "provider_totals_usd": {"vast": 0.0, "digitalocean": 0.0},
    }), encoding="utf-8")
    return billing


def _guard_args(tmp_path: Path, output_root: Path, billing: Path) -> list[str]:
    return ["--reap", "--output-root", str(output_root), "--max-boot-seconds", "480",
            "--spend-ledger", str(tmp_path / "ledger.json"),
            "--billing-export", str(billing), "--require-billing-reconciliation",
            "--admission-lock-report", str(tmp_path / "lock.json"),
            "--json-report", str(tmp_path / "guard.json")]


def test_runpod_key_present_still_inventories_blocks_and_reaps(patched_guard, monkeypatch) -> None:
    """While a RunPod key exists the retired provider is still a required inventory:
    a live orphan pod is reaped and keeps provider-zero and paid admission closed."""

    tmp_path, terminated = patched_guard
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: {
        "runpod_api_key": "rp-super-secret", "vast_api_key": "va-super-secret",
        "digitalocean_api_token": "do-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_a, **_k: [])
    billing = _keyed_billing(tmp_path, guard._now())
    assert guard.main(_guard_args(tmp_path, tmp_path, billing)) == 2
    report = json.loads((tmp_path / "guard.json").read_text(encoding="utf-8"))
    runpod = next(row for row in report["inventory_results"] if row["provider"] == "runpod")
    assert runpod["required"] is True and runpod["status"] == "succeeded" and runpod["row_count"] == 4
    assert sorted(report["provider_zero"]["required_provider_ids"]) == ["digitalocean", "runpod", "vast"]
    assert report["provider_zero_verified"] is False
    assert sorted(url.rsplit("/", 1)[-1] for url in terminated) == ["pod-booted-orphan", "pod-dud"]
    # The live pods' provider has no billing total, so paid admission stays closed.
    assert "provider_billing_export_missing:runpod" in report["billing_reconciliation"]["blockers"]
    lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    assert lock["admission_allowed"] is False
    assert "runpod" in {row["provider"] for row in lock["provider_inventory"]}


def test_a_restore_hold_keeps_admission_closed_until_a_reap_and_billing_postdate_it_then_clears_itself(
    patched_guard, monkeypatch,
) -> None:
    from blueprint_pipeline import control_plane_restore_money_hold as restore_hold

    tmp_path, _terminated = patched_guard
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: {
        "vast_api_key": "va-super-secret", "digitalocean_api_token": "do-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_a, **_k: [])
    now = guard._now()
    marker = tmp_path / restore_hold.MARKER_NAME
    restore_hold.write_hold(marker, generation="g-20260626T235500000000Z-00000000",
                            generation_started_at_epoch=now - 900, restored_at_epoch=now - 60)
    # The billing feed predates the restore: closed, and the hold stays.
    stale = _keyed_billing(tmp_path, now - 120)
    assert guard.main(_guard_args(tmp_path, tmp_path, stale)) == 2
    lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    assert lock["admission_allowed"] is False
    assert lock["blockers"] == [restore_hold.BLOCKER]
    assert lock["restore_hold"]["waiting_on"] == ["billing_reconciled_after_restore"]
    assert marker.exists()
    # The next run's reap and billing feed both postdate it: that run opens admission and retires the hold.
    fresh = _keyed_billing(tmp_path, now)
    assert guard.main(_guard_args(tmp_path, tmp_path, fresh)) == 0
    lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    assert lock["admission_allowed"] is True and lock["restore_hold"]["status"] == "cleared"
    assert not marker.exists() and list(tmp_path.glob("restore_hold.retired-*.v1.json"))
    assert guard.main(_guard_args(tmp_path, tmp_path, fresh)) == 0
    assert "restore_hold" not in json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))


def test_runpod_key_absent_is_retired_not_required_and_nothing_else_changes(
    patched_guard, monkeypatch, capsys,
) -> None:
    tmp_path, terminated = patched_guard
    fetched: list[str] = []
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: {
        "vast_api_key": "va-super-secret", "digitalocean_api_token": "do-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_runpod_pods", lambda *_a, **_k: fetched.append("runpod") or [])
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_a, **_k: [])
    billing = _keyed_billing(tmp_path, guard._now())
    for extra in ([], ["--require-provider", "runpod"]):
        assert guard.main([*_guard_args(tmp_path, tmp_path, billing), *extra]) == 0
        report = json.loads((tmp_path / "guard.json").read_text(encoding="utf-8"))
        runpod = next(row for row in report["inventory_results"] if row["provider"] == "runpod")
        assert runpod == {
            "provider": "runpod", "required": False, "credential_present": False,
            "status": "unavailable", "row_count": None, "api_confirmed": False,
            "reason": "runpod_provider_retired_credential_absent", "blockers": [],
        }
        assert report["status"] == "passed" and report["blockers"] == []
        assert report["provider_zero_verified"] is True
        assert sorted(report["provider_zero"]["required_provider_ids"]) == ["digitalocean", "vast"]
        assert "runpod" in report["provider_zero"]["excluded_retired_provider_ids"]
        vast = next(row for row in report["inventory_results"] if row["provider"] == "vast")
        assert vast["required"] is True and vast["status"] == "succeeded"
        lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
        assert lock["admission_allowed"] is True
        assert lock["billing_uncovered_provider_ids"] == []
        assert lock["provider_admission"]["vast"] == {"admission_allowed": True, "blockers": []}
    assert fetched == [] and terminated == []
    assert "rp-super-secret" not in capsys.readouterr().out


def _runpod_query_fails(*_args, **_kwargs):
    raise guard.ProviderInventoryError("runpod", 401)


def test_runpod_key_present_but_query_failing_is_retired_not_a_blocker(patched_guard, monkeypatch, capsys) -> None:
    """The host's state since 2026-11-13: a leftover RunPod key whose query fails. It no longer fails the guard on
    every run (which hid any new failure), and the row still says the key is there and the query failed."""

    tmp_path, terminated = patched_guard
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: {
        "runpod_api_key": "rp-super-secret", "vast_api_key": "va-super-secret",
        "digitalocean_api_token": "do-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_runpod_pods", _runpod_query_fails)
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_a, **_k: [])
    billing = _keyed_billing(tmp_path, guard._now())
    for extra in ([], ["--require-provider", "runpod"]):
        assert guard.main([*_guard_args(tmp_path, tmp_path, billing), *extra]) == 0
        report = json.loads((tmp_path / "guard.json").read_text(encoding="utf-8"))
        runpod = next(row for row in report["inventory_results"] if row["provider"] == "runpod")
        assert runpod == {
            "provider": "runpod", "required": False, "credential_present": True,
            "status": "failed", "row_count": None, "api_confirmed": False,
            "error_type": "ProviderInventoryError",
            "reason": "runpod_provider_retired_inventory_query_failed", "blockers": [],
        }
        assert report["status"] == "passed" and report["blockers"] == []
        assert report["provider_zero_verified"] is True
        assert sorted(report["provider_zero"]["required_provider_ids"]) == ["digitalocean", "vast"]
        assert "runpod" in report["provider_zero"]["excluded_retired_provider_ids"]
        lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
        assert lock["admission_allowed"] is True
        assert lock["provider_admission"]["vast"] == {"admission_allowed": True, "blockers": []}
    assert terminated == []
    assert "rp-super-secret" not in capsys.readouterr().out


def test_runpod_query_failing_never_hides_a_live_providers_failure(patched_guard, monkeypatch) -> None:
    tmp_path, _terminated = patched_guard
    monkeypatch.setattr(guard, "_read_secret", lambda name, **_kw: {
        "runpod_api_key": "rp-super-secret", "vast_api_key": "va-super-secret",
        "digitalocean_api_token": "do-super-secret"}.get(name))
    monkeypatch.setattr(guard, "fetch_runpod_pods", _runpod_query_fails)
    monkeypatch.setattr(guard, "fetch_vast_instances",
                        lambda *_a, **_k: (_ for _ in ()).throw(guard.ProviderInventoryError("vast", 503)))
    monkeypatch.setattr(guard, "fetch_do_droplets", lambda *_a, **_k: [])
    billing = _keyed_billing(tmp_path, guard._now())
    assert guard.main(_guard_args(tmp_path, tmp_path, billing)) == 2
    report = json.loads((tmp_path / "guard.json").read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    assert "vast_inventory_query_failed" in report["blockers"]
    assert not any("runpod" in blocker for blocker in report["blockers"])
    assert "provider_zero_inventory_unverified:vast" in report["provider_zero"]["blockers"]
    lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    assert lock["provider_admission"]["vast"]["admission_allowed"] is False


def test_runpod_query_failing_keeps_runpod_required_for_readers_that_need_its_absence() -> None:
    from blueprint_pipeline.spend_admission_lock import (
        provider_zero_required_ids,
        retired_provider_failed_inventory_row,
    )

    failed = retired_provider_failed_inventory_row("runpod", {"error_type": "ProviderInventoryError"})
    assert provider_zero_required_ids([failed], ("runpod", "vast")) == {"runpod", "vast"}
    with pytest.raises(ValueError):
        retired_provider_failed_inventory_row("vast", {})


def test_runpod_key_absent_never_relaxes_vast_digitalocean_or_gcp(patched_guard, monkeypatch) -> None:
    tmp_path, _terminated = patched_guard
    monkeypatch.setattr(guard, "cloud_provider_configured", lambda _provider: False)
    billing = _keyed_billing(tmp_path, guard._now())
    for present, missing in ((("vast",), ("digitalocean", "gcp")), ((), ("vast",))):
        keys = {"vast": "va-super-secret"} if present else {}
        monkeypatch.setattr(guard, "_read_secret",
                            lambda name, keys=keys, **_kw: keys.get(name.replace("_api_key", "")))
        requires = [arg for provider in ("vast", "digitalocean", "gcp")
                    for arg in ("--require-provider", provider)]
        assert guard.main([*_guard_args(tmp_path, tmp_path, billing), *requires]) == 2
        report = json.loads((tmp_path / "guard.json").read_text(encoding="utf-8"))
        rows = {row["provider"]: row for row in report["inventory_results"]}
        assert rows["runpod"]["required"] is False
        for provider in ("vast", "digitalocean", "gcp"):
            assert rows[provider]["required"] is True
        for provider in missing:
            assert f"{provider}_inventory_credential_missing" in report["blockers"]
            assert f"provider_zero_inventory_unverified:{provider}" in report["provider_zero"]["blockers"]
        lock = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
        for provider in missing:
            assert lock["provider_admission"][provider]["admission_allowed"] is False
