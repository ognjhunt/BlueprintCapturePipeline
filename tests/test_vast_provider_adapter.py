from __future__ import annotations

import base64
import fcntl
import gzip
import inspect
import json
import os
import re
import shlex
import subprocess
import urllib.error
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

import blueprint_pipeline.vast_provider_adapter as vpa
import blueprint_pipeline.vast_cuda_runtime_probe as vcrp
from blueprint_pipeline.vast_args_payload_transport import (
    VAST_ARGS_GZIP_BASE64_MARKER,
    VAST_ARGS_STR_SAFE_MAX_BYTES,
)
from blueprint_pipeline.paid_resource_admission import (
    PAID_LANE_ADMISSION_SCHEMA_VERSION,
    build_paid_lane_admission,
    require_paid_resource_admission,
)
from blueprint_pipeline.vast_provider_adapter import (
    DEFAULT_ISAAC_IMAGE,
    DEFAULT_ISAAC_DISK_GB,
    VAST_API_GATE_ENV,
    VAST_API_KEY_FILE_ENV,
    VAST_INSTANCE_LAUNCH_GATE_ENV,
    _redact_text,
    _offer_selection_manifest,
    _select_offer,
    _url_secret_values,
    run_vast_provider_adapter,
)
from blueprint_pipeline.vast_provider_bundle_digest_guard import (
    provider_bundle_digest_guard,
)


pytestmark = pytest.mark.slow


def test_provider_bundle_digest_guard_fails_before_extraction() -> None:
    guard = provider_bundle_digest_guard(
        "sha256:" + "a" * 64,
        '"$WORK_DIR/policy-canary.zip"',
        "policy_canary_bundle_digest_mismatch",
        "BLUEPRINT_POLICY_CANARY_BUNDLE_SHA256_VERIFIED",
    )

    assert "sha256sum" in guard
    assert "policy_canary_bundle_digest_mismatch" in guard
    assert "BLUEPRINT_POLICY_CANARY_BUNDLE_SHA256_VERIFIED" in guard
    assert "bundle_digest_rc=86" in guard


def _decoded_compressed_script(value: str) -> str:
    match = re.search(
        re.escape(VAST_ARGS_GZIP_BASE64_MARKER) + r"([A-Za-z0-9+/=]+)", value
    )
    assert match is not None
    return gzip.decompress(base64.b64decode(match.group(1))).decode("utf-8")


def _created_instance_detail(
    status: str = "running", *, dph_total: float = 0.2
) -> dict[str, object]:
    """Return the authoritative post-create price shape used by Vast.

    Live admission no longer trusts the offer-search price after allocation;
    every successful mock must model the created-instance ``dph_total`` that
    includes storage.  Tests that exercise a missing or excessive rate keep
    their bespoke responses instead of using this helper.
    """

    return {
        "instances": {
            "actual_status": status,
            "cur_state": status,
            "dph_total": dph_total,
        }
    }


def test_gpu_sanity_requires_container_cuda_runtime_for_paid_bundles() -> None:
    incompatible = vcrp.gpu_sanity_from_log(
        "\n".join(
            [
                "BLUEPRINT_VAST_GPU_SANITY_OK",
                "BLUEPRINT_VAST_CUDA_RUNTIME_BLOCKED:cudaGetDeviceCount:803",
                "BLUEPRINT_VAST_CUDA_RUNTIME_EXIT_CODE:3",
            ]
        ),
        require_cuda_runtime=True,
    )
    assert incompatible["nvidia_smi_ok"] is True
    assert incompatible["gpu_ok"] is False
    assert incompatible["blockers"] == ["vast_cuda_runtime_host_image_incompatible"]

    compatible = vcrp.gpu_sanity_from_log(
        "\n".join(
            [
                "BLUEPRINT_VAST_GPU_SANITY_OK",
                "BLUEPRINT_VAST_CUDA_RUNTIME_API_OK:devices=1",
                "BLUEPRINT_VAST_CUDA_RUNTIME_OK",
            ]
        ),
        require_cuda_runtime=True,
    )
    assert compatible["gpu_ok"] is True
    assert compatible["blockers"] == []


def test_retention_requires_healthy_host_and_armed_watchdog() -> None:
    decision = vpa._retention_decision(
        requested=True,
        watchdog_handoff={
            "status": "armed",
            "independent_process": True,
            "watchdog_armed_before_allocation": True,
            "watchdog_pid": 123,
            "watchdog_deadline_epoch": 2_000.0,
        },
        instance_ids=[456],
        startup_probe={"status": "completed", "startup_probe_proven": True},
        gpu_sanity={"status": "completed", "gpu_sanity_proven": True},
        video_smoke={
            "status": "blocked",
            "cosmos_server_loaded": True,
            "cosmos_runtime_status": "blocked",
        },
        observed_now_epoch=1_000.0,
    )

    assert decision["status"] == "retained_owned"
    assert decision["blockers"] == []


def test_native_task_arena_warm_retention_requires_cache_and_direct_access() -> None:
    decision = vpa._retention_decision(
        requested=True,
        watchdog_handoff={
            "status": "armed",
            "independent_process": True,
            "watchdog_armed_before_allocation": True,
            "watchdog_pid": 123,
            "watchdog_deadline_epoch": 2_000.0,
        },
        instance_ids=[456],
        startup_probe={"status": "completed", "startup_probe_proven": True},
        gpu_sanity={"status": "completed", "gpu_sanity_proven": True},
        video_smoke={},
        retention_mode=vpa.NATIVE_TASK_ARENA_WARM_RETENTION_MODE,
        warm_worker_evidence={
            "provider_bundle_kind": "native_task_arena",
            "runtime_dependency_cache_ready": True,
            "instance_running": True,
            "workload_independent_access_recorded": True,
            "ssh_host": "ssh.example",
            "ssh_port": 12345,
        },
        observed_now_epoch=1_000.0,
    )

    assert decision["status"] == "retained_owned"
    assert decision["retention_mode"] == "native_task_arena_warm_worker"
    assert decision["blockers"] == []


def test_warm_cache_proof_survives_a_truncated_noisy_log_tail() -> None:
    marker = (
        "BLUEPRINT_VAST_RUNTIME_DEPENDENCY_CACHE_FILLED:"
        "sha256:" + "a" * 64
    )

    assert vpa.runtime_dependency_cache_ready(
        startup_log_text=(
            "Error: remote port forwarding failed for listen port 14060\n"
        ),
        isaac_smoke={
            "container_log_result": {
                "observed_blueprint_marker_lines": [marker],
                "break_reason": "success_marker_found",
            }
        },
    ) is True


def test_lifecycle_record_failure_blocks_result_without_raising() -> None:
    result: dict[str, object] = {"status": "completed", "blockers": ["prior_blocker"]}

    recorded = vpa._record_lifecycle_or_block(
        result,
        operation="terminal",
        recorder=lambda: (_ for _ in ()).throw(ValueError("sensitive details omitted")),
    )

    assert recorded is False
    assert result["status"] == "failed"
    assert result["reason"] == "retained_gpu_lifecycle_record_failed"
    assert result["blockers"] == [
        "prior_blocker",
        "retained_gpu_lifecycle_terminal_record_failed:ValueError",
    ]
    assert "sensitive details omitted" not in json.dumps(result)


def test_retention_reads_loaded_nonterminal_cosmos_evidence_from_output_zip(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "runtime-output.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "cosmos_server_retention.json",
            json.dumps(
                {
                    "status": "retained_loaded",
                    "process_alive": True,
                    "server_remained_loaded": True,
                }
            ),
        )
        archive.writestr("wam_runtime_result.json", json.dumps({"status": "blocked"}))

    decision = vpa._retention_decision(
        requested=True,
        watchdog_handoff={
            "status": "armed",
            "independent_process": True,
            "watchdog_armed_before_allocation": True,
            "watchdog_pid": 123,
            "watchdog_deadline_epoch": 2_000.0,
        },
        instance_ids=[456],
        startup_probe={"status": "completed", "startup_probe_proven": True},
        gpu_sanity={"status": "completed", "gpu_sanity_proven": True},
        video_smoke={"provider_runtime_output_zip_path": str(archive_path)},
        observed_now_epoch=1_000.0,
    )

    assert decision["status"] == "retained_owned"
    assert decision["cosmos_server_loaded"] is True
    assert decision["cosmos_runtime_status"] == "blocked"


@pytest.mark.parametrize(
    ("watchdog", "startup", "gpu", "video", "expected_blocker"),
    [
        (
            {},
            {"status": "completed", "startup_probe_proven": True},
            {"status": "completed", "gpu_sanity_proven": True},
            {"status": "blocked", "cosmos_server_loaded": True, "cosmos_runtime_status": "blocked"},
            "retention_independent_watchdog_not_armed",
        ),
        (
            {
                "status": "armed",
                "independent_process": True,
                "watchdog_armed_before_allocation": True,
                "watchdog_deadline_epoch": 2_000.0,
            },
            {},
            {"status": "completed", "gpu_sanity_proven": True},
            {"status": "blocked", "cosmos_server_loaded": True, "cosmos_runtime_status": "blocked"},
            "retention_container_health_not_proven",
        ),
        (
            {
                "status": "armed",
                "independent_process": True,
                "watchdog_armed_before_allocation": True,
                "watchdog_deadline_epoch": 2_000.0,
            },
            {"status": "completed", "startup_probe_proven": True},
            {},
            {"status": "blocked", "cosmos_server_loaded": True, "cosmos_runtime_status": "blocked"},
            "retention_gpu_health_not_proven",
        ),
        (
            {
                "status": "armed",
                "independent_process": True,
                "watchdog_armed_before_allocation": True,
                "watchdog_deadline_epoch": 2_000.0,
            },
            {"status": "completed", "startup_probe_proven": True},
            {"status": "completed", "gpu_sanity_proven": True},
            {
                "status": "completed",
                "cosmos_server_loaded": True,
                "cosmos_runtime_status": "completed",
            },
            "retention_not_needed_after_terminal_bundle_success",
        ),
    ],
)
def test_retention_fails_closed(
    watchdog: dict[str, object],
    startup: dict[str, object],
    gpu: dict[str, object],
    video: dict[str, object],
    expected_blocker: str,
) -> None:
    decision = vpa._retention_decision(
        requested=True,
        watchdog_handoff=watchdog,
        instance_ids=[456],
        startup_probe=startup,
        gpu_sanity=gpu,
        video_smoke=video,
        observed_now_epoch=1_000.0,
    )

    assert decision["status"] == "teardown_required"
    assert expected_blocker in decision["blockers"]


def test_args_log_hold_wraps_terminal_heredoc_and_preserves_probe_rc() -> None:
    probe = """set -e
python3 - <<'PY'
raise SystemExit(7)
PY
"""
    payload = vpa._create_payload(
        image="image",
        label="heredoc-probe",
        launch_mode="args",
        probe_script=probe,
        disk_gb=20,
    )
    command = shlex.split(payload["args_str"])

    assert command[:2] == ["bash", "-lc"]
    syntax = subprocess.run(
        ["bash", "-n", "-c", command[2]],
        capture_output=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr.decode("utf-8", errors="replace")

    executed = subprocess.run(
        command,
        env={**os.environ, "BLUEPRINT_VAST_ARGS_LOG_HOLD_SECONDS": "0"},
        capture_output=True,
        check=False,
        text=True,
    )
    assert executed.returncode == 7
    assert "BLUEPRINT_VAST_ARGS_LOG_HOLD_STARTED" in executed.stdout
    assert "BLUEPRINT_VAST_ARGS_LOG_HOLD_DONE" in executed.stdout
    assert "syntax error" not in executed.stderr.lower()


def _paid_grant():
    admission = build_paid_lane_admission(
        resource_class="vast_provider_adapter",
        blockers=[],
    )
    return require_paid_resource_admission(
        admission,
        resource_class="vast_provider_adapter",
        expected_schema_version=PAID_LANE_ADMISSION_SCHEMA_VERSION,
    )


@pytest.fixture(autouse=True)
def _isolate_vast_launch_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(vpa.VAST_LAUNCH_LOCK_FILE_ENV, str(tmp_path / "vast_paid_launch.lock"))
    monkeypatch.delenv(vpa.VAST_WAM_MIN_GPU_RAM_MB_ENV, raising=False)
    monkeypatch.delenv(vpa.VAST_MIN_COMPUTE_CAP_ENV, raising=False)
    monkeypatch.delenv(vpa.VAST_IMAGE_LOGIN_MODE_ENV, raising=False)
    monkeypatch.delenv(vpa.VAST_HEARTBEAT_NO_PROGRESS_SECONDS_ENV, raising=False)
    for env_name in vpa.HF_TOKEN_FILE_ENV_NAMES:
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv(vpa.HF_TOKEN_FILE_ENV, str(tmp_path / "missing_hf_token"))
    for env_name in (
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_COMMAND",
        "BLUEPRINT_UNITREE_GROOT_N17_CHECKPOINT",
        "BLUEPRINT_UNITREE_G1_SONIC_CHECKPOINT",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_SERVER_URL",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SIM2SIM_COMMAND",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(env_name, raising=False)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_secret(path: Path, value: str = "secret-vast-key") -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def _configure_live_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    secret = "secret-vast-key"
    key_file = tmp_path / "vast_api_key"
    _write_secret(key_file, secret)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")
    return secret


def test_vast_launch_lock_path_defaults_beside_api_key_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(vpa.VAST_LAUNCH_LOCK_FILE_ENV, raising=False)
    key_file = tmp_path / "secrets" / "vast_api_key"
    key_file.parent.mkdir()
    _write_secret(key_file)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(key_file))

    assert vpa._vast_launch_lock_path() == key_file.parent / "vast_paid_launch.lock"


def test_vast_session_budget_ledger_path_defaults_beside_api_key_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(vpa.VAST_SESSION_BUDGET_LEDGER_FILE_ENV, raising=False)
    key_file = tmp_path / "secrets" / "vast_api_key"
    key_file.parent.mkdir()
    _write_secret(key_file)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(key_file))

    assert (
        vpa._vast_session_budget_ledger_path() == key_file.parent / "vast_session_cost_summary.json"
    )
    explicit = tmp_path / "explicit-session-cost.json"
    monkeypatch.setenv(vpa.VAST_SESSION_BUDGET_LEDGER_FILE_ENV, str(explicit))

    assert vpa._vast_session_budget_ledger_path() == explicit


def _write_valid_provider_bundle(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_isaac_realistic_runtime.sh",
            "write_missing_result\n"
            "isaac_runner_process_exited_without_runtime_result\n"
            "blocked_isaac_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/isaac_realistic_runtime_runner.py",
            "from isaacsim import SimulationApp\n"
            "controller_grade_execution_proven = False\n"
            "official_policy_execution_proven = False\n"
            "generated_world_rank_fidelity_result_proven = False\n"
            "generated_world_policy_evaluation_scope_proven = False\n",
        )
        for name in (
            "provider_runtime/isaac_provider_eval_manifest.json",
            "provider_runtime/scenario_eval_matrix.json",
            "provider_runtime/camera_manifest.json",
            "provider_runtime/episode_spec_manifest.json",
        ):
            archive.writestr(name, "{}\n")
        archive.writestr("provider_runtime/generated_site_scene.usda", "#usda 1.0\n")
        archive.writestr("provider_runtime/generated_site_scene.usd", b"USD")


def _write_valid_wam_provider_bundle(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_wam_provider_runtime.sh",
            "write_missing_result\n"
            "wam_runner_process_exited_without_runtime_result\n"
            "blocked_wam_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/wam_provider_runtime_runner.py",
            "model_name = 'OSCAR-2B'\n"
            "output = 'wam_runtime_result.json'\n"
            "action_conditioned_video_rollout_generated = True\n",
        )
        archive.writestr("provider_runtime/wam_provider_runtime_manifest.json", "{}\n")
        archive.writestr("provider_runtime/wam_rollout_input_manifest.json", "{}\n")
        archive.writestr("provider_runtime/oscar_input/first_frame.png", b"png")
        archive.writestr(
            "provider_runtime/oscar_input/blueprint_proxy_skeleton_conditioning.mp4",
            b"mp4",
        )


def _write_valid_unitree_unifolm_provider_bundle(path: Path) -> None:
    readiness = {
        "schema_version": "unitree_unifolm_policy_provider_bundle.v1",
        "local_bundle_ready_for_remote_staging": True,
        "ready_for_fresh_model_execution": True,
        "runtime_execution_blockers": [],
    }
    readiness_path = (
        path.parent / "provider_runtime" / "unitree_unifolm_policy_provider_manifest.json"
    )
    readiness_path.parent.mkdir(parents=True, exist_ok=True)
    readiness_path.write_text(json.dumps(readiness), encoding="utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_unitree_unifolm_provider_runtime.sh",
            "unitree_unifolm_provider_runner_failed_without_runtime_result\n"
            "blocked_unitree_unifolm_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/unitree_unifolm_provider_runner.py",
            "unitree_unifolm_policy_provider_output.json\n"
            "unitree_unifolm_model_executed = False\n"
            "unitree_unifolm_policy_action_command_ran = False\n",
        )
        archive.writestr(
            "provider_runtime/unitree_unifolm_policy_provider_manifest.json",
            json.dumps(readiness),
        )
        archive.writestr("provider_runtime/policy_input.json", "{}\n")
        archive.writestr("provider_runtime/input_frame.png", b"png")
        archive.writestr("provider_runtime/blueprint_pipeline/__init__.py", "")
        archive.writestr(
            "provider_runtime/blueprint_pipeline/unitree_unifolm_policy_command_adapter.py",
            "# bundled adapter\n",
        )
        archive.writestr(
            "provider_runtime/blueprint_pipeline/unitree_unifolm_vla_server_bridge.py",
            "# bundled bridge\n",
        )


def _write_valid_unitree_groot_n17_sonic_provider_bundle(path: Path) -> None:
    readiness = {
        "schema_version": "unitree_groot_n17_sonic_policy_provider_bundle.v1",
        "local_bundle_ready_for_remote_staging": True,
        "ready_for_fresh_model_execution": True,
        "runtime_execution_blockers": [],
    }
    readiness_path = (
        path.parent / "provider_runtime" / "unitree_groot_n17_sonic_policy_provider_manifest.json"
    )
    readiness_path.parent.mkdir(parents=True, exist_ok=True)
    readiness_path.write_text(json.dumps(readiness), encoding="utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_unitree_groot_n17_sonic_provider_runtime.sh",
            "unitree_groot_n17_sonic_provider_runner_failed_without_runtime_result\n"
            "blocked_unitree_groot_n17_sonic_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/unitree_groot_n17_sonic_provider_runner.py",
            "unitree_groot_n17_sonic_policy_provider_output.json\n"
            "unitree_groot_n17_sonic_model_executed = False\n"
            "unitree_groot_n17_sonic_policy_action_command_ran = False\n",
        )
        archive.writestr(
            "provider_runtime/unitree_groot_n17_sonic_policy_provider_manifest.json",
            json.dumps(readiness),
        )
        archive.writestr("provider_runtime/policy_input.json", "{}\n")
        archive.writestr("provider_runtime/input_frame.png", b"png")
        archive.writestr("provider_runtime/blueprint_pipeline/__init__.py", "")
        archive.writestr("provider_runtime/blueprint_pipeline/common.py", "# bundled common\n")
        archive.writestr(
            "provider_runtime/blueprint_pipeline/unitree_groot_n17_sonic_policy_command_adapter.py",
            "# bundled adapter\n",
        )
        archive.writestr(
            "provider_runtime/blueprint_pipeline/unitree_groot_n17_sonic_policy_runtime.py",
            "# bundled runtime\n",
        )
        archive.writestr(
            "provider_runtime/blueprint_pipeline/unitree_groot_n17_sonic_policy_server_command.py",
            "# bundled server command\n",
        )


def test_blocked_phase_artifacts_refresh_stale_video_smoke_result(tmp_path: Path) -> None:
    stale_video_path = tmp_path / "vast_video_smoke_result.json"
    stale_video_path.write_text(
        json.dumps(
            {
                "schema_version": "vast_video_smoke_result.v1",
                "generated_at": "old-run",
                "status": "blocked",
                "blockers": ["dry_run_no_vast_instance_started"],
                "video_smoke_proven": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    vpa._write_blocked_phase_artifacts(
        job_dir=tmp_path,
        generated_at="new-run",
        provider_reason="vast_heartbeat_blocked",
    )

    refreshed = _read_json(stale_video_path)
    assert refreshed["generated_at"] == "new-run"
    assert refreshed["blockers"] == ["vast_heartbeat_blocked"]
    assert refreshed["video_smoke_proven"] is False


def test_blocked_phase_artifacts_preserve_completed_video_smoke_result(tmp_path: Path) -> None:
    completed_video_path = tmp_path / "vast_video_smoke_result.json"
    completed_video_path.write_text(
        json.dumps(
            {
                "schema_version": "vast_video_smoke_result.v1",
                "generated_at": "completed-run",
                "status": "completed",
                "blockers": [],
                "video_smoke_proven": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    vpa._write_blocked_phase_artifacts(
        job_dir=tmp_path,
        generated_at="later-blocked-run",
        provider_reason="vast_heartbeat_blocked",
    )

    preserved = _read_json(completed_video_path)
    assert preserved["generated_at"] == "completed-run"
    assert preserved["status"] == "completed"
    assert preserved["video_smoke_proven"] is True


def test_isaac_image_startup_preflight_blocks_cold_official_pull(tmp_path: Path) -> None:
    manifest = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id=None,
        use_vast_template_image=False,
        max_live_minutes=8,
        allow_cold_isaac_image_pull=False,
        min_cold_isaac_pull_live_minutes=18,
    )

    assert manifest["status"] == "blocked"
    assert "cold_official_isaac_image_pull_not_authorized" in manifest["blockers"]
    persisted = _read_json(tmp_path / "vast_isaac_image_startup_preflight.json")
    assert persisted["direct_official_isaac_image"] is True


def test_isaac_image_startup_preflight_blocks_short_template_path_without_cache_proof(
    tmp_path: Path,
) -> None:
    manifest = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id="template-hash",
        use_vast_template_image=True,
        max_live_minutes=8,
        allow_cold_isaac_image_pull=True,
        min_cold_isaac_pull_live_minutes=18,
    )

    assert manifest["status"] == "blocked"
    assert "vast_template_image_cache_not_proven_for_short_live_window" in manifest["blockers"]
    assert manifest["template_image_cache_proven"] is False
    assert manifest["template_image_cache_evidence"] == "not_proven_by_vast_template_hash"


def test_isaac_image_startup_preflight_allows_custom_image_path(tmp_path: Path) -> None:
    manifest = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="isaac",
        selected_container_image="ghcr.io/blueprint/isaac-smoke:runtime-cache-v1",
        vast_template_hash_id=None,
        use_vast_template_image=False,
        max_live_minutes=8,
        allow_cold_isaac_image_pull=False,
        min_cold_isaac_pull_live_minutes=18,
    )

    assert manifest["status"] == "passed"
    assert manifest["custom_or_template_image_path"] is True
    assert manifest["blockers"] == []


def test_wam_bundle_preflight_does_not_require_isaac_smoke(tmp_path: Path) -> None:
    bundle = tmp_path / "wam_bundle.zip"
    _write_valid_wam_provider_bundle(bundle)
    readiness = {
        "schema_version": "oscar_wam_provider_bundle_manifest.v1",
        "local_bundle_ready_for_remote_staging": True,
        "blockers": [],
    }
    (tmp_path / "oscar_wam_provider_bundle_manifest.json").write_text(
        json.dumps(readiness), encoding="utf-8"
    )

    manifest = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=bundle,
        provider_bundle_url="https://example.trycloudflare.com/bundle.zip?token=redacted",
        provider_output_put_url="https://example.trycloudflare.com/output.zip?token=redacted",
    )

    assert manifest["status"] == "passed"
    assert manifest["provider_bundle_kind"] == "wam"
    assert manifest["isaac_smoke_enabled"] is False
    assert manifest["missing_zip_entries"] == []
    assert (
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="wam",
        )
        == "ssh_direct"
    )


def test_unitree_unifolm_bundle_preflight_uses_unitree_entrypoint(tmp_path: Path) -> None:
    bundle = tmp_path / "unitree_unifolm_bundle.zip"
    _write_valid_unitree_unifolm_provider_bundle(bundle)

    manifest = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-22T00:00:00+00:00",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="unitree_unifolm",
        bundle_path=bundle,
        provider_bundle_url="https://example.trycloudflare.com/bundle.zip?token=redacted",
        provider_output_put_url="https://example.trycloudflare.com/output.zip?token=redacted",
    )

    assert manifest["status"] == "passed"
    assert manifest["provider_bundle_kind"] == "unitree_unifolm"
    assert manifest["isaac_smoke_enabled"] is False
    assert manifest["missing_zip_entries"] == []
    assert manifest["provider_bundle_local_ready_for_remote_staging"] is True
    assert (
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="unitree_unifolm",
        )
        == "ssh_direct"
    )


def test_unitree_groot_n17_sonic_bundle_preflight_uses_groot_entrypoint(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "unitree_groot_n17_sonic_bundle.zip"
    _write_valid_unitree_groot_n17_sonic_provider_bundle(bundle)

    manifest = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-24T00:00:00+00:00",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="unitree_groot_n17_sonic",
        bundle_path=bundle,
        provider_bundle_url="https://example.trycloudflare.com/groot.zip?token=redacted",
        provider_output_put_url="https://example.trycloudflare.com/groot-out.zip?token=redacted",
    )

    assert manifest["status"] == "passed"
    assert manifest["provider_bundle_kind"] == "unitree_groot_n17_sonic"
    assert manifest["isaac_smoke_enabled"] is False
    assert manifest["missing_zip_entries"] == []
    assert manifest["provider_bundle_local_ready_for_remote_staging"] is True
    assert (
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="unitree_groot_n17_sonic",
        )
        == "ssh_direct"
    )


def test_inline_wam_provider_bundle_payload_is_redacted_in_request_summary(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "wam_bundle.zip"
    _write_valid_wam_provider_bundle(bundle)

    inline = vpa._inline_provider_bundle_payload(
        bundle,
        provider_bundle_kind="wam",
        enable_blueprint_bundle=True,
    )
    assert inline["inline_provider_bundle_transport_used"] is True
    assert inline["inline_provider_bundle_size_bytes"] == bundle.stat().st_size
    assert inline["inline_provider_bundle_sha256_present"] is True

    env = vpa._probe_env(
        job_dir=tmp_path / "inline-env",
        enable_isaac_smoke=False,
        provider_bundle_url="https://example.invalid/wam.zip?token=secret-token",
        provider_output_put_url="https://example.invalid/output.zip?token=secret-token",
        provider_bundle_inline_base64=str(inline["inline_provider_bundle_base64"]),
        provider_bundle_inline_sha256=str(inline["inline_provider_bundle_sha256"]),
    )
    assert (
        env[vpa.VAST_INLINE_PROVIDER_BUNDLE_BASE64_ENV] == inline["inline_provider_bundle_base64"]
    )
    assert (
        env[vpa.VAST_INLINE_PROVIDER_BUNDLE_SHA256_ENV] == inline["inline_provider_bundle_sha256"]
    )

    payload = vpa._create_payload(
        image="image",
        label="inline-wam",
        launch_mode="ssh_direct",
        probe_script="echo hi",
        disk_gb=20,
        env=env,
    )
    summary = vpa._create_request_summary(
        payload,
        secret_values=[str(inline["inline_provider_bundle_base64"]), "secret-token"],
    )

    assert summary["inline_provider_bundle_transport_present"] is True
    assert (
        summary["inline_provider_bundle_base64_length"]
        == inline["inline_provider_bundle_base64_length"]
    )
    assert summary["inline_provider_bundle_sha256_present"] is True
    assert (
        summary["raw_payload_redacted"]["env"][vpa.VAST_INLINE_PROVIDER_BUNDLE_BASE64_ENV]
        == vpa.REDACTED_INLINE_PROVIDER_BUNDLE
    )
    assert str(inline["inline_provider_bundle_base64"]) not in json.dumps(summary)


def test_inline_provider_bundle_payload_is_wam_only_and_size_capped(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "wam_bundle.zip"
    _write_valid_wam_provider_bundle(bundle)

    isaac_inline = vpa._inline_provider_bundle_payload(
        bundle,
        provider_bundle_kind="isaac",
        enable_blueprint_bundle=True,
    )
    assert isaac_inline["inline_provider_bundle_transport_used"] is False
    assert (
        isaac_inline["inline_provider_bundle_transport_reason"]
        == "inline_transport_provider_kind_not_supported"
    )

    unitree_bundle = tmp_path / "unitree_bundle.zip"
    _write_valid_unitree_unifolm_provider_bundle(unitree_bundle)
    unitree_inline = vpa._inline_provider_bundle_payload(
        unitree_bundle,
        provider_bundle_kind="unitree_unifolm",
        enable_blueprint_bundle=True,
    )
    assert unitree_inline["inline_provider_bundle_transport_used"] is True
    assert unitree_inline["inline_provider_bundle_sha256_present"] is True

    groot_bundle = tmp_path / "unitree_groot_bundle.zip"
    _write_valid_unitree_groot_n17_sonic_provider_bundle(groot_bundle)
    groot_inline = vpa._inline_provider_bundle_payload(
        groot_bundle,
        provider_bundle_kind="unitree_groot_n17_sonic",
        enable_blueprint_bundle=True,
    )
    assert groot_inline["inline_provider_bundle_transport_used"] is True
    assert groot_inline["inline_provider_bundle_sha256_present"] is True

    too_large = vpa._inline_provider_bundle_payload(
        bundle,
        provider_bundle_kind="wam",
        enable_blueprint_bundle=True,
        max_raw_bytes=1,
    )
    assert too_large["inline_provider_bundle_transport_used"] is False
    assert (
        too_large["inline_provider_bundle_transport_reason"]
        == "provider_bundle_too_large_for_inline_env"
    )


def test_vast_adapter_disables_inline_wam_or_unitree_bundle_when_fetch_url_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "wam_bundle.zip"
    _write_valid_wam_provider_bundle(bundle)

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "dry-run",
        mode="dry-run",
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        provider_bundle_url="https://bundle.example/wam.zip?token=redacted",
        provider_output_put_url="https://bundle.example/out.zip?token=redacted",
        enable_blueprint_bundle=True,
        provider_bundle_kind="wam",
        vast_launch_mode="ssh_direct",
        session_max_live_minutes=None,
    )

    assert result["status"] == "dry_run_ready"
    assert result["provider_bundle_inline_transport_used"] is False
    assert (
        result["provider_bundle_inline_transport_reason"]
        == "disabled_for_vast_env_size_with_fetch_url"
    )

    unitree_bundle = tmp_path / "unitree_bundle.zip"
    _write_valid_unitree_unifolm_provider_bundle(unitree_bundle)
    unitree_result = run_vast_provider_adapter(
        job_dir=tmp_path / "unitree-dry-run",
        mode="dry-run",
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=unitree_bundle,
        provider_bundle_url="https://bundle.example/unitree.zip?token=redacted",
        provider_output_put_url="https://bundle.example/unitree-out.zip?token=redacted",
        enable_blueprint_bundle=True,
        provider_bundle_kind="unitree_unifolm",
        vast_launch_mode="ssh_direct",
        session_max_live_minutes=None,
    )

    assert unitree_result["status"] == "dry_run_ready"
    assert unitree_result["provider_bundle_inline_transport_used"] is False
    assert (
        unitree_result["provider_bundle_inline_transport_reason"]
        == "disabled_for_vast_env_size_with_fetch_url"
    )

    groot_bundle = tmp_path / "unitree-groot-dry-run.zip"
    _write_valid_unitree_groot_n17_sonic_provider_bundle(groot_bundle)
    groot_result = run_vast_provider_adapter(
        job_dir=tmp_path / "unitree-groot-dry-run",
        mode="dry-run",
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=groot_bundle,
        provider_bundle_url="https://bundle.example/groot.zip?token=redacted",
        provider_output_put_url="https://bundle.example/groot-out.zip?token=redacted",
        enable_blueprint_bundle=True,
        provider_bundle_kind="unitree_groot_n17_sonic",
        vast_launch_mode="ssh_direct",
        session_max_live_minutes=None,
    )

    assert groot_result["status"] == "dry_run_ready"
    assert groot_result["provider_bundle_inline_transport_used"] is False
    assert (
        groot_result["provider_bundle_inline_transport_reason"]
        == "disabled_for_vast_env_size_with_fetch_url"
    )


def test_vast_adapter_blocks_stale_isaac_bundle_prefixed_paths_without_resolver(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "stale_isaac_provider_runtime_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_isaac_realistic_runtime.sh",
            "write_missing_result\n"
            "isaac_runner_process_exited_without_runtime_result\n"
            "blocked_isaac_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/isaac_realistic_runtime_runner.py",
            "from isaacsim import SimulationApp\n",
        )
        archive.writestr(
            "provider_runtime/isaac_provider_eval_manifest.json",
            json.dumps(
                {
                    "relative_paths": {
                        "generated_site_scene_usda": ("provider_runtime/generated_site_scene.usda"),
                        "camera_manifest": "provider_runtime/camera_manifest.json",
                    }
                }
            ),
        )
        for name in (
            "provider_runtime/scenario_eval_matrix.json",
            "provider_runtime/camera_manifest.json",
            "provider_runtime/episode_spec_manifest.json",
        ):
            archive.writestr(name, "{}\n")
        archive.writestr("provider_runtime/generated_site_scene.usda", "#usda 1.0\n")
        archive.writestr("provider_runtime/generated_site_scene.usd", b"USD")

    manifest = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=bundle,
        provider_bundle_url="https://example.trycloudflare.com/bundle.zip?token=redacted",
        provider_output_put_url="https://example.trycloudflare.com/output.zip?token=redacted",
    )

    assert manifest["status"] == "blocked"
    assert "provider_runtime_bundle_stale_prefixed_paths_without_resolver" in manifest["blockers"]
    assert (
        manifest["provider_eval_manifest_relative_paths"]["generated_site_scene_usda"]
        == "provider_runtime/generated_site_scene.usda"
    )


def test_bundle_preflight_uses_public_dns_fallback_when_normal_head_dns_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(bundle)

    def failing_urlopen(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise urllib.error.URLError(OSError("nodename nor servname provided"))

    monkeypatch.setattr(vpa.urllib.request, "urlopen", failing_urlopen)
    monkeypatch.setattr(
        vpa,
        "_head_with_public_dns_fallback",
        lambda url, timeout_seconds=20: {
            "status": "passed",
            "method": "HEAD_WITH_PUBLIC_DNS_FALLBACK",
            "http_status_code": 200,
            "content_type": "application/zip",
            "content_length": bundle.stat().st_size,
            "public_dns_resolver": "dig @1.1.1.1",
            "resolved_ip_count": 2,
            "resolved_ip_used": "104.16.230.132",
        },
    )

    manifest = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path,
        generated_at="2026-06-20T00:00:00+00:00",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=bundle,
        provider_bundle_url="https://example.trycloudflare.com/bundle.zip?token=secret-token",
        provider_output_put_url="https://example.trycloudflare.com/output.zip?token=secret-token",
        verify_staging_urls=True,
    )

    assert manifest["status"] == "passed"
    assert manifest["blockers"] == []
    assert manifest["bundle_url_probe"]["status"] == "passed"
    assert manifest["bundle_url_probe"]["method"] == "HEAD_WITH_PUBLIC_DNS_FALLBACK"
    assert manifest["bundle_url_probe"]["normal_head_error_type"] == "URLError"
    persisted = (tmp_path / "vast_blueprint_bundle_preflight.json").read_text(encoding="utf-8")
    assert "secret-token" not in persisted


def test_wam_provider_output_zip_accepts_wam_runtime_result(tmp_path: Path) -> None:
    output_zip = tmp_path / "output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "wam_runtime_result.json",
            json.dumps({"status": "completed", "blockers": []}),
        )

    result = vpa._inspect_provider_runtime_output_zip(
        output_zip,
        expected_video_count=1,
    )

    assert result["runtime_result_present"] is True
    assert result["runtime_result_status"] == "completed"


def test_provider_output_zip_accepts_aura_interiorgs_result(tmp_path: Path) -> None:
    output_zip = tmp_path / "aura-interiorgs-output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "immutable_execution/adp_aura_interiorgs_result.json",
            json.dumps({"status": "blocked", "blockers": ["reference_lama_failed"]}),
        )

    result = vpa._inspect_provider_runtime_output_zip(
        output_zip,
        expected_video_count=0,
    )

    assert result["runtime_result_present"] is True
    assert result["runtime_result_status"] == "blocked"
    assert result["runtime_result_blockers"] == ["reference_lama_failed"]


def test_unitree_unifolm_provider_output_zip_accepts_policy_output(tmp_path: Path) -> None:
    output_zip = tmp_path / "unitree-output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "unitree_unifolm_policy_provider_output.json",
            json.dumps(
                {
                    "status": "completed",
                    "unitree_unifolm_model_executed": True,
                    "unitree_unifolm_policy_action_command_ran": True,
                    "action": {"action_type": "manipulation_contact"},
                    "blockers": [],
                }
            ),
        )

    result = vpa._inspect_provider_runtime_output_zip(
        output_zip,
        expected_video_count=0,
    )

    assert result["runtime_result_present"] is True
    assert result["runtime_result_status"] == "completed"
    assert result["video_smoke_proven"] is False


def test_unitree_groot_n17_sonic_provider_output_zip_accepts_policy_output(
    tmp_path: Path,
) -> None:
    output_zip = tmp_path / "unitree-groot-output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "unitree_groot_n17_sonic_policy_provider_output.json",
            json.dumps(
                {
                    "status": "completed",
                    "unitree_groot_n17_sonic_model_executed": True,
                    "unitree_groot_n17_sonic_policy_action_command_ran": True,
                    "action": {"action_type": "unitree_g1_sonic_latent_action_chunk"},
                    "blockers": [],
                }
            ),
        )

    result = vpa._inspect_provider_runtime_output_zip(
        output_zip,
        expected_video_count=0,
    )

    assert result["runtime_result_present"] is True
    assert result["runtime_result_status"] == "completed"
    assert result["video_smoke_proven"] is False


def test_request_logs_breaks_on_missing_container_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        return 200, {"result_url": "https://example.invalid/log.txt"}

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: "Error response from daemon: No such container: C.123",
    )
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_kwargs: {
            "observed": True,
            "status": "running",
            "exited": False,
            "probe_error": None,
        },
    )

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=99,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        container_missing_retry_attempts=1,
    )

    assert calls["count"] == 1
    assert result["log_poll_attempts"][0]["container_missing_marker_observed"] is True
    assert "No such container" in (tmp_path / "onstart.log").read_text(encoding="utf-8")


def test_request_logs_retries_transient_missing_container_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    log_texts = iter(
        [
            "Error response from daemon: No such container: C.123",
            "Error response from daemon: No such container: C.123",
            "BLUEPRINT_VAST_HEARTBEAT_OK\nBLUEPRINT_VAST_ONSTART_DONE\n",
        ]
    )

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        return 200, {"result_url": "https://example.invalid/log.txt"}

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(log_texts))
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    liveness = iter(
        [
            {"observed": True, "status": "loading", "exited": False, "probe_error": None},
            {"observed": True, "status": "loading", "exited": False, "probe_error": None},
            {"observed": True, "status": "running", "exited": False, "probe_error": None},
        ]
    )
    monkeypatch.setattr(vpa, "_instance_liveness", lambda **_kwargs: next(liveness))

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=99,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        container_missing_retry_attempts=5,
    )

    assert calls["count"] == 3
    assert result["log_poll_attempts"][0]["container_missing_marker_observed"] is True
    assert result["log_poll_attempts"][0]["instance_status"] == "loading"
    assert result["log_poll_attempts"][1]["container_missing_observed_count"] == 2
    assert result["log_poll_attempts"][2]["success_marker_found"] is True
    assert result["break_reason"] == "success_marker_found"
    assert "BLUEPRINT_VAST_ONSTART_DONE" in (tmp_path / "onstart.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("phase", ["apt", "prefix_capsule"])
def test_silent_onstart_steps_stay_inside_the_no_progress_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """apt update (<=300 s) then install (<=900 s) write only to their own logs.

    Their timeouts add up to the scene-configuration no-progress window
    (1 200 s) exactly. The rendered on-start's own lines after each step must
    keep a slow but healthy mirror alive, and must not be ``_PROGRESS:`` lines,
    which would make every later unstructured line (the bundle and capsule
    downloads) stop counting before the entrypoint's ticker starts.
    """

    script = vpa._probe_shell_script(
        "https://heartbeat.example.test",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="task_evaluation_scene_configuration",
        expected_provider_bundle_sha256="sha256:" + "a" * 64,
    )

    def emitted(marker: str, rc: str = "0") -> list[str]:
        return [f"{marker}:{rc}"] if f"echo {marker}:" in script else []

    if phase == "apt":
        # (seconds after the step starts, lines the on-start prints then)
        timeline = [
            (0, ["BLUEPRINT_VAST_ISAAC_SMOKE_COMPLETED", "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED"]),
            (299, emitted("BLUEPRINT_VAST_SCENE_CONFIGURATION_APT_UPDATE_EXIT_CODE")),
            (299 + 899, emitted("BLUEPRINT_VAST_SCENE_CONFIGURATION_APT_INSTALL_EXIT_CODE")),
            (299 + 899 + 300, ["BLUEPRINT_VAST_ONSTART_DONE"]),
        ]
    else:
        # A 274 MB capsule at the transfer floor (512 KiB/s) takes ~535 s.
        timeline = [
            (0, ["BLUEPRINT_VAST_SCENE_CONFIGURATION_BUNDLE_SHA256_VERIFIED"]),
            (660, [line for line in ("BLUEPRINT_VAST_SCENE_CONFIGURATION_STAGE_PREFIX_DOWNLOAD_STARTED",)
                   if f"echo {line};" in script]),
            (660 + 535, emitted("BLUEPRINT_VAST_SCENE_CONFIGURATION_STAGE_PREFIX_DOWNLOAD_EXIT_CODE")),
            (660 + 535 + 600, ["BLUEPRINT_VAST_ONSTART_DONE"]),
        ]
    assert not [line for _at, lines in timeline for line in lines if "_PROGRESS:" in line]
    clock = {"now": 0.0}

    def log_text(*_args, **_kwargs) -> str:
        return "\n".join(line for at, lines in timeline if clock["now"] >= at for line in lines) + "\n"

    def sleep(seconds: float = 0) -> None:
        clock["now"] += float(seconds)

    monkeypatch.setattr(vpa.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vpa.time, "sleep", sleep)
    monkeypatch.setattr(vpa, "_api_json", lambda **_kwargs: (200, {"result_url": "https://example.invalid/log"}))
    monkeypatch.setattr(vpa, "_fetch_text", log_text)
    monkeypatch.setattr(vpa, "_instance_liveness", lambda **_kwargs: {
        "observed": True, "status": "running", "exited": False, "probe_error": None})

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=25,
        max_wait_seconds=6 * 3600,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        no_progress_seconds=1_200,
    )

    assert result["break_reason"] == "success_marker_found"
    assert result["no_progress_timeout_reached"] is False
    assert not any(row["structured_phase_tracking_active"] for row in result["log_poll_attempts"])


def test_request_logs_records_api_url_error_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_api_json(**_kwargs):  # type: ignore[no-untyped-def]
        raise urllib.error.URLError("temporary dns failure")

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=99,
        max_wait_seconds=0,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
    )

    assert result["result_url_present"] is False
    assert result["output_size_bytes"] == 0
    assert result["output_fetch_error"].startswith("URLError:")
    assert result["log_poll_attempts"][0]["api_request_error"].startswith("URLError:")
    assert (tmp_path / "onstart.log").read_text(encoding="utf-8") == ""


def test_simready_isaac_cold_pull_extends_heartbeat_like_the_other_isaac_kinds() -> None:
    """2026-08-18: two consecutive machines died at vast_heartbeat_container_missing.

    The cold pull was admitted, the live window was sized for it, and the
    heartbeat window -- extended for wam and paired_target_native_import but
    never for adp_simready_isaac -- expired mid-pull on every cold machine,
    deterministically, at $0.12-$0.16 a lesson. A kind that ships the same
    multi-gigabyte image gets the same admitted window.
    """

    assert (
        vpa.cold_pull_aware_heartbeat_no_progress_seconds(
            configured_seconds=600,
            provider_bundle_kind="adp_simready_isaac",
            allow_cold_image_pull=True,
            min_cold_image_pull_live_minutes=18,
            startup_timeout_seconds=3600,
            max_live_minutes=180,
        )
        == 1080
    )


def test_wam_cold_pull_extends_heartbeat_no_progress_to_admitted_minimum() -> None:
    assert (
        vpa.cold_pull_aware_heartbeat_no_progress_seconds(
            configured_seconds=600,
            provider_bundle_kind="wam",
            allow_cold_image_pull=True,
            min_cold_image_pull_live_minutes=18,
            startup_timeout_seconds=3600,
            max_live_minutes=180,
        )
        == 1080
    )


def test_cold_pull_heartbeat_extension_never_exceeds_startup_window() -> None:
    assert (
        vpa.cold_pull_aware_heartbeat_no_progress_seconds(
            configured_seconds=300,
            provider_bundle_kind="wam",
            allow_cold_image_pull=True,
            min_cold_image_pull_live_minutes=18,
            startup_timeout_seconds=900,
            max_live_minutes=180,
        )
        == 900
    )
    assert (
        vpa.cold_pull_aware_heartbeat_no_progress_seconds(
            configured_seconds=600,
            provider_bundle_kind="isaac",
            allow_cold_image_pull=True,
            min_cold_image_pull_live_minutes=18,
            startup_timeout_seconds=3600,
            max_live_minutes=180,
        )
        == 600
    )
    assert (
        vpa.cold_pull_aware_heartbeat_no_progress_seconds(
            configured_seconds=60,
            provider_bundle_kind="paired_target_native_import",
            allow_cold_image_pull=True,
            min_cold_image_pull_live_minutes=30,
            startup_timeout_seconds=3600,
            max_live_minutes=100,
        )
        == 1800
    )


def test_request_logs_breaks_on_no_progress_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: "")

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        no_progress_seconds=2,
    )

    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["no_progress_timeout_reached"] is True
    assert result["log_poll_attempts"][-1]["no_progress_timeout_reached"] is True
    assert result["log_poll_attempts"][-1]["progress_observed"] is False
    assert (tmp_path / "onstart.log").read_text(encoding="utf-8") == ""


def test_request_logs_names_confirmed_provider_exit_at_watchdog_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    calls = {"logs": 0, "liveness": 0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "PUT":
            calls["logs"] += 1
            return 200, {"result_url": "https://example.invalid/log.txt"}
        assert kwargs["path"] == "/instances/123/"
        calls["liveness"] += 1
        return 200, {
            "instances": {"actual_status": "exited"},
        }

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: "")

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        no_progress_seconds=2,
    )

    assert calls["logs"] == 1
    assert calls["liveness"] == 2
    assert result["break_reason"] == "instance_exited"
    assert result["instance_final_status"] == "exited"
    assert result["instance_exited_observed"] is True
    assert result["log_poll_attempts"][-1]["instance_exited_observed_count"] == 2


def test_instance_liveness_rejects_unrecognized_payload_as_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )

    result = vpa._instance_liveness(instance_id=123, api_key="secret")

    assert result == {
        "observed": False,
        "status": "unknown",
        "exited": False,
        "probe_error": "provider_instance_listing_unrecognized",
        # Every return path carries the same keys, so a caller never has to know
        # which branch it came from before testing one.
        "ssh_host": None,
        "ssh_port": None,
    }


def test_remote_progress_probe_is_only_bound_for_policy_canary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Other paid bundles must not call a policy canary SSH probe returning None."""

    calls: list[tuple[object, Path]] = []

    def fake_probe(connection: object, *, attempt_dir: Path, maximum_cell_count: int = 10) -> dict[str, object]:
        calls.append((connection, attempt_dir, maximum_cell_count))
        return {"status": "observed", "milestones": []}

    monkeypatch.setattr(vpa, "probe_policy_canary_remote_progress", fake_probe)
    assert vpa._remote_progress_probe_for_bundle(
        "native_g1_development_campaign", tmp_path
    ) is None
    assert vpa._remote_progress_probe_for_bundle("native_task_arena", tmp_path) is None
    canary = vpa._remote_progress_probe_for_bundle(
        "native_task_arena_policy_canary_session", tmp_path
    )
    assert canary is not None
    assert canary({"status": "running"}) == {"status": "observed", "milestones": []}
    team = vpa._remote_progress_probe_for_bundle("native_task_arena_policy_canary_session", tmp_path, cell_count=200)
    assert team is not None
    team({"status": "running"})
    assert calls == [
        ({"status": "running"}, tmp_path / "policy_remote_progress_ssh", 10),
        ({"status": "running"}, tmp_path / "policy_remote_progress_ssh", 200),
    ]
    assert vpa._remote_progress_probe_for_bundle("native_task_arena_policy_canary_session", tmp_path, cell_count=201) is None


def test_request_logs_tolerates_null_diagnostic_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_sleep: None,
) -> None:
    monkeypatch.setattr(
        vpa, "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log"}),
    )
    monkeypatch.setattr(
        vpa, "_fetch_text", lambda *_args, **_kwargs: "BLUEPRINT_VAST_ONSTART_DONE"
    )
    monkeypatch.setattr(
        vpa, "_instance_liveness",
        lambda **_kwargs: {"observed": True, "status": "running", "exited": False},
    )

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=2,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        remote_progress_probe=lambda _connection: None,
    )

    assert result["break_reason"] == "success_marker_found"
    assert result["remote_progress_status"] == "unavailable"


def test_request_logs_dud_container_flicker_is_not_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dud offer whose container never materializes flickers between empty logs and a
    Docker 'No such container' error. That changing text must NOT be counted as progress —
    otherwise the no-progress watchdog never fires and the dud idles the whole live window.
    """
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    flicker = iter(["", "Error response from daemon: No such container: C.123"] * 50)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(flicker))

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        # high container-missing tolerance so the win must come from the no-progress path,
        # proving the flicker no longer fakes progress (the actual bug we fixed)
        container_missing_retry_attempts=999,
        no_progress_seconds=4,
    )

    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["no_progress_timeout_reached"] is True
    # none of the flickering error/empty polls counted as progress
    assert all(a["progress_observed"] is False for a in result["log_poll_attempts"])


def test_request_logs_ignores_unstructured_noise_after_worker_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read-only SSH diagnostics and other stdout noise cannot extend paid work."""

    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    noise = iter(
        [
            "BLUEPRINT_WAM_RUNTIME_PHASE:worker:environment_build:started\n",
            "BLUEPRINT_WAM_RUNTIME_PHASE:worker:environment_build:started\n"
            "Accepted publickey for root\n",
            "BLUEPRINT_WAM_RUNTIME_PHASE:worker:environment_build:started\n"
            "Disconnected from user root\n",
        ]
        * 20
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(noise))

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        no_progress_seconds=4,
    )

    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["no_progress_timeout_reached"] is True
    attempts = result["log_poll_attempts"]
    assert attempts[0]["progress_observed"] is True
    assert all(item["structured_phase_tracking_active"] is True for item in attempts)
    assert all(item["progress_observed"] is False for item in attempts[1:])


def test_request_logs_ignores_timestamp_only_ssh_forwarding_noise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reverse-tunnel retry must not extend a capped provider run."""

    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    snapshots = iter(
        [
            "Wed Aug 12 11:00:00 UTC 2026\n"
            "Warning: Permanently added 'ssh9.vast.ai' (ED25519) to the list of known hosts.\n"
            "Error: remote port forwarding failed for listen port 20068\n"
            "BLUEPRINT_PUBLIC_SCENE_AURA_EXACT_RESIDUAL_PROGRESS:execute:2026-08-12T11:00:00Z:output_bytes=1024\n",
            "Wed Aug 12 11:01:00 UTC 2026\n"
            "Warning: Permanently added 'ssh9.vast.ai' (ED25519) to the list of known hosts.\n"
            "Error: remote port forwarding failed for listen port 20068\n"
            "BLUEPRINT_PUBLIC_SCENE_AURA_EXACT_RESIDUAL_PROGRESS:execute:2026-08-12T11:01:00Z:output_bytes=1024\n",
            "Wed Aug 12 11:02:00 UTC 2026\n"
            "Warning: Permanently added 'ssh9.vast.ai' (ED25519) to the list of known hosts.\n"
            "Error: remote port forwarding failed for listen port 20068\n"
            "BLUEPRINT_PUBLIC_SCENE_AURA_EXACT_RESIDUAL_PROGRESS:execute:2026-08-12T11:02:00Z:output_bytes=2048\n",
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n",
        ]
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(snapshots))
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_kwargs: {
            "observed": True,
            "status": "running",
            "exited": False,
            "probe_error": None,
        },
    )

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED"],
        no_progress_seconds=99,
    )

    attempts = result["log_poll_attempts"]
    assert result["break_reason"] == "success_marker_found"
    assert attempts[0]["structured_progress_observed"] is True
    assert attempts[1]["semantic_output_changed"] is False
    assert attempts[1]["structured_progress_observed"] is False
    assert attempts[1]["progress_observed"] is False
    assert attempts[2]["structured_progress_observed"] is True
    assert attempts[2]["progress_observed"] is True


def test_request_logs_counts_only_new_pinned_remote_cell_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa, "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    snapshots = iter(
        ["BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"] * 4
        + ["BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"]
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(snapshots))
    monkeypatch.setattr(
        vpa, "_instance_liveness",
        lambda **_kwargs: {
            "observed": True, "status": "running", "exited": False,
            "ssh_host": "ssh.vast.ai", "ssh_port": 1234,
        },
    )
    remote_calls = {"count": 0}

    def remote_probe(_connection):
        remote_calls["count"] += 1
        milestones = ["REMOTE_STAGE:runtime_source_receipt"]
        if remote_calls["count"] >= 2:
            milestones.append(
                "BLUEPRINT_POLICY_CANARY_PROGRESS:cell=0:stage=static_preflight_passed"
            )
        return {"status": "observed", "milestones": milestones}

    result = vpa._request_logs_and_fetch(
        instance_id=123, api_key="secret",
        output_log_path=tmp_path / "onstart.log", secret_values=["secret"],
        wait_seconds=0, retry_interval_seconds=1, max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED"],
        no_progress_seconds=999, remote_progress_probe=remote_probe,
    )
    attempts = result["log_poll_attempts"]
    assert result["break_reason"] == "success_marker_found"
    assert attempts[0]["remote_progress_observed"] is True
    assert attempts[1]["remote_progress_observed"] is False
    assert attempts[3]["remote_progress_observed"] is True
    assert len(result["remote_progress_milestones"]) == 2


def test_request_logs_repeated_remote_milestone_cannot_defeat_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa, "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    monkeypatch.setattr(
        vpa, "_fetch_text",
        lambda *_args, **_kwargs: "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n",
    )
    monkeypatch.setattr(
        vpa, "_instance_liveness",
        lambda **_kwargs: {"observed": True, "status": "running", "exited": False},
    )
    result = vpa._request_logs_and_fetch(
        instance_id=123, api_key="secret",
        output_log_path=tmp_path / "onstart.log", secret_values=["secret"],
        wait_seconds=0, retry_interval_seconds=1, max_wait_seconds=999,
        success_markers=["never seen"], no_progress_seconds=15,
        remote_progress_probe=lambda _connection: {
            "status": "observed",
            "milestones": ["REMOTE_STAGE:runtime_source_receipt"],
        },
    )
    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["remote_progress_milestones"] == [
        "REMOTE_STAGE:runtime_source_receipt"
    ]


def test_request_logs_persists_last_redacted_snapshot_before_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (200, {"result_url": "https://example.invalid/log.txt"}),
    )
    snapshots = iter(
        [
            "BLUEPRINT_WAM_RUNTIME_PHASE:worker:static_sdf:completed\nsecret\n",
            KeyboardInterrupt(),
        ]
    )

    def fetch(*_args, **_kwargs):
        value = next(snapshots)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(vpa, "_fetch_text", fetch)
    output = tmp_path / "onstart.log"

    with pytest.raises(KeyboardInterrupt):
        vpa._request_logs_and_fetch(
            instance_id=123,
            api_key="secret",
            output_log_path=output,
            secret_values=["secret"],
            wait_seconds=0,
            retry_interval_seconds=1,
            max_wait_seconds=999,
            success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
            no_progress_seconds=999,
        )

    assert output.read_text(encoding="utf-8") == (
        "BLUEPRINT_WAM_RUNTIME_PHASE:worker:static_sdf:completed\nREDACTED_SECRET\n"
    )


def test_vast_adapter_dry_run_writes_required_artifacts(tmp_path: Path) -> None:
    result = run_vast_provider_adapter(job_dir=tmp_path, mode="dry-run")

    assert result["status"] == "dry_run_ready"
    assert result["api_call_performed"] is False
    assert result["raw_api_key_stored"] is False
    required = [
        "vast_runtime_discovery.json",
        "vast_provider_plan.json",
        "vast_offer_selection_manifest.json",
        "vast_budget_ledger.json",
        "vast_runtime_phase_log.jsonl",
        "vast_startup_probe_manifest.json",
        "vast_gpu_sanity_report.json",
        "vast_isaac_smoke_result.json",
        "vast_provider_command_result.json",
        "vast_teardown_manifest.json",
        "vast_final_validation.json",
        "provider_worker_endpoint_manifest.json",
    ]
    for name in required:
        assert (tmp_path / name).is_file(), name
    endpoint_manifest_path = Path(result["provider_worker_endpoint_manifest_path"])
    endpoint_manifest = _read_json(endpoint_manifest_path)
    assert endpoint_manifest_path == tmp_path / "provider_worker_endpoint_manifest.json"
    assert endpoint_manifest["provider"] == "vast"
    assert endpoint_manifest["status"] == "endpoint_discovery_pending_provider_runtime"
    assert endpoint_manifest["direct_http_worker_endpoint_expected"] is True
    assert endpoint_manifest["direct_policy_infer_from_local_loop_allowed"] is False
    assert endpoint_manifest["claim_boundary"]["readyz_probe_required_before_customer_eval"] is True
    assert endpoint_manifest["blockers"] == ["provider_worker_endpoint_not_discovered_yet"]
    assert endpoint_manifest == result["provider_worker_endpoint_manifest"]
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["status"] == "dry_run_ready"
    assert offer["offer_search_performed"] is False
    validation = _read_json(tmp_path / "vast_final_validation.json")
    assert validation["status"] == "passed"
    assert validation["continuing_spend_from_this_run"] is False


def test_vast_adapter_uses_image_login_mode_env_for_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(vpa.VAST_IMAGE_LOGIN_MODE_ENV, "never")

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="dry-run",
        public_image="docker.io/nijelhunt/blueprint-vast-unitree-groot-sonic:20260624-pydeps-vast1",
    )

    assert result["status"] == "dry_run_ready"
    assert result["ngc_image_login_mode"] == "never"


def test_vast_adapter_template_discovery_blocks_before_api_without_read_only_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(VAST_API_GATE_ENV, raising=False)
    monkeypatch.delenv(VAST_INSTANCE_LAUNCH_GATE_ENV, raising=False)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(tmp_path / "missing-vast-key"))

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="template-discovery",
        allow_vast_api_call=False,
        allow_instance_launch=False,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["vast_side_effects_may_have_occurred"] is False
    assert result["vast_instance_ids"] == []
    assert "missing_read_only_vast_api_gate" in result["blockers"]
    assert "missing_file_based_vast_api_key" in result["blockers"]
    discovery = _read_json(tmp_path / "vast_template_discovery.json")
    assert discovery["status"] == "blocked"
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["continuing_spend_from_this_run"] is False
    validation = _read_json(tmp_path / "vast_final_validation.json")
    assert validation["status"] == "passed"


def test_vast_adapter_template_discovery_reads_templates_without_launch_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "secret-vast-key"
    key_file = tmp_path / "vast_api_key"
    _write_secret(key_file, secret)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.delenv(VAST_INSTANCE_LAUNCH_GATE_ENV, raising=False)
    calls: list[tuple[str, str, object]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        calls.append((method, path, payload))
        assert method == "GET"
        assert str(path).startswith("https://console.vast.ai/api/v0/template/?")
        assert "select_filters" in str(path)
        assert payload is None
        return 200, {
            "templates_found": 2,
            "templates": [
                {
                    "id": 11,
                    "hash_id": "isaac-template",
                    "name": "NVIDIA Isaac Sim 6",
                    "image": "nvcr.io/nvidia/isaac-sim:6.0.0",
                    "count_created": 9,
                },
                {
                    "id": 12,
                    "hash_id": "pytorch-template",
                    "name": "PyTorch",
                    "image": "pytorch/pytorch:latest",
                    "count_created": 100,
                },
            ],
        }

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="template-discovery",
        allow_vast_api_call=True,
        allow_instance_launch=False,
    )

    assert calls
    assert result["status"] == "completed"
    assert result["api_call_performed"] is True
    assert result["vast_side_effects_may_have_occurred"] is False
    assert result["vast_instance_ids"] == []
    assert result["final_validation_status"] == "passed"
    discovery = _read_json(tmp_path / "vast_template_discovery.json")
    assert discovery["status"] == "completed"
    assert discovery["templates_returned"] == 2
    assert discovery["isaac_candidate_count"] == 1
    assert discovery["isaac_template_candidates"][0]["hash_id"] == "isaac-template"
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_template_discovery"
    assert teardown["continuing_spend_from_this_run"] is False
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert secret not in persisted


def test_vast_adapter_blocks_live_without_gates_or_secret(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv(VAST_API_GATE_ENV, raising=False)
    monkeypatch.delenv(VAST_INSTANCE_LAUNCH_GATE_ENV, raising=False)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(tmp_path / "missing-vast-key"))

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=False,
        allow_instance_launch=False,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert f"missing_env_{VAST_API_GATE_ENV}" in result["blockers"]
    assert f"missing_env_{VAST_INSTANCE_LAUNCH_GATE_ENV}" in result["blockers"]
    assert "missing_cli_allow_vast_api_call" in result["blockers"]
    assert "missing_cli_allow_vast_instance_launch" in result["blockers"]
    assert f"missing_file_based_secret_{VAST_API_KEY_FILE_ENV}" in result["blockers"]
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["continuing_spend_from_this_run"] is False


def test_vast_adapter_blocks_session_runtime_exhaustion_before_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    ledger = tmp_path / "vast_session_cost_summary.json"
    ledger.write_text(
        json.dumps(
            {
                "schema_version": "vast_session_cost_summary.v3",
                "attempts": [
                    {
                        "runtime_seconds_observed_by_adapter": 2700,
                        "estimated_cost_usd": 0.05,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        max_live_minutes=1,
        session_max_live_minutes=45,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["vast_instance_ids"] == []
    assert result["blockers"] == ["session_live_runtime_limit_exhausted"]
    guard = _read_json(tmp_path / "vast_session_budget_guard.json")
    assert guard["status"] == "blocked"
    assert guard["prior_live_runtime_minutes"] == 45
    assert guard["requested_max_live_runtime_minutes"] == 1
    assert guard["blockers"] == ["session_live_runtime_limit_exhausted"]
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["offer_search_performed"] is False
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_session_budget_blocked"
    assert teardown["continuing_spend_from_this_run"] is False


def test_vast_adapter_blocks_paid_launch_when_launch_lock_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    lock_path = tmp_path / "busy-vast-paid-launch.lock"
    monkeypatch.setenv(vpa.VAST_LAUNCH_LOCK_FILE_ENV, str(lock_path))
    # The lock is an N-slot semaphore, so "busy" means every slot is taken.
    # Holding one used to be enough; under the authorized concurrency policy a
    # single held slot is capacity to use, not a refusal.
    lock_handles = []
    for slot in vpa.vast_launch_lock_paths(lock_path):
        handle = slot.open("a+", encoding="utf-8")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.write('{"pid":123,"purpose":"test-holder"}\n')
        handle.flush()
        lock_handles.append(handle)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)
    try:
        result = run_vast_provider_adapter(
            job_dir=tmp_path / "lock-blocked",
            mode="live-startup-probe",
            paid_resource_admission_grant=_paid_grant(),
            allow_vast_api_call=True,
            allow_instance_launch=True,
            max_live_minutes=1,
            session_max_live_minutes=None,
        )
    finally:
        for handle in lock_handles:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()

    assert result["status"] == "blocked"
    assert result["reason"] == "vast_paid_launch_lock_blocked"
    assert result["api_call_performed"] is False
    assert result["vast_side_effects_may_have_occurred"] is False
    assert result["vast_instance_ids"] == []
    assert result["blockers"] == ["vast_paid_launch_lock_busy"]
    job_dir = tmp_path / "lock-blocked"
    lock_manifest = _read_json(job_dir / "vast_launch_lock_manifest.json")
    assert lock_manifest["status"] == "blocked"
    assert lock_manifest["lock_acquired"] is False
    offer = _read_json(job_dir / "vast_offer_selection_manifest.json")
    assert offer["offer_search_performed"] is False
    teardown = _read_json(job_dir / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_launch_lock_blocked"
    assert teardown["continuing_spend_from_this_run"] is False
    validation = _read_json(job_dir / "vast_final_validation.json")
    assert validation["continuing_spend_from_this_run"] is False


def test_vast_adapter_blocks_paid_launch_when_existing_instance_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    calls: list[tuple[str, str]] = []

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        calls.append((kwargs["method"], kwargs["path"]))
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {
                "instances": [
                    {
                        "id": 123,
                        "machine_id": 456,
                        "actual_status": "loading",
                        "cur_state": "running",
                        "gpu_name": "RTX 3090",
                        "dph_total": 0.2,
                    }
                ]
            }
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    job_dir = tmp_path / "active-instance-blocked"
    result = run_vast_provider_adapter(
        job_dir=job_dir,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        max_live_minutes=1,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["reason"] == "vast_prelaunch_inventory_guard_blocked"
    assert result["api_call_performed"] is True
    assert result["vast_side_effects_may_have_occurred"] is False
    assert result["vast_instance_ids"] == []
    assert result["blockers"] == ["active_vast_instances_detected_before_new_launch"]
    assert calls == [("GET", "/instances/")]
    guard = _read_json(job_dir / "vast_prelaunch_inventory_guard.json")
    assert guard["status"] == "blocked"
    assert guard["active_instance_count"] == 1
    assert guard["continuing_spend_detected_before_new_launch"] is True
    assert guard["active_instances"][0]["id"] == 123
    assert guard["raw_secret_values_recorded"] is False
    offer = _read_json(job_dir / "vast_offer_selection_manifest.json")
    assert offer["offer_search_performed"] is False
    assert offer["blockers"] == ["active_vast_instances_detected_before_new_launch"]
    lock_manifest = _read_json(job_dir / "vast_launch_lock_manifest.json")
    assert lock_manifest["status"] == "released"
    assert lock_manifest["lock_released"] is True
    teardown = _read_json(job_dir / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_prelaunch_inventory_guard_blocked"
    assert teardown["continuing_spend_from_this_run"] is False


def test_prelaunch_inventory_guard_allows_only_exact_authorized_active_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_kwargs: (
            200,
            {
                "instances": [
                    {"id": 123, "actual_status": "running", "gpu_name": "RTX 4090"},
                    {"id": 124, "actual_status": "running", "gpu_name": "L40S"},
                ]
            },
        ),
    )
    blocked = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "blocked",
        generated_at="2026-08-05T00:00:00Z",
        api_key="test-key",
        allowed_active_instance_ids=(123,),
    )
    assert blocked["status"] == "blocked"
    assert blocked["allowed_active_instance_ids"] == [123]
    assert blocked["unexpected_active_instance_count"] == 1
    assert blocked["unexpected_active_instances"][0]["id"] == 124

    passed = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "passed",
        generated_at="2026-08-05T00:00:00Z",
        api_key="test-key",
        allowed_active_instance_ids=(123, 124),
    )
    assert passed["status"] == "passed"
    assert passed["continuing_spend_detected_before_new_launch"] is True
    assert passed["unexpected_active_instance_count"] == 0


def test_vast_adapter_blocks_blueprint_bundle_missing_staging_before_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(bundle)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["reason"] == "vast_blueprint_bundle_preflight_blocked"
    assert result["estimated_cost_usd"] == 0.0
    assert result["continuing_spend_from_this_run"] is False
    assert result["blockers"] == [
        "provider_bundle_fetch_url_missing",
        "provider_output_put_url_missing",
    ]
    preflight = _read_json(tmp_path / "vast_blueprint_bundle_preflight.json")
    assert preflight["status"] == "blocked"
    assert preflight["zip_required_entries_present"] is True
    assert preflight["provider_bundle_fetch_url_present"] is False
    assert preflight["provider_output_put_url_present"] is False
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["offer_search_performed"] is False
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    assert provider["provider_command_path_remote_proven"] is False
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_blueprint_bundle_preflight_blocked"
    assert teardown["continuing_spend_from_this_run"] is False


def test_vast_adapter_blocks_stale_bundle_url_before_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(bundle)

    def fake_urlopen(request, timeout=0):  # type: ignore[no-untyped-def]
        method = request.get_method()
        if method == "HEAD":
            raise urllib.error.HTTPError(
                request.full_url,
                404,
                "not found",
                {},
                BytesIO(b"missing"),
            )
        raise AssertionError(method)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/bundle.zip?token=secret-token",
        provider_output_put_url="https://example.invalid/output.zip?token=secret-token",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        verify_staging_urls=True,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["blockers"] == ["provider_bundle_fetch_url_unreachable"]
    preflight = _read_json(tmp_path / "vast_blueprint_bundle_preflight.json")
    assert preflight["staging_url_verification_requested"] is True
    assert preflight["bundle_url_probe"]["status"] == "blocked"
    assert preflight["bundle_url_probe"]["http_status_code"] == 404
    assert preflight["output_put_probe"]["status"] == "skipped"
    assert "provider_output_put_url_not_mutation_probed" in preflight["warnings"]
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert "secret-token" not in persisted


def test_vast_adapter_blocks_localhost_staging_urls_before_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(bundle)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        provider_bundle_url="http://127.0.0.1:8765/bundle.zip?token=secret-token",
        provider_output_put_url="http://localhost:8765/output.zip?token=secret-token",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        verify_staging_urls=True,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert "provider_bundle_fetch_url_not_publicly_reachable" in result["blockers"]
    assert "provider_output_put_url_not_publicly_reachable" in result["blockers"]
    preflight = _read_json(tmp_path / "vast_blueprint_bundle_preflight.json")
    assert preflight["bundle_url_probe"]["blockers"] == [
        "provider_bundle_fetch_url_not_publicly_reachable"
    ]
    assert preflight["output_put_probe"]["blockers"] == [
        "provider_output_put_url_not_publicly_reachable"
    ]
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert "secret-token" not in persisted


def test_vast_adapter_redacts_url_encoded_signed_url_tokens() -> None:
    url = "https://example.invalid/bundle.zip?token=abc%2Bdef%3D"
    secrets = _url_secret_values(url)

    assert "abc+def=" in secrets
    assert "abc%2Bdef%3D" in secrets
    redacted = _redact_text(url, secrets)
    assert "abc%2Bdef%3D" not in redacted
    assert redacted == "https://example.invalid/bundle.zip?REDACTED_QUERY"

    s3_url = (
        "https://object.example/bundle.zip?"
        "X-Amz-Credential=AKIAEXAMPLE%2F20260621%2Fus-east-1%2Fs3%2Faws4_request"
        "&X-Amz-Signature=s3-secret&X-Amz-Date=20260621"
    )
    s3_secrets = _url_secret_values(s3_url)
    assert "s3-secret" in s3_secrets
    assert "AKIAEXAMPLE/20260621/us-east-1/s3/aws4_request" in s3_secrets
    s3_redacted = _redact_text(s3_url, s3_secrets)
    assert "s3-secret" not in s3_redacted
    assert "X-Amz-Credential" not in s3_redacted
    assert "AKIAEXAMPLE" not in s3_redacted
    assert s3_redacted == "https://object.example/bundle.zip?REDACTED_QUERY"


def test_vast_adapter_mocked_live_heartbeat_gpu_and_teardown(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = "secret-vast-key"
    key_file = tmp_path / "vast_api_key"
    key_file.write_text(secret + "\n", encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")

    calls: list[tuple[str, str, object]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        calls.append((method, path, payload))
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 101,
                        "ask_contract_id": 101,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.42,
                        "num_gpus": 1,
                        "rentable": True,
                        "verified": True,
                    }
                ]
            }
        if method == "PUT" and path == "/asks/101/":
            assert payload["image"].startswith("nvidia/cuda")  # type: ignore[index]
            assert payload["runtype"] == "ssh_direct"  # type: ignore[index]
            return 200, {"success": True, "new_contract": 555}
        if method == "GET" and path == "/instances/555/":
            return 200, _created_instance_detail(dph_total=0.42)
        if method == "PUT" and path == "/instances/request_logs/555/":
            return 200, {"success": True, "result_url": f"https://logs.example/{len(calls)}"}
        if method == "DELETE" and path == "/instances/555/":
            return 200, {"success": True, "msg": "Instance destroyed successfully"}
        raise AssertionError((method, path))

    fetch_outputs = iter(
        [
            "echo response\nBLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 550.54, 24564 MiB\n---DF---\n/dev/root 10G\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n",
        ]
    )

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url.startswith("https://logs.example/")
        return next(fetch_outputs)

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        machine_avoidlist_path=tmp_path / "vast_machine_avoidlist.json",
    )

    assert result["status"] == "completed"
    assert result["vast_instance_ids"] == [555]
    assert result["continuing_spend_from_this_run"] is False
    lock_manifest = _read_json(tmp_path / "vast_launch_lock_manifest.json")
    assert lock_manifest["status"] == "released"
    assert lock_manifest["lock_released"] is True
    heartbeat = _read_json(tmp_path / "vast_startup_probe_manifest.json")
    assert heartbeat["status"] == "completed"
    assert heartbeat["heartbeat_completed"] is True
    gpu = _read_json(tmp_path / "vast_gpu_sanity_report.json")
    assert gpu["status"] == "completed"
    assert gpu["nvidia_smi_visible"] is True
    isaac = _read_json(tmp_path / "vast_isaac_smoke_result.json")
    assert isaac["status"] == "blocked"
    assert "isaac_smoke_disabled_for_this_bounded_probe" in isaac["blockers"]
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["status"] == "completed"
    assert teardown["continuing_spend_from_this_run"] is False
    session_summary = _read_json(tmp_path / "vast_session_cost_summary.json")
    assert session_summary["status"] == "completed"
    assert session_summary["attempt_count"] == 1
    assert session_summary["attempts"][0]["vast_instance_ids"] == [555]
    assert session_summary["attempts"][0]["status"] == "completed"
    persisted = (tmp_path / "vast_provider_adapter_result.json").read_text(encoding="utf-8")
    assert secret not in persisted
    assert (tmp_path / "vast_final_validation.json").is_file()


def test_vast_adapter_honors_min_gpu_ram_env_in_offer_selection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_WAM_MIN_GPU_RAM_MB_ENV, "48000")
    selected_ask_paths: list[str] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 201,
                        "ask_contract_id": 201,
                        "gpu_name": "RTX 3090",
                        "gpu_ram": 24576,
                        "dph_total": 0.12,
                        "driver_version": "580.159.03",
                        "machine_id": 9201,
                        "num_gpus": 1,
                        "rentable": True,
                    },
                    {
                        "id": 202,
                        "ask_contract_id": 202,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.42,
                        "driver_version": "580.159.03",
                        "machine_id": 9202,
                        "num_gpus": 1,
                        "rentable": True,
                    },
                ]
            }
        if method == "PUT" and path == "/asks/202/":
            selected_ask_paths.append(path)
            return 200, {"success": True, "new_contract": 2020}
        if method == "PUT" and path == "/asks/201/":
            raise AssertionError("24GB offer should be excluded by min GPU RAM")
        if method == "GET" and path == "/instances/2020/":
            return 200, _created_instance_detail(dph_total=0.42)
        if method == "PUT" and path == "/instances/request_logs/2020/":
            return 200, {"success": True, "result_url": "https://logs.example/min-gpu"}
        if method == "DELETE" and path == "/instances/2020/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/min-gpu"
        return (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX A6000, 580.159.03, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "completed"
    assert selected_ask_paths == ["/asks/202/"]
    assert result["min_gpu_ram_mb"] == 48000
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["min_gpu_ram_mb"] == 48000
    assert offer["selected_offer"]["ask_contract_id"] == 202
    assert offer["selected_offer"]["gpu_ram_mb"] == 49152


def test_vast_adapter_retries_stale_offer_create_before_allocation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_CREATE_STALE_OFFER_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    created_paths: list[str] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 301,
                        "ask_contract_id": 301,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.25,
                        "driver_version": "580.159.03",
                        "machine_id": 9301,
                        "num_gpus": 1,
                        "rentable": True,
                    },
                    {
                        "id": 302,
                        "ask_contract_id": 302,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.26,
                        "driver_version": "580.159.03",
                        "machine_id": 9302,
                        "num_gpus": 1,
                        "rentable": True,
                    },
                ]
            }
        if method == "PUT" and path == "/asks/301/":
            created_paths.append(path)
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/asks/301/",
                400,
                "bad request",
                {},
                BytesIO(
                    b'{"success":false,"error":"invalid_args",'
                    b'"msg":"error 404/3603: no_such_ask Instance type is not available"}'
                ),
            )
        if method == "PUT" and path == "/asks/302/":
            created_paths.append(path)
            return 200, {"success": True, "new_contract": 3020}
        if method == "GET" and path == "/instances/3020/":
            return 200, _created_instance_detail(dph_total=0.26)
        if method == "PUT" and path == "/instances/request_logs/3020/":
            return 200, {"success": True, "result_url": "https://logs.example/stale-retry"}
        if method == "DELETE" and path == "/instances/3020/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/stale-retry"
        return (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX A6000, 580.159.03, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "completed"
    assert created_paths == ["/asks/301/", "/asks/302/"]
    assert result["vast_instance_ids"] == [3020]
    assert result["excluded_machine_ids"] == [9301]
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["selected_offer"]["ask_contract_id"] == 302
    assert offer["create_retry_attempts"][0]["http_status_code"] == 400
    assert offer["create_retry_attempts"][0]["machine_id"] == 9301
    assert "no_such_ask" in offer["create_retry_attempts"][0]["error_preview"]
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["status"] == "completed"
    assert teardown["continuing_spend_from_this_run"] is False


def test_vast_adapter_empty_create_400_stays_ambiguous_after_offer_absence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_CREATE_STALE_OFFER_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    created_paths: list[str] = []
    catalog_readback_payloads: list[dict[str, object]] = []

    offers = [
        {
            "id": 401,
            "ask_contract_id": 401,
            "gpu_name": "RTX A6000",
            "gpu_ram": 49152,
            "dph_total": 0.25,
            "driver_version": "580.159.03",
            "machine_id": 9401,
            "num_gpus": 1,
            "rentable": True,
        },
        {
            "id": 402,
            "ask_contract_id": 402,
            "gpu_name": "RTX A6000",
            "gpu_ram": 49152,
            "dph_total": 0.26,
            "driver_version": "580.159.03",
            "machine_id": 9402,
            "num_gpus": 1,
            "rentable": True,
        },
    ]

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            if payload.get("id") == {"eq": 401}:
                catalog_readback_payloads.append(dict(payload))
                return 200, {"offers": []}
            return 200, {"offers": offers}
        if method == "PUT" and path == "/asks/401/":
            created_paths.append(path)
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/asks/401/",
                400,
                "bad request",
                {},
                BytesIO(b""),
            )
        if method == "PUT" and path == "/asks/402/":
            created_paths.append(path)
            return 200, {"success": True, "new_contract": 4020}
        if method == "GET" and path == "/instances/4020/":
            return 200, _created_instance_detail(dph_total=0.26)
        if method == "PUT" and path == "/instances/request_logs/4020/":
            return 200, {"success": True, "result_url": "https://logs.example/empty-400"}
        if method == "DELETE" and path == "/instances/4020/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/empty-400"
        return (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX A6000, 580.159.03, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "failed"
    assert created_paths == ["/asks/401/"]
    assert len(catalog_readback_payloads) == 1
    assert catalog_readback_payloads[0]["limit"] == 1
    retry = result["create_failure_diagnosis"]
    assert retry["definite_create_refusal"] is False
    assert retry["status"] == "create_failure_not_proven_safe_to_retry"
    assert retry["selected_offer_absent_from_fresh_search"] is True
    assert retry["catalog_readback_http_status_code"] == 200
    assert retry["catalog_readback_offer_count"] == 0
    # Still ambiguous here, never reselected in this run; the code tells a caller the offer left
    # the market and nothing was created, so it may search again later under its own proof.
    assert result["blockers"] == ["vast_api_http_error", "vast_selected_offer_gone_before_create"]


def test_vast_adapter_empty_create_400_stays_ambiguous_after_empty_inventory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """An empty listing cannot prove that an ambiguous create will not appear later."""

    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_CREATE_STALE_OFFER_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    created_paths: list[str] = []
    instance_listings = 0

    offers = [
        {
            "id": 501,
            "ask_contract_id": 501,
            "gpu_name": "RTX A6000",
            "gpu_ram": 49152,
            "dph_total": 0.25,
            "driver_version": "580.159.03",
            "machine_id": 9501,
            "num_gpus": 1,
            "rentable": True,
        },
        {
            "id": 502,
            "ask_contract_id": 502,
            "gpu_name": "RTX A6000",
            "gpu_ram": 49152,
            "dph_total": 0.26,
            "driver_version": "580.159.03",
            "machine_id": 9502,
            "num_gpus": 1,
            "rentable": True,
        },
    ]

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        nonlocal instance_listings
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            instance_listings += 1
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            if payload.get("id") == {"eq": 501}:
                # The offer is still listed, so the vanished-offer proof does
                # not apply -- exactly the production case.
                return 200, {"offers": [offers[0]]}
            return 200, {"offers": offers}
        if method == "PUT" and path == "/asks/501/":
            created_paths.append(path)
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/asks/501/",
                400,
                "bad request",
                {},
                BytesIO(b""),
            )
        if method == "PUT" and path == "/asks/502/":
            created_paths.append(path)
            return 200, {"success": True, "new_contract": 5020}
        if method == "GET" and path == "/instances/5020/":
            return 200, _created_instance_detail(dph_total=0.26)
        if method == "PUT" and path == "/instances/request_logs/5020/":
            return 200, {"success": True, "result_url": "https://logs.example/no-mutation"}
        if method == "DELETE" and path == "/instances/5020/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/no-mutation"
        return (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX A6000, 580.159.03, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "failed"
    assert created_paths == ["/asks/501/"]
    assert result["excluded_machine_ids"] == []
    retry = result["create_failure_diagnosis"]
    assert retry["definite_create_refusal"] is False
    assert retry["status"] == "create_failure_not_proven_safe_to_retry"
    assert retry["selected_offer_absent_from_fresh_search"] is False
    assert retry["create_produced_no_instance"] is True
    assert retry["create_inventory_http_status_code"] == 200
    # The offer is still listed: a rejected payload, not a vanished offer.
    assert result["blockers"] == ["vast_api_http_error"]
    teardown = _read_json(tmp_path / "vast_teardown_manifest.json")
    assert teardown["continuing_spend_from_this_run"] is False


def test_vast_adapter_fails_closed_when_create_mutation_is_unproven(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """No proof, no retry: an unreadable inventory must still fail closed."""

    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_CREATE_STALE_OFFER_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    created_paths: list[str] = []
    prelaunch_done = False

    offers = [
        {
            "id": 601,
            "ask_contract_id": 601,
            "gpu_name": "RTX A6000",
            "gpu_ram": 49152,
            "dph_total": 0.25,
            "driver_version": "580.159.03",
            "machine_id": 9601,
            "num_gpus": 1,
            "rentable": True,
        },
    ]

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        nonlocal prelaunch_done
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            if not prelaunch_done:
                prelaunch_done = True
                return 200, {"instances": []}
            # The post-create listing is the one that must prove non-mutation.
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/instances/",
                503,
                "unavailable",
                {},
                BytesIO(b""),
            )
        if method == "POST" and path == "/bundles/":
            if payload.get("id") == {"eq": 601}:
                return 200, {"offers": offers}
            return 200, {"offers": offers}
        if method == "PUT" and path == "/asks/601/":
            created_paths.append(path)
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/asks/601/",
                400,
                "bad request",
                {},
                BytesIO(b""),
            )
        raise AssertionError((method, path))

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "failed"
    assert result["blockers"] == ["vast_api_http_error"]
    assert created_paths == ["/asks/601/"]
    diagnosis = result["create_failure_diagnosis"]
    assert diagnosis["status"] == "create_failure_not_proven_safe_to_retry"
    assert diagnosis["create_produced_no_instance"] is False
    assert diagnosis["create_inventory_error"] == "HTTPError"
    assert diagnosis["catalog_readback_offer_count"] == 1


def test_vast_adapter_researches_empty_capacity_before_authority_or_create(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    search_count = 0
    created_paths: list[str] = []
    authority_calls: list[str] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        nonlocal search_count
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            search_count += 1
            if search_count == 1:
                return 200, {"offers": []}
            return 200, {
                "offers": [
                    {
                        "id": 303,
                        "ask_contract_id": 303,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.25,
                        "driver_version": "580.159.03",
                        "machine_id": 9303,
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if method == "PUT" and path == "/asks/303/":
            created_paths.append(path)
            return 200, {"success": True, "new_contract": 3030}
        if method == "GET" and path == "/instances/3030/":
            return 200, _created_instance_detail(dph_total=0.25)
        if method == "PUT" and path == "/instances/request_logs/3030/":
            return 200, {"success": True, "result_url": "https://logs.example/search-retry"}
        if method == "DELETE" and path == "/instances/3030/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/search-retry"
        return (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX A6000, 580.159.03, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
        )

    def consume_authority():  # type: ignore[no-untyped-def]
        authority_calls.append("consumed")
        return {"status": "consumed", "blockers": []}

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
        pre_provider_mutation_hook=consume_authority,
        stale_offer_create_retry_limit=0,
    )

    assert result["status"] == "completed"
    assert search_count == 2
    assert created_paths == ["/asks/303/"]
    assert authority_calls == ["consumed"]
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["selected_offer"]["ask_contract_id"] == 303
    assert offer["create_retry_attempts"] == []
    assert offer["offer_search_retry_attempts"] == [
        {
            "attempt": 0,
            "authority_consumed": False,
            "blockers": ["no_vast_offer_at_or_below_max_hourly_rate"],
            "http_status_code": 200,
            "offer_count": 0,
            "provider_mutation_performed": False,
            "raw_secret_values_recorded": False,
            "status": "no_qualifying_offer_read_only_retry",
            "wait_seconds": 60.0,
        }
    ]


def test_vast_adapter_exhausts_empty_capacity_without_authority_or_create(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_ATTEMPTS_ENV, "2")
    # 2026-09-12: a thin marketplace refills over minutes; the wait between
    # read-only re-searches is configurable and recorded, and no sleep happens
    # after the final exhausted search.
    monkeypatch.setenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_INTERVAL_SECONDS_ENV, "7.5")
    sleeps: list[float] = []
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda seconds: sleeps.append(seconds))
    search_count = 0
    authority_calls: list[str] = []

    def no_offer_api(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal search_count
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST" and kwargs["path"] == "/bundles/":
            search_count += 1
            return 200, {"offers": []}
        raise AssertionError("provider create reached after empty capacity")

    monkeypatch.setattr(vpa, "_api_json", no_offer_api)
    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
        pre_provider_mutation_hook=lambda: authority_calls.append("consumed")
        or {"status": "consumed"},
        stale_offer_create_retry_limit=0,
    )

    assert result["status"] == "blocked"
    assert search_count == 3
    assert authority_calls == []
    assert result["provider_create_attempted"] is False
    assert result["vast_side_effects_may_have_occurred"] is False
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert len(offer["offer_search_retry_attempts"]) == 2
    assert all(
        row["provider_mutation_performed"] is False
        and row["authority_consumed"] is False
        and row["wait_seconds"] == 7.5
        for row in offer["offer_search_retry_attempts"]
    )
    assert [s for s in sleeps if s == 7.5] == [7.5, 7.5]


def test_empty_offer_search_retry_interval_defaults_to_minutes_of_patience(monkeypatch) -> None:
    monkeypatch.delenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_INTERVAL_SECONDS_ENV, raising=False)
    assert vpa._vast_empty_offer_search_retry_interval_seconds() == 60.0
    assert vpa._vast_empty_offer_search_retry_attempts() * vpa._vast_empty_offer_search_retry_interval_seconds() >= 300
    for raw, expected in (("90", 90.0), ("0", 0.0), ("abc", 60.0), ("-5", 60.0), ("inf", 60.0)):
        monkeypatch.setenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_INTERVAL_SECONDS_ENV, raw)
        assert vpa._vast_empty_offer_search_retry_interval_seconds() == expected


def test_vast_adapter_exact_campaign_label_and_zero_stale_offer_retry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)
    exact_name = "blueprint-native-task-policy-pi05-" + "a" * 32
    created_payloads: list[dict[str, object]] = []

    def fake_api_json(
        *, method: str, path: str, api_key: str, payload=None, timeout_seconds: int = 30
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 301,
                        "ask_contract_id": 301,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.25,
                        "driver_version": "580.159.03",
                        "machine_id": 9301,
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if method == "PUT" and path == "/asks/301/":
            created_payloads.append(dict(payload))
            raise urllib.error.HTTPError(
                "https://vast.invalid/api/v0/asks/301/",
                400,
                "bad request",
                {},
                BytesIO(b'{"msg":"no_such_ask Instance type is not available"}'),
            )
        raise AssertionError((method, path))

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
        instance_label_prefix="blueprint-native-task-policy-diagnostic-",
        instance_label_exact=exact_name,
        stale_offer_create_retry_limit=0,
    )

    assert len(created_payloads) == 1
    assert created_payloads[0]["label"] == exact_name
    assert result["status"] == "failed"
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["create_retry_attempts"] == []


def test_vast_adapter_does_not_retry_unrelated_create_http_400() -> None:
    error = urllib.error.HTTPError(
        "https://vast.invalid/api/v0/asks/301/",
        400,
        "bad request",
        {},
        BytesIO(b'{"error":"invalid_args","msg":"invalid image"}'),
    )
    assert vpa._is_stale_offer_create_http_error(error, "invalid image") is False

    empty_error = urllib.error.HTTPError(
        "https://vast.invalid/api/v0/asks/301/",
        400,
        "bad request",
        {},
        BytesIO(b""),
    )
    assert vpa._is_stale_offer_create_http_error(empty_error, "") is False
    assert (
        vpa._is_stale_offer_create_http_error(
            empty_error,
            "",
            selected_offer_absent_from_fresh_search=True,
        )
        is False
    )


def test_vast_adapter_mocked_isaac_uses_args_mode_required_env_and_disk(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vast_secret = "secret-vast-key"
    vast_key_file = tmp_path / "vast_api_key"
    vast_key_file.write_text(vast_secret + "\n", encoding="utf-8")
    vast_key_file.chmod(0o600)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(vast_key_file))
    monkeypatch.setenv("NGC_API_KEY_FILE", str(tmp_path / "missing-ngc-key"))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")

    created_payloads: list[dict[str, object]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == vast_secret
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 202,
                        "ask_contract_id": 202,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.21,
                        "num_gpus": 1,
                        "rentable": True,
                        "verified": True,
                    }
                ]
            }
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "PUT" and path == "/asks/202/":
            assert payload is not None
            created_payloads.append(dict(payload))
            assert payload["image"] == DEFAULT_ISAAC_IMAGE
            assert payload["runtype"] == "args"
            assert payload["disk"] == DEFAULT_ISAAC_DISK_GB
            assert "entrypoint" not in payload
            assert "onstart" not in payload
            assert "args" not in payload
            assert payload["args_str"].startswith("bash -lc ")
            assert len(payload["args_str"].encode("utf-8")) <= VAST_ARGS_STR_SAFE_MAX_BYTES
            startup_program = _decoded_compressed_script(payload["args_str"])
            assert "BLUEPRINT_VAST_ISAAC_SMOKE_OK" in startup_program
            assert "BLUEPRINT_VAST_ARGS_LOG_HOLD_STARTED" in startup_program
            assert payload["env"]["ACCEPT_EULA"] == "Y"
            assert payload["env"]["PRIVACY_CONSENT"] == "Y"
            assert payload["env"]["NVIDIA_DRIVER_CAPABILITIES"] == "all"
            assert "image_login" not in payload
            return 200, {"success": True, "new_contract": 777}
        if method == "GET" and path == "/instances/777/":
            return 200, _created_instance_detail("exited", dph_total=0.2)
        if method == "PUT" and path == "/instances/request_logs/777/":
            return 200, {"success": True, "result_url": "https://logs.example/isaac"}
        if method == "DELETE" and path == "/instances/777/":
            return 200, {"success": True, "msg": "Instance destroyed successfully"}
        raise AssertionError((method, path))

    fetch_outputs = iter(
        [
            "BLUEPRINT_VAST_ONSTART_STARTED\n"
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 550.54, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n",
            "BLUEPRINT_VAST_ONSTART_STARTED\n"
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 550.54, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_ISAAC_SMOKE_OK\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n",
        ]
    )

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/isaac"
        return next(fetch_outputs)

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
    )

    assert created_payloads
    non_campaign_label = str(created_payloads[0]["label"])
    assert non_campaign_label.startswith("blueprint-vast-probe-")
    assert non_campaign_label.removeprefix("blueprint-vast-probe-").isdigit()
    assert result["status"] == "completed"
    assert result["selected_container_image"] == DEFAULT_ISAAC_IMAGE
    assert result["vast_launch_mode"] == "args"
    assert result["disk_gb"] == DEFAULT_ISAAC_DISK_GB
    startup = _read_json(tmp_path / "vast_startup_probe_manifest.json")
    assert startup["status"] == "completed"
    assert len(startup["container_log_result"]["log_poll_attempts"]) == 2
    assert startup["launch_mode_used"] == "args"
    assert startup["disk_gb"] == DEFAULT_ISAAC_DISK_GB
    summary = startup["create_request_summary"]
    assert summary["onstart_present"] is False
    assert summary["args_str_present"] is True
    assert summary["args_str_length"] > 0
    assert "ACCEPT_EULA" in summary["env_keys"]
    assert summary["isaac_required_env_present"]["ACCEPT_EULA"] is True
    assert summary["image_login_supplied"] is False
    assert (
        startup["image_login_summary"]["reason"]
        == "public_official_isaac_image_without_registry_login"
    )
    assert startup["image_login_summary"]["ngc_secret_file_present"] is False
    assert startup["container_image"] == DEFAULT_ISAAC_IMAGE
    isaac = _read_json(tmp_path / "vast_isaac_smoke_result.json")
    assert isaac["status"] == "completed"
    assert isaac["isaac_simulation_app_started"] is True
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert vast_secret not in persisted


def test_vast_adapter_prefers_known_supported_driver_over_known_unsupported_driver() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 4090",
                "dph_total": 0.20,
                "driver_version": "570.86.10",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 4090",
                "dph_total": 0.31,
                "driver_version": "580.95.05",
            },
        ],
        max_hourly_rate=0.60,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert (
        selected["isaac_driver_support_status"]
        == "outside_known_unsupported_omniverse_rtx_driver_range"
    )


def test_vast_offer_selection_prices_transfer_inside_hard_cap() -> None:
    offers = [
        {
            "id": 1,
            "gpu_name": "RTX 6000 Ada",
            "dph_total": 0.60,
            "driver_version": "580.82.09",
            "inet_down_cost": 0.01,
            "inet_up_cost": 0.02,
        }
    ]

    blocked = _select_offer(
        offers,
        max_hourly_rate=0.70,
        hard_cap_usd=0.75,
        max_live_minutes=60,
        expected_provider_download_bytes=20_000_000_000,
        expected_provider_upload_bytes=1_000_000_000,
    )
    admitted = _select_offer(
        offers,
        max_hourly_rate=0.70,
        hard_cap_usd=0.85,
        max_live_minutes=60,
        expected_provider_download_bytes=20_000_000_000,
        expected_provider_upload_bytes=1_000_000_000,
    )

    assert blocked is None
    assert admitted is not None
    assert admitted["provider_download_cost_per_gb_usd"] == pytest.approx(0.01)
    assert admitted["provider_upload_cost_per_gb_usd"] == pytest.approx(0.02)


def test_vast_offer_selection_fails_closed_when_transfer_rate_is_missing() -> None:
    assert (
        _select_offer(
            [{"id": 1, "gpu_name": "RTX 6000 Ada", "dph_total": 0.20}],
            max_hourly_rate=0.70,
            hard_cap_usd=0.75,
            max_live_minutes=60,
            expected_provider_download_bytes=1,
        )
        is None
    )


def test_pi05_observed_offer_requires_transfer_headroom_for_full_ttl() -> None:
    offer = {
        "id": 48_659_094,
        "gpu_name": "L40",
        "dph_base": 0.5733333333333334,
        "storage_cost": 0.4,
        "driver_version": "580.82.09",
        "inet_down_cost": 0.005208333333333333,
        "inet_up_cost": 0.006510416666666667,
    }
    kwargs = {
        "max_hourly_rate": 0.70,
        "hard_cap_usd": 0.75,
        "disk_gb": 200,
        "expected_provider_download_bytes": 25_934_530_837,
        "expected_provider_upload_bytes": 1_000_000_000,
    }

    assert _select_offer([offer], max_live_minutes=60, **kwargs) is None
    selected = _select_offer([offer], max_live_minutes=46, **kwargs)

    assert selected is not None
    transfer = vpa._projected_provider_transfer_cost_usd(
        selected,
        expected_provider_download_bytes=25_934_530_837,
        expected_provider_upload_bytes=1_000_000_000,
    )
    assert transfer == pytest.approx(0.141586)
    assert selected["hourly_rate_usd"] * 46 / 60 + transfer < 0.75


def test_vast_adapter_enforces_backend_minimum_driver_version() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "L40",
                "dph_total": 0.20,
                "driver_version": "580.82.09",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 6000 Ada Generation",
                "dph_total": 0.31,
                "driver_version": "580.119.02",
            },
        ],
        max_hourly_rate=0.60,
        minimum_driver_version="580.95.05",
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2


def test_vast_adapter_can_require_known_supported_driver_for_rendering() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 4090",
                "dph_total": 0.20,
                "driver_version": "570.86.10",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 4090",
                "dph_total": 0.25,
                "driver_version": "",
            },
        ],
        max_hourly_rate=0.60,
        require_known_supported_isaac_driver=True,
    )

    assert selected is None


def test_vast_adapter_prefers_newer_supported_driver_branch() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 3090",
                "dph_total": 0.15,
                "driver_version": "565.57.01",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 3090",
                "dph_total": 0.20,
                "driver_version": "580.159.03",
            },
        ],
        max_hourly_rate=0.60,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["driver_version"] == "580.159.03"


def test_vast_adapter_can_require_minimum_gpu_memory() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 3090",
                "gpu_ram_mb": 24576,
                "dph_total": 0.15,
                "driver_version": "580.159.03",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 6000 Ada",
                "gpu_ram_mb": 49152,
                "dph_total": 0.82,
                "driver_version": "580.159.03",
            },
        ],
        max_hourly_rate=1.00,
        min_gpu_ram_mb=48000,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["gpu_ram_mb"] == 49152


def test_vast_adapter_rejects_offer_without_requested_disk_capacity() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "A100",
                "gpu_ram_mb": 40960,
                "disk_space": 10.0,
                "storage_cost": 0.0,
                "dph_total": 0.20,
                "driver_version": "580.173.02",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "L40S",
                "gpu_ram_mb": 49152,
                "disk_space": 160.0,
                "storage_cost": 0.0,
                "dph_total": 0.35,
                "driver_version": "580.159.03",
            },
        ],
        max_hourly_rate=0.60,
        disk_gb=96,
        required_provider_disk_gb=96,
        prefer_isaac_rt=False,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["provider_available_disk_gb"] == 160.0


def test_vast_offer_prices_requested_disk_before_instance_creation() -> None:
    """Offer search must not price only Vast's default 8 GB disk.

    The provider row observed in production exposed a 200 GB request as
    ``storage_total_cost=0.005925...`` before create, then charged
    ``0.148148...`` after create.  ``storage_cost`` is the monthly per-GB value
    that resolves both sides to the same amount.
    """

    summary = vpa._offer_summary(
        {
            "ask_contract_id": 48064193,
            "gpu_name": "RTX 6000Ada",
            "dph_base": 0.5733333333333334,
            "dph_total": 0.5792592592592593,
            "storage_cost": 0.5333333333333332,
            "storage_total_cost": 0.005925925925925925,
            "gpu_ram": 49_140,
            "driver_version": "580.119.02",
        },
        disk_gb=200,
    )

    assert summary["compute_hourly_rate_usd"] == pytest.approx(0.5733333333333334)
    assert summary["storage_hourly_rate_usd"] == pytest.approx(0.1481481481481481)
    assert summary["hourly_rate_usd"] == pytest.approx(0.7214814814814815)


def test_vast_offer_selection_rejects_requested_disk_all_in_rate_over_cap() -> None:
    selected = _select_offer(
        [
            {
                "ask_contract_id": 48064193,
                "gpu_name": "RTX 6000Ada",
                "dph_base": 0.5733333333333334,
                "dph_total": 0.5792592592592593,
                "storage_cost": 0.5333333333333332,
                "storage_total_cost": 0.005925925925925925,
                "gpu_ram": 49_140,
                "driver_version": "580.119.02",
            }
        ],
        max_hourly_rate=0.64,
        disk_gb=200,
        prefer_isaac_rt=False,
    )

    assert selected is None


def test_vast_offer_selection_fails_closed_without_requested_disk_price() -> None:
    selected = _select_offer(
        [
            {
                "ask_contract_id": 48064193,
                "gpu_name": "RTX 6000Ada",
                "dph_base": 0.5733333333333334,
                "dph_total": 0.5792592592592593,
                # The default-disk total is not a price for the requested
                # 200 GB container disk, and no monthly per-GB value exists.
                "storage_total_cost": 0.005925925925925925,
                "disk_space": 300,
                "gpu_ram": 49_140,
                "driver_version": "580.119.02",
            }
        ],
        max_hourly_rate=0.80,
        disk_gb=200,
        required_provider_disk_gb=200,
        prefer_isaac_rt=False,
    )

    assert selected is None


def test_vast_adapter_caps_host_total_memory_for_known_4090_model() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 4090",
                # Live Vast rows can expose the two-card host total here even
                # though this ask allocates only one 24 GB GPU.
                "gpu_ram": 49140,
                "gpu_frac": 0.5,
                "num_gpus": 1,
                "dph_total": 0.40,
                "driver_version": "590.48.01",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 6000Ada",
                "gpu_ram": 49140,
                "gpu_frac": 1.0,
                "num_gpus": 1,
                "dph_total": 0.60,
                "driver_version": "580.119.02",
            },
        ],
        max_hourly_rate=1.00,
        min_gpu_ram_mb=40000,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["gpu_ram_mb"] == 49140
    rejected_4090 = vpa._offer_summary(
        {
            "id": 1,
            "gpu_name": "RTX 4090",
            "gpu_ram": 49140,
        }
    )
    assert rejected_4090["provider_reported_gpu_ram_mb"] == 49140
    assert rejected_4090["known_model_vram_cap_mb"] == 24576
    assert rejected_4090["gpu_ram_mb"] == 24576
    assert rejected_4090["gpu_ram_normalization"] == "known_model_cap_applied"


def test_vast_adapter_can_require_minimum_compute_capability() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "Quadro RTX 8000",
                "gpu_ram_mb": 49152,
                "compute_cap": 750,
                "dph_total": 0.24,
                "driver_version": "580.95.05",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 6000Ada",
                "gpu_ram_mb": 49140,
                "compute_cap": 890,
                "dph_total": 0.57,
                "driver_version": "580.142",
            },
        ],
        max_hourly_rate=0.60,
        min_gpu_ram_mb=48000,
        min_compute_cap=800,
        prefer_isaac_rt=False,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["compute_cap_normalized"] == 890


def test_vast_adapter_rejects_gpus_above_tensorrt_compute_cap_by_default() -> None:
    """Blackwell (sm_120) cannot build the pinned TensorRT 10.4 policy engine.

    Observed live on Vast instance 45771989 (RTX PRO 6000 WS, compute_cap 1200):
    the GEAR-SONIC controller tried to convert policy/release/model_decoder.onnx
    at startup and TensorRT failed with ``Error Code 10: Could not find any
    implementation``, so the controller never came ready and the episode exited 1.

    The ceiling must be a DEFAULT, not opt-in: every current and future Vast
    selection path has to inherit it, otherwise the next lane silently rents an
    incompatible GPU again.
    """

    offers = [
        {
            "id": 1,
            "ask_contract_id": 1,
            "gpu_name": "RTX PRO 6000 WS",
            "gpu_ram_mb": 49140,
            "compute_cap": 1200,
            "dph_total": 0.30,
            "driver_version": "580.95.05",
        },
        {
            "id": 2,
            "ask_contract_id": 2,
            "gpu_name": "RTX 4090",
            "gpu_ram_mb": 24564,
            "compute_cap": 890,
            "dph_total": 0.90,
            "driver_version": "580.159.03",
        },
    ]

    # Blackwell is both cheaper and higher-VRAM here, so only an architecture
    # ceiling can reject it -- a rate or memory filter cannot.
    selected = _select_offer(offers, max_hourly_rate=1.00, prefer_isaac_rt=False)

    assert selected is not None
    assert selected["ask_contract_id"] == 2, "must not select the sm_120 offer"
    assert selected["compute_cap_normalized"] == 890


def test_vast_adapter_compute_cap_ceiling_allows_offers_without_compute_cap() -> None:
    """An unreported architecture is allowed through, deliberately.

    Live Vast offers always carry ``compute_cap`` (verified against the live
    catalogue: 1200/890/860/700), so rejecting unknowns would not catch the
    incompatibility this ceiling exists for.  It would only convert an upstream
    schema change into a total selection outage.  The ceiling is strict about
    architectures it can prove unusable and permissive about ones it cannot see.
    """

    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "Mystery GPU",
                "gpu_ram_mb": 49140,
                "dph_total": 0.10,
                "driver_version": "580.95.05",
            }
        ],
        max_hourly_rate=1.00,
        prefer_isaac_rt=False,
    )

    assert selected is not None
    assert selected["compute_cap_normalized"] is None


def test_vast_adapter_compute_cap_ceiling_can_be_lifted_explicitly() -> None:
    """A lane that does not build a TensorRT engine may opt out."""

    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX PRO 6000 WS",
                "gpu_ram_mb": 49140,
                "compute_cap": 1200,
                "dph_total": 0.30,
                "driver_version": "580.95.05",
            }
        ],
        max_hourly_rate=1.00,
        max_compute_cap=0,
        prefer_isaac_rt=False,
    )

    assert selected is not None
    assert selected["compute_cap_normalized"] == 1200


def test_vast_public_adapter_exposes_the_compute_ceiling_opt_out() -> None:
    """PR #181 review P1: the documented opt-out must be reachable.

    The ceiling defaults on so a future TensorRT lane inherits it, but callers
    running a workload that never builds the pinned engine (generic CUDA probes,
    WAM) must be able to lift it.  Without a public parameter those callers see
    Blackwell-only capacity reported as unavailable with no recourse.
    """

    import inspect

    from blueprint_pipeline.vast_provider_adapter import run_vast_provider_adapter

    params = inspect.signature(run_vast_provider_adapter).parameters
    assert "max_compute_cap" in params, "opt-out unreachable from the public entry point"
    assert params["max_compute_cap"].default is None, "must default to the safe ceiling"


def test_vast_offer_manifest_records_architecture_exclusions() -> None:
    """PR #181 review P2: evidence must name architecture as the reason.

    Otherwise an operator debugging "no capacity" sees only a rate-shaped
    blocker and cannot tell that an affordable, high-VRAM offer was rejected for
    compatibility -- the exact diagnostic gap that let this lane rent an sm_120
    GPU in the first place.
    """

    manifest = _offer_selection_manifest(
        generated_at="2026-07-25T00:00:00Z",
        status_code=200,
        offers=[
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX PRO 6000 WS",
                "gpu_ram_mb": 49140,
                "compute_cap": 1200,
                "dph_total": 0.30,
                "driver_version": "580.95.05",
            }
        ],
        selected_offer=None,
        max_hourly_rate=1.00,
        min_gpu_ram_mb=40_000,
        require_known_supported_isaac_driver=False,
        excluded_machine_ids=(),
        allowed_machine_ids=(),
        machine_avoidlist_path=Path("/tmp/avoidlist.json"),
        avoidlist_status=None,
        blockers=[],
        prefer_isaac_rt=False,
    )

    assert manifest["max_compute_cap"] == 900
    assert manifest["architecture_excluded_offer_count"] == 1


def test_vast_adapter_excludes_avoidlisted_machine_ids() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 3090",
                "dph_total": 0.15,
                "driver_version": "580.159.03",
                "machine_id": 101,
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX 3090",
                "dph_total": 0.22,
                "driver_version": "580.159.03",
                "machine_id": 202,
            },
        ],
        max_hourly_rate=0.60,
        excluded_machine_ids=[101],
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["machine_id"] == 202


def test_vast_adapter_binds_explicit_machine_exclusions_before_selection(
    tmp_path: Path,
) -> None:
    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="dry-run",
        excluded_machine_ids=[140718],
    )
    assert result["status"] == "dry_run_ready"
    assert result["excluded_machine_ids"] == [140718]
    plan = _read_json(tmp_path / "vast_provider_plan.json")
    assert plan["excluded_machine_ids"] == [140718]


def test_vast_adapter_restricts_to_allowed_machine_ids() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX A6000",
                "gpu_ram_mb": 49140,
                "dph_total": 0.31,
                "driver_version": "580.159.03",
                "machine_id": 111,
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX A6000",
                "gpu_ram_mb": 49140,
                "dph_total": 0.42,
                "driver_version": "580.159.03",
                "machine_id": 222,
            },
        ],
        max_hourly_rate=0.60,
        min_gpu_ram_mb=48000,
        allowed_machine_ids=[222],
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["machine_id"] == 222


def test_vast_offer_selection_fail_closes_to_allowed_country_codes() -> None:
    offers = [
        {
            "id": 1,
            "ask_contract_id": 1,
            "gpu_name": "RTX 4090",
            "gpu_ram_mb": 49140,
            "dph_total": 0.20,
            "driver_version": "580.159.03",
            "machine_id": 111,
            "reliability": 0.999,
            "direct_port_count": 99,
            "geolocation": "hong_kong_hk",
        },
        {
            "id": 2,
            "ask_contract_id": 2,
            "gpu_name": "RTX 4090",
            "gpu_ram_mb": 49140,
            "dph_total": 0.40,
            "driver_version": "580.159.03",
            "machine_id": 222,
            "reliability": 0.998,
            "direct_port_count": 99,
            "geolocation": "ontario_ca",
        },
    ]

    selected = _select_offer(
        offers,
        max_hourly_rate=1.0,
        prefer_isaac_rt=False,
        allowed_geolocation_country_codes={"ca", "us"},
    )

    assert selected is not None
    assert selected["machine_id"] == 222
    assert (
        _select_offer(
            offers[:1],
            max_hourly_rate=1.0,
            prefer_isaac_rt=False,
            allowed_geolocation_country_codes={"ca", "us"},
        )
        is None
    )
    manifest = _offer_selection_manifest(
        generated_at="2026-08-15T00:00:00Z",
        status_code=200,
        offers=offers,
        selected_offer=selected,
        max_hourly_rate=1.0,
        min_gpu_ram_mb=0,
        require_known_supported_isaac_driver=False,
        excluded_machine_ids=(),
        allowed_machine_ids=(),
        machine_avoidlist_path=Path("/tmp/avoidlist.json"),
        avoidlist_status=None,
        blockers=[],
        prefer_isaac_rt=False,
        allowed_geolocation_country_codes={"ca", "us"},
    )
    assert manifest["allowed_geolocation_country_codes"] == ["ca", "us"]
    assert manifest["geolocation_country_allowlist_active"] is True
    assert manifest["geolocation_country_allowed_offer_count"] == 1
    assert manifest["quality_filtered_offer_count"] == 1
    with pytest.raises(ValueError, match="invalid_vast_allowed_geolocation_country_code"):
        _select_offer(
            offers,
            max_hourly_rate=1.0,
            prefer_isaac_rt=False,
            allowed_geolocation_country_codes={"usa"},
        )


def test_vast_adapter_wam_selection_can_prefer_workstation_gpu_over_isaac_rt_pool() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "RTX 4090",
                "gpu_ram_mb": 49140,
                "dph_total": 0.39,
                "driver_version": "580.159.03",
                "machine_id": 111,
                "reliability": 0.991,
                "direct_port_count": 99,
                "geolocation": "cn",
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "RTX A6000",
                "gpu_ram_mb": 49140,
                "dph_total": 0.55,
                "driver_version": "580.159.03",
                "machine_id": 222,
                "reliability": 0.995,
                "direct_port_count": 32,
                "geolocation": "california_us",
            },
        ],
        max_hourly_rate=0.80,
        min_gpu_ram_mb=48000,
        min_reliability=0.99,
        require_direct_port=True,
        preferred_gpu_keywords=("RTX A6000", "L40S", "A100"),
        preferred_geolocation_regex="california|oregon|texas",
        prefer_isaac_rt=False,
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["machine_id"] == 222


def test_vast_adapter_inline_policy_rejects_offer_below_cuda_floor() -> None:
    selected = _select_offer(
        [
            {
                "id": 1,
                "ask_contract_id": 1,
                "gpu_name": "H100 SXM",
                "gpu_ram_mb": 81_559,
                "dph_total": 1.70,
                "driver_version": "555.58.02",
                "cuda_max_good": 12.5,
                "machine_id": 111,
            },
            {
                "id": 2,
                "ask_contract_id": 2,
                "gpu_name": "H100 NVL",
                "gpu_ram_mb": 94_000,
                "dph_total": 2.00,
                "driver_version": "590.48.01",
                "cuda_max_good": 13.1,
                "machine_id": 222,
            },
        ],
        max_hourly_rate=2.50,
        min_gpu_ram_mb=80_000,
        prefer_isaac_rt=False,
        gpu_selection_policy={
            "policy_id": "reasoner_cuda_floor",
            "allowed_gpu_keywords": ["H100"],
            "minimum_cuda_max_good": 12.8,
        },
    )

    assert selected is not None
    assert selected["ask_contract_id"] == 2
    assert selected["cuda_max_good"] == 13.1


def test_vast_adapter_mocked_blueprint_bundle_run_uploads_and_inspects_zip(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vast_secret = "secret-vast-key"
    ngc_secret = "secret-ngc-key"
    tunnel_token = "secret-tunnel-token"
    vast_key_file = tmp_path / "vast_api_key"
    ngc_key_file = tmp_path / "ngc_api_key"
    vast_key_file.write_text(vast_secret + "\n", encoding="utf-8")
    ngc_key_file.write_text(ngc_secret + "\n", encoding="utf-8")
    vast_key_file.chmod(0o600)
    ngc_key_file.chmod(0o600)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(vast_key_file))
    monkeypatch.setenv("NGC_API_KEY_FILE", str(ngc_key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")

    provider_bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(provider_bundle)
    runtime_output_zip = tmp_path / "vast_provider_runtime_output.zip"
    import zipfile

    with zipfile.ZipFile(runtime_output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "isaac_runtime_result.json",
            json.dumps(
                {
                    "status": "blocked_controller_runtime_unavailable",
                    "blockers": ["real_unitree_g1_controller_policy_stack_not_packaged"],
                    "controller_grade_execution_proven": False,
                    "official_policy_execution_proven": False,
                }
            ),
        )

    created_payloads: list[dict[str, object]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == vast_secret
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 303,
                        "ask_contract_id": 303,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.31,
                        "driver_version": "580.95.05",
                        "num_gpus": 1,
                        "rentable": True,
                        "verified": True,
                    }
                ]
            }
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "PUT" and path == "/asks/303/":
            assert payload is not None
            created_payloads.append(dict(payload))
            assert payload["image"] == DEFAULT_ISAAC_IMAGE
            assert payload["runtype"] == "args"
            assert "onstart" not in payload
            assert "args" not in payload
            assert payload["args_str"].startswith("bash -lc ")
            startup_program = _decoded_compressed_script(payload["args_str"])
            assert "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED" in startup_program
            assert "BLUEPRINT_VAST_WORK_DIR:$WORK_DIR" in startup_program
            assert "/tmp/blueprint_vast_work" in startup_program
            assert "BLUEPRINT_VAST_ARGS_LOG_HOLD_STARTED" in startup_program
            env = payload["env"]
            assert env["BLUEPRINT_EVAL_MANIFEST_URI"].endswith(tunnel_token)
            assert env["BLUEPRINT_WORKER_RUNTIME_MANIFEST_SIGNED_PUT_URL"].endswith(tunnel_token)
            return 200, {"success": True, "new_contract": 888}
        if method == "GET" and path == "/instances/888/":
            return 200, _created_instance_detail("exited", dph_total=0.31)
        if method == "PUT" and path == "/instances/request_logs/888/":
            return 200, {"success": True, "result_url": "https://logs.example/provider"}
        if method == "DELETE" and path == "/instances/888/":
            return 200, {"success": True, "msg": "Instance destroyed successfully"}
        raise AssertionError((method, path))

    fetched_log_tails = {"count": 0}

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/provider"
        fetched_log_tails["count"] += 1
        if fetched_log_tails["count"] == 1:
            return (
                "BLUEPRINT_VAST_ONSTART_STARTED\n"
                "BLUEPRINT_VAST_HEARTBEAT_OK\n"
                "RTX 4090, 580.95.05, 24564 MiB\n"
                "BLUEPRINT_VAST_GPU_SANITY_OK\n"
                "BLUEPRINT_VAST_CUDA_RUNTIME_OK\n"
                "BLUEPRINT_VAST_ISAAC_SMOKE_OK\n"
                "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n"
                "BLUEPRINT_VAST_PROVIDER_BUNDLE_DOWNLOADED\n"
                "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"
                "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:2\n"
            )
        # The request_logs API returns a moving tail.  The terminal slice no
        # longer includes startup/GPU evidence, which must remain cumulative.
        return (
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_ZIP_WRITTEN:512\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
            '{"ok": true, "bytes": 512}\n'
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=provider_bundle,
        provider_bundle_url=f"https://example.invalid/bundle.zip?token={tunnel_token}",
        provider_output_put_url=f"https://example.invalid/output.zip?token={tunnel_token}",
        provider_runtime_output_zip=runtime_output_zip,
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
    )

    assert created_payloads
    assert result["status"] == "blocked"
    assert result["reason"] == "vast_blueprint_video_smoke_blocked"
    assert "mp4_count_below_expected_video_smoke_camera_count" in result["blockers"]
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    assert provider["status"] == "completed"
    assert provider["provider_command_path_remote_proven"] is True
    assert provider["provider_runtime_output_zip_received"] is True
    assert provider["provider_entrypoint_exit_code"] == 2
    assert provider["blueprint_provider_bundle_execution_proven"] is True
    assert provider["video_smoke_proven"] is False
    assert provider["runtime_result_status"] == "blocked_controller_runtime_unavailable"
    assert (
        "real_unitree_g1_controller_policy_stack_not_packaged"
        in provider["runtime_result_blockers"]
    )
    startup = _read_json(tmp_path / "vast_startup_probe_manifest.json")
    assert fetched_log_tails["count"] == 2
    assert "BLUEPRINT_VAST_GPU_SANITY_OK" in startup["container_log_result"][
        "observed_blueprint_marker_lines"
    ]
    gpu = _read_json(tmp_path / "vast_gpu_sanity_report.json")
    assert gpu["status"] == "completed"
    video = _read_json(tmp_path / "vast_video_smoke_result.json")
    assert video["status"] == "blocked"
    assert video["video_smoke_proven"] is False
    assert video["expected_video_count"] == 6
    assert "mp4_count_below_expected_video_smoke_camera_count" in video["blockers"]
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert vast_secret not in persisted
    assert ngc_secret not in persisted
    assert tunnel_token not in persisted


def test_structured_policy_canary_output_does_not_require_video(tmp_path: Path) -> None:
    native_action = [[float(row * 8 + column) for column in range(8)] for row in range(32)]
    receipt = {
        "native_action_shape": [32, 8],
        "wam_prefix_action_shape": [16, 8],
        "executed_prefix_steps": 8,
        "server_identity_sha256": "a" * 64,
        "observation_sha256": "b" * 64,
        "native_action_sha256": "c" * 64,
        "wam_prefix_action_sha256": "d" * 64,
        "executed_prefix_action_sha256": "e" * 64,
        "commanded_next_state_sha256": "f" * 64,
        "receipt_sha256": "1" * 64,
    }
    output_zip = tmp_path / "policy-output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "policy_structured_canary.json",
            json.dumps(
                {
                    "status": "passed",
                    "native_action": native_action,
                    "wam_prefix_action": native_action[:16],
                    "executed_action": native_action[:8],
                    "commanded_next_joint_position": native_action[7][:7],
                    "commanded_next_gripper_position": [native_action[7][7]],
                    "policy_endpoint_evidence": {
                        "identity_verified": True,
                        "request_count": 1,
                        "server_metadata": {
                            "policy_id": "model/policy",
                            "model_revision": "2" * 40,
                        },
                    },
                    "policy_request_receipt": receipt,
                }
            ),
        )

    summary = vpa._inspect_structured_policy_canary_output(output_zip)
    runtime_result = {
        "status": "completed",
        "runtime": "policy_structured_canary",
        "structured_policy_canary_passed": True,
        "learned_wam_model_ran": False,
        "action_conditioned_video_rollout_generated": False,
        "native_action_shape": [32, 8],
        "wam_prefix_action_shape": [16, 8],
        "executed_prefix_steps": 8,
        "commanded_state_advance_proven": True,
    }

    assert summary["status"] == "passed"
    assert summary["native_action_sha256"] == "c" * 64
    assert vpa._structured_policy_canary_runtime_passed(runtime_result, summary) is True
    assert vpa._provider_expected_video_count("wam") > 0
    assert (
        vpa._provider_expected_video_count_for_result("wam", structured_policy_canary_passed=True)
        == 0
    )

    runtime_result["learned_wam_model_ran"] = True
    assert vpa._structured_policy_canary_runtime_passed(runtime_result, summary) is False


def test_vast_adapter_unitree_groot_bundle_completes_without_video_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vast_secret = _configure_live_gates(tmp_path, monkeypatch)
    docker_username = "nijelhunt"
    docker_pat = "secret-docker-pat"
    username_file = tmp_path / "docker_username"
    pat_file = tmp_path / "docker_pat"
    _write_secret(username_file, docker_username)
    _write_secret(pat_file, docker_pat)
    monkeypatch.setenv(vpa.DOCKER_USERNAME_FILE_ENV, str(username_file))
    monkeypatch.setenv(vpa.DOCKER_PAT_FILE_ENV, str(pat_file))
    provider_bundle = tmp_path / "unitree_groot_n17_sonic_provider_bundle.zip"
    _write_valid_unitree_groot_n17_sonic_provider_bundle(provider_bundle)
    runtime_output_zip = tmp_path / "vast_provider_runtime_output.zip"
    with zipfile.ZipFile(runtime_output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "unitree_groot_n17_sonic_policy_provider_output.json",
            json.dumps(
                {
                    "schema_version": "unitree_groot_n17_sonic_policy_provider_output.v1",
                    "status": "completed",
                    "canary_only": True,
                    "unitree_groot_n17_sonic_model_executed": False,
                    "unitree_groot_n17_sonic_policy_action_command_ran": False,
                    "policy_action_model_command_ran": False,
                    "action": None,
                    "blockers": [],
                }
            ),
        )

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == vast_secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 424,
                        "ask_contract_id": 424,
                        "gpu_name": "RTX 3090",
                        "gpu_ram_mb": 24576,
                        "dph_total": 0.13,
                        "driver_version": "580.159.03",
                        "machine_id": 4242,
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/424/":
            payload = kwargs["payload"]
            assert payload["image"] == (
                "docker.io/nijelhunt/blueprint-vast-unitree-groot-sonic:20260624-pydeps-vast1"
            )
            assert payload["runtype"] == "ssh_direct"
            assert payload["image_login"].startswith("-u nijelhunt -p ")
            return 200, {"new_contract": 4241}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/4241/":
            return 200, _created_instance_detail(dph_total=0.13)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/4241/":
            return 200, {"success": True, "result_url": "https://logs.example/unitree"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "NVIDIA GeForce RTX 3090, 580.159.03, 24576 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_DOWNLOADED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:0\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "unitree-live",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        public_image="docker.io/nijelhunt/blueprint-vast-unitree-groot-sonic:20260624-pydeps-vast1",
        provider_bundle=provider_bundle,
        provider_bundle_url="https://example.invalid/unitree.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        provider_runtime_output_zip=runtime_output_zip,
        enable_blueprint_bundle=True,
        provider_bundle_kind="unitree_groot_n17_sonic",
        ngc_image_login_mode="auto",
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )

    assert result["status"] == "completed"
    assert result["reason"] == "vast_startup_probe_completed"
    provider = _read_json(tmp_path / "unitree-live" / "vast_provider_command_result.json")
    assert provider["status"] == "completed"
    assert provider["blueprint_provider_bundle_execution_proven"] is True
    assert provider["video_smoke_expected_video_count"] == 0
    video = _read_json(tmp_path / "unitree-live" / "vast_video_smoke_result.json")
    assert video["status"] == "not_required"
    assert video["expected_video_count"] == 0
    persisted = "\n".join(
        path.read_text(encoding="utf-8") for path in (tmp_path / "unitree-live").glob("*.json")
    )
    assert vast_secret not in persisted
    assert docker_pat not in persisted


def test_vast_adapter_infers_provider_start_when_log_tail_drops_early_markers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vast_secret = "secret-vast-key"
    tunnel_token = "secret-tunnel-token"
    vast_key_file = tmp_path / "vast_api_key"
    vast_key_file.write_text(vast_secret + "\n", encoding="utf-8")
    vast_key_file.chmod(0o600)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(vast_key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")

    provider_bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(provider_bundle)
    runtime_output_zip = tmp_path / "vast_provider_runtime_output.zip"
    import zipfile

    with zipfile.ZipFile(runtime_output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "isaac_runtime_phase_log.jsonl",
            '{"phase":"runner_referencing_official_g1","status":"running"}\n',
        )

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == vast_secret
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 404,
                        "ask_contract_id": 404,
                        "gpu_name": "RTX 3090",
                        "dph_total": 0.20,
                        "driver_version": "580.159.03",
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "PUT" and path == "/asks/404/":
            return 200, {"success": True, "new_contract": 889}
        if method == "GET" and path == "/instances/889/":
            return 200, _created_instance_detail("exited", dph_total=0.2)
        if method == "PUT" and path == "/instances/request_logs/889/":
            return 200, {"success": True, "result_url": "https://logs.example/tail"}
        if method == "DELETE" and path == "/instances/889/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/tail"
        return (
            "BLUEPRINT_VAST_ONSTART_STARTED\n"
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 3090, 580.159.03, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:139\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_ZIP_WRITTEN:294\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        )

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        public_image=DEFAULT_ISAAC_IMAGE,
        provider_bundle=provider_bundle,
        provider_bundle_url=f"https://example.invalid/bundle.zip?token={tunnel_token}",
        provider_output_put_url=f"https://example.invalid/output.zip?token={tunnel_token}",
        provider_runtime_output_zip=runtime_output_zip,
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
    )

    assert result["status"] == "blocked"
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    assert provider["provider_bundle_started"] is True
    assert provider["provider_bundle_downloaded"] is True
    assert provider["provider_entrypoint_started"] is True
    assert provider["provider_entrypoint_exit_code"] == 139
    assert "provider_runtime_result_missing_from_output_zip" in provider["blockers"]
    assert "provider_bundle_start_marker_missing" not in provider["blockers"]
    assert "provider_bundle_download_marker_missing" not in provider["blockers"]
    assert "provider_entrypoint_start_marker_missing" not in provider["blockers"]


def test_vast_adapter_records_machine_avoidlist_on_heartbeat_blocker(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vast_secret = "secret-vast-key"
    vast_key_file = tmp_path / "vast_api_key"
    vast_key_file.write_text(vast_secret + "\n", encoding="utf-8")
    vast_key_file.chmod(0o600)
    monkeypatch.setenv(VAST_API_KEY_FILE_ENV, str(vast_key_file))
    monkeypatch.setenv(VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(VAST_INSTANCE_LAUNCH_GATE_ENV, "true")

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == vast_secret
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 505,
                        "ask_contract_id": 505,
                        "gpu_name": "RTX 3090",
                        "dph_total": 0.20,
                        "driver_version": "580.159.03",
                        "machine_id": 909,
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "PUT" and path == "/asks/505/":
            return 200, {"success": True, "new_contract": 990}
        if method == "GET" and path == "/instances/990/":
            return 200, _created_instance_detail(dph_total=0.2)
        if method == "PUT" and path == "/instances/request_logs/990/":
            return 200, {"success": True, "result_url": "https://logs.example/heartbeat-blocked"}
        if method == "DELETE" and path == "/instances/990/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        assert url == "https://logs.example/heartbeat-blocked"
        return "BLUEPRINT_VAST_ONSTART_STARTED\nBLUEPRINT_VAST_HEARTBEAT_BLOCKED:7\n"

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._fetch_text", fake_fetch_text)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        machine_avoidlist_path=tmp_path / "vast_machine_avoidlist.json",
    )

    assert result["status"] == "failed"
    assert result["continuing_spend_from_this_run"] is False
    assert result["provider_attempt_classification"]["classification"] == (
        "pre_execution_provider_null"
    )
    assert result["provider_attempt_classification"]["scientific_attempt_consumed"] is False
    assert result["provider_attempt_classification"]["automatic_requeue_authorized"] is False
    avoidlist = _read_json(tmp_path / "vast_machine_avoidlist.json")
    assert avoidlist["machine_ids"] == [909]
    assert avoidlist["entries"][0]["instance_id"] == 990
    assert avoidlist["entries"][0]["reason"] == (
        "vast_startup_control_plane_did_not_reach_onstart_heartbeat"
    )
    assert avoidlist["entries"][0]["retry_policy"] == (
        "exclude_persistently_across_sibling_jobs_until_manual_review"
    )
    offer = _read_json(tmp_path / "vast_offer_selection_manifest.json")
    assert offer["selected_offer"]["machine_id"] == 909


def test_vast_adapter_heartbeat_no_progress_has_startup_specific_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_WAM_NO_PROGRESS_SECONDS_ENV, "1200")
    monkeypatch.setenv(vpa.VAST_HEARTBEAT_NO_PROGRESS_SECONDS_ENV, "2")
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 606,
                        "ask_contract_id": 606,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                        "machine_id": 6060,
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/606/":
            return 200, {"success": True, "new_contract": 6061}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/6061/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/6061/":
            return 200, {"success": True, "result_url": "https://logs.example/empty-startup"}
        if kwargs["method"] == "DELETE" and kwargs["path"] == "/instances/6061/":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: "")

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "empty-heartbeat",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=1200,
        session_max_live_minutes=None,
    )

    assert result["status"] == "failed"
    assert result["blockers"] == ["vast_heartbeat_no_log_progress_timeout"]
    assert result["continuing_spend_from_this_run"] is False
    startup = _read_json(tmp_path / "empty-heartbeat" / "vast_startup_probe_manifest.json")
    assert startup["status"] == "blocked"
    assert startup["blockers"][0] == "vast_heartbeat_no_log_progress_timeout"
    log_result = startup["container_log_result"]
    assert log_result["break_reason"] == "no_log_progress_timeout"
    assert log_result["no_progress_timeout_seconds"] == 2
    avoidlist = _read_json(tmp_path / "vast_machine_avoidlist.json")
    assert avoidlist["machine_ids"] == [6060]
    assert result["machine_avoidlist_path"] == str(tmp_path / "vast_machine_avoidlist.json")


def test_vast_adapter_accepts_downstream_markers_when_heartbeat_url_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    bundle = tmp_path / "unitree_groot_n17_sonic_bundle.zip"
    _write_valid_unitree_groot_n17_sonic_provider_bundle(bundle)
    output_zip = tmp_path / "provider-output.zip"
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "unitree_groot_n17_sonic_wam_persistent_session_output.json",
            json.dumps(
                {
                    "schema_version": "unitree_groot_n17_sonic_wam_persistent_session_output.v1",
                    "status": "completed",
                    "blockers": [],
                    "persistent_provider_session_used": True,
                    "provider_instance_reused_for_policy_and_wam_loop": True,
                }
            ),
        )

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 707,
                        "ask_contract_id": 707,
                        "gpu_name": "RTX A6000",
                        "gpu_ram_mb": 49140,
                        "compute_cap": 860,
                        "dph_total": 0.42,
                        # A driver below the Isaac ceiling: this test covers
                        # heartbeat-URL failure, not offer admission, and 595.x
                        # is now rejected before selection (attempt 069).
                        "driver_version": "580.159.03",
                        "machine_id": 7070,
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/707/":
            return 200, {"new_contract": 7071}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/7071/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/7071/":
            return 200, {"success": True, "result_url": "https://logs.example/downstream"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_ONSTART_STARTED\n"
            "BLUEPRINT_VAST_HEARTBEAT_BLOCKED:6\n"
            "NVIDIA RTX A6000, 595.71.05, 49140 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_DOWNLOADED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:0\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "downstream-after-heartbeat",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle_kind="unitree_groot_n17_sonic",
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/groot.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        provider_runtime_output_zip=output_zip,
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        session_max_live_minutes=None,
    )

    assert result["status"] == "completed"
    assert "vast_heartbeat_output_missing_success_marker" not in result["blockers"]
    startup = _read_json(
        tmp_path / "downstream-after-heartbeat" / "vast_startup_probe_manifest.json"
    )
    assert startup["status"] == "completed"
    assert startup["heartbeat_completed"] is False
    assert startup["startup_probe_proof_source"] == "downstream_provider_marker"
    assert startup["warnings"] == ["vast_heartbeat_url_failed_but_downstream_provider_marker_seen"]


def test_vast_adapter_records_machine_avoidlist_on_probe_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda _: None)

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 506,
                        "ask_contract_id": 506,
                        "gpu_name": "RTX 3090",
                        "dph_total": 0.20,
                        "driver_version": "580.159.03",
                        "machine_id": 910,
                        "num_gpus": 1,
                        "rentable": True,
                    }
                ]
            }
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "PUT" and path == "/asks/506/":
            return 200, {"success": True, "new_contract": 991}
        if method == "GET" and path == "/instances/991/":
            return 200, _created_instance_detail(dph_total=0.2)
        if method == "PUT" and path == "/instances/request_logs/991/":
            raise KeyboardInterrupt("simulated_request_log_interrupt")
        if method == "DELETE" and path == "/instances/991/":
            return 200, {"success": True}
        raise AssertionError((method, path))

    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        machine_avoidlist_path=tmp_path / "vast_machine_avoidlist.json",
    )

    assert result["status"] == "blocked"
    assert result["reason"] == "vast_probe_interrupted"
    assert result["continuing_spend_from_this_run"] is False
    avoidlist = _read_json(tmp_path / "vast_machine_avoidlist.json")
    assert avoidlist["machine_ids"] == [910]
    assert avoidlist["entries"][0]["instance_id"] == 991
    assert avoidlist["entries"][0]["blockers"] == ["vast_probe_interrupted_before_completion"]


def test_vast_adapter_private_helper_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vpa._number(True) is None
    assert vpa._number("1.25") == 1.25
    assert vpa._number("nope") is None
    assert vpa._version_tuple("") is None
    assert vpa._version_tuple("driver unknown") is None
    assert vpa._version_tuple("580.1") == (580, 1, 0)
    assert vpa._driver_sort_rank({"isaac_driver_support_status": "new"}) == 3
    assert vpa._driver_newer_branch_sort_rank({"driver_version": ""}) == 4
    assert vpa._driver_newer_branch_sort_rank({"driver_version": "570.158.1"}) == 1
    assert vpa._driver_newer_branch_sort_rank({"driver_version": "576.0.0"}) == 2
    assert vpa._driver_newer_branch_sort_rank({"driver_version": "565.0.0"}) == 3
    assert vpa._string_list("one") == ["one"]
    assert vpa._string_list(b"raw") == []

    redacted = vpa._redact_runtime_value(
        {"API_KEY": "secret", "items": ("secret", "public", "visible")},
        ["secret"],
    )
    assert redacted == {
        "API_KEY": vpa.REDACTED_SECRET_FIELD,
        "items": [vpa.REDACTED_SECRET, "public", "visible"],
    }
    assert vpa._redact_runtime_value(("API_KEY", "secret"), []) == [
        "API_KEY",
        vpa.REDACTED_SECRET_FIELD,
    ]
    assert vpa._redact_runtime_value(["secret", "public"], ["secret"]) == [
        vpa.REDACTED_SECRET,
        "public",
    ]
    assert vpa._redact_runtime_value(
        {"extra_env": [["HF_TOKEN", "hf_raw_value"], ["VISIBLE", "ok"]]},
        [],
    ) == {
        "extra_env": [["HF_TOKEN", vpa.REDACTED_SECRET_FIELD], ["VISIBLE", "ok"]],
    }
    assert vpa._redact_runtime_value(
        {"last_instance_payload": {"jupyter_token": "raw-vast-token", "label": "ok"}},
        [],
    ) == {
        "last_instance_payload": {
            "jupyter_token": vpa.REDACTED_SECRET_FIELD,
            "label": "ok",
        }
    }

    assert vpa._offers_from_response({"offers": {"id": 11}}) == [{"id": 11}]
    assert vpa._offers_from_response({"offers": {"a": {"id": 12}, "bad": []}}) == [{"id": 12}]
    assert vpa._offers_from_response({"response": [{"id": 13}, "bad"]}) == [{"id": 13}]
    assert vpa._offers_from_response({}) == []
    assert vpa._offer_id({"ask_contract_id": 0, "id": "42"}) == 42
    assert vpa._offer_id({"id": "bad"}) is None
    assert vpa._offer_hourly_rate({"pricing": {"machine": {"discountTotalHour": "0.33"}}}) == 0.33
    assert vpa._offer_hourly_rate({}) is None

    avoidlist = tmp_path / "avoidlist.json"
    avoidlist.write_text("{bad json", encoding="utf-8")
    assert vpa._load_machine_avoidlist(avoidlist)["status"] == "blocked_parse_failed"
    avoidlist.write_text("[]", encoding="utf-8")
    assert vpa._load_machine_avoidlist(avoidlist)["status"] == "blocked_invalid_shape"
    avoidlist.write_text(
        json.dumps({"machine_ids": ["5"], "entries": [{"machine_id": "6"}]}),
        encoding="utf-8",
    )
    assert vpa._avoidlist_machine_ids(avoidlist) == {5, 6}
    assert (
        vpa._select_offer(
            [
                {"id": None, "gpu_name": "RTX 4090", "dph_total": 0.1},
                {"id": 2, "gpu_name": "RTX 4090", "dph_total": 2.0},
                {"id": 3, "gpu_name": "H100", "dph_total": 0.1},
            ],
            max_hourly_rate=0.5,
        )
        is None
    )

    env_string = vpa._make_env_string({"A": "one two", "": "skip", "B": "ok"})
    assert "-e" in env_string
    assert "'A=one two'" in env_string
    with pytest.raises(ValueError, match="unsupported_vast_launch_mode"):
        vpa._resolve_launch_mode(requested="bad", enable_isaac_smoke=False)
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            provider_bundle_kind="bad",
        )
    assert vpa._resolve_launch_mode(requested="auto", enable_isaac_smoke=False) == "ssh_direct"
    assert (
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="wam",
        )
        == "ssh_direct"
    )
    assert (
        vpa._resolve_launch_mode(requested="jupyter_direct", enable_isaac_smoke=True)
        == "jupyter_direct"
    )
    assert vpa._resolve_disk_gb(requested=42, enable_isaac_smoke=True) == 42

    with pytest.raises(ValueError, match="unsupported_ngc_image_login_mode"):
        vpa._resolve_image_login(image="nvcr.io/private/image:1", ngc_key="", mode="bad")
    assert (
        vpa._resolve_image_login(
            image="ubuntu:22.04",
            ngc_key="secret-ngc",
            mode="always",
        )[1]["reason"]
        == "non_ngc_image"
    )
    login, summary = vpa._resolve_image_login(
        image="docker.io/nijelhunt/blueprint-unitree-unifolm:20260622-cu124-sdpa3",
        ngc_key="",
        docker_username="nijelhunt",
        docker_pat="secret-docker-pat",
        mode="auto",
    )
    assert login == "-u nijelhunt -p secret-docker-pat docker.io"
    assert summary["reason"] == "docker_hub_image_login_supplied"
    assert summary["image_login_supplied"] is True
    assert summary["docker_secret_file_present"] is True
    public_login, public_summary = vpa._resolve_image_login(
        image="docker.io/nijelhunt/blueprint-unitree-unifolm:20260622-cu124-sdpa3",
        ngc_key="",
        docker_username="nijelhunt",
        docker_pat="secret-docker-pat",
        mode="never",
    )
    assert public_login is None
    assert public_summary["reason"] == "docker_hub_image_login_disabled"
    assert public_summary["image_login_supplied"] is False
    missing_login, missing_summary = vpa._resolve_image_login(
        image="docker.io/nijelhunt/blueprint-unitree-unifolm:20260622-cu124-sdpa3",
        ngc_key="",
        docker_username="nijelhunt",
        docker_pat="",
        mode="auto",
    )
    assert missing_login is None
    assert missing_summary["reason"] == "docker_pat_missing"
    assert (
        vpa._resolve_image_login(
            image="nvidia/cuda:12.4.1-runtime-ubuntu22.04",
            ngc_key="",
            docker_username="nijelhunt",
            docker_pat="secret-docker-pat",
            mode="auto",
        )[1]["reason"]
        == "non_ngc_image"
    )
    assert (
        vpa._resolve_image_login(
            image="nvcr.io/private/image:1",
            ngc_key="",
            mode="always",
        )[1]["reason"]
        == "ngc_key_missing"
    )
    assert (
        vpa._resolve_image_login(
            image="nvcr.io/private/image:1",
            ngc_key="secret-ngc",
            mode="never",
        )[1]["reason"]
        == "ngc_image_login_disabled"
    )
    login, summary = vpa._resolve_image_login(
        image="nvcr.io/private/image:1",
        ngc_key="secret-ngc",
        mode="always",
    )
    assert login is not None
    assert login == "-u $oauthtoken -p secret-ngc nvcr.io"
    assert "'$oauthtoken'" not in login
    assert summary["image_login_supplied"] is True

    payload = vpa._create_payload(
        image="image",
        label="label",
        launch_mode="jupyter_direct",
        probe_script="echo hi",
        disk_gb=12,
        env={"A": "B"},
        image_login="login",
    )
    assert payload["use_jupyter_lab"] is True
    assert payload["jupyter_dir"] == "/workspace"
    assert payload["image_login"] == "login"
    summary = vpa._create_request_summary(
        payload,
        secret_values=["login", "secret-docker-pat", "secret-ngc"],
    )
    assert summary["image_login_supplied"] is True
    assert summary["raw_payload_redacted"]["image_login"] == vpa.REDACTED_SECRET_FIELD
    template_payload = vpa._create_payload(
        image=None,
        label="label",
        launch_mode="args",
        probe_script="echo hi",
        disk_gb=12,
        template_hash_id="template-hash",
    )
    assert "image" not in template_payload
    assert template_payload["template_hash_id"] == "template-hash"
    assert vpa._instance_id_from_create_response({"instance": {"id": "99"}}) == 99
    assert vpa._instance_id_from_create_response({}) is None
    assert vpa._instance_status({"status": "queued"}) == "queued"
    assert vpa._instance_status({"instances": {"cur_state": "loading"}}) == "loading"
    assert vpa._instance_list_rows({"instances": {"a": {"id": 1}, "bad": []}}) == [{"id": 1}]
    assert vpa._instance_list_rows({"instances": {"id": 2, "status": "running"}}) == [
        {"id": 2, "status": "running"}
    ]
    assert vpa._instance_list_rows({"results": [{"id": 3}, "bad"]}) == [{"id": 3}]
    assert vpa._instance_list_rows({"data": {"a": {"id": 4}, "bad": []}}) == [{"id": 4}]
    assert vpa._instance_list_rows({"actual_status": "running", "id": 5}) == [
        {"actual_status": "running", "id": 5}
    ]
    assert vpa._instance_list_rows({"unrelated": True}) == []

    secret_dir = tmp_path / "secret-dir"
    secret_dir.mkdir()
    old_env = vpa.os.environ.get(VAST_API_KEY_FILE_ENV)
    try:
        vpa.os.environ[VAST_API_KEY_FILE_ENV] = str(secret_dir)
        key, status = vpa._read_secret_file(VAST_API_KEY_FILE_ENV, str(secret_dir))
    finally:
        if old_env is None:
            vpa.os.environ.pop(VAST_API_KEY_FILE_ENV, None)
        else:
            vpa.os.environ[VAST_API_KEY_FILE_ENV] = old_env
    assert key == ""
    assert status["read_error"] == "IsADirectoryError"

    secret_file = tmp_path / "unreadable-secret"
    secret_file.write_text("secret", encoding="utf-8")
    original_read_text = Path.read_text

    def fake_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == secret_file:
            raise OSError("cannot read")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    old_env = vpa.os.environ.get(VAST_API_KEY_FILE_ENV)
    try:
        vpa.os.environ[VAST_API_KEY_FILE_ENV] = str(secret_file)
        key, status = vpa._read_secret_file(VAST_API_KEY_FILE_ENV, str(secret_file))
    finally:
        if old_env is None:
            vpa.os.environ.pop(VAST_API_KEY_FILE_ENV, None)
        else:
            vpa.os.environ[VAST_API_KEY_FILE_ENV] = old_env
    assert key == ""
    assert status["read_error"] == "OSError"

    assert vpa._attempt_runtime_seconds({"runtime_seconds_observed_by_adapter": -5}) == 0.0
    assert (
        vpa._attempt_runtime_seconds({"estimated_cost_usd": 0.5, "selected_hourly_rate_usd": 1.0})
        == 1800.0
    )
    assert vpa._attempt_runtime_seconds({}) == 0.0
    assert vpa._attempt_estimated_cost({"estimated_cost_usd": -1}) == 0.0
    assert vpa._attempt_estimated_cost({}) == 0.0

    guard_dir = tmp_path / "guard"
    guard_dir.mkdir()
    budget = guard_dir / "budget.json"
    budget.write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "actual_live_runtime_seconds_observed_by_adapter": 120,
                        "estimated_cost_usd": 0.3,
                    },
                    {
                        "estimated_cost_usd_using_observed_rate": 0.4,
                        "observed_hourly_rate_usd": 1.2,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    guard = vpa._session_budget_guard(
        job_dir=guard_dir,
        generated_at="2026-06-20T00:00:00Z",
        budget_path=budget,
        session_max_live_minutes=2,
        requested_max_live_minutes=3,
        target_spend_usd=0.5,
        hard_cap_usd=1.0,
        max_hourly_rate=0.5,
    )
    assert guard["status"] == "blocked"
    assert "session_live_runtime_limit_exhausted" in guard["blockers"]
    assert "session_estimated_spend_target_already_exceeded" in guard["warnings"]
    budget.write_text("{bad json", encoding="utf-8")
    parse_guard = vpa._session_budget_guard(
        job_dir=guard_dir,
        generated_at="2026-06-20T00:00:00Z",
        budget_path=budget,
        session_max_live_minutes=None,
        requested_max_live_minutes=1,
        target_spend_usd=10.0,
        hard_cap_usd=10.0,
        max_hourly_rate=0.1,
    )
    assert "session_budget_ledger_parse_failed" in parse_guard["blockers"]
    budget.write_text(
        json.dumps({"attempts": [{"estimated_cost_usd": 0.2}]}),
        encoding="utf-8",
    )
    projected_spend_guard = vpa._session_budget_guard(
        job_dir=guard_dir,
        generated_at="2026-06-20T00:00:00Z",
        budget_path=budget,
        session_max_live_minutes=None,
        requested_max_live_minutes=60,
        target_spend_usd=10.0,
        hard_cap_usd=0.3,
        max_hourly_rate=0.2,
    )
    assert "requested_max_spend_would_exceed_hard_cap" in projected_spend_guard["blockers"]


def test_vast_adapter_public_dns_socket_and_url_probe_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vpa._provider_url_public_blocker("ftp://example.com/file", "bundle") == (
        "bundle_url_scheme_not_http"
    )
    assert vpa._provider_url_public_blocker("https:///missing-host", "bundle") == (
        "bundle_url_host_missing"
    )
    assert vpa._provider_url_public_blocker("https://10.0.0.1/file", "bundle") == (
        "bundle_url_not_publicly_reachable"
    )
    assert vpa._provider_url_public_blocker("https://8.8.8.8/file", "bundle") is None
    assert vpa._provider_url_public_blocker("https://example.com/file", "bundle") is None

    monkeypatch.setattr(vpa.shutil, "which", lambda name: None if name == "dig" else name)
    assert vpa._resolve_public_dns_a_records("example.com") == []

    monkeypatch.setattr(vpa.shutil, "which", lambda name: "/usr/bin/dig")
    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("dig failed")),
    )
    assert vpa._resolve_public_dns_a_records("example.com") == []

    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="not-an-ip\n::1\n127.0.0.1\n10.0.0.2\n8.8.8.8\n8.8.8.8\n",
            stderr="",
        ),
    )
    assert vpa._resolve_public_dns_a_records("example.com") == ["8.8.8.8"]

    class HeaderSocket:
        def __init__(self, chunks: list[bytes]) -> None:
            self.chunks = chunks
            self.sent = b""
            self.closed = False

        def recv(self, _size: int) -> bytes:
            return self.chunks.pop(0) if self.chunks else b""

        def settimeout(self, _timeout: int) -> None:
            return None

        def sendall(self, data: bytes) -> None:
            self.sent += data

        def close(self) -> None:
            self.closed = True

    status_code, headers = vpa._read_http_headers_from_socket(
        HeaderSocket(
            [
                b"HTTP/1.1 204 No Content\r\nContent-Length: 12\r\n",
                b"Content-Type: application/zip\r\nIgnored\r\n\r\nbody",
            ]
        )
    )
    assert status_code == 204
    assert headers["Content-Length"] == "12"
    assert vpa._read_http_headers_from_socket(HeaderSocket([b""])) == (None, {})
    bad_status, _bad_headers = vpa._read_http_headers_from_socket(
        HeaderSocket([b"HTTP/1.1 OK\r\nX-Test: yes\r\n\r\n"])
    )
    assert bad_status is None

    assert vpa._head_with_public_dns_fallback("ftp://example.com/file")["status"] == "blocked"
    time_values = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(vpa.time, "time", lambda: next(time_values))
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vpa, "_resolve_public_dns_a_records", lambda *_, **__: [])
    no_dns = vpa._head_with_public_dns_fallback(
        "https://example.com/runtime.zip", timeout_seconds=0
    )
    assert no_dns["blockers"] == ["provider_bundle_fetch_url_public_dns_fallback_failed"]

    monkeypatch.setattr(vpa, "_resolve_public_dns_a_records", lambda *_, **__: ["8.8.8.8"])
    monkeypatch.setattr(vpa.time, "time", lambda: 10.0)

    raw_sock = HeaderSocket([])
    wrapped_sock = HeaderSocket(
        [b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nContent-Type: text/plain\r\n\r\nbody"]
    )

    class FakeContext:
        def wrap_socket(self, sock: HeaderSocket, *, server_hostname: str) -> HeaderSocket:
            assert sock is raw_sock
            assert server_hostname == "example.com"
            return wrapped_sock

    monkeypatch.setattr(vpa.socket, "create_connection", lambda *_, **__: raw_sock)
    monkeypatch.setattr(vpa.ssl, "create_default_context", lambda: FakeContext())
    head = vpa._head_with_public_dns_fallback(
        "https://example.com/runtime.zip?token=secret",
        timeout_seconds=1,
    )
    assert head["status"] == "passed"
    assert head["http_status_code"] == 200
    assert head["content_length"] == 4
    assert wrapped_sock.closed is True

    http_sock = HeaderSocket([b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n"])
    monkeypatch.setattr(vpa.socket, "create_connection", lambda *_, **__: http_sock)
    http_head = vpa._head_with_public_dns_fallback(
        "http://example.com/runtime.zip", timeout_seconds=1
    )
    assert http_head["http_status_code"] == 201
    assert http_sock.closed is True

    raw_error_sock = HeaderSocket([])

    class FailingContext:
        def wrap_socket(self, sock: HeaderSocket, *, server_hostname: str) -> HeaderSocket:
            raise OSError("tls failed")

    monkeypatch.setattr(vpa.socket, "create_connection", lambda *_, **__: raw_error_sock)
    monkeypatch.setattr(vpa.ssl, "create_default_context", lambda: FailingContext())
    failed = vpa._head_with_public_dns_fallback(
        "https://example.com/runtime.zip", timeout_seconds=1
    )
    assert failed["status"] == "blocked"
    assert failed["connection_errors"][0]["error_type"] == "OSError"
    assert raw_error_sock.closed is True


def test_vast_adapter_template_discovery_and_preservation_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpa, "_api_json", lambda **_: (200, {"templates": {"bad": True}}))
    missing_list = vpa._discover_vast_templates(
        job_dir=tmp_path / "templates-missing-list",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert missing_list["blockers"] == ["vast_template_response_missing_templates_list"]

    def raise_http_error(**_kwargs):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError("https://vast.invalid", 500, "bad", {}, BytesIO(b"bad"))

    monkeypatch.setattr(vpa, "_api_json", raise_http_error)
    http_error = vpa._discover_vast_templates(
        job_dir=tmp_path / "templates-http-error",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert http_error["blockers"] == ["vast_template_search_http_error:500"]

    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (_ for _ in ()).throw(RuntimeError("template api failed")),
    )
    generic_error = vpa._discover_vast_templates(
        job_dir=tmp_path / "templates-generic-error",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert generic_error["blockers"] == ["vast_template_search_failed:RuntimeError"]

    job_dir = tmp_path / "preserve"
    job_dir.mkdir()
    artifact = job_dir / "vast_startup_probe_manifest.json"
    artifact.write_text('{"status":"old"}', encoding="utf-8")
    slug = vpa._attempt_preservation_slug("2026-06-20T00:00:00Z")
    (job_dir / f"attempt_preserved_{slug}").mkdir()

    def fail_copy(*_args: object, **_kwargs: object) -> None:
        raise OSError("copy failed")

    monkeypatch.setattr(vpa.shutil, "copy2", fail_copy)
    preserved = vpa._preserve_existing_live_attempt_artifacts(
        job_dir=job_dir,
        generated_at="2026-06-20T00:00:00Z",
        reason="unit-test",
        artifact_names=["vast_startup_probe_manifest.json"],
    )
    assert preserved is not None
    assert preserved["status"] == "blocked_copy_errors"
    assert preserved["preserve_dir"].endswith("_2")
    assert preserved["copy_errors"][0]["error_type"] == "OSError"

    budget = tmp_path / "bad-session-budget.json"
    budget.write_text("{bad json", encoding="utf-8")
    summary = vpa._append_session_budget_attempt(
        budget_path=budget,
        job_dir=tmp_path / "job",
        generated_at="2026-06-20T00:00:00Z",
        ledger={
            "vast_instance_ids": [1],
            "selected_hourly_rate_usd": 0.2,
            "actual_live_runtime_seconds_observed_by_adapter": 30,
            "estimated_cost_usd": 0.002,
            "continuing_spend_from_this_run": False,
        },
        selected_offer={"gpu_name": "RTX 4090", "machine_id": 7, "ask_contract_id": 9},
        result_status="blocked",
        result_reason="unit-test",
        blockers=["blocked"],
    )
    assert summary["status"] == "completed_after_parse_reset"
    assert summary["parse_error_recovered"].startswith("JSONDecodeError:")


def test_vast_adapter_blueprint_preflight_branch_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._blueprint_bundle_preflight(
            job_dir=tmp_path / "bad-kind",
            generated_at="2026-06-20T00:00:00Z",
            enable_blueprint_bundle=True,
            enable_isaac_smoke=False,
            provider_bundle_kind="bad",
            bundle_path=None,
            provider_bundle_url=None,
            provider_output_put_url=None,
        )

    wam_bundle = tmp_path / "wam-incomplete.zip"
    with zipfile.ZipFile(wam_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("provider_runtime/run_wam_provider_runtime.sh", "echo no fallback")
        archive.writestr("provider_runtime/wam_provider_runtime_runner.py", "print('no contract')")
        archive.writestr("provider_runtime/wam_provider_runtime_manifest.json", "{}")
        archive.writestr("provider_runtime/wam_rollout_input_manifest.json", "{}")
        archive.writestr("provider_runtime/oscar_input/first_frame.png", b"png")
        archive.writestr(
            "provider_runtime/oscar_input/blueprint_proxy_skeleton_conditioning.mp4",
            b"mp4",
        )
    wam_preflight = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "wam-preflight",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=wam_bundle,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_entrypoint_missing_runtime_result_crash_fallback" in wam_preflight["blockers"]
    assert "provider_runner_missing_wam_runtime_contract" in wam_preflight["blockers"]

    missing_bundle = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "missing-bundle",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=tmp_path / "missing.zip",
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_missing" in missing_bundle["blockers"]

    not_zip = tmp_path / "not-a-bundle.zip"
    not_zip.write_text("not a zip", encoding="utf-8")
    zip_failed = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "zip-failed",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=not_zip,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_zip_inspection_failed:BadZipFile" in zip_failed["blockers"]

    incomplete_zip = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("provider_runtime/run_wam_provider_runtime.sh", "echo hi")
    incomplete = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "incomplete",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=incomplete_zip,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_required_entries_missing" in incomplete["blockers"]

    powered_zip = tmp_path / "powered-wam.zip"
    powered_rows = [
        {"initial_observation_relative_path": f"images/session-{index:02d}/window.png"}
        for index in range(51)
    ]
    with zipfile.ZipFile(powered_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_wam_provider_runtime.sh",
            "write_missing_result\nwam_runner_process_exited_without_runtime_result\n"
            "blocked_wam_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/wam_provider_runtime_runner.py",
            "wam_runtime_result.json\nCosmos3-Nano\naction_conditioned_video_rollout_generated\n",
        )
        archive.writestr("provider_runtime/wam_provider_runtime_manifest.json", "{}")
        archive.writestr("provider_runtime/wam_rollout_input_manifest.json", "{}")
        archive.writestr(
            "provider_runtime/cosmos3_powered_droid/packet.json",
            json.dumps(
                {
                    "schema_version": "policy_ranking_powered_droid_provider_packet.v1",
                    "rows": powered_rows,
                }
            ),
        )
        for row in powered_rows:
            archive.writestr(
                "provider_runtime/cosmos3_powered_droid/"
                + row["initial_observation_relative_path"],
                b"png",
            )
        for name in ("canary_manifest.json", "initial_observation.png", "action_streams.json"):
            archive.writestr(
                "provider_runtime/cosmos3_powered_droid/official_canary/" + name,
                b"{}" if name.endswith(".json") else b"png",
            )
    powered = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "powered",
        generated_at="2026-07-29T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=powered_zip,
        provider_bundle_url="https://example.invalid/powered.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_required_entries_missing" not in powered["blockers"]

    integrity_zip = tmp_path / "integrity.zip"
    integrity_zip.write_text("placeholder", encoding="utf-8")

    class FakeZip:
        def __init__(self, _path: Path) -> None:
            self.entries = {
                "provider_runtime/run_wam_provider_runtime.sh": (
                    "write_missing_result\n"
                    "wam_runner_process_exited_without_runtime_result\n"
                    "blocked_wam_process_exited_without_result\n"
                ),
                "provider_runtime/wam_provider_runtime_runner.py": (
                    "wam_runtime_result.json\nOSCAR-2B\n"
                    "action_conditioned_video_rollout_generated\n"
                ),
                "provider_runtime/wam_provider_runtime_manifest.json": "{}",
                "provider_runtime/wam_rollout_input_manifest.json": "{}",
                "provider_runtime/oscar_input/first_frame.png": "png",
                "provider_runtime/oscar_input/blueprint_proxy_skeleton_conditioning.mp4": "mp4",
            }

        def __enter__(self) -> "FakeZip":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def namelist(self) -> list[str]:
            return list(self.entries)

        def testzip(self) -> str:
            return "provider_runtime/wam_provider_runtime_runner.py"

        def read(self, member: str) -> bytes:
            return self.entries[member].encode("utf-8")

    monkeypatch.setattr(vpa.zipfile, "ZipFile", FakeZip)
    integrity_failed = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "integrity-failed",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="wam",
        bundle_path=integrity_zip,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_zip_integrity_failed" in integrity_failed["blockers"]
    monkeypatch.undo()

    isaac_bad_eval = tmp_path / "isaac-bad-eval.zip"
    with zipfile.ZipFile(isaac_bad_eval, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "provider_runtime/run_isaac_realistic_runtime.sh",
            "write_missing_result\nisaac_runner_process_exited_without_runtime_result\nblocked_isaac_process_exited_without_result\n",
        )
        archive.writestr(
            "provider_runtime/isaac_realistic_runtime_runner.py",
            "from isaacsim import SimulationApp\n",
        )
        archive.writestr("provider_runtime/isaac_provider_eval_manifest.json", "{bad json")
        archive.writestr("provider_runtime/scenario_eval_matrix.json", "{bad matrix")
        for name in (
            "provider_runtime/generated_site_scene.usda",
            "provider_runtime/generated_site_scene.usd",
            "provider_runtime/camera_manifest.json",
            "provider_runtime/episode_spec_manifest.json",
        ):
            archive.writestr(name, "{}")
    readiness_path = tmp_path / "isaac_provider_bundle_readiness.json"
    readiness_path.write_text("{bad json", encoding="utf-8")
    isaac_preflight = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "isaac-preflight",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=isaac_bad_eval,
        provider_bundle_url="https://example.invalid/isaac.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_eval_manifest_parse_failed" in isaac_preflight["blockers"]
    assert "provider_runtime_bundle_json_parse_failed" in isaac_preflight["blockers"]
    assert (
        "provider_runtime/scenario_eval_matrix.json:JSONDecodeError"
        in isaac_preflight["json_member_parse_errors"]
    )
    assert "provider_bundle_readiness_parse_failed" in isaac_preflight["blockers"]

    _write_valid_provider_bundle(tmp_path / "valid-isaac.zip")
    valid_bundle = tmp_path / "valid-isaac.zip"
    (tmp_path / "isaac_provider_bundle_readiness.json").write_text(
        json.dumps(
            {
                "local_bundle_ready_for_remote_staging": False,
                "blockers": ["missing-camera", "provider_launch_request_blocked:ignored"],
            }
        ),
        encoding="utf-8",
    )
    readiness_failed = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "readiness-failed",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=valid_bundle,
        provider_bundle_url="https://example.invalid/isaac.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_bundle_readiness_local_failed" in readiness_failed["blockers"]
    assert "provider_bundle_readiness:missing-camera" in readiness_failed["blockers"]

    class FakeResponse:
        def __init__(
            self,
            *,
            status: int,
            headers: dict[str, str] | None = None,
            body: bytes = b"",
        ) -> None:
            self.status = status
            self.headers = headers or {}
            self._body = body

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int = -1) -> bytes:
            return self._body

    def run_preflight_with_urlopen(fake_urlopen, *, allow_put: bool = True) -> dict[str, object]:
        monkeypatch.setattr(vpa.urllib.request, "urlopen", fake_urlopen)
        return vpa._blueprint_bundle_preflight(
            job_dir=tmp_path / f"url-preflight-{len(list(tmp_path.glob('url-preflight-*')))}",
            generated_at="2026-06-20T00:00:00Z",
            enable_blueprint_bundle=True,
            enable_isaac_smoke=True,
            provider_bundle_kind="isaac",
            bundle_path=valid_bundle,
            provider_bundle_url="https://storage.example/isaac.zip",
            provider_output_put_url="https://storage.example/out.zip",
            verify_staging_urls=True,
            allow_staging_output_put_probe=allow_put,
        )

    responses = iter(
        [
            FakeResponse(
                status=200,
                headers={"Content-Length": str(valid_bundle.stat().st_size + 1)},
            ),
        ]
    )
    head_size_mismatch = run_preflight_with_urlopen(
        lambda *_a, **_k: next(responses), allow_put=False
    )
    assert "provider_bundle_fetch_url_size_mismatch" in head_size_mismatch["blockers"]
    assert head_size_mismatch["output_put_probe"]["status"] == "skipped"

    head_500 = run_preflight_with_urlopen(
        lambda *_a, **_k: FakeResponse(status=500, headers={"Content-Length": "0"}),
        allow_put=False,
    )
    assert "provider_bundle_fetch_url_unreachable" in head_500["blockers"]

    def http_error_urlopen(request, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        method = request.get_method()
        code = 404 if method == "HEAD" else 403
        raise urllib.error.HTTPError(request.full_url, code, "blocked", {}, BytesIO(b"blocked"))

    http_errors = run_preflight_with_urlopen(http_error_urlopen)
    assert http_errors["bundle_url_probe"]["http_status_code"] == 404
    assert http_errors["output_put_probe"]["http_status_code"] == 403

    def head_403_get_range_urlopen(request, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        method = request.get_method()
        if method == "HEAD":
            raise urllib.error.HTTPError(
                request.full_url,
                403,
                "head denied",
                {},
                BytesIO(b"denied"),
            )
        assert method == "GET"
        range_header = (
            request.get_header("Range")
            or request.headers.get("Range")
            or request.unredirected_hdrs.get("Range")
        )
        assert range_header == "bytes=0-0"
        return FakeResponse(
            status=206,
            headers={
                "Content-Length": "1",
                "Content-Range": f"bytes 0-0/{valid_bundle.stat().st_size}",
            },
            body=b"P",
        )

    head_403_get_range = run_preflight_with_urlopen(
        head_403_get_range_urlopen,
        allow_put=False,
    )
    assert head_403_get_range["bundle_url_probe"]["status"] == "passed"
    assert head_403_get_range["bundle_url_probe"]["method"] == "GET"
    assert head_403_get_range["bundle_url_probe"]["head_http_status_code"] == 403
    assert "provider_bundle_fetch_url_unreachable" not in head_403_get_range["blockers"]

    monkeypatch.setattr(
        vpa,
        "_head_with_public_dns_fallback",
        lambda *_args, **_kwargs: {
            "status": "passed",
            "content_length": valid_bundle.stat().st_size + 2,
        },
    )

    def url_error_urlopen(request, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise urllib.error.URLError(TimeoutError("timed out"))

    url_errors = run_preflight_with_urlopen(url_error_urlopen)
    assert url_errors["bundle_url_probe"]["normal_head_reason_type"] == "TimeoutError"
    assert "provider_bundle_fetch_url_size_mismatch" in url_errors["blockers"]
    assert url_errors["output_put_probe"]["reason_type"] == "TimeoutError"

    monkeypatch.setattr(
        vpa,
        "_head_with_public_dns_fallback",
        lambda *_args, **_kwargs: {"status": "blocked", "blockers": ["dns failed"]},
    )
    fallback_blocked = run_preflight_with_urlopen(url_error_urlopen, allow_put=False)
    assert "provider_bundle_fetch_url_unreachable" in fallback_blocked["blockers"]

    def generic_error_urlopen(_request, *_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("network shim failed")

    generic_errors = run_preflight_with_urlopen(generic_error_urlopen)
    assert generic_errors["bundle_url_probe"]["error_type"] == "RuntimeError"
    assert generic_errors["output_put_probe"]["error_type"] == "RuntimeError"

    put_responses = iter(
        [
            FakeResponse(
                status=200,
                headers={"Content-Length": str(valid_bundle.stat().st_size)},
            ),
            FakeResponse(status=500, body=b"denied"),
        ]
    )
    put_blocked = run_preflight_with_urlopen(lambda *_a, **_k: next(put_responses))
    assert put_blocked["output_put_probe"]["http_status_code"] == 500
    assert "provider_output_put_url_unwritable" in put_blocked["blockers"]

    blocked_url_probe = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "blocked-staging-urls",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=valid_bundle,
        provider_bundle_url="http://localhost/bundle.zip",
        provider_output_put_url="ftp://storage.example/out.zip",
        verify_staging_urls=True,
        allow_staging_output_put_probe=True,
    )
    assert blocked_url_probe["bundle_url_probe"]["blockers"] == [
        "provider_bundle_fetch_url_not_publicly_reachable"
    ]
    assert blocked_url_probe["output_put_probe"]["blockers"] == [
        "provider_output_put_url_scheme_not_http"
    ]


def test_vast_adapter_small_provider_helper_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        vpa._isaac_image_startup_preflight(
            job_dir=tmp_path / "image-not-required",
            generated_at="2026-06-20T00:00:00Z",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="wam",
            selected_container_image=DEFAULT_ISAAC_IMAGE,
            vast_template_hash_id=None,
            use_vast_template_image=False,
            max_live_minutes=5,
            allow_cold_isaac_image_pull=True,
            min_cold_isaac_pull_live_minutes=10,
        )["status"]
        == "not_required"
    )
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._isaac_image_startup_preflight(
            job_dir=tmp_path / "bad-image-kind",
            generated_at="2026-06-20T00:00:00Z",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=False,
            provider_bundle_kind="bad",
            selected_container_image=DEFAULT_ISAAC_IMAGE,
            vast_template_hash_id=None,
            use_vast_template_image=False,
            max_live_minutes=5,
            allow_cold_isaac_image_pull=True,
            min_cold_isaac_pull_live_minutes=10,
        )
    template_missing = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path / "template-missing",
        generated_at="2026-06-20T00:00:00Z",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=False,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id=None,
        use_vast_template_image=True,
        max_live_minutes=5,
        allow_cold_isaac_image_pull=True,
        min_cold_isaac_pull_live_minutes=10,
    )
    assert "vast_template_hash_required_when_using_template_image" in template_missing["blockers"]
    cold_short = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path / "cold-short",
        generated_at="2026-06-20T00:00:00Z",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=False,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id=None,
        use_vast_template_image=False,
        max_live_minutes=5,
        allow_cold_isaac_image_pull=True,
        min_cold_isaac_pull_live_minutes=10,
    )
    assert "cold_official_isaac_image_pull_live_window_too_short" in cold_short["blockers"]
    assert "-e" not in vpa._make_env_string({"": "skip", "A": None})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._resolve_probe_image(
            public_image="public",
            isaac_image="isaac",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=False,
            provider_bundle_kind="bad",
        )
    assert (
        vpa._resolve_probe_image(
            public_image="public",
            isaac_image="isaac",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="wam",
        )
        == "public"
    )
    for env_name in (
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_AUTO_START_POLICY_SERVER",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_BOOTSTRAP_MODE",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SPARSE_CHECKOUT",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON_INSTALL_REQUIREMENTS",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_URL",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_REF",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_UV_SYNC_TIMEOUT_SECONDS",
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SERVER_STARTUP_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(env_name, raising=False)
    assert vpa._probe_env(job_dir=tmp_path / "env", enable_isaac_smoke=False) == {
        "BLUEPRINT_VAST_PROBE": "true",
        "BLUEPRINT_VAST_PROBE_JOB_DIR_BASENAME": "env",
    }
    runtime_secret = tmp_path / "openai-key"
    runtime_secret.write_text("sk-ephemeral-test-value\n", encoding="utf-8")
    runtime_secret.chmod(0o600)
    secret_values = vpa._runtime_secret_file_values(
        {"OPENAI_API_KEY_FILE": runtime_secret}
    )
    secret_env = vpa._probe_env(
        job_dir=tmp_path / "secret-env",
        enable_isaac_smoke=False,
        runtime_secret_file_values=secret_values,
        provider_runtime_environment={
            "BLUEPRINT_SCENE_CONFIGURATION_AUTHORITY_DIGEST": "sha256:" + "a" * 64,
            "OPENAI_PROJECT_ID": "proj_test",
            "OPENAI_API_KEY_ID": "key_test",
            "OPENAI_ARTIFIXER_SEMANTIC_TEACHER_API_KEY_ID": "key_semantic",
            "OPENAI_ARTIFIXER_VISUAL_REVIEW_API_KEY_ID": "key_review",
            "OPENAI_CONTENT_AGENTS_API_KEY_ID": "key_content_agents",
        },
    )
    bootstrap_name = (
        vpa.VAST_RUNTIME_SECRET_BOOTSTRAP_PREFIX + "OPENAI_API_KEY_FILE"
    )
    assert base64.b64decode(secret_env[bootstrap_name]).decode() == (
        "sk-ephemeral-test-value"
    )
    assert secret_env["BLUEPRINT_SCENE_CONFIGURATION_AUTHORITY_DIGEST"] == (
        "sha256:" + "a" * 64
    )
    assert secret_env["OPENAI_PROJECT_ID"] == "proj_test"
    assert secret_env["OPENAI_ARTIFIXER_SEMANTIC_TEACHER_API_KEY_ID"] == (
        "key_semantic"
    )
    with pytest.raises(
        ValueError, match="invalid_vast_provider_runtime_environment"
    ):
        vpa._probe_env(
            job_dir=tmp_path / "secret-env-refused",
            enable_isaac_smoke=False,
            runtime_secret_file_values=secret_values,
            provider_runtime_environment={
                "OPENAI_UNREGISTERED_STAGE_API_KEY_ID": "key_other"
            },
        )
    shell = vpa._probe_shell_script(
        "https://example.com/heartbeat",
        provider_bundle_kind="task_evaluation_scene_configuration",
    )
    assert "BLUEPRINT_VAST_RUNTIME_SECRET_FILES_READY" in shell
    assert "sk-ephemeral-test-value" not in shell
    runtime_secret.chmod(0o644)
    with pytest.raises(ValueError, match="invalid_vast_runtime_secret_file"):
        vpa._runtime_secret_file_values({"OPENAI_API_KEY_FILE": runtime_secret})
    monkeypatch.setenv(vpa.VAST_FORWARD_SECRET_ENV_VARS_ENV, "SAFE_NAME,MY_API_KEY")
    monkeypatch.setenv("SAFE_NAME", "not-forwarded")
    monkeypatch.setenv("MY_API_KEY", "forwarded-secret")
    forwarded_env = vpa._probe_env(job_dir=tmp_path / "forwarded", enable_isaac_smoke=False)
    assert forwarded_env["MY_API_KEY"] == "forwarded-secret"
    assert "SAFE_NAME" not in forwarded_env
    assert vpa._forwarded_secret_values() == ["forwarded-secret"]
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_TRANSFORMER_ENGINE_STRATEGY", "disabled")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_SKIP_RUNTIME_PIP_INSTALL", "true")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_OMIT_FPS_ARG", "true")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_NUM_STEPS", "35")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_VISUAL_PROFILE", "temporal_rgb35")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_NUM_FRAMES", "49")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_HEIGHT", "480")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_WIDTH", "640")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_FPS", "12")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_CHECKPOINT_RESOLUTION_TIMEOUT_SECONDS", "1200")
    monkeypatch.setenv("BLUEPRINT_OSCAR_WAM_ENABLE_HF_TRANSFER", "false")
    runtime_env = vpa._probe_env(job_dir=tmp_path / "runtime", enable_isaac_smoke=False)
    assert runtime_env["BLUEPRINT_OSCAR_WAM_TRANSFORMER_ENGINE_STRATEGY"] == "disabled"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_SKIP_RUNTIME_PIP_INSTALL"] == "true"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_OMIT_FPS_ARG"] == "true"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_NUM_STEPS"] == "35"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_VISUAL_PROFILE"] == "temporal_rgb35"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_NUM_FRAMES"] == "49"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_HEIGHT"] == "480"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_WIDTH"] == "640"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_FPS"] == "12"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_CHECKPOINT_RESOLUTION_TIMEOUT_SECONDS"] == "1200"
    assert runtime_env["BLUEPRINT_OSCAR_WAM_ENABLE_HF_TRANSFER"] == "false"
    assert runtime_env["MY_API_KEY"] == "forwarded-secret"
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_COMMAND",
        "python3 -m blueprint_pipeline.unitree_groot_n17_sonic_policy_server_command",
    )
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_CHECKPOINT", "LucaFrat/groot-bs16")
    monkeypatch.setenv("BLUEPRINT_UNITREE_G1_SONIC_CHECKPOINT", "nvidia/GEAR-SONIC")
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_SERVER_URL",
        "tcp://127.0.0.1:5550",
    )
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_SONIC_AUTO_START_POLICY_SERVER", "true")
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_SONIC_BOOTSTRAP_MODE", "system_python_minimal")
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_SONIC_SPARSE_CHECKOUT", "true")
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON", "/opt/conda/bin/python")
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON_INSTALL_REQUIREMENTS",
        "huggingface_hub pyzmq",
    )
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_URL",
        "https://github.com/NVIDIA/Isaac-GR00T.git",
    )
    monkeypatch.setenv("BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_REF", "main")
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_UV_SYNC_TIMEOUT_SECONDS",
        "1800",
    )
    monkeypatch.setenv(
        "BLUEPRINT_UNITREE_GROOT_N17_SONIC_SERVER_STARTUP_TIMEOUT_SECONDS",
        "900",
    )
    unitree_env = vpa._probe_env(job_dir=tmp_path / "unitree", enable_isaac_smoke=False)
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_COMMAND"].startswith("python3 -m")
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_CHECKPOINT"] == "LucaFrat/groot-bs16"
    assert unitree_env["BLUEPRINT_UNITREE_G1_SONIC_CHECKPOINT"] == "nvidia/GEAR-SONIC"
    assert (
        unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_POLICY_SERVER_URL"] == "tcp://127.0.0.1:5550"
    )
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_AUTO_START_POLICY_SERVER"] == "true"
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_BOOTSTRAP_MODE"] == (
        "system_python_minimal"
    )
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_SPARSE_CHECKOUT"] == "true"
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON"] == (
        "/opt/conda/bin/python"
    )
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_SYSTEM_PYTHON_INSTALL_REQUIREMENTS"] == (
        "huggingface_hub pyzmq"
    )
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_URL"].endswith(
        "/NVIDIA/Isaac-GR00T.git"
    )
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_REPO_REF"] == "main"
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_UV_SYNC_TIMEOUT_SECONDS"] == "1800"
    assert unitree_env["BLUEPRINT_UNITREE_GROOT_N17_SONIC_SERVER_STARTUP_TIMEOUT_SECONDS"] == "900"
    payload = vpa._create_payload(
        image="image",
        label="label",
        launch_mode="ssh_direct",
        probe_script="echo hi",
        disk_gb=20,
        env={"TOKEN": "secret"},
    )
    summary = vpa._create_request_summary(payload, secret_values=["secret"])
    assert summary["isaac_required_env_present"] == {
        "ACCEPT_EULA": False,
        "PRIVACY_CONSENT": False,
        "NVIDIA_DRIVER_CAPABILITIES": False,
    }
    assert summary["raw_payload_redacted"]["env"]["TOKEN"] == vpa.REDACTED_SECRET_FIELD
    assert vpa._instance_id_from_create_response({"new_contract": "123"}) == 123
    assert (
        vpa._sanitized_instance_row(
            {
                "instance_id": 77,
                "machine_id": 88,
                "gpu_display_name": "RTX 4090",
                "actual_status": "running",
                "price_per_hour": 0.2,
            }
        )["machine_id"]
        == 88
    )
    script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="isaac",
    )
    assert "BLUEPRINT_VAST_PROVIDER_BUNDLE_BLOCKED:isaac_python_missing" in script
    # Isaac images do not reliably expose a standalone libcudart to their
    # bundled Python.  The paid Isaac path therefore defers CUDA admission to
    # the SimulationApp + Warp smoke rather than running the generic ctypes
    # probe used by non-Isaac bundles.
    assert "BLUEPRINT_VAST_CUDA_RUNTIME_DEFERRED_TO_ISAAC_SIMULATION_APP" in script
    assert "wp.get_devices()" in script
    assert "isaac_simulation_app_warp" in script
    assert "cudaGetDeviceCount" not in script
    assert "BLUEPRINT_VAST_CUDA_RUNTIME_OK" in script
    assert "BLUEPRINT_VAST_PROVIDER_BUNDLE_BLOCKED:cuda_runtime_incompatible" in script
    assert "/isaac-sim/python.sh" in script
    arena_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="native_task_arena",
    )
    assert "BLUEPRINT_RUNTIME_DEPENDENCY_URI" in arena_script
    assert "BLUEPRINT_VAST_RUNTIME_DEPENDENCY_READY" in arena_script
    assert "runtime_dependency_download_failed" in arena_script
    assert "native_task_runtime_dependency_cache" in arena_script
    assert "BLUEPRINT_VAST_RUNTIME_DEPENDENCY_CACHE_HIT" in arena_script
    assert "BLUEPRINT_VAST_RUNTIME_DEPENDENCY_CACHE_FILLED" in arena_script
    assert arena_script.index('if [ -f "$dependency_cache_packet" ]') < (
        arena_script.index('if [ -z "$DEPENDENCY_URL" ]')
    )
    assert 're.fullmatch(r"sha256:[0-9a-f]{64}", value)' in arena_script
    assert 'downloaded_sha" != "$dependency_sha' in arena_script
    assert 'downloaded_size" != "$dependency_size' in arena_script
    policy_canary_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="native_task_arena_policy_canary_session",
        expected_provider_bundle_sha256="sha256:" + "a" * 64,
    )
    assert "BLUEPRINT_RUNTIME_DEPENDENCY_URI" in policy_canary_script
    assert "native_task_runtime_dependency_cache" in policy_canary_script
    assert "arena_bundle_digest_mismatch" in policy_canary_script
    assert "BLUEPRINT_VAST_ARENA_BUNDLE_SHA256_VERIFIED" in policy_canary_script
    assert policy_canary_script.index("arena_bundle_digest_mismatch") < (
        policy_canary_script.index("-m zipfile -e")
    )
    layered_env = vpa._probe_env(
        job_dir=tmp_path / "layered-arena",
        enable_isaac_smoke=True,
        runtime_dependency_url="https://layers.example/runtime.zip?token=secret",
        provider_bundle_kind="native_task_arena",
    )
    assert layered_env["BLUEPRINT_RUNTIME_DEPENDENCY_URI"].startswith(
        "https://layers.example/"
    )
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._probe_shell_script("https://heartbeat.example", provider_bundle_kind="bad")
    wam_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_blueprint_bundle=True,
        provider_bundle_kind="wam",
    )
    assert "wam_provider_bundle" in wam_script
    assert vpa.VAST_INLINE_PROVIDER_BUNDLE_BASE64_ENV in wam_script
    assert "BLUEPRINT_VAST_INLINE_BUNDLE_DECODED" in wam_script
    assert "BLUEPRINT_VAST_INLINE_BUNDLE_SHA256_MISMATCH" in wam_script
    assert "BLUEPRINT_VAST_CUDA_RUNTIME_BLOCKED" in wam_script
    assert "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_DIAGNOSTIC_WRITTEN" in wam_script
    assert "provider_entrypoint_diagnostic.json" in wam_script
    assert "BLUEPRINT_VAST_PROVIDER_EARLY_DIAGNOSTIC_UPLOAD_OK" in wam_script
    assert "if [ -x /opt/conda/bin/python ]; then RUNTIME_PY=/opt/conda/bin/python" in wam_script
    assert "elif [ -x /usr/local/bin/python ]; then RUNTIME_PY=/usr/local/bin/python" in wam_script
    unitree_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_blueprint_bundle=True,
        provider_bundle_kind="unitree_unifolm",
    )
    assert "unitree_unifolm_provider_bundle" in unitree_script
    assert "run_unitree_unifolm_provider_runtime.sh" in unitree_script
    assert "unitree_unifolm_policy_provider_output.json" in unitree_script
    groot_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_blueprint_bundle=True,
        provider_bundle_kind="unitree_groot_n17_sonic",
    )
    assert "unitree_groot_n17_sonic_provider_bundle" in groot_script
    assert "run_unitree_groot_n17_sonic_provider_runtime.sh" in groot_script
    assert "unitree_groot_n17_sonic_policy_provider_output.json" in groot_script
    assert "BLUEPRINT_VAST_PROVIDER_PYTHON_DEPS_MISSING" in groot_script
    assert "msgpack-numpy" in groot_script
    evaluator_script = vpa._probe_shell_script(
        "https://heartbeat.example",
        enable_blueprint_bundle=True,
        provider_bundle_kind="evaluator",
    )
    for generated_script in (script, wam_script, unitree_script, groot_script, evaluator_script):
        subprocess.run(
            ["bash", "-n"],
            input=generated_script,
            text=True,
            check=True,
            capture_output=True,
        )

    monkeypatch.setattr(vpa.shutil, "which", lambda name: None if name == "ffprobe" else name)
    missing_video = vpa._ffprobe_video(tmp_path / "missing.mp4")
    assert missing_video["blockers"] == ["mp4_file_missing"]
    empty_video = tmp_path / "empty.mp4"
    empty_video.write_bytes(b"")
    unavailable = vpa._ffprobe_video(empty_video)
    assert "ffprobe_not_available" in unavailable["blockers"]

    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(vpa.shutil, "which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(
                {
                    "streams": [{"duration": "2.5", "nb_read_frames": "75"}],
                    "format": {"duration": "2.5"},
                }
            ),
            stderr="",
        ),
    )
    probed = vpa._ffprobe_video(video)
    assert probed["status"] == "completed"
    assert probed["duration_seconds"] == 2.5
    assert probed["frame_count"] == 75

    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("ffprobe exploded")),
    )
    failed_probe = vpa._ffprobe_video(video)
    assert failed_probe["blockers"] == ["ffprobe_failed:RuntimeError"]

    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=2,
            stdout="{bad json",
            stderr="bad",
        ),
    )
    invalid_probe = vpa._ffprobe_video(video)
    assert "ffprobe_returncode:2" in invalid_probe["blockers"]
    assert "ffprobe_json_parse_failed" in invalid_probe["blockers"]
    assert "mp4_duration_not_positive" in invalid_probe["blockers"]
    assert "mp4_frame_count_not_positive" in invalid_probe["blockers"]

    blocked_video_zip = tmp_path / "blocked-videos.zip"
    with zipfile.ZipFile(blocked_video_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("camera.mp4", b"fake")
    monkeypatch.setattr(
        vpa,
        "_ffprobe_video",
        lambda path: {
            "status": "blocked",
            "path": str(path),
            "blockers": ["mp4_duration_not_positive"],
        },
    )
    blocked_inspection = vpa._inspect_provider_runtime_output_zip(
        blocked_video_zip,
        video_extract_dir=tmp_path / "blocked-extract",
        expected_video_count=1,
    )
    assert (
        "ffprobe_validation_failed_for_one_or_more_mp4s"
        in blocked_inspection["mp4_validation"]["blockers"]
    )
    no_extract_inspection = vpa._inspect_provider_runtime_output_zip(blocked_video_zip)
    assert no_extract_inspection["mp4_validation"]["blockers"] == [
        "mp4_ffprobe_validation_not_requested"
    ]

    invalid_video_dir = tmp_path / "invalid-video-smoke"
    invalid_video_dir.mkdir()
    (invalid_video_dir / "vast_video_smoke_result.json").write_text("{bad json", encoding="utf-8")
    vpa._write_blocked_phase_artifacts(
        job_dir=invalid_video_dir,
        generated_at="2026-06-20T00:00:00Z",
        provider_reason="unit-test",
    )
    assert _read_json(invalid_video_dir / "vast_video_smoke_result.json")["status"] == "blocked"

    final_dir = tmp_path / "final-corrupt-video"
    final_dir.mkdir()
    for name in (
        "vast_runtime_discovery.json",
        "vast_provider_plan.json",
        "vast_offer_selection_manifest.json",
        "vast_budget_ledger.json",
        "vast_startup_probe_manifest.json",
        "vast_gpu_sanity_report.json",
        "vast_isaac_smoke_result.json",
        "vast_provider_command_result.json",
        "vast_teardown_manifest.json",
    ):
        (final_dir / name).write_text("{}", encoding="utf-8")
    (final_dir / "vast_video_smoke_result.json").write_text("{bad json", encoding="utf-8")
    (final_dir / "vast_runtime_phase_log.jsonl").write_text(
        "\n".join(json.dumps({"phase": phase}) for phase in vpa.VAST_REQUIRED_PHASES),
        encoding="utf-8",
    )
    corrupt_video_validation = vpa._final_validation(
        job_dir=final_dir,
        generated_at="2026-06-20T00:00:00Z",
        instance_ids=[],
        continuing_spend=False,
        estimated_cost_usd=0.0,
        hard_cap_usd=1.0,
    )
    assert "json_parse_errors" in corrupt_video_validation["blockers"]
    assert vpa._release_vast_launch_lock(None) is None

    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (_ for _ in ()).throw(RuntimeError("inventory failed")),
    )
    inventory = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "inventory",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert inventory["blockers"] == ["vast_prelaunch_inventory_query_failed"]

    inventory_calls = {"count": 0}

    def rate_limited_once_then_passes(**_kwargs):  # type: ignore[no-untyped-def]
        inventory_calls["count"] += 1
        if inventory_calls["count"] == 1:
            raise urllib.error.HTTPError(
                "https://console.vast.ai/api/v0/instances/",
                429,
                "Too Many Requests",
                {},
                None,
            )
        return 200, {"instances": []}

    monkeypatch.setattr(vpa, "_api_json", rate_limited_once_then_passes)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    retried_inventory = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "inventory-retried",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert retried_inventory["status"] == "passed"
    assert retried_inventory["query_attempt_count"] == 2
    assert inventory_calls["count"] == 2

    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        run_vast_provider_adapter(job_dir=tmp_path / "bad-kind-run", provider_bundle_kind="bad")


def test_vast_adapter_request_logs_container_missing_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (200, {"result_url": "https://logs.example/result"}),
    )
    texts = iter(["No such container\n", "No such container\n"])
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: next(texts))
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_kwargs: {
            "observed": True,
            "status": "running",
            "exited": False,
            "probe_error": None,
        },
    )
    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "container-missing.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=60,
        success_markers=["SUCCESS"],
        container_missing_retry_attempts=2,
    )
    assert len(result["log_poll_attempts"]) == 2
    assert result["log_poll_attempts"][-1]["container_missing_observed_count"] == 2
    assert (tmp_path / "container-missing.log").read_text(encoding="utf-8") == (
        "No such container\n"
    )


def test_adp_simpler_uses_bounded_cold_pull_container_window() -> None:
    assert vpa._container_missing_max_seconds("isaac") == 720
    assert vpa._container_missing_max_seconds("adp_simready_isaac") == 720
    assert vpa._container_missing_max_seconds("adp_simpler") == 720
    assert vpa._container_missing_max_seconds("paired_target_native_import") == 1800
    assert vpa._container_missing_max_seconds("unitree_unifolm") == 60


def test_paired_target_preoutput_container_missing_uses_admitted_cold_pull_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BLUEPRINT_VAST_WAM_CONTAINER_MISSING_MAX_SECONDS", raising=False)
    assert vpa._container_missing_max_seconds("paired_target_native_import") == 1800
    assert 526.6513859109837 < vpa._container_missing_max_seconds(
        "paired_target_native_import"
    )


def test_exact_simready_isaac_bundle_does_not_require_policy_video() -> None:
    assert vpa._provider_expected_video_count("isaac") > 0
    assert vpa._provider_expected_video_count("adp_simready_isaac") == 0


def test_exact_simready_isaac_bundle_forces_http1_download() -> None:
    script = vpa._probe_shell_script(
        "https://example.invalid/heartbeat",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        provider_bundle_kind="adp_simready_isaac",
    )

    # Intent, not flag order: HTTP/1.1 with retries, however it is spelled.
    # A literal pin here broke when retry flags were added between the two.
    assert '--http1.1' in script and '--retry-all-errors' in script
    assert '--continue-at -' in script
    assert '--retry-max-time 420' in script
    # A healthy but sub-4 MiB/s provider link must be allowed to keep making
    # bounded progress; the independent hard-TTL watchdog remains authoritative.
    assert '--speed-limit 524288 --speed-time 180' in script
    assert 'chmod 700 /root/.ssh' in script
    assert 'chmod 600 /root/.ssh/authorized_keys' in script
    assert '-fL "$blueprint_download_src"' in script


def test_vast_adapter_falls_back_to_command_execute_after_missing_container_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "secret-vast-key"
    key_file = tmp_path / "vast_api_key"
    key_file.write_text(secret + "\n", encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv(vpa.VAST_API_KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(vpa.VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(vpa.VAST_INSTANCE_LAUNCH_GATE_ENV, "true")
    monkeypatch.setenv(vpa.VAST_ALLOW_COMMAND_EXECUTE_SCRIPT_FALLBACK_ENV, "true")
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    calls: list[tuple[str, str]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        calls.append((method, path))
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 101,
                        "ask_contract_id": 101,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.42,
                        "num_gpus": 1,
                        "rentable": True,
                        "verified": True,
                    }
                ]
            }
        if method == "PUT" and path == "/asks/101/":
            return 200, {"success": True, "new_contract": 556}
        if method == "GET" and path == "/instances/556/":
            return 200, _created_instance_detail(dph_total=0.42)
        if method == "PUT" and path == "/instances/request_logs/556/":
            return 200, {"success": True, "result_url": "https://logs.example/request"}
        if method == "PUT" and path == "/instances/command/556/":
            assert payload is not None
            assert "BLUEPRINT_VAST_ONSTART_STARTED" in payload["command"]
            return 200, {"success": True, "result_url": "https://logs.example/execute"}
        if method == "DELETE" and path == "/instances/556/":
            return 200, {"success": True, "msg": "Instance destroyed successfully"}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        if url == "https://logs.example/request":
            return "Error response from daemon: No such container: C.556\n"
        if url == "https://logs.example/execute":
            return (
                "BLUEPRINT_VAST_HEARTBEAT_OK\n"
                "RTX 4090, 590.48, 24576 MiB\n"
                "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            )
        raise AssertionError(url)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
    )

    assert result["status"] == "completed"
    assert ("PUT", "/instances/command/556/") in calls
    heartbeat = _read_json(tmp_path / "vast_startup_probe_manifest.json")
    assert heartbeat["status"] == "completed"
    assert heartbeat["container_log_result"]["effective_log_source"] == "command_execute_fallback"
    gpu = _read_json(tmp_path / "vast_gpu_sanity_report.json")
    assert gpu["status"] == "completed"


def test_native_arena_falls_back_when_vast_log_transport_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "secret-vast-key"
    key_file = tmp_path / "vast_api_key"
    key_file.write_text(secret + "\n", encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv(vpa.VAST_API_KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(vpa.VAST_API_GATE_ENV, "true")
    monkeypatch.setenv(vpa.VAST_INSTANCE_LAUNCH_GATE_ENV, "true")
    monkeypatch.delenv(vpa.VAST_ALLOW_COMMAND_EXECUTE_SCRIPT_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    calls: list[tuple[str, str]] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        calls.append((method, path))
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {
                "offers": [
                    {
                        "id": 101,
                        "ask_contract_id": 101,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.42,
                        "num_gpus": 1,
                        "rentable": True,
                        "verified": True,
                    }
                ]
            }
        if method == "PUT" and path == "/asks/101/":
            return 200, {"success": True, "new_contract": 556}
        if method == "GET" and path == "/instances/556/":
            return 200, _created_instance_detail(dph_total=0.42)
        if method == "PUT" and path == "/instances/request_logs/556/":
            return 200, {"success": True, "result_url": "https://logs.example/request"}
        if method == "PUT" and path == "/instances/command/556/":
            assert payload is not None
            assert "BLUEPRINT_VAST_ONSTART_STARTED" in payload["command"]
            return 200, {"success": True, "result_url": "https://logs.example/execute"}
        if method == "DELETE" and path == "/instances/556/":
            return 200, {"success": True, "msg": "Instance destroyed successfully"}
        raise AssertionError((method, path))

    def fake_fetch_text(url: str, timeout_seconds: int = 30) -> str:
        if url == "https://logs.example/request":
            raise PermissionError("log transport unavailable")
        if url == "https://logs.example/execute":
            return (
                "BLUEPRINT_VAST_HEARTBEAT_OK\n"
                "RTX 4090, 590.48, 24576 MiB\n"
                "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            )
        raise AssertionError(url)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch_text)

    result = run_vast_provider_adapter(
        job_dir=tmp_path,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=20,
        provider_bundle_kind="native_task_arena",
    )

    assert result["status"] == "completed"
    assert ("PUT", "/instances/command/556/") in calls
    heartbeat = _read_json(tmp_path / "vast_startup_probe_manifest.json")
    assert heartbeat["status"] == "completed"
    assert heartbeat["container_log_result"]["break_reason"] == (
        "log_transport_unavailable"
    )
    assert heartbeat["container_log_result"]["effective_log_source"] == (
        "command_execute_fallback"
    )


def test_execute_and_fetch_records_api_error_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_api_json(**_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("provider execute temporarily unavailable")

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    result = vpa._execute_and_fetch(
        instance_id=123,
        api_key="secret",
        command="echo hi",
        output_log_path=tmp_path / "execute.log",
        secret_values=[],
        wait_seconds=0,
    )

    assert result["http_status_code"] == 0
    assert result["result_url_present"] is False
    assert "RuntimeError" in result["api_request_error"]
    assert (tmp_path / "execute.log").is_file()


def test_vast_adapter_io_zip_poll_and_validation_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResponse:
        def __init__(self, payload: bytes, status: int = 200) -> None:
            self._payload = payload
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self._payload

    responses = iter(
        [
            FakeResponse(b"", status=204),
            FakeResponse(b"[1, 2]", status=200),
            FakeResponse(b"hello", status=200),
        ]
    )
    monkeypatch.setattr(
        "blueprint_pipeline.safe_outbound_http._open_with_policy",
        lambda *_, **__: next(responses),
    )

    assert vpa._api_json(method="GET", path="https://example.invalid", api_key="k") == (204, {})
    assert vpa._api_json(method="POST", path="/path", api_key="k", payload={"a": 1}) == (
        200,
        {"response": [1, 2]},
    )
    assert vpa._fetch_text("https://example.invalid/log") == "hello"

    monkeypatch.setattr(vpa.shutil, "which", lambda _name: None)
    assert vpa._vastai_version() == {"present": False, "path": None}

    assert vpa._poll_instance(
        instance_id=1,
        api_key="k",
        timeout_seconds=0,
        poll_interval_seconds=0,
    ) == ("unknown", [], {})

    poll_calls = iter([(200, {"status": "queued"}), (200, {"status": "running"})])
    monkeypatch.setattr(vpa, "_api_json", lambda **_: next(poll_calls))
    assert (
        vpa._poll_instance(
            instance_id=2,
            api_key="k",
            timeout_seconds=10,
            poll_interval_seconds=0,
        )[0]
        == "running"
    )

    never_started_payload = {
        "actual_status": "created",
        "cur_state": "stopped",
        "intended_status": "stopped",
        "uptime": None,
    }
    monkeypatch.setattr(vpa, "_api_json", lambda **_: (200, never_started_payload))
    stopped_status, stopped_observations, _ = vpa._poll_instance(
        instance_id=3,
        api_key="k",
        timeout_seconds=10,
        poll_interval_seconds=0,
    )
    assert stopped_status == "stopped_before_start"
    assert stopped_observations[0]["status"] == "stopped_before_start"

    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (
            200,
            {
                "result_url": (
                    "https://logs.invalid/result?X-Amz-Signature=abc123&X-Amz-Credential=credential"
                )
            },
        ),
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: "secret output")
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    execute_result = vpa._execute_and_fetch(
        instance_id=12,
        api_key="k",
        command="echo secret",
        output_log_path=tmp_path / "execute.log",
        secret_values=["secret"],
        wait_seconds=0,
    )
    assert execute_result["result_url_present"] is True
    assert execute_result["result_url"] == "https://logs.invalid/result?REDACTED_QUERY"
    assert "abc123" not in json.dumps(execute_result)
    assert (tmp_path / "execute.log").read_text(encoding="utf-8") == (
        f"{vpa.REDACTED_SECRET} output"
    )
    log_result = vpa._request_logs_and_fetch(
        instance_id=12,
        api_key="k",
        output_log_path=tmp_path / "request.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=0,
    )
    assert log_result["http_status_code"] == 200
    assert log_result["result_url"] == "https://logs.invalid/result?REDACTED_QUERY"
    assert "abc123" not in json.dumps(log_result)
    assert log_result["log_poll_attempts"][0]["success_marker_found"] is False

    assert vpa._inspect_provider_runtime_output_zip(None)["status"] == "not_configured"
    assert vpa._inspect_provider_runtime_output_zip(tmp_path / "missing.zip")["status"] == "missing"
    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_text("not a zip", encoding="utf-8")
    assert vpa._inspect_provider_runtime_output_zip(bad_zip)["status"] == "blocked"
    invalid_json_zip = tmp_path / "invalid-json.zip"
    with zipfile.ZipFile(invalid_json_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("isaac_runtime_result.json", "{bad json")
    inspected = vpa._inspect_provider_runtime_output_zip(invalid_json_zip)
    assert inspected["status"] == "completed"
    assert inspected["runtime_result_present"] is False
    assert inspected["json_parse_errors"] == ["isaac_runtime_result.json:JSONDecodeError"]
    video_zip = tmp_path / "videos.zip"
    with zipfile.ZipFile(video_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index in range(6):
            archive.writestr(f"realistic_videos/camera_{index}.mp4", b"fake mp4")
    monkeypatch.setattr(
        vpa,
        "_ffprobe_video",
        lambda path: {
            "status": "completed",
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "duration_seconds": 1.0,
            "frame_count": 10,
            "blockers": [],
        },
    )
    video_inspected = vpa._inspect_provider_runtime_output_zip(
        video_zip,
        video_extract_dir=tmp_path / "extracted-videos",
        expected_video_count=6,
    )
    assert video_inspected["video_smoke_proven"] is True
    assert video_inspected["mp4_validation"]["validated_mp4_count"] == 6

    fill_dir = tmp_path / "fill-missing"
    fill_dir.mkdir()
    phase_path = fill_dir / "vast_runtime_phase_log.jsonl"
    phase_path.write_text("\n{bad json\n", encoding="utf-8")
    vpa._fill_missing_phase_rows(fill_dir, reason="unit-test")
    assert "vast_docs_checked" in phase_path.read_text(encoding="utf-8")

    validation_dir = tmp_path / "validation"
    validation_dir.mkdir()
    vpa._ensure_offer_manifest(
        validation_dir,
        generated_at="2026-06-20T00:00:00Z",
        blockers=["blocked"],
    )
    assert (validation_dir / "vast_offer_selection_manifest.json").is_file()
    (validation_dir / "broken.json").write_text("{bad json", encoding="utf-8")
    (validation_dir / "vast_runtime_phase_log.jsonl").write_text(
        "\n{bad phase json\n" + json.dumps({"phase": "vast_docs_checked"}) + "\n",
        encoding="utf-8",
    )
    validation = vpa._final_validation(
        job_dir=validation_dir,
        generated_at="2026-06-20T00:00:00Z",
        instance_ids=[123],
        continuing_spend=True,
        estimated_cost_usd=2.0,
        hard_cap_usd=1.0,
    )
    assert validation["status"] == "blocked"
    assert "missing_required_vast_artifacts" in validation["blockers"]
    assert "json_parse_errors" in validation["blockers"]
    assert "missing_required_vast_runtime_phases" in validation["blockers"]
    assert "continuing_vast_spend_detected" in validation["blockers"]
    assert "vast_estimated_spend_exceeded_hard_cap" in validation["blockers"]


def test_poll_instance_terminalizes_on_positive_specific_instance_absence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disappeared contract is terminal evidence, not a reason to burn the TTL."""

    calls = iter(
        [
            (
                200,
                {
                    "instances": {
                        "id": 47_890_266,
                        "actual_status": "loading",
                        "cur_state": "running",
                    }
                },
            ),
            (200, {"instances": []}),
        ]
    )
    sleeps: list[int] = []
    monkeypatch.setattr(vpa, "_api_json", lambda **_: next(calls))
    monkeypatch.setattr(vpa.time, "sleep", lambda seconds: sleeps.append(seconds))

    status, observations, final_payload = vpa._poll_instance(
        instance_id=47_890_266,
        api_key="secret",
        timeout_seconds=3_600,
        poll_interval_seconds=17,
    )

    assert status == "absent"
    assert final_payload == {"instances": []}
    assert [row["status"] for row in observations] == ["loading", "absent"]
    assert observations[-1] == {
        "observed_at": observations[-1]["observed_at"],
        "http_status_code": 200,
        "status": "absent",
        "actual_status": None,
        "cur_state": None,
        "specific_instance_absent": True,
        "probe_error": None,
    }
    assert sleeps == [17]


def test_poll_instance_retains_transient_api_error_without_calling_it_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def api(**_kwargs):  # type: ignore[no-untyped-def]
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary Vast API failure for secret")
        return 200, {"instances": {"actual_status": "running", "cur_state": "running"}}

    sleeps: list[int] = []
    monkeypatch.setattr(vpa, "_api_json", api)
    monkeypatch.setattr(vpa.time, "sleep", lambda seconds: sleeps.append(seconds))

    status, observations, final_payload = vpa._poll_instance(
        instance_id=47_890_266,
        api_key="secret",
        timeout_seconds=3_600,
        poll_interval_seconds=11,
    )

    assert status == "running"
    assert final_payload["instances"]["actual_status"] == "running"
    assert [row["status"] for row in observations] == ["unknown", "running"]
    assert observations[0]["specific_instance_absent"] is False
    assert observations[0]["probe_error"] == (
        f"RuntimeError: temporary Vast API failure for {vpa.REDACTED_SECRET}"
    )
    assert observations[1]["probe_error"] is None
    assert sleeps == [11]


def test_poll_instance_does_not_treat_non_success_empty_body_as_absence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = iter(
        [
            (503, {"instances": []}),
            (200, {"instances": {"actual_status": "running", "cur_state": "running"}}),
        ]
    )
    monkeypatch.setattr(vpa, "_api_json", lambda **_: next(calls))
    monkeypatch.setattr(vpa.time, "sleep", lambda _seconds: None)

    status, observations, _ = vpa._poll_instance(
        instance_id=47_890_266,
        api_key="secret",
        timeout_seconds=3_600,
        poll_interval_seconds=0,
    )

    assert status == "running"
    assert [row["status"] for row in observations] == ["unknown", "running"]
    assert observations[0]["specific_instance_absent"] is False


def test_vast_adapter_missing_grant_dominates_provider_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)

    def inventory_only_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        raise AssertionError("Vast create/search reached without opaque grant")

    monkeypatch.setattr(vpa, "_api_json", inventory_only_api)
    result = run_vast_provider_adapter(
        job_dir=tmp_path / "missing-grant",
        mode="live-startup-probe",
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["vast_side_effects_may_have_occurred"] is False
    assert "vast_provider_shared_admission_missing_or_invalid" in result["blockers"]


def test_vast_adapter_live_error_paths_are_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    unsupported = run_vast_provider_adapter(job_dir=tmp_path / "unsupported", mode="invalid")
    assert unsupported["status"] == "blocked"
    assert unsupported["blockers"] == ["unsupported_vast_adapter_mode:invalid"]

    def no_offer_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {"offers": []}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", no_offer_api)
    no_offer = run_vast_provider_adapter(
        job_dir=tmp_path / "no-offer",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert no_offer["status"] == "blocked"
    assert no_offer["blockers"] == ["no_vast_offer_at_or_below_max_hourly_rate"]

    no_compute_cap_offer = run_vast_provider_adapter(
        job_dir=tmp_path / "no-compute-cap-offer",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
        min_compute_cap=800,
    )
    assert no_compute_cap_offer["status"] == "blocked"
    assert no_compute_cap_offer["blockers"] == [
        "no_vast_offer_meeting_min_compute_cap",
        "no_vast_offer_at_or_below_max_hourly_rate",
    ]

    def no_allowed_offer_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 11,
                        "ask_contract_id": 11,
                        "gpu_name": "RTX A6000",
                        "gpu_ram_mb": 49140,
                        "dph_total": 0.40,
                        "driver_version": "580.159.03",
                        "machine_id": 111,
                    }
                ]
            }
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", no_allowed_offer_api)
    no_allowed_offer = run_vast_provider_adapter(
        job_dir=tmp_path / "no-allowed-offer",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
        allowed_machine_ids=[222],
    )
    assert no_allowed_offer["status"] == "blocked"
    assert no_allowed_offer["blockers"] == [
        "no_vast_offer_matching_allowed_machine_ids",
        "no_vast_offer_at_or_below_max_hourly_rate",
    ]

    def expensive_offer_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 10,
                        "ask_contract_id": 10,
                        "gpu_name": "RTX 4090",
                        "dph_total": 2.0,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", expensive_offer_api)
    original_session_budget_guard = vpa._session_budget_guard
    monkeypatch.setattr(
        vpa,
        "_session_budget_guard",
        lambda **kwargs: {
            "schema_version": "vast_session_budget_guard.v1",
            "generated_at": kwargs["generated_at"],
            "status": "passed",
            "blockers": [],
            "warnings": [],
        },
    )
    expensive = run_vast_provider_adapter(
        job_dir=tmp_path / "expensive",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        max_hourly_rate=3.0,
        hard_cap_usd=0.01,
        max_live_minutes=60,
        session_max_live_minutes=None,
    )
    assert expensive["status"] == "failed"
    assert expensive["blockers"] == ["selected_offer_projected_max_runtime_exceeds_hard_cap"]
    monkeypatch.setattr(vpa, "_session_budget_guard", original_session_budget_guard)

    def create_missing_id_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 20,
                        "ask_contract_id": 20,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/20/":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", create_missing_id_api)
    missing_id = run_vast_provider_adapter(
        job_dir=tmp_path / "missing-id",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert missing_id["status"] == "failed"
    assert missing_id["blockers"] == ["vast_create_response_missing_instance_id"]

    def failed_instance_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 30,
                        "ask_contract_id": 30,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/30/":
            return 200, {"new_contract": 300}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/300/":
            return 200, _created_instance_detail("failed", dph_total=0.2)
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", failed_instance_api)
    failed_instance = run_vast_provider_adapter(
        job_dir=tmp_path / "failed-instance",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert failed_instance["status"] == "failed"
    assert failed_instance["blockers"] == ["vast_instance_not_running:failed"]
    startup = _read_json(tmp_path / "failed-instance" / "vast_startup_probe_manifest.json")
    assert startup["blockers"] == ["vast_instance_status:failed"]

    def http_error_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        raise urllib.error.HTTPError(
            "https://vast.invalid",
            503,
            "unavailable",
            {},
            BytesIO(f"{secret} leaked".encode("utf-8")),
        )

    monkeypatch.setattr(vpa, "_api_json", http_error_api)
    http_error = run_vast_provider_adapter(
        job_dir=tmp_path / "http-error",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert http_error["status"] == "failed"
    assert http_error["http_status_code"] == 503
    assert secret not in http_error["vast_error"]

    def interrupt_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        raise KeyboardInterrupt

    monkeypatch.setattr(vpa, "_api_json", interrupt_api)
    interrupted = run_vast_provider_adapter(
        job_dir=tmp_path / "interrupted",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert interrupted["status"] == "blocked"
    assert interrupted["blockers"] == ["vast_probe_interrupted_before_completion"]


def test_vast_adapter_blocks_isaac_image_preflight_before_offer_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)
    result = run_vast_provider_adapter(
        job_dir=tmp_path / "image-preflight-blocked",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=True,
        use_vast_template_image=True,
        vast_template_hash_id=None,
        max_live_minutes=8,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["reason"] == "vast_isaac_image_startup_preflight_blocked"
    assert result["api_call_performed"] is False
    assert "vast_template_hash_required_when_using_template_image" in result["blockers"]
    assert "vast_template_image_cache_not_proven_for_short_live_window" in result["blockers"]
    teardown = _read_json(tmp_path / "image-preflight-blocked" / "vast_teardown_manifest.json")
    assert teardown["status"] == "not_required_isaac_image_startup_preflight_blocked"


def test_vast_adapter_signal_handler_ignore_raise_and_registration_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_EMPTY_OFFER_SEARCH_RETRY_ATTEMPTS_ENV, "0")
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("BLUEPRINT_VAST_IGNORE_LOCAL_SIGTERM_DURING_PROVIDER_RUN", "true")
    captured: dict[int, object] = {}

    def signal_with_restore_failure(signum: int, handler: object) -> object:
        if callable(handler):
            captured[signum] = handler
            return "previous-handler"
        raise OSError("restore failed")

    monkeypatch.setattr(vpa.signal, "signal", signal_with_restore_failure)

    def ignore_signal_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            sigint_handler = captured[vpa.signal.SIGINT]
            sigterm_handler = captured[vpa.signal.SIGTERM]
            assert callable(sigint_handler)
            assert callable(sigterm_handler)
            sigint_handler(vpa.signal.SIGINT, None)
            sigterm_handler(vpa.signal.SIGTERM, None)
            return 200, {"offers": []}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", ignore_signal_api)
    ignored = run_vast_provider_adapter(
        job_dir=tmp_path / "ignored-signal",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert ignored["status"] == "blocked"
    signal_manifest = _read_json(tmp_path / "ignored-signal" / "vast_signal_handling_manifest.json")
    assert signal_manifest["status"] == "ignored_local_probe_signal"
    assert signal_manifest["ignored_signal_counts"][str(vpa.signal.SIGINT)] == 1
    assert signal_manifest["ignored_signal_counts"][str(vpa.signal.SIGTERM)] == 1

    monkeypatch.delenv("BLUEPRINT_VAST_IGNORE_LOCAL_SIGTERM_DURING_PROVIDER_RUN", raising=False)
    captured.clear()
    monkeypatch.setattr(
        vpa.signal,
        "signal",
        lambda signum, handler: captured.setdefault(signum, handler) or "previous",
    )

    def raising_signal_api(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            handler = captured[vpa.signal.SIGINT]
            assert callable(handler)
            handler(vpa.signal.SIGINT, None)
            raise AssertionError("handler should raise before this line")
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", raising_signal_api)
    raised = run_vast_provider_adapter(
        job_dir=tmp_path / "raised-signal",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert raised["status"] == "blocked"
    assert raised["reason"] == "vast_probe_interrupted"

    monkeypatch.setattr(
        vpa.signal,
        "signal",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("registration failed")),
    )
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **kwargs: (
            (200, {"instances": []}) if kwargs["method"] == "GET" else (200, {"offers": []})
        ),
    )
    registration_failed = run_vast_provider_adapter(
        job_dir=tmp_path / "signal-registration-failed",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_max_live_minutes=None,
    )
    assert registration_failed["status"] == "blocked"
    assert registration_failed["blockers"] == ["no_vast_offer_at_or_below_max_hourly_rate"]


def test_vast_adapter_mocked_wam_bundle_marks_isaac_not_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    bundle = tmp_path / "wam-bundle.zip"
    _write_valid_wam_provider_bundle(bundle)

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 818,
                        "ask_contract_id": 818,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/818/":
            return 200, {"new_contract": 8181}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/8181/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/8181/":
            return 200, {"success": True, "result_url": "https://logs.example/wam"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 580.95.05, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_DOWNLOADED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:0\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "wam-live",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle_kind="wam",
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    isaac = _read_json(tmp_path / "wam-live" / "vast_isaac_smoke_result.json")
    assert isaac["status"] == "not_required"
    assert isaac["provider_bundle_kind"] == "wam"


def test_vast_adapter_isaac_ngc_missing_blocks_smoke_after_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv("NGC_API_KEY_FILE", str(tmp_path / "missing-ngc"))
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 919,
                        "ask_contract_id": 919,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/919/":
            assert "image_login" not in kwargs["payload"]
            return 200, {"new_contract": 9191}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/9191/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/9191/":
            return 200, {"success": True, "result_url": "https://logs.example/isaac-ngc"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 580.95.05, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "isaac-ngc-missing",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=True,
        isaac_image="nvcr.io/private/isaac:1",
        ngc_image_login_mode="always",
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )

    assert result["status"] == "completed"
    isaac = _read_json(tmp_path / "isaac-ngc-missing" / "vast_isaac_smoke_result.json")
    assert isaac["status"] == "blocked"
    assert "ngc_api_key_file_missing_or_empty_for_required_ngc_login" in isaac["blockers"]


def test_vast_adapter_provider_blockers_after_mocked_preflight_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_blueprint_bundle_preflight",
        lambda **kwargs: {
            "schema_version": vpa.VAST_BLUEPRINT_BUNDLE_PREFLIGHT_SCHEMA_VERSION,
            "generated_at": kwargs["generated_at"],
            "status": "passed",
            "blockers": [],
        },
    )

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 616,
                        "ask_contract_id": 616,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/616/":
            return 200, {"new_contract": 6161}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/6161/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/6161/":
            return 200, {"success": True, "result_url": "https://logs.example/provider-blockers"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 580.95.05, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "provider-blockers",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        max_live_minutes=20,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    provider = _read_json(tmp_path / "provider-blockers" / "vast_provider_command_result.json")
    assert "blueprint_bundle_execution_requires_isaac_smoke_path" in provider["blockers"]
    assert "isaac_provider_runtime_bundle_missing" not in provider["blockers"]
    assert "provider_bundle_fetch_url_missing" in provider["blockers"]
    assert "provider_output_put_url_missing" in provider["blockers"]


def test_vast_adapter_run_clears_stale_artifacts_and_blocks_session_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    job_dir = tmp_path / "stale-job"
    job_dir.mkdir()
    stale_names = [
        "vast_offer_selection_manifest.json",
        "vast_startup_probe_manifest.json",
        "vast_isaac_smoke_result.json",
        "vast_final_validation.json",
        "vast_session_budget_guard.json",
    ]
    for stale_name in stale_names:
        (job_dir / stale_name).write_text('{"stale": true}', encoding="utf-8")
    (job_dir / "vast_runtime_phase_log.jsonl").write_text('{"phase":"old"}\n', encoding="utf-8")
    stale_output = job_dir / "provider_runtime_output.zip"
    stale_output.write_bytes(b"old-provider-output")
    budget = tmp_path / "budget.json"
    budget.write_text(
        json.dumps(
            {
                "attempts": [
                    {
                        "actual_live_runtime_seconds_observed_by_adapter": 60,
                        "estimated_cost_usd": 3.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = run_vast_provider_adapter(
        job_dir=job_dir,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        session_budget_ledger_path=budget,
        session_max_live_minutes=10,
        hard_cap_usd=1.0,
        provider_runtime_output_zip=stale_output,
        provider_output_get_url="https://object.example/current-attempt.zip",
    )

    assert result["status"] == "blocked"
    assert result["reason"] == "vast_session_budget_guard_blocked"
    assert result["provider_create_attempted"] is False
    guard = _read_json(job_dir / "vast_session_budget_guard.json")
    assert "session_estimated_spend_hard_cap_exhausted" in guard["blockers"]
    preservation = _read_json(job_dir / "vast_latest_attempt_preservation_manifest.json")
    assert preservation["reason"] == "preserve_existing_live_attempt_before_new_vast_run"
    assert preservation["raw_secret_values_recorded"] is False
    assert "vast_runtime_phase_log.jsonl" in preservation["copied_artifacts"]
    assert "vast_startup_probe_manifest.json" in preservation["copied_artifacts"]
    assert "provider_runtime_output.zip" in preservation["copied_artifacts"]
    preserved_dir = Path(preservation["preserve_dir"])
    assert (preserved_dir / "vast_runtime_phase_log.jsonl").read_text(
        encoding="utf-8"
    ) == '{"phase":"old"}\n'
    assert json.loads(
        (preserved_dir / "vast_startup_probe_manifest.json").read_text(encoding="utf-8")
    ) == {"stale": True}
    assert (preserved_dir / "provider_runtime_output.zip").read_bytes() == b"old-provider-output"
    assert not stale_output.exists()
    assert (job_dir / "vast_runtime_phase_log.jsonl").read_text(encoding="utf-8") != (
        '{"phase":"old"}\n'
    )


@pytest.mark.parametrize("gpu_name", ["GTX 1080", "RTX 4090"])
def test_vast_adapter_non_rt_gpu_and_gpu_failure_block_isaac_and_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gpu_name: str,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv("NGC_API_KEY_FILE", str(tmp_path / "missing-ngc-key"))
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    bundle = tmp_path / "bundle.zip"
    _write_valid_provider_bundle(bundle)
    api_calls = []

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        api_calls.append((kwargs["method"], kwargs["path"]))
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 606,
                        "ask_contract_id": 606,
                        "gpu_name": gpu_name,
                        "dph_total": 0.2,
                        "driver_version": "565.57.01",
                        "machine_id": 6060,
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/606/":
            return 200, {"new_contract": 6061}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "GET":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/6061/":
            return 200, {"success": True, "result_url": "https://logs.example/non-rt"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "nvidia-smi: command not found\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "non-rt",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
    )

    assert result["status"] == "blocked"
    manifest = _read_json(tmp_path / "non-rt" / "vast_offer_selection_manifest.json")
    assert manifest["require_isaac_rt_candidate"] is True
    if gpu_name == "GTX 1080":
        assert result["continuing_spend_from_this_run"] is False
        assert ("PUT", "/asks/606/") not in api_calls
        assert manifest["selected_offer"] is None and manifest["quality_filtered_offer_count"] == 0
        assert manifest["blockers"] == ["no_vast_offer_with_required_isaac_rt_capability"]
        assert result["blockers"] == manifest["blockers"]
        return
    assert ("PUT", "/asks/606/") in api_calls
    isaac = _read_json(tmp_path / "non-rt" / "vast_isaac_smoke_result.json")
    assert "selected_gpu_not_in_isaac_rt_candidate_allowlist" not in isaac["blockers"]
    assert "ngc_api_key_file_missing_or_empty_for_required_ngc_login" not in isaac["blockers"]
    assert "gpu_sanity_not_proven" in isaac["blockers"]
    provider = _read_json(tmp_path / "non-rt" / "vast_provider_command_result.json")
    assert "provider_bundle_start_marker_missing" in provider["blockers"]


def test_vast_adapter_provider_marker_missing_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    ngc_key = tmp_path / "ngc_api_key"
    _write_secret(ngc_key, "secret-ngc-key")
    monkeypatch.setenv("NGC_API_KEY_FILE", str(ngc_key))
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    bundle = tmp_path / "bundle.zip"
    _write_valid_provider_bundle(bundle)

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "POST":
            return 200, {
                "offers": [
                    {
                        "id": 707,
                        "ask_contract_id": 707,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/707/":
            return 200, {"new_contract": 7071}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "GET":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/7071/":
            return 200, {"success": True, "result_url": "https://logs.example/missing-markers"}
        if kwargs["method"] == "DELETE":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 580.95.05, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_ISAAC_SMOKE_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_BLOCKED:download_failed:23\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "missing-markers",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        public_image=DEFAULT_ISAAC_IMAGE,
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
    )

    assert result["status"] == "blocked"
    provider = _read_json(tmp_path / "missing-markers" / "vast_provider_command_result.json")
    assert "provider_bundle_start_marker_missing" in provider["blockers"]
    assert "provider_entrypoint_start_marker_missing" in provider["blockers"]
    assert "provider_output_upload_marker_missing" in provider["blockers"]
    assert "provider_remote_blocker:download_failed:23" in provider["blockers"]


def test_vast_adapter_blueprint_bundle_requires_isaac_smoke_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "bundle.zip"
    _write_valid_provider_bundle(bundle)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "bundle-needs-isaac",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_isaac_smoke=False,
        enable_blueprint_bundle=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["reason"] == "vast_blueprint_bundle_preflight_blocked"
    provider = _read_json(tmp_path / "bundle-needs-isaac" / "vast_provider_command_result.json")
    assert provider["blockers"] == ["blueprint_bundle_execution_requires_isaac_smoke_path"]
    offer = _read_json(tmp_path / "bundle-needs-isaac" / "vast_offer_selection_manifest.json")
    assert offer["offer_search_performed"] is False


def test_vast_adapter_main_prints_success_and_blocked_statuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, object]] = []

    def fake_success(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return {"status": "completed", "vast_instance_ids": [1, 2]}

    monkeypatch.setattr(vpa, "run_vast_provider_adapter", fake_success)
    assert (
        vpa.main(
            [
                "--job-dir",
                str(tmp_path / "cli-success"),
                "--mode",
                "live-startup-probe",
                "--allow-vast-api-call",
                "--allow-vast-instance-launch",
                "--provider-bundle",
                str(tmp_path / "bundle.zip"),
                "--provider-bundle-url",
                "https://example.invalid/bundle.zip?token=abc",
                "--provider-output-put-url",
                "https://example.invalid/out.zip?token=abc",
                "--provider-runtime-output-zip",
                str(tmp_path / "out.zip"),
                "--enable-isaac-smoke",
                "--enable-blueprint-bundle",
                "--vast-launch-mode",
                "args",
                "--ngc-image-login-mode",
                "never",
                "--disk-gb",
                "64",
                "--poll-interval-seconds",
                "0",
                "--startup-timeout-seconds",
                "1",
                "--heartbeat-no-progress-seconds",
                "2",
                "--machine-avoidlist",
                str(tmp_path / "avoid.json"),
                "--session-budget-ledger",
                str(tmp_path / "session-cost.json"),
                "--session-max-live-minutes",
                "12",
                "--verify-staging-urls",
                "--allow-staging-output-put-probe",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "legacy_vast_provider_mutation_cli_disabled" in captured.err
    assert calls == []

    def fake_blocked(**_kwargs):  # type: ignore[no-untyped-def]
        return {"status": "blocked", "vast_instance_ids": [], "blockers": ["blocked"]}

    monkeypatch.setattr(vpa, "run_vast_provider_adapter", fake_blocked)
    assert vpa.main(["--job-dir", str(tmp_path / "cli-blocked")]) == 1
    blocked_output = capsys.readouterr().out
    assert "status=blocked" in blocked_output
    assert "blockers=blocked" in blocked_output


def test_vast_adapter_remaining_small_helper_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vpa._redact_runtime_value(["token=abc"], ["abc"]) == [f"token={vpa.REDACTED_SECRET}"]
    assert vpa._provider_url_public_blocker("https://8.8.8.8/bundle.zip", "bundle") is None

    class HeaderSocket:
        def __init__(self, chunks: list[bytes]) -> None:
            self.chunks = chunks
            self.closed = False
            self.sent = b""

        def recv(self, _size: int) -> bytes:
            return self.chunks.pop(0) if self.chunks else b""

        def settimeout(self, _timeout: int) -> None:
            return None

        def sendall(self, data: bytes) -> None:
            self.sent += data

        def close(self) -> None:
            self.closed = True

    assert vpa._read_http_headers_from_socket(HeaderSocket([b""])) == (None, {})
    assert vpa._read_http_headers_from_socket(
        HeaderSocket([b"HTTP/1.1 nope\r\nX-Test: yes\r\n\r\n"])
    ) == (None, {"X-Test": "yes"})

    monkeypatch.setattr(vpa, "_resolve_public_dns_a_records", lambda *_, **__: [])
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    assert vpa._head_with_public_dns_fallback("https://example.com/file", timeout_seconds=1)[
        "blockers"
    ] == ["provider_bundle_fetch_url_public_dns_fallback_failed"]

    raw_sock = HeaderSocket([b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n"])
    monkeypatch.setattr(vpa, "_resolve_public_dns_a_records", lambda *_, **__: ["8.8.8.8"])
    monkeypatch.setattr(vpa.socket, "create_connection", lambda *_, **__: raw_sock)
    http_head = vpa._head_with_public_dns_fallback("http://example.com/file", timeout_seconds=1)
    assert http_head["status"] == "passed"
    assert raw_sock.closed is True

    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._isaac_image_startup_preflight(
            job_dir=tmp_path / "bad-image-kind",
            generated_at="2026-06-20T00:00:00Z",
            enable_isaac_smoke=True,
            enable_blueprint_bundle=False,
            provider_bundle_kind="bad",
            selected_container_image=DEFAULT_ISAAC_IMAGE,
            vast_template_hash_id=None,
            use_vast_template_image=False,
            max_live_minutes=5,
            allow_cold_isaac_image_pull=True,
            min_cold_isaac_pull_live_minutes=10,
        )
    missing_template = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path / "missing-template",
        generated_at="2026-06-20T00:00:00Z",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=False,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id=None,
        use_vast_template_image=True,
        max_live_minutes=5,
        allow_cold_isaac_image_pull=True,
        min_cold_isaac_pull_live_minutes=10,
    )
    assert "vast_template_hash_required_when_using_template_image" in missing_template["blockers"]
    assert (
        "vast_template_image_cache_not_proven_for_short_live_window" in missing_template["blockers"]
    )
    short_pull = vpa._isaac_image_startup_preflight(
        job_dir=tmp_path / "short-pull",
        generated_at="2026-06-20T00:00:00Z",
        enable_isaac_smoke=True,
        enable_blueprint_bundle=False,
        provider_bundle_kind="isaac",
        selected_container_image=DEFAULT_ISAAC_IMAGE,
        vast_template_hash_id=None,
        use_vast_template_image=False,
        max_live_minutes=5,
        allow_cold_isaac_image_pull=True,
        min_cold_isaac_pull_live_minutes=10,
    )
    assert "cold_official_isaac_image_pull_live_window_too_short" in short_pull["blockers"]

    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._resolve_launch_mode(
            requested="auto",
            enable_isaac_smoke=False,
            enable_blueprint_bundle=True,
            provider_bundle_kind="bad",
        )
    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        vpa._probe_shell_script(
            "https://heartbeat.example",
            enable_blueprint_bundle=True,
            provider_bundle_kind="bad",
        )

    monkeypatch.setenv(vpa.VAST_FORWARD_SECRET_ENV_VARS_ENV, "SAFE_NAME,API_TOKEN,OTHER_SECRET")
    monkeypatch.setenv("API_TOKEN", "token-secret")
    monkeypatch.setenv("OTHER_SECRET", "other-secret")
    env = vpa._probe_env(job_dir=tmp_path / "env", enable_isaac_smoke=False)
    assert env["API_TOKEN"] == "token-secret"
    assert env["OTHER_SECRET"] == "other-secret"
    assert vpa._forwarded_secret_values() == ["token-secret", "other-secret"]

    monkeypatch.delenv(vpa.VAST_FORWARD_SECRET_ENV_VARS_ENV, raising=False)
    hf_token_file = tmp_path / "hf_token"
    _write_secret(hf_token_file, "hf-secret-token")
    monkeypatch.setenv(vpa.HF_TOKEN_FILE_ENV, str(hf_token_file))
    hf_env = vpa._probe_env(job_dir=tmp_path / "hf-env", enable_isaac_smoke=False)
    assert hf_env["HF_TOKEN"] == "hf-secret-token"
    assert hf_env["HUGGING_FACE_HUB_TOKEN"] == "hf-secret-token"
    assert hf_env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert vpa._forwarded_secret_values() == ["hf-secret-token"]
    summary = vpa._create_request_summary(
        {"env": hf_env},
        secret_values=vpa._forwarded_secret_values(),
    )
    assert summary["raw_payload_redacted"]["env"]["HF_TOKEN"] == vpa.REDACTED_SECRET_FIELD
    assert (
        summary["raw_payload_redacted"]["env"]["HUGGING_FACE_HUB_TOKEN"]
        == vpa.REDACTED_SECRET_FIELD
    )

    public_env = vpa._probe_env(
        job_dir=tmp_path / "public-model-env",
        enable_isaac_smoke=False,
        forward_hf_token=False,
    )
    assert "HF_TOKEN" not in public_env
    assert "HUGGING_FACE_HUB_TOKEN" not in public_env

    with pytest.raises(ValueError, match="unsupported_provider_bundle_kind"):
        run_vast_provider_adapter(job_dir=tmp_path / "bad-kind", provider_bundle_kind="bad")
    assert vpa._release_vast_launch_lock(None) is None


def test_vast_adapter_bundle_ffprobe_instance_and_validation_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_bundle = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "missing-bundle",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=tmp_path / "missing.zip",
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "isaac_provider_runtime_bundle_missing" in missing_bundle["blockers"]

    bad_zip = tmp_path / "bad-runtime.zip"
    bad_zip.write_text("not a zip", encoding="utf-8")
    bad_zip_preflight = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "bad-zip",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=bad_zip,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert any(
        blocker.startswith("provider_runtime_bundle_zip_inspection_failed:")
        for blocker in bad_zip_preflight["blockers"]
    )

    incomplete_zip = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("provider_runtime/run_isaac_realistic_runtime.sh", "echo no fallback")
    incomplete = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "incomplete",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=incomplete_zip,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_required_entries_missing" in incomplete["blockers"]
    assert "provider_entrypoint_missing_runtime_result_crash_fallback" in incomplete["blockers"]
    assert "provider_runner_missing_isaac_simulation_app_smoke" in incomplete["blockers"]

    integrity_zip = tmp_path / "integrity.zip"
    _write_valid_provider_bundle(integrity_zip)
    original_zipfile = vpa.zipfile.ZipFile

    class IntegrityZip:
        def __init__(self, *args, **kwargs):
            self.inner = original_zipfile(*args, **kwargs)

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, *args):
            return self.inner.__exit__(*args)

        def namelist(self):
            return self.inner.namelist()

        def read(self, name):
            return self.inner.read(name)

        def testzip(self):
            return "provider_runtime/run_isaac_realistic_runtime.sh"

    monkeypatch.setattr(vpa.zipfile, "ZipFile", IntegrityZip)
    integrity = vpa._blueprint_bundle_preflight(
        job_dir=tmp_path / "integrity",
        generated_at="2026-06-20T00:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=True,
        provider_bundle_kind="isaac",
        bundle_path=integrity_zip,
        provider_bundle_url="https://example.invalid/bundle.zip",
        provider_output_put_url="https://example.invalid/out.zip",
    )
    assert "provider_runtime_bundle_zip_integrity_failed" in integrity["blockers"]
    monkeypatch.setattr(vpa.zipfile, "ZipFile", original_zipfile)

    assert vpa._instance_list_rows({"instances": {"a": {"status": "running"}, "b": "skip"}}) == [
        {"status": "running"}
    ]
    assert vpa._instance_list_rows({"instances": {"status": "running"}}) == [{"status": "running"}]
    assert vpa._instance_list_rows({"results": [{"status": "running"}, "skip"]}) == [
        {"status": "running"}
    ]
    assert vpa._instance_list_rows({"data": {"one": {"status": "running"}}}) == [
        {"status": "running"}
    ]
    assert vpa._instance_list_rows({"status": "running"}) == [{"status": "running"}]
    assert vpa._instance_list_rows({"other": True}) == []

    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (_ for _ in ()).throw(RuntimeError("inventory down")),
    )
    inventory = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "inventory",
        generated_at="2026-06-20T00:00:00Z",
        api_key="secret",
    )
    assert inventory["blockers"] == ["vast_prelaunch_inventory_query_failed"]

    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(vpa.shutil, "which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("ffprobe crashed")),
    )
    assert vpa._ffprobe_video(video)["blockers"] == ["ffprobe_failed:RuntimeError"]
    monkeypatch.setattr(
        vpa.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=2,
            stdout="{bad json",
            stderr="bad",
        ),
    )
    blocked_probe = vpa._ffprobe_video(video)
    assert {
        "ffprobe_returncode:2",
        "ffprobe_json_parse_failed",
        "mp4_duration_not_positive",
        "mp4_frame_count_not_positive",
    }.issubset(set(blocked_probe["blockers"]))

    mp4_zip = tmp_path / "mp4s.zip"
    with zipfile.ZipFile(mp4_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("camera.mp4", b"fake")
    monkeypatch.setattr(
        vpa, "_ffprobe_video", lambda path: {"status": "blocked", "blockers": ["bad"]}
    )
    invalid_mp4 = vpa._inspect_provider_runtime_output_zip(
        mp4_zip,
        video_extract_dir=tmp_path / "extract",
        expected_video_count=2,
    )
    assert (
        "ffprobe_validation_failed_for_one_or_more_mp4s"
        in invalid_mp4["mp4_validation"]["blockers"]
    )
    no_extract = vpa._inspect_provider_runtime_output_zip(mp4_zip)
    assert no_extract["mp4_validation"]["blockers"] == ["mp4_ffprobe_validation_not_requested"]

    stale_video = tmp_path / "blocked-video" / "vast_video_smoke_result.json"
    stale_video.parent.mkdir()
    stale_video.write_text("{bad json", encoding="utf-8")
    vpa._write_blocked_phase_artifacts(
        job_dir=stale_video.parent,
        generated_at="2026-06-20T00:00:00Z",
        provider_reason="blocked",
    )
    assert _read_json(stale_video)["status"] == "blocked"

    validation_dir = tmp_path / "video-validation"
    validation_dir.mkdir()
    for name in (
        "vast_runtime_discovery.json",
        "vast_provider_plan.json",
        "vast_offer_selection_manifest.json",
        "vast_budget_ledger.json",
        "vast_startup_probe_manifest.json",
        "vast_gpu_sanity_report.json",
        "vast_isaac_smoke_result.json",
        "vast_provider_command_result.json",
        "vast_teardown_manifest.json",
    ):
        (validation_dir / name).write_text("{}", encoding="utf-8")
    (validation_dir / "vast_runtime_phase_log.jsonl").write_text(
        "\n".join(json.dumps({"phase": phase}) for phase in vpa.VAST_REQUIRED_PHASES) + "\n",
        encoding="utf-8",
    )
    (validation_dir / "vast_video_smoke_result.json").write_text("{bad json", encoding="utf-8")
    validation = vpa._final_validation(
        job_dir=validation_dir,
        generated_at="2026-06-20T00:00:00Z",
        instance_ids=[],
        continuing_spend=False,
        estimated_cost_usd=0.0,
        hard_cap_usd=1.0,
    )
    assert "json_parse_errors" in validation["blockers"]


def test_vast_adapter_run_preflight_and_wam_live_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)
    image_blocked = run_vast_provider_adapter(
        job_dir=tmp_path / "image-blocked",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=True,
        allow_cold_isaac_image_pull=False,
        session_max_live_minutes=None,
    )
    assert image_blocked["reason"] == "vast_isaac_image_startup_preflight_blocked"
    assert image_blocked["api_call_performed"] is False

    secret = _configure_live_gates(tmp_path, monkeypatch)
    wam_bundle = tmp_path / "wam.zip"
    _write_valid_wam_provider_bundle(wam_bundle)
    mutation_order: list[str] = []
    drop_bundle_after_preflight = {"enabled": True}

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": []}
        if kwargs["method"] == "POST":
            mutation_order.append("offer_search")
            return 200, {
                "offers": [
                    {
                        "id": 808,
                        "ask_contract_id": 808,
                        "gpu_name": "RTX 4090",
                        "dph_total": 0.2,
                        "driver_version": "580.95.05",
                    }
                ]
            }
        if kwargs["method"] == "PUT" and kwargs["path"] == "/asks/808/":
            mutation_order.append("provider_create")
            return 200, {"new_contract": 8081}
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/8081/":
            return 200, _created_instance_detail(dph_total=0.2)
        if kwargs["method"] == "PUT" and kwargs["path"] == "/instances/request_logs/8081/":
            return 200, {"success": True, "result_url": "https://logs.example/wam"}
        if kwargs["method"] == "DELETE":
            mutation_order.append("provider_delete")
            return 200, {"success": True}
        raise AssertionError(kwargs)

    def consume_authorization() -> dict[str, object]:
        mutation_order.append("authorization_consumed")
        if drop_bundle_after_preflight["enabled"]:
            wam_bundle.unlink()
        return {"status": "consumed", "blockers": []}

    original_write_json = vpa.write_json

    def reject_write_between_consumption_and_create(*args, **kwargs):  # type: ignore[no-untyped-def]
        if "authorization_consumed" in mutation_order and "provider_create" not in mutation_order:
            raise AssertionError("fallible evidence write occurred after authorization consumption")
        return original_write_json(*args, **kwargs)

    monkeypatch.setattr(vpa, "write_json", reject_write_between_consumption_and_create)

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(
        vpa,
        "_fetch_text",
        lambda *_args, **_kwargs: (
            "BLUEPRINT_VAST_HEARTBEAT_OK\n"
            "RTX 4090, 580.95.05, 24564 MiB\n"
            "BLUEPRINT_VAST_GPU_SANITY_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n"
            "BLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
            "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n"
            "BLUEPRINT_VAST_ONSTART_DONE\n"
        ),
    )
    wam = run_vast_provider_adapter(
        job_dir=tmp_path / "wam-live",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=wam_bundle,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_isaac_smoke=False,
        enable_blueprint_bundle=True,
        provider_bundle_kind="wam",
        pre_provider_mutation_hook=consume_authorization,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )
    assert wam["status"] == "blocked"
    assert wam["reason"] == "vast_blueprint_video_smoke_blocked"
    assert mutation_order.index("offer_search") < mutation_order.index("authorization_consumed")
    assert mutation_order.index("authorization_consumed") < mutation_order.index("provider_create")
    assert wam["pre_provider_mutation_hook_result"]["status"] == "consumed"
    assert (
        "provider_runtime_bundle_missing"
        not in _read_json(tmp_path / "wam-live" / "vast_provider_command_result.json")["blockers"]
    )
    assert (
        _read_json(tmp_path / "wam-live" / "vast_isaac_smoke_result.json")["status"]
        == "not_required"
    )

    monkeypatch.setattr(
        vpa,
        "record_terminal_lifecycle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("journal write failed")),
    )
    _write_valid_wam_provider_bundle(wam_bundle)
    drop_bundle_after_preflight["enabled"] = False
    delete_count_before = mutation_order.count("provider_delete")
    lifecycle_failed = run_vast_provider_adapter(
        job_dir=tmp_path / "wam-lifecycle-failed",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        provider_bundle=wam_bundle,
        provider_bundle_url="https://example.invalid/wam.zip",
        provider_output_put_url="https://example.invalid/out.zip",
        enable_isaac_smoke=False,
        enable_blueprint_bundle=True,
        provider_bundle_kind="wam",
        retain_instance_on_runtime_failure=True,
        pre_provider_mutation_hook=consume_authorization,
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )
    assert lifecycle_failed["status"] == "failed"
    assert lifecycle_failed["reason"] == "retained_gpu_lifecycle_record_failed"
    assert mutation_order.count("provider_delete") == delete_count_before + 1
    lifecycle_teardown = _read_json(
        tmp_path / "wam-lifecycle-failed" / "vast_teardown_manifest.json"
    )
    assert lifecycle_teardown["continuing_spend_from_this_run"] is False
    assert lifecycle_teardown["runner_gpu_teardown_completed"] is True

    monkeypatch.setenv("NGC_API_KEY_FILE", str(tmp_path / "missing-ngc-key"))
    ngc_missing = run_vast_provider_adapter(
        job_dir=tmp_path / "ngc-missing",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=True,
        enable_blueprint_bundle=False,
        ngc_image_login_mode="always",
        poll_interval_seconds=0,
        startup_timeout_seconds=10,
        session_max_live_minutes=None,
    )
    assert ngc_missing["status"] == "completed"
    isaac = _read_json(tmp_path / "ngc-missing" / "vast_isaac_smoke_result.json")
    assert "ngc_api_key_file_missing_or_empty_for_required_ngc_login" in isaac["blockers"]


def _running_liveness(**_kwargs):  # type: ignore[no-untyped-def]
    return {"observed": True, "status": "running", "exited": False, "probe_error": None}


@pytest.fixture
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """The poll loop sleeps a floor of one second plus five before each fetch."""
    monkeypatch.setattr(vpa.time, "sleep", lambda *_a, **_k: None)


def test_request_logs_aborts_when_the_log_channel_never_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """A log transport that never once succeeded is not a silent workload.

    Observed on a live paid run: 34 consecutive polls returned HTTP 200 from the
    Vast API with a result_url, and every fetch of that URL returned 403. The
    instance reported ``running`` for the entire twenty-minute window, so the
    workload was never shown to have failed -- but the run was torn down and
    reported as ``vast_probe_failed``, which named the workload.
    """
    fetches = {"count": 0}

    def fake_fetch(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        fetches["count"] += 1
        raise RuntimeError("HTTPError: HTTP Error 403: Forbidden")

    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch)
    monkeypatch.setattr(vpa, "_instance_liveness", _running_liveness)

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=999,
        no_progress_seconds=1200,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        log_transport_failure_limit=6,
    )

    assert result["break_reason"] == "log_transport_unavailable"
    assert result["log_bytes_ever_read"] is False
    assert result["log_transport_failure_streak"] == 6
    assert "403" in str(result["last_log_transport_error"])
    # Six polls, not the full no-progress window: the paid instance is torn down
    # in about a minute instead of twenty.
    assert fetches["count"] == 6


def test_request_logs_tolerates_a_transient_transport_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """One API glitch must not kill a run whose logs are otherwise readable."""
    texts = iter(["", "", "BLUEPRINT_VAST_ONSTART_DONE"])

    def fake_fetch(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        value = next(texts)
        if value == "":
            raise RuntimeError("HTTPError: HTTP Error 403: Forbidden")
        return value

    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch)
    monkeypatch.setattr(vpa, "_instance_liveness", _running_liveness)

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=999,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        log_transport_failure_limit=6,
    )

    assert result["break_reason"] == "success_marker_found"


def test_request_logs_does_not_abort_on_a_readable_but_empty_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """A working channel over a quiet workload is the no-progress watchdog's job."""
    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_a, **_k: "")
    monkeypatch.setattr(vpa, "_instance_liveness", _running_liveness)

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=30,
        no_progress_seconds=1,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        log_transport_failure_limit=6,
    )

    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["log_transport_failure_streak"] == 0


def test_request_logs_streak_resets_once_bytes_are_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """After a successful read the channel is proven; later 403s are not fatal."""
    steps = iter(["BLUEPRINT_WAM_RUNTIME_PHASE: start", None, None, None, None, None, None, None])

    def fake_fetch(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        value = next(steps)
        if value is None:
            raise RuntimeError("HTTPError: HTTP Error 403: Forbidden")
        return value

    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch)
    monkeypatch.setattr(vpa, "_instance_liveness", _running_liveness)

    result = vpa._request_logs_and_fetch(
        instance_id=123,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=30,
        no_progress_seconds=1,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        log_transport_failure_limit=6,
    )

    assert result["log_bytes_ever_read"] is True
    assert result["break_reason"] == "no_log_progress_timeout"


def test_instance_liveness_retains_the_provider_ssh_endpoint() -> None:
    """The one observation path that does not require the workload to cooperate.

    A live paid run went twenty minutes with every observation channel silent --
    log fetch 403, echo endpoint unmarked, worker endpoint discovery pending --
    while the instance reported `running`. All three depend on the workload
    phoning home, so a workload that never starts is unobservable and the run
    reports a verdict about a render that may never have run.

    The provider hands us an SSH endpoint on the same call the liveness probe
    already makes. It was being discarded.
    """
    payload = {
        "instances": [
            {
                "id": 47574163,
                "actual_status": "running",
                "ssh_host": "ssh5.vast.ai",
                "ssh_port": 41234,
            }
        ]
    }

    liveness = vpa._instance_liveness_from_payload(payload, instance_id=47574163)

    assert liveness["status"] == "running"
    assert liveness["ssh_host"] == "ssh5.vast.ai"
    assert liveness["ssh_port"] == 41234


def test_instance_liveness_prefers_reachable_direct_ssh_mapping_over_relay() -> None:
    """Warm proof must not strand a reachable pod behind a broken Vast relay."""

    payload = {
        "instances": [
            {
                "id": 49042956,
                "actual_status": "running",
                "ssh_host": "ssh1.vast.ai",
                "ssh_port": 12956,
                "public_ipaddr": "50.175.95.210",
                "ports": {
                    "22/tcp": [
                        {"HostIp": "0.0.0.0", "HostPort": "53055"},
                        {"HostIp": "::", "HostPort": "53055"},
                    ]
                },
            }
        ]
    }

    liveness = vpa._instance_liveness_from_payload(payload, instance_id=49042956)

    assert liveness["status"] == "running"
    assert liveness["ssh_host"] == "50.175.95.210"
    assert liveness["ssh_port"] == 53055


def test_instance_liveness_endpoint_is_absent_not_invented() -> None:
    """A provider row without an endpoint must not fabricate one."""
    payload = {"instances": [{"id": 1, "actual_status": "running"}]}

    liveness = vpa._instance_liveness_from_payload(payload, instance_id=1)

    assert liveness["ssh_host"] is None
    assert liveness["ssh_port"] is None


def test_instance_liveness_classifies_unresolvable_gpu_cdi_device() -> None:
    payload = {
        "instances": {
            "id": 48315465,
            "actual_status": "created",
            "cur_state": "running",
            "status_msg": (
                "OCI runtime create failed: failed to inject CDI devices: "
                "unresolvable CDI devices D.example/gpu=5"
            ),
        }
    }

    liveness = vpa._instance_liveness_from_payload(payload, instance_id=48315465)

    assert liveness["status"] == "created"
    assert liveness["exited"] is False
    assert liveness["terminal_startup_error"] == "vast_gpu_cdi_device_unresolvable"


def test_request_logs_stops_immediately_on_unresolvable_gpu_cdi_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    calls = {"logs": 0, "liveness": 0}

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        if kwargs["method"] == "PUT":
            calls["logs"] += 1
            return 200, {"result_url": "https://example.invalid/log.txt"}
        calls["liveness"] += 1
        return 200, {
            "instances": {
                "actual_status": "created",
                "cur_state": "running",
                "status_msg": (
                    "failed to inject CDI devices: unresolvable CDI devices "
                    "D.example/gpu=5"
                ),
            }
        }

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_args, **_kwargs: "")

    result = vpa._request_logs_and_fetch(
        instance_id=48315465,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=10,
        max_wait_seconds=420,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        no_progress_seconds=1800,
    )

    assert calls == {"logs": 1, "liveness": 1}
    assert result["break_reason"] == "vast_gpu_cdi_device_unresolvable"
    assert result["terminal_startup_error"] == "vast_gpu_cdi_device_unresolvable"
    assert result["log_poll_attempts"][0]["terminal_startup_error"] == (
        "vast_gpu_cdi_device_unresolvable"
    )


@pytest.mark.parametrize("instances", ([], None))
def test_instance_liveness_recognizes_provider_absence_envelopes(instances) -> None:
    """The detail endpoint returns either empty shape after destruction."""

    liveness = vpa._instance_liveness_from_payload(
        {"instances": instances}, instance_id=48237576
    )

    assert liveness == {
        "probe_error": None,
        "observed": True,
        "status": "absent",
        "exited": True,
        "ssh_host": None,
        "ssh_port": None,
    }


def test_request_logs_reports_the_endpoint_for_an_unobservable_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """When we abort on a dead log channel, hand back the way in."""

    def fake_fetch(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("HTTPError: HTTP Error 403: Forbidden")

    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", fake_fetch)
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_k: {
            "observed": True,
            "status": "running",
            "exited": False,
            "probe_error": None,
            "ssh_host": "ssh5.vast.ai",
            "ssh_port": 41234,
        },
    )

    result = vpa._request_logs_and_fetch(
        instance_id=47574163,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=30,
        no_progress_seconds=1200,
        success_markers=["BLUEPRINT_VAST_ONSTART_DONE"],
        log_transport_failure_limit=3,
    )

    assert result["break_reason"] == "log_transport_unavailable"
    # Without this a human has no way to reach an instance we are still paying
    # for, and the forensic trail ends at "403".
    assert result["instance_ssh_host"] == "ssh5.vast.ai"
    assert result["instance_ssh_port"] == 41234
    assert result["workload_independent_access_recorded"] is True


def test_request_logs_marks_access_unrecorded_when_the_provider_omits_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_sleep: None,
) -> None:
    """An unobservable instance with no way in is a distinct, worse state."""
    monkeypatch.setattr(
        vpa, "_api_json", lambda **_k: (200, {"result_url": "https://example.invalid/log.txt"})
    )
    monkeypatch.setattr(
        vpa, "_fetch_text", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("403"))
    )
    monkeypatch.setattr(vpa, "_instance_liveness", _running_liveness)

    result = vpa._request_logs_and_fetch(
        instance_id=1,
        api_key="secret",
        output_log_path=tmp_path / "onstart.log",
        secret_values=["secret"],
        wait_seconds=0,
        retry_interval_seconds=0,
        max_wait_seconds=30,
        no_progress_seconds=1200,
        success_markers=["done"],
        log_transport_failure_limit=3,
    )

    assert result["workload_independent_access_recorded"] is False
    assert result["instance_ssh_host"] is None


def _dead_log_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exactly the 2026-08-12 shape: HTTP 200 with a result_url, every fetch of
    that url 403s, instance reports running throughout."""

    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa,
        "_api_json",
        lambda **_: (200, {"result_url": "https://logs.example/result"}),
    )

    def _forbidden(*_args, **_kwargs):
        raise OSError("HTTP Error 403: Forbidden")

    monkeypatch.setattr(vpa, "_fetch_text", _forbidden)
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_kwargs: {
            "observed": True,
            "status": "running",
            "exited": False,
            "probe_error": None,
            "ssh_host": "ssh.example",
            "ssh_port": 22,
        },
    )


def test_an_unreadable_log_channel_no_longer_ends_a_run_that_has_a_second_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workload's output lands in object storage, on a channel that has
    nothing to do with Vast's log API. A dead log channel is a loss of
    narration, not a loss of the result."""

    _dead_log_transport(monkeypatch)
    polls = {"count": 0}

    def _probe() -> bool:
        polls["count"] += 1
        # Absent while the render runs, present once it uploads.
        return polls["count"] >= 4

    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "dead-logs.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=600,
        success_markers=["SUCCESS"],
        log_transport_failure_limit=2,
        output_probe=_probe,
    )

    assert result["output_probe_configured"] is True
    assert result["output_probe_observed"] is True
    assert result["output_probe_failed"] is False
    # It waited for the object instead of abandoning the run at the log fault,
    # then made one bounded final log refresh for a lagging completion marker.
    assert polls["count"] == 5
    assert result["post_output_log_refresh_performed"] is True
    assert result["log_bytes_ever_read"] is False


def test_a_dead_log_channel_with_no_second_one_still_aborts_quickly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing else to wait for, keeping the instance is paying to watch a
    black screen."""

    _dead_log_transport(monkeypatch)

    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "dead-logs-no-probe.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=600,
        success_markers=["SUCCESS"],
        log_transport_failure_limit=2,
        output_probe=None,
    )

    assert result["output_probe_configured"] is False
    assert len(result["log_poll_attempts"]) == 2
    assert result["log_transport_failure_streak"] >= 2


def test_a_second_channel_that_faults_does_not_hold_a_run_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dead_log_transport(monkeypatch)

    def _probe() -> bool:
        raise RuntimeError("object store unreachable")

    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "dead-both.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=600,
        success_markers=["SUCCESS"],
        log_transport_failure_limit=2,
        output_probe=_probe,
    )

    assert result["output_probe_failed"] is True
    assert result["output_probe_observed"] is False
    assert len(result["log_poll_attempts"]) == 2


def test_the_output_probe_treats_a_not_yet_uploaded_object_as_not_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error

    probe = vpa._provider_output_probe("https://objects.example/output.zip?signed")
    assert probe is not None

    def _missing(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://objects.example/output.zip", 404, "Not Found", {}, None
        )

    monkeypatch.setattr(vpa.urllib.request, "urlopen", _missing)
    assert probe() is False

    assert vpa._provider_output_probe("") is None


def test_the_output_probe_keeps_the_method_its_signature_was_issued_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A presigned URL's signature covers the HTTP method. A HEAD against a
    URL signed for GET is rejected as a signature mismatch, which from here is
    indistinguishable from "not there yet" -- the probe would never fire and the
    run would sit until its deadline having learned nothing."""

    seen: dict[str, object] = {}

    class _Response:
        status = 206

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _capture(request, *_args, **_kwargs):
        seen["method"] = request.get_method()
        seen["range"] = request.get_header("Range")
        return _Response()

    monkeypatch.setattr(vpa.urllib.request, "urlopen", _capture)
    probe = vpa._provider_output_probe("https://objects.example/output.zip?signed")

    assert probe is not None
    assert probe() is True
    assert seen["method"] == "GET"
    # One byte, so polling costs nothing meaningful.
    assert seen["range"] == "bytes=0-0"


def test_a_signature_that_cannot_answer_disables_the_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treating an unusable channel as a quiet one would hold a paid run open
    waiting for an answer that can never arrive."""

    import urllib.error

    def _forbidden(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://objects.example/output.zip", 403, "SignatureDoesNotMatch", {}, None
        )

    monkeypatch.setattr(vpa.urllib.request, "urlopen", _forbidden)
    probe = vpa._provider_output_probe("https://objects.example/output.zip?signed")

    assert probe is not None
    with pytest.raises(urllib.error.HTTPError):
        probe()


def test_a_store_having_a_moment_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def _unavailable(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://objects.example/output.zip", 503, "Slow Down", {}, None
        )

    monkeypatch.setattr(vpa.urllib.request, "urlopen", _unavailable)
    probe = vpa._provider_output_probe("https://objects.example/output.zip?signed")

    assert probe is not None
    assert probe() is False


def _inventory(rows):
    def _api(**kwargs):
        if kwargs["method"] == "GET" and kwargs["path"] == "/instances/":
            return 200, {"instances": rows}
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    return _api


def test_another_lane_s_running_instance_does_not_block_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed live: a concurrent operator sharing the provider account had
    `blueprint-groot-oscar-canary-...` running, which is not on this lane's
    frozen allowlist and never will be. Blocking on it leaves only two moves --
    keep editing the authorization, or tear down an instance we do not own."""

    monkeypatch.setattr(
        vpa,
        "_api_json",
        _inventory(
            [
                {
                    "id": 47588731,
                    "machine_id": 456,
                    "actual_status": "running",
                    "cur_state": "running",
                    "label": "blueprint-groot-oscar-canary-adp-artifixer3d-1786581301",
                    "dph_total": 1.04,
                }
            ]
        ),
    )

    guard = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "foreign",
        generated_at="2026-08-13T01:00:00Z",
        api_key="secret",
        allowed_active_instance_ids=[],
        lane_label_prefix="blueprint-adp-retained-render-",
    )

    assert guard["status"] == "passed"
    assert guard["blockers"] == []
    # Recorded and left alone, so it is an observation rather than an omission.
    assert guard["foreign_active_instance_count"] == 1
    assert guard["unexpected_active_instance_count"] == 0


def test_this_lane_s_own_stray_instance_still_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case the guard exists for: a previous attempt of this lane still
    running and unaccounted for."""

    monkeypatch.setattr(
        vpa,
        "_api_json",
        _inventory(
            [
                {
                    "id": 99,
                    "machine_id": 1,
                    "actual_status": "running",
                    "cur_state": "running",
                    "label": "blueprint-adp-retained-render-1786500000",
                    "dph_total": 0.4,
                }
            ]
        ),
    )

    guard = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "own-stray",
        generated_at="2026-08-13T01:00:00Z",
        api_key="secret",
        allowed_active_instance_ids=[],
        lane_label_prefix="blueprint-adp-retained-render-",
    )

    assert guard["status"] == "blocked"
    assert "active_vast_instances_detected_before_new_launch" in guard["blockers"]
    assert guard["foreign_active_instance_count"] == 0


def test_an_unlabelled_instance_is_unattributable_and_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It cannot be attributed to another lane either, and unattributable spend
    immediately before a launch is what this guard is for."""

    monkeypatch.setattr(
        vpa,
        "_api_json",
        _inventory(
            [{"id": 123, "machine_id": 456, "actual_status": "loading", "cur_state": "running"}]
        ),
    )

    guard = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "unlabelled",
        generated_at="2026-08-13T01:00:00Z",
        api_key="secret",
        allowed_active_instance_ids=[],
        lane_label_prefix="blueprint-adp-retained-render-",
    )

    assert guard["status"] == "blocked"


def test_an_allowlisted_instance_is_still_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        vpa,
        "_api_json",
        _inventory(
            [
                {
                    "id": 47373597,
                    "machine_id": 1,
                    "actual_status": "running",
                    "cur_state": "running",
                    "label": "blueprint-adp-retained-render-old",
                }
            ]
        ),
    )

    guard = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "allowlisted",
        generated_at="2026-08-13T01:00:00Z",
        api_key="secret",
        allowed_active_instance_ids=[47373597],
        lane_label_prefix="blueprint-adp-retained-render-",
    )

    assert guard["status"] == "passed"


def test_without_a_lane_prefix_the_fleet_wide_rule_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lanes that have not adopted labelling keep the stricter behaviour."""

    monkeypatch.setattr(
        vpa,
        "_api_json",
        _inventory(
            [
                {
                    "id": 47588731,
                    "machine_id": 456,
                    "actual_status": "running",
                    "cur_state": "running",
                    "label": "some-other-lane",
                }
            ]
        ),
    )

    guard = vpa._prelaunch_inventory_guard(
        job_dir=tmp_path / "no-prefix",
        generated_at="2026-08-13T01:00:00Z",
        api_key="secret",
        allowed_active_instance_ids=[],
    )

    assert guard["status"] == "blocked"
def test_the_no_progress_watchdog_does_not_end_a_run_it_cannot_measure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """"No progress in the logs" measures the workload only when the logs work.
    A channel that never delivered a byte reports no progress forever, so this
    watchdog would end a healthy render and name it `no_log_progress_timeout` --
    blaming the workload for a transport fault."""

    _dead_log_transport(monkeypatch)
    clock = {"now": 0.0}
    monkeypatch.setattr(vpa.time, "monotonic", lambda: clock["now"])
    polls = {"count": 0}

    def _probe() -> bool:
        polls["count"] += 1
        # Well past the 60-second no-progress limit before the object lands.
        clock["now"] += 40.0
        return polls["count"] >= 6

    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "deferred.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=10_000,
        success_markers=["SUCCESS"],
        no_progress_seconds=60,
        log_transport_failure_limit=2,
        output_probe=_probe,
    )

    assert result["output_probe_observed"] is True
    assert result["no_progress_timeout_reached"] is False
    assert polls["count"] == 7
    assert result["post_output_log_refresh_performed"] is True


def test_a_readable_log_channel_keeps_its_no_progress_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deferral is only for a channel that never worked; a log channel that
    delivered bytes and then went quiet is a stalled workload."""

    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vpa, "_api_json", lambda **_: (200, {"result_url": "https://logs.example/result"})
    )
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_a, **_k: "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\n")
    monkeypatch.setattr(
        vpa,
        "_instance_liveness",
        lambda **_kwargs: {"observed": True, "status": "running", "exited": False, "probe_error": None},
    )
    clock = {"now": 0.0}
    monkeypatch.setattr(vpa.time, "monotonic", lambda: clock["now"])

    def _probe() -> bool:
        clock["now"] += 40.0
        return False

    result = vpa._request_logs_and_fetch(
        instance_id=42,
        api_key="secret",
        output_log_path=tmp_path / "stalled.log",
        secret_values=[],
        wait_seconds=0,
        retry_interval_seconds=1,
        max_wait_seconds=10_000,
        success_markers=["SUCCESS"],
        no_progress_seconds=60,
        output_probe=_probe,
    )

    assert result["log_bytes_ever_read"] is True
    assert result["no_progress_timeout_reached"] is True


def test_vast_adapter_records_an_unusable_lock_as_unusable_not_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retained artifacts must name the cause the run actually hit.

    "Busy" is the fleet at its authorized concurrency and clears by waiting.
    "Unusable" is a host that cannot honour its own semaphore -- production had
    `slot1`/`slot2` owned `root:root` at 0644 while the adapter runs as
    `blueprint`. Writing "busy" into the phase artifacts for that would send
    the next operator to wait for capacity that was never the problem.
    """

    _configure_live_gates(tmp_path, monkeypatch)
    lock_path = tmp_path / "unusable-vast-paid-launch.lock"
    monkeypatch.setenv(vpa.VAST_LAUNCH_LOCK_FILE_ENV, str(lock_path))
    for slot in vpa.vast_launch_lock_paths(lock_path):
        slot.parent.mkdir(parents=True, exist_ok=True)
        slot.mkdir()  # exists, unopenable for any uid including root

    def fail_if_called(**kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(f"unexpected Vast API call: {kwargs}")

    monkeypatch.setattr(vpa, "_api_json", fail_if_called)
    result = run_vast_provider_adapter(
        job_dir=tmp_path / "lock-unusable",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        max_live_minutes=1,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    assert result["api_call_performed"] is False
    assert result["blockers"] == ["vast_paid_launch_lock_unusable"]

    job_dir = tmp_path / "lock-unusable"
    probe = _read_json(job_dir / "vast_startup_probe_manifest.json")
    assert probe["blockers"] == ["vast_paid_launch_lock_unusable"], (
        "the phase artifact recorded a cause the run did not hit"
    )


def test_offer_search_pushes_the_driver_floor_into_the_provider_query() -> None:
    """A bounded result page must not decide whether a driver exists.

    The endpoint returns an arbitrary page of `limit` matches. Filtering the
    driver only after the response makes allocation depend on which offers
    that page happened to contain, so a lane requiring a recent Isaac driver
    reports `no_vast_offer_meeting_minimum_driver_version` while hundreds of
    qualifying offers are rentable and under budget. Arena run r16 failed
    exactly this way at $0.00 with offer_count=100, while a direct provider
    query for the same floor returned offers from $0.37/hr.

    This is the same reasoning the machine allowlist already documents.
    """

    payload = vpa._search_payload(
        limit=100,
        max_hourly_rate=1.0,
        minimum_driver_version="580.65.06",
    )
    assert payload["driver_version"] == {"gte": "580.65.06"}
    # the page is still bounded by the other admission constraints
    assert payload["dph_total"] == {"lte": 1.0}
    assert payload["rentable"] == {"eq": True}

    # No floor requested -> no constraint invented.
    assert "driver_version" not in vpa._search_payload(
        limit=100, max_hourly_rate=1.0
    )


def test_driver_floor_comparison_is_numeric_not_lexicographic() -> None:
    """580.142 is newer than 580.65.06 even though it sorts earlier as text.

    The downstream fail-closed check keeps running after the narrowed query,
    so a string comparison here would silently reject the newest drivers.
    """

    assert vpa._version_tuple("580.142") > vpa._version_tuple("580.65.06")
    assert vpa._version_tuple("595.71.05") > vpa._version_tuple("580.65.06")
    assert vpa._version_tuple("570.153.02") < vpa._version_tuple("580.65.06")


def test_offer_search_pushes_vram_and_compute_cap_into_the_provider_query() -> None:
    """VRAM and compute cap decide this lane's page more than price does.

    Measured against the live endpoint with the arena lane's own constraints
    (min_gpu_ram_mb=46000, max_compute_cap=900, driver>=580.65.06):

        current payload      -> 100 offers returned,  9 with >=46000MB VRAM
        all three pushed     ->  14 offers returned, 14 with >=46000MB VRAM

    The unconstrained page fills with cheap RTX 5090 (32607MB, cap 1200) and
    5070 Ti (16303MB) that cannot run this lane, so the qualifying RTX 6000Ada
    at $0.60 never appears. Arena r16 was blocked at $0.00 for exactly this.
    """

    payload = vpa._search_payload(
        limit=100,
        max_hourly_rate=1.0,
        minimum_driver_version="580.65.06",
        min_gpu_ram_mb=46000,
        max_compute_cap=900,
    )
    # megabytes, not gigabytes -- see below
    assert payload["gpu_ram"] == {"gte": 46000}
    assert payload["compute_cap"] == {"lte": 900}
    assert payload["driver_version"] == {"gte": "580.65.06"}

    # A floor and a ceiling coexist on the one compute_cap operator map.
    both = vpa._search_payload(
        limit=100, max_hourly_rate=1.0, min_compute_cap=750, max_compute_cap=900
    )
    assert both["compute_cap"] == {"gte": 750, "lte": 900}

    # Unset constraints must not invent a filter.
    bare = vpa._search_payload(limit=100, max_hourly_rate=1.0)
    for key in ("gpu_ram", "compute_cap", "driver_version"):
        assert key not in bare


def test_gpu_ram_floor_is_expressed_in_megabytes() -> None:
    """A gigabyte value is silently ignored by the endpoint, not rejected.

    Probing the live API with gpu_ram>=46 returned the same unfiltered 100
    offers as no filter at all, while gpu_ram>=46000 returned 29 offers that
    all qualified. A GB value would therefore be a no-op fix that still let
    the page fill with 24GB hardware.
    """

    payload = vpa._search_payload(limit=100, max_hourly_rate=1.0, min_gpu_ram_mb=46000)
    floor = payload["gpu_ram"]["gte"]
    assert floor == 46000
    assert floor > 1024, "a value this small would be gigabytes and match everything"


def test_signal_delivery_context_names_who_could_have_killed_the_probe() -> None:
    """A signal that terminates a paid run has to record who delivered it.

    Three GR00T launches on 2026-08-25 ended
    ``vast_probe_interrupted_before_completion`` with a healthy pod -- heartbeat,
    GPU sanity, Isaac smoke and bundle download all OK -- and every retained
    receipt said only "interrupted". Nothing distinguished an operator stop from
    a sibling unit's reaper, so each diagnosis cost another rented GPU.
    """

    context = vpa._signal_delivery_context()

    assert context["receiving_pid"] == os.getpid()
    assert context["parent_pid"] == os.getppid()
    # The unit is the load-bearing part: signalled from outside our own unit is
    # a different defect than stopped by it. Either the value or a typed
    # lookup failure must be present -- never silence.
    assert ("cgroup" in context) or ("cgroup_error" in context)
    assert ("parent_command" in context) or ("parent_command_error" in context)


def test_signal_delivery_context_survives_an_unreadable_proc(monkeypatch) -> None:
    """Best effort by construction: the interrupt must never be masked."""

    def refuse(self, *args, **kwargs):
        raise OSError("proc unavailable")

    monkeypatch.setattr(vpa.Path, "read_text", refuse)

    context = vpa._signal_delivery_context()

    assert context["receiving_pid"] == os.getpid()
    assert context["parent_command_error"] == "OSError"
    assert context["cgroup_error"] == "OSError"


def test_probe_interrupt_records_the_signal_before_unwinding(tmp_path) -> None:
    """The sidecar manifest is written by the handler, not after teardown."""

    import signal as signal_module

    source = inspect.getsource(vpa.run_vast_provider_adapter)
    handler = source[source.index("def _raise_probe_interrupt") :]
    handler = handler[: handler.index("for signum in (signal.SIGINT")]

    # Recorded on the refusing branch, before the KeyboardInterrupt unwinds.
    assert "vast_signal_handling_manifest.json" in handler
    assert handler.index("_signal_delivery_context()") < handler.index(
        "raise KeyboardInterrupt"
    )
    assert '"status": "probe_interrupted_by_signal"' in handler
    assert "signal.Signals(signum).name" in handler
    assert signal_module.Signals(15).name == "SIGTERM"


def test_interrupt_result_carries_the_signal_context_not_just_a_blocker() -> None:
    """A reader diagnosing a terminated paid run opens the result first."""

    source = inspect.getsource(vpa.run_vast_provider_adapter)
    block = source[source.index("except KeyboardInterrupt as exc:") :]
    block = block[: block.index("except Exception as exc:")]

    assert '"interrupt_signal_context": interrupt_signal_context,' in block
    assert '"interrupt_signal_manifest_path"' in block
    for key in ("interrupt_signal", "parent_command", "cgroup", "parent_pid"):
        assert f'"{key}"' in block, key


def test_environment_machine_avoidlist_path_survives_across_run_roots(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A proven-bad host must outlive the attempt that proved it.

    Runs ...-202000Z and ...-204021Z paid for the same container-exit failure
    on two machines back to back: each attempt's default avoidlist lives under
    its own run root and dies with it, so nothing remembered the first host.
    """

    stable = tmp_path / "persistent" / "vast_machine_avoidlist.json"
    stable.parent.mkdir()
    stable.write_text(
        json.dumps(
            {
                "schema_version": "vast_machine_avoidlist.v1",
                "status": "active",
                "machine_ids": [140607, 138964],
                "entries": [],
                "raw_secret_values_recorded": False,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BLUEPRINT_VAST_MACHINE_AVOIDLIST_PATH", str(stable))
    secret = _configure_live_gates(tmp_path, monkeypatch)
    # Every empty offer search waits a real minute before the next: 360 s of nothing.
    monkeypatch.setattr("blueprint_pipeline.vast_provider_adapter.time.sleep", lambda *_: None)

    searched_payloads: list[dict] = []

    def fake_api_json(
        *,
        method: str,
        path: str,
        api_key: str,
        payload=None,
        timeout_seconds: int = 30,
    ):  # type: ignore[no-untyped-def]
        assert api_key == secret
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            searched_payloads.append(dict(payload))
            return 200, {"offers": []}
        raise AssertionError((method, path))

    monkeypatch.setattr(
        "blueprint_pipeline.vast_provider_adapter._api_json", fake_api_json
    )

    result = run_vast_provider_adapter(
        job_dir=tmp_path / "run-root" / "job",
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        poll_interval_seconds=0,
        startup_timeout_seconds=5,
        session_max_live_minutes=None,
    )

    assert result["status"] == "blocked"
    manifest = _read_json(
        tmp_path / "run-root" / "job" / "vast_offer_selection_manifest.json"
    )
    assert manifest["machine_avoidlist_path"] == str(stable)
    assert sorted(manifest["excluded_machine_ids"]) == [138964, 140607]


def _retained_render_bundle(tmp_path, *, manifest: dict, members: list[str]):
    import zipfile as _zipfile

    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle = tmp_path / "bundle.zip"
    with _zipfile.ZipFile(bundle, "w") as archive:
        for member in members:
            archive.writestr(member, b"x")
        archive.writestr(
            "provider_runtime/adp_retained_scene_gpu_render_manifest.json", json.dumps(manifest)
        )
        archive.writestr("provider_runtime/render_request.json", json.dumps({"render_scope": manifest.get("render_scope")}))
    return bundle


_RETAINED_RENDER_COMMON = [
    "provider_runtime/run_adp_retained_scene_render_provider_runtime.sh",
    "provider_runtime/adp_retained_scene_render_provider_runner.mjs",
    "provider_runtime/renderer/render_splat.mjs",
]


def _retained_render_preflight(tmp_path, bundle):
    from blueprint_pipeline.vast_provider_adapter import _blueprint_bundle_preflight

    return _blueprint_bundle_preflight(
        job_dir=tmp_path / "preflight",
        generated_at="2026-09-05T14:00:00Z",
        enable_blueprint_bundle=True,
        enable_isaac_smoke=False,
        provider_bundle_kind="adp_retained_scene_render",
        bundle_path=bundle,
        provider_bundle_url="https://example.test/bundle",
        provider_output_put_url="https://example.test/output",
    )


def test_source_calibration_render_bundle_is_required_by_its_own_manifest_layers(tmp_path):
    """The SAM calibration variant shares the retained-scene runner but carries its
    own authority member and the raw scene's layers.  Requiring the retained
    variant's entries refused a correct bundle before any provider was rented."""
    manifest = {
        "schema_version": "adp009d_source_calibration_gpu_render_bundle.v1",
        "render_scope": "source_calibration",
        "layers": {"images": {}, "scene_without_target": {}, "target_support": {}},
    }
    complete = _retained_render_bundle(
        tmp_path / "complete",
        manifest=manifest,
        members=_RETAINED_RENDER_COMMON
        + [
            "provider_runtime/source_calibration_execution_authority.json",
            "provider_runtime/input/cameras.v1.json",
            "provider_runtime/input/images.ply",
            "provider_runtime/input/scene_without_target.ply",
            "provider_runtime/input/target_support.ply",
        ],
    )
    preflight = _retained_render_preflight(tmp_path / "complete", complete)
    assert preflight["missing_zip_entries"] == []
    assert preflight["zip_required_entries_present"] is True
    assert preflight["render_scope"] == "source_calibration"
    assert "provider_runtime_bundle_required_entries_missing" not in preflight["blockers"]

    partial = _retained_render_bundle(
        tmp_path / "partial",
        manifest=manifest,
        members=_RETAINED_RENDER_COMMON
        + [
            "provider_runtime/source_calibration_execution_authority.json",
            "provider_runtime/input/cameras.v1.json",
            "provider_runtime/input/images.ply",
        ],
    )
    preflight = _retained_render_preflight(tmp_path / "partial", partial)
    assert preflight["missing_zip_entries"] == [
        "provider_runtime/input/scene_without_target.ply",
        "provider_runtime/input/target_support.ply",
    ]
    assert "provider_runtime_bundle_required_entries_missing" in preflight["blockers"]

    layerless = _retained_render_bundle(
        tmp_path / "layerless",
        manifest={**manifest, "layers": {}},
        members=_RETAINED_RENDER_COMMON
        + ["provider_runtime/source_calibration_execution_authority.json", "provider_runtime/input/cameras.v1.json"],
    )
    preflight = _retained_render_preflight(tmp_path / "layerless", layerless)
    assert "source_calibration_render_manifest_layers_invalid" in preflight["blockers"]


def test_retained_scene_render_bundle_still_requires_the_retained_layers(tmp_path):
    bundle = _retained_render_bundle(
        tmp_path / "retained",
        manifest={"schema_version": "adp009d_retained_scene_gpu_render_bundle.v1", "render_scope": "retained_scene"},
        members=_RETAINED_RENDER_COMMON + ["provider_runtime/execution_authority.json"],
    )
    preflight = _retained_render_preflight(tmp_path / "retained", bundle)
    assert preflight["missing_zip_entries"] == [
        "provider_runtime/input/shared_deleted_source_layer.ply",
        "provider_runtime/input/shared_retained_scene.ply",
    ]
    assert "provider_runtime_bundle_required_entries_missing" in preflight["blockers"]


def test_uploaded_result_survives_log_failure_before_teardown(tmp_path, monkeypatch):
    """Exercise the real adapter ordering, not just its output/log poll helper."""
    _configure_live_gates(tmp_path, monkeypatch)
    bundle = tmp_path / "bundle.zip"
    _write_valid_provider_bundle(bundle)
    output = tmp_path / "result.zip"
    events = []

    def api(*, method, path, **kwargs):
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            return 200, {"offers": [{"id": 303, "ask_contract_id": 303,
                "gpu_name": "RTX 4090", "dph_total": 0.31, "num_gpus": 1,
                "rentable": True, "verified": True, "driver_version": "580.95.05"}]}
        if method == "PUT" and path == "/asks/303/":
            return 200, {"success": True, "new_contract": 888}
        if method == "GET" and path == "/instances/888/":
            return 200, _created_instance_detail(dph_total=0.31)
        if method == "DELETE" and path == "/instances/888/":
            events.append("teardown")
            assert output.is_file(), "teardown must follow preservation of observed output"
            assert (tmp_path / "provider_runtime_diagnostics.v1.json").is_file(), \
                "the run's own failure account is kept before teardown"
            return 200, {"success": True}
        raise AssertionError((method, path))

    def logs(**kwargs):
        kwargs["output_log_path"].write_text("")
        return {"output_log_path": str(kwargs["output_log_path"]),
                "output_probe_observed": True, "break_reason": "output_available",
                "log_bytes_ever_read": False, "log_transport_failure_streak": 20}

    def download(**kwargs):
        import zipfile
        assert kwargs["url"] == "https://example.invalid/output.zip?signed"
        events.append("download")
        with zipfile.ZipFile(kwargs["output_path"], "w") as archive:
            archive.writestr("native_task_arena_construction_result.v1.json",
                             json.dumps({"status": "blocked", "blockers": ["pregrasp"]}))
        return {"status": "completed", "download_attempted": True,
                "downloaded_size_bytes": kwargs["output_path"].stat().st_size}

    monkeypatch.setattr(vpa, "_api_json", api)
    monkeypatch.setattr(vpa, "_request_logs_and_fetch", logs)
    monkeypatch.setattr(vpa, "_download_provider_output_with_capacity_guard", download)
    monkeypatch.setattr(vpa.time, "sleep", lambda _: None)
    result = run_vast_provider_adapter(
        job_dir=tmp_path, mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True, allow_instance_launch=True,
        provider_bundle=bundle, provider_bundle_url="https://example.invalid/bundle.zip?signed",
        provider_output_put_url="https://example.invalid/output.zip?signed",
        provider_output_get_url="https://example.invalid/output.zip?signed",
        provider_runtime_output_zip=output, enable_blueprint_bundle=True,
        enable_isaac_smoke=True, poll_interval_seconds=0, startup_timeout_seconds=20,
    )
    assert events == ["download", "teardown"]
    assert output.is_file()
    assert "vast_heartbeat_log_transport_failed" in result["blockers"]
    assert result["status"] != "completed"
    assert result["continuing_spend_from_this_run"] is False
    receipt = _read_json(tmp_path / "vast_provider_output_preclassification_receipt.json")
    assert receipt["transfer"]["status"] == "completed"
    assert receipt["startup_or_scientific_success_claimed"] is False
    # The full summary lives in its own file; the receipt keeps the compact copy.
    compact = receipt["transfer"]["runtime_diagnostics"]
    assert "results" not in compact and "logs" not in compact
    assert compact["path"] == str(tmp_path / "provider_runtime_diagnostics.v1.json") and compact["written"]
    assert compact["failing_results"] == [{"member": "native_task_arena_construction_result.v1.json",
                                           "status": "blocked", "blockers": ["pregrasp"]}]


_OUTPUT_GET_URL = "https://storage.example.invalid/private/run.zip?X-Amz-Signature=SECRET_DO_NOT_RECORD"


def _runtime_output_archive(*, mp4_members: int = 2) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("isaac_runtime_result.json", json.dumps(
            {"status": "blocked_controller_runtime_unavailable", "blockers": ["controller_missing"]}))
        for index in range(mp4_members):
            archive.writestr(f"media/camera_{index}.mp4", b"\0" * 4096)
    return buffer.getvalue()


def _run_with_staged_output(tmp_path: Path, monkeypatch, events: list[str], *,
                            provider_offers=None, provider_offer_limit=None, search_requests=None, **adapter_options):
    """Drive the real adapter to its output collection with a staged GET URL."""

    _configure_live_gates(tmp_path, monkeypatch)
    ngc_key = tmp_path / "ngc_api_key"
    _write_secret(ngc_key, "secret-ngc-key")
    monkeypatch.setenv("NGC_API_KEY_FILE", str(ngc_key))
    bundle = tmp_path / "isaac_provider_runtime_bundle.zip"
    _write_valid_provider_bundle(bundle)

    def api(*, method, path, **kwargs):
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST" and path == "/bundles/":
            if provider_offers is not None:
                query = kwargs["payload"]
                if search_requests is not None:
                    search_requests.append(dict(query))
                if query["limit"] > 100 and provider_offer_limit == "timeout":
                    raise TimeoutError("simulated expanded offer search timeout")
                if query["limit"] > 100 and provider_offer_limit == "http503":
                    return 503, {}
                limit = query["limit"] if not isinstance(provider_offer_limit, int) else min(query["limit"], provider_offer_limit)
                return 200, {"offers": provider_offers[:limit]}
            return 200, {"offers": [{"id": 303, "ask_contract_id": 303, "gpu_name": "RTX 4090",
                                     "dph_total": 0.31, "driver_version": "580.95.05", "num_gpus": 1,
                                     "rentable": True, "verified": True}]}
        if method == "PUT" and path == "/asks/303/":
            return 200, {"success": True, "new_contract": 888}
        if method == "GET" and path == "/instances/888/":
            return 200, _created_instance_detail("exited", dph_total=0.31)
        if method == "PUT" and path == "/instances/request_logs/888/":
            return 200, {"success": True, "result_url": "https://logs.example/provider"}
        if method == "DELETE" and path == "/instances/888/":
            events.append("teardown")
            return 200, {"success": True}
        raise AssertionError((method, path))

    tails = iter([
        "BLUEPRINT_VAST_ONSTART_STARTED\nBLUEPRINT_VAST_HEARTBEAT_OK\nRTX 4090, 580.95.05, 24564 MiB\n"
        "BLUEPRINT_VAST_GPU_SANITY_OK\nBLUEPRINT_VAST_CUDA_RUNTIME_OK\nBLUEPRINT_VAST_ISAAC_SMOKE_OK\n"
        "BLUEPRINT_VAST_PROVIDER_BUNDLE_STARTED\nBLUEPRINT_VAST_PROVIDER_BUNDLE_DOWNLOADED\n"
        "BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\nBLUEPRINT_VAST_PROVIDER_ENTRYPOINT_EXIT_CODE:0\n",
        "BLUEPRINT_VAST_PROVIDER_OUTPUT_ZIP_WRITTEN:4096\nBLUEPRINT_VAST_PROVIDER_OUTPUT_UPLOAD_OK\n"
        "BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\nBLUEPRINT_VAST_ONSTART_DONE\n",
    ])
    monkeypatch.setattr(vpa, "_api_json", api)
    monkeypatch.setattr(vpa, "_fetch_text", lambda url, timeout_seconds=30: next(tails))
    monkeypatch.setattr(vpa, "_provider_output_probe", lambda url: None)
    monkeypatch.setattr(vpa.time, "sleep", lambda _: None)
    output = tmp_path / "vast_provider_runtime_output.zip"
    result = run_vast_provider_adapter(
        job_dir=tmp_path, mode="live-startup-probe", paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True, allow_instance_launch=True, provider_bundle=bundle,
        provider_bundle_url="https://example.invalid/bundle.zip?token=secret-token",
        provider_output_put_url="https://example.invalid/output.zip?token=secret-token",
        provider_output_get_url=_OUTPUT_GET_URL, provider_runtime_output_zip=output,
        enable_isaac_smoke=True, enable_blueprint_bundle=True, poll_interval_seconds=0,
        startup_timeout_seconds=20, **adapter_options)
    return result, output


def test_default_collector_still_downloads_before_teardown(tmp_path: Path, monkeypatch) -> None:
    events: list[str] = []
    calls: list[dict] = []

    def download(**kwargs):
        events.append("download")
        calls.append(dict(kwargs))
        kwargs["output_path"].write_bytes(_runtime_output_archive())
        return {"status": "completed", "download_attempted": True, "http_status_code": 200,
                "downloaded_size_bytes": kwargs["output_path"].stat().st_size}

    monkeypatch.setattr(vpa, "_download_provider_output_with_capacity_guard", download)
    _, output = _run_with_staged_output(tmp_path, monkeypatch, events)

    assert events == ["download", "teardown"]
    assert calls == [{"url": _OUTPUT_GET_URL, "output_path": output, "minimum_free_bytes": 0}]
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    assert "provider_output_remote_observation" not in provider
    assert provider["provider_runtime_output_zip_received"] is True
    # Without a collector the path inspection still copies MP4s for ffprobe.
    assert len(list((tmp_path / "vast_provider_runtime_output_videos").glob("*.mp4"))) == 2
    manifest = _read_json(tmp_path / "vast_provider_output_download_manifest.json")
    assert manifest["output_zip_present_after_download"] is True
    summary = _read_json(tmp_path / "provider_runtime_diagnostics.v1.json")
    assert (summary["status"], summary["archive_source"]) == ("completed", "local_file")
    assert summary["unread_member_counts"] == {"not_a_text_member": 2}  # the MP4s are listed, never read
    assert provider["provider_runtime_diagnostics"]["failing_results"][0]["blockers"] == ["controller_missing"]


def test_remote_transfer_replaces_path_inspection_and_records_the_observation(
    tmp_path: Path, monkeypatch
) -> None:
    from blueprint_pipeline.provider_output_remote_collection import RemoteProviderOutputCollector
    from tests.provider_output_fixtures import RangeStore

    events: list[str] = []
    store = RangeStore(_runtime_output_archive(), etag='"spaces-etag"', url=_OUTPUT_GET_URL)

    def opener(request, timeout, policy):
        events.append("collect")
        return store.opener(request, timeout, policy)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a completed remote transfer must not be downloaded or re-inspected")

    monkeypatch.setattr(vpa, "_download_provider_output_with_capacity_guard", refuse)
    monkeypatch.setattr(vpa, "_inspect_provider_runtime_output_zip", refuse)
    monkeypatch.setattr(vpa, "_inspect_structured_policy_canary_output", refuse)
    collector = RemoteProviderOutputCollector(maximum_archive_bytes=10**6, expected_video_count=6,
                                              opener=opener)
    _, output = _run_with_staged_output(tmp_path, monkeypatch, events,
                                        provider_output_collector=collector)

    assert events[-1] == "teardown" and set(events[:-1]) == {"collect"}
    assert not output.exists() and not (tmp_path / "vast_provider_runtime_output_videos").exists()
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    observation = {"size_bytes": store.object.size, "etag": '"spaces-etag"'}
    assert provider["provider_output_remote_observation"] == observation == collector.observation
    inspection = provider["provider_runtime_output_zip_inspection"]
    assert inspection["zip_path"] == str(output) and inspection["zip_present"] is True
    assert inspection["mp4_count"] == 2 and inspection["mp4_validation"]["files"] == []
    assert provider["provider_runtime_output_zip_received"] is True
    assert provider["runtime_result_status"] == "blocked_controller_runtime_unavailable"
    # Read by range in the paid window: the archive itself never lands here.
    summary = _read_json(tmp_path / "provider_runtime_diagnostics.v1.json")
    assert (summary["status"], summary["archive_source"]) == ("completed", "remote_range")
    assert provider["provider_runtime_diagnostics"]["failing_results"] == [
        {"member": "isaac_runtime_result.json", "status": "blocked_controller_runtime_unavailable",
         "blockers": ["controller_missing"]}]
    assert provider["structured_policy_canary"]["blockers"] == [
        "structured_policy_canary_member_missing"]
    manifest = _read_json(tmp_path / "vast_provider_output_download_manifest.json")
    # The download-manifest zeros a remote observation leaves.
    assert (manifest["status"], manifest["download_attempted"]) == ("completed", False)
    assert manifest["output_zip_present_after_download"] is False
    assert manifest["output_zip_size_bytes"] == 0
    assert manifest["disk_capacity"]["status"] == "not_required"
    persisted = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert "SECRET_DO_NOT_RECORD" not in persisted


def test_absent_remote_output_keeps_the_ssh_recovery_path_without_mp4_copies(
    tmp_path: Path, monkeypatch
) -> None:
    from blueprint_pipeline.provider_output_remote_collection import RemoteProviderOutputCollector
    from tests.provider_output_fixtures import RangeStore

    events: list[str] = []
    store = RangeStore(b"never uploaded", url=_OUTPUT_GET_URL)
    store.absent = True
    recoveries: list[dict] = []

    def recover(**kwargs):
        events.append("ssh_recovery")
        recoveries.append(kwargs)
        kwargs["output_path"].write_bytes(_runtime_output_archive())
        return {"status": "completed", "recovered_size_bytes": kwargs["output_path"].stat().st_size}

    monkeypatch.setattr(vpa, "recover_provider_output_before_teardown", recover)
    collector = RemoteProviderOutputCollector(maximum_archive_bytes=10**6, expected_video_count=6,
                                              opener=store.opener)
    _, output = _run_with_staged_output(tmp_path, monkeypatch, events,
                                        provider_output_collector=collector)

    assert events == ["ssh_recovery", "teardown"] and output.is_file()
    assert recoveries[0]["expected_size_bytes"] == 4096 and collector.observation is None
    manifest = _read_json(tmp_path / "vast_provider_output_download_manifest.json")
    assert manifest["blockers"] == [] and manifest["ssh_recovery"]["status"] == "completed"
    assert manifest["output_zip_present_after_download"] is True
    provider = _read_json(tmp_path / "vast_provider_command_result.json")
    assert "provider_output_remote_observation" not in provider
    inspection = provider["provider_runtime_output_zip_inspection"]
    # With a collector set, even the SSH zip's MP4s are not copied.
    assert not (tmp_path / "vast_provider_runtime_output_videos").exists()
    assert inspection["mp4_count"] == 2 and inspection["mp4_validation"]["files"] == []
    assert "mp4_ffprobe_validation_not_requested" in inspection["mp4_validation"]["blockers"]
    assert provider["runtime_result_status"] == "blocked_controller_runtime_unavailable"


def test_request_logs_recognizes_advancing_remote_tail_after_64_milestones(tmp_path, monkeypatch):
    clock = {'now': 0.0}
    def monotonic():
        clock['now'] += 1
        return clock['now']
    monkeypatch.setattr(vpa.time, 'monotonic', monotonic)
    monkeypatch.setattr(vpa.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(vpa, '_api_json', lambda **kw: (200, {'result_url': 'https://example.invalid/log'}))
    snapshots = iter(['BLUEPRINT_VAST_PROVIDER_ENTRYPOINT_STARTED\n'] * 80 +
                     ['BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED\n'])
    monkeypatch.setattr(vpa, '_fetch_text', lambda *a, **kw: next(snapshots))
    monkeypatch.setattr(vpa, '_instance_liveness', lambda **kw: {'observed': True, 'exited': False})
    calls = []
    stages = ('static_preflight_passed', 'isaac_launch_started', 'isaac_launch_completed',
              'observation_gate_passed', 'policy_loaded', 'episode_completed')
    def probe(_connection):
        end = min(199, 10 + len(calls) * 10)
        rows = [f'BLUEPRINT_POLICY_CANARY_PROGRESS:cell={cell}:stage={stage}'
                for cell in range(end + 1) for stage in stages][-64:]
        calls.append(rows)
        return {'status': 'observed', 'milestones': rows}
    result = vpa._request_logs_and_fetch(instance_id=123, api_key='secret',
        output_log_path=tmp_path / 'log', secret_values=['secret'], wait_seconds=0,
        retry_interval_seconds=1, max_wait_seconds=999,
        success_markers=['BLUEPRINT_VAST_PROVIDER_BUNDLE_COMPLETED_OR_BLOCKED'],
        no_progress_seconds=50, remote_progress_probe=probe)
    assert result['break_reason'] == 'success_marker_found'
    assert any('cell=199:stage=episode_completed' in row for row in result['remote_progress_milestones'])
    assert all(len(rows) == 64 for rows in calls)
    assert sum(row['remote_progress_observed'] for row in result['log_poll_attempts']) >= 20


def test_policy_canary_deadline_environment_uses_watchdog_value_and_forbids_override(tmp_path):
    env = vpa._probe_env(job_dir=tmp_path, enable_isaac_smoke=False,
                         provider_hard_deadline_epoch=1792981479.7891347)
    assert env["BLUEPRINT_POLICY_CANARY_HARD_DEADLINE_EPOCH"] == "1792981479.7891347"
    with pytest.raises(ValueError, match="vast_provider_deadline_override_forbidden"):
        vpa._probe_env(job_dir=tmp_path, enable_isaac_smoke=False,
                       provider_hard_deadline_epoch=1792981479.7891347,
                       provider_runtime_environment={"BLUEPRINT_POLICY_CANARY_HARD_DEADLINE_EPOCH": "9999999999"})


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -1, 0, True, "9999999999"])
def test_invalid_provider_deadline_refuses_before_create(tmp_path, deadline):
    with pytest.raises(ValueError, match="vast_provider_hard_deadline_invalid"):
        vpa._probe_env(job_dir=tmp_path, enable_isaac_smoke=False, provider_hard_deadline_epoch=deadline)


def test_vendored_toolchain_runtime_json_is_not_parsed_as_blueprint_json() -> None:
    """capture-447ae4f4, 2026-11-01: Blender's USD plugInfo.json files carry '#' comments."""
    vendored = "provider_runtime/toolchain/components/content_agents_rigid_replacement/package/runtime/"
    assert vpa._vendored_toolchain_runtime_member(vendored + "blender/lib/usd/usdGeom/resources/plugInfo.json")
    assert vpa._vendored_toolchain_runtime_member(vendored + "site_packages/pkg/fixtures/case.json")
    component = "provider_runtime/toolchain/components/content_agents_rigid_replacement/package/"
    for member in (component + "artisan_runtime_manifest.v1.json",
                   vendored + "runtime_manifest.json",
                   "provider_runtime/toolchain/toolchain_inventory.json",
                   "provider_runtime/scenario_eval_matrix.json",
                   "provider_runtime/toolchain/components/x/other/runtime/a/b.json"):
        assert not vpa._vendored_toolchain_runtime_member(member), member


def test_bundle_preflight_skips_vendored_runtime_json_but_still_parses_manifests(tmp_path: Path) -> None:
    bundle = tmp_path / "valid-isaac.zip"
    _write_valid_provider_bundle(bundle)
    vendored = ("provider_runtime/toolchain/components/content_agents_rigid_replacement/package/"
                "runtime/blender/lib/usd/usdGeom/resources/plugInfo.json")
    with zipfile.ZipFile(bundle, "a") as archive:
        archive.writestr(vendored, '# Portions of this file auto-generated by usdGenSchema.\n{"Plugins": []}\n')

    def preflight(name: str) -> dict:
        return vpa._blueprint_bundle_preflight(
            job_dir=tmp_path / name, generated_at="2026-11-01T07:05:30Z",
            enable_blueprint_bundle=True, enable_isaac_smoke=True, provider_bundle_kind="isaac",
            bundle_path=bundle, provider_bundle_url="https://example.invalid/isaac.zip",
            provider_output_put_url="https://example.invalid/out.zip")

    skipped = preflight("vendored")
    assert skipped["json_member_parse_errors"] == []
    assert "provider_runtime_bundle_json_parse_failed" not in skipped["blockers"]
    manifest = "provider_runtime/toolchain/components/content_agents_rigid_replacement/package/broken_manifest.json"
    with zipfile.ZipFile(bundle, "a") as archive:
        archive.writestr(manifest, "{not json")
    parsed = preflight("manifest")
    assert parsed["json_member_parse_errors"] == [manifest + ":JSONDecodeError"]
    assert "provider_runtime_bundle_json_parse_failed" in parsed["blockers"]


# ---------------------------------------------------------------------------
# Cold-pull download-speed preference and the readable start-up ending
# (2026-11-12: two cheapest RTX 4090 offers never finished the Isaac pull).
# ---------------------------------------------------------------------------

_COLD_PULL_FLOOR = vpa.COLD_PULL_PREFERRED_MIN_DOWNLOAD_MBPS


def _speed_offer(offer_id: int, dph: float, inet_down: object = None, **extra: object) -> dict:
    offer: dict[str, object] = {
        "id": offer_id,
        "ask_contract_id": offer_id,
        "gpu_name": "RTX 4090",
        "dph_total": dph,
        "driver_version": "580.95.05",
        "machine_id": offer_id * 10,
        "num_gpus": 1,
        "rentable": True,
    }
    if inet_down is not None:
        offer["inet_down"] = inet_down
    offer.update(extra)
    return offer


def test_cold_pull_download_floor_is_500_megabits() -> None:
    assert _COLD_PULL_FLOOR == 500.0


def test_cold_pull_prefers_a_dearer_fast_offer_over_a_cheap_slow_one() -> None:
    offers = [_speed_offer(1, 0.40, 120.0), _speed_offer(2, 0.55, 900.0)]

    today = _select_offer(offers, max_hourly_rate=0.80)
    cold = _select_offer(offers, max_hourly_rate=0.80, prefer_min_download_mbps=_COLD_PULL_FLOOR)

    assert today is not None and today["ask_contract_id"] == 1
    assert cold is not None and cold["ask_contract_id"] == 2
    assert cold["provider_download_speed_mbps"] == 900.0


def test_cold_pull_picks_the_cheapest_fast_offer() -> None:
    offers = [
        _speed_offer(1, 0.30, 100.0),
        _speed_offer(2, 0.70, 2000.0),
        _speed_offer(3, 0.50, 500.0),  # at the floor counts as fast
    ]

    cold = _select_offer(offers, max_hourly_rate=0.80, prefer_min_download_mbps=_COLD_PULL_FLOOR)

    assert cold is not None and cold["ask_contract_id"] == 3


@pytest.mark.parametrize(
    "speeds",
    [
        (120.0, 80.0, 499.9),
        (None, None, None),
        ("n/a", float("nan"), -5.0),
        (None, "300", 10.0),
    ],
)
def test_cold_pull_with_no_fast_offer_selects_exactly_what_today_selects(speeds) -> None:
    offers = [
        _speed_offer(1, 0.45, speeds[0], reliability=0.99),
        _speed_offer(2, 0.40, speeds[1], reliability=0.98),
        _speed_offer(3, 0.35, speeds[2], gpu_name="RTX A6000", reliability=0.97),
    ]
    kwargs = {"max_hourly_rate": 0.80, "preferred_gpu_keywords": ("RTX 4090",)}

    today = _select_offer(offers, **kwargs)
    cold = _select_offer(offers, prefer_min_download_mbps=_COLD_PULL_FLOOR, **kwargs)

    assert today is not None
    assert cold == today
    assert today["ask_contract_id"] == 1


def test_offer_download_speed_reading_is_tolerant() -> None:
    def speed(value: object) -> object:
        offer = {"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.2}
        if value is not None:
            offer["inet_down"] = value
        return vpa._offer_summary(offer)["provider_download_speed_mbps"]

    assert speed(858.3) == 858.3
    assert speed("640") == 640.0
    for unknown in (None, "fast", True, float("inf"), float("nan"), -1, [], {}):
        assert speed(unknown) is None


def test_cold_pull_preference_never_brings_back_an_excluded_or_unlisted_machine() -> None:
    offers = [_speed_offer(1, 0.40, 120.0), _speed_offer(2, 0.55, 900.0)]
    floor = {"max_hourly_rate": 0.80, "prefer_min_download_mbps": _COLD_PULL_FLOOR}

    avoided = _select_offer(offers, excluded_machine_ids=[20], **floor)
    unlisted = _select_offer(offers, allowed_machine_ids=[10], **floor)

    # The fast machine is avoided / not admitted: the slow one is still found.
    assert avoided is not None and avoided["ask_contract_id"] == 1
    assert unlisted is not None and unlisted["ask_contract_id"] == 1


def test_cold_pull_preference_keeps_gpu_keyword_and_rt_order_inside_each_group() -> None:
    offers = [
        _speed_offer(1, 0.20, 100.0),  # slow RTX 4090, cheapest
        _speed_offer(2, 0.30, 900.0, gpu_name="RTX A6000"),
        _speed_offer(3, 0.60, 900.0),  # fast RTX 4090
    ]
    cold = _select_offer(
        offers,
        max_hourly_rate=0.80,
        preferred_gpu_keywords=("RTX 4090",),
        prefer_min_download_mbps=_COLD_PULL_FLOOR,
    )
    assert cold is not None and cold["ask_contract_id"] == 3

    # prefer_isaac_rt still chooses the RT pool first: a fast non-RT machine
    # does not displace a slow RT one.
    rt_first = _select_offer(
        [_speed_offer(1, 0.40, 100.0), _speed_offer(2, 0.30, 900.0, gpu_name="Tesla V100")],
        max_hourly_rate=0.80,
        prefer_min_download_mbps=_COLD_PULL_FLOOR,
    )
    assert rt_first is not None and rt_first["ask_contract_id"] == 1


def test_cold_pull_preference_ranks_after_driver_support_when_drivers_are_not_filtered() -> None:
    # A lane that does not require a known driver: driver support is
    # correctness, speed a preference, so the slow supported machine wins.
    offers = [
        _speed_offer(1, 0.50, 100.0, driver_version="580.95.05"),
        _speed_offer(2, 0.40, 2000.0, driver_version=""),
    ]
    selected = _select_offer(
        offers, max_hourly_rate=0.80, prefer_min_download_mbps=_COLD_PULL_FLOOR
    )
    assert selected is not None and selected["ask_contract_id"] == 1
    assert offers[1]["driver_version"] == "" and selected["driver_version"] == "580.95.05"


def test_cold_pull_fast_machine_wins_where_drivers_are_filtered() -> None:
    # Scene configuration's shape: known-supported drivers required, its GPU
    # keywords preferred. The unknown-driver offer is filtered out; among the
    # supported ones the dearer fast machine beats the cheap slow one.
    offers = [
        _speed_offer(1, 0.40, 120.0),
        _speed_offer(2, 0.30, 2000.0, driver_version=""),
        _speed_offer(3, 0.55, 900.0),
    ]
    kwargs = {
        "max_hourly_rate": 0.80,
        "require_known_supported_isaac_driver": True,
        "preferred_gpu_keywords": ("RTX 4090", "L40S", "RTX A6000"),
    }
    assert _select_offer(offers, **kwargs)["ask_contract_id"] == 1  # today
    cold = _select_offer(offers, prefer_min_download_mbps=_COLD_PULL_FLOOR, **kwargs)
    assert cold is not None and cold["ask_contract_id"] == 3


def test_cold_pull_speed_ranks_ahead_of_gpu_keyword_and_reliability() -> None:
    # By decision: the image must arrive, so with the preference on a fast
    # machine of a lower-preference GPU beats a slow machine of the top one,
    # and a fast less-reliable host beats a slow more-reliable one.
    floor = {"max_hourly_rate": 0.80, "prefer_min_download_mbps": _COLD_PULL_FLOOR,
             "preferred_gpu_keywords": ("RTX 4090",)}
    keyword = _select_offer(
        [_speed_offer(1, 0.40, 100.0), _speed_offer(2, 0.60, 900.0, gpu_name="RTX A6000")],
        **floor,
    )
    assert keyword is not None and keyword["ask_contract_id"] == 2
    reliability = _select_offer(
        [_speed_offer(1, 0.40, 100.0, reliability=0.99),
         _speed_offer(2, 0.60, 900.0, reliability=0.90)],
        **floor,
    )
    assert reliability is not None and reliability["ask_contract_id"] == 2


@pytest.mark.parametrize(
    ("preflight", "expected"),
    [
        ({"isaac_path_requested": True, "allow_cold_isaac_image_pull": True,
          "template_image_cache_proven": False}, 500.0),
        ({"isaac_path_requested": True, "allow_cold_isaac_image_pull": False,
          "template_image_cache_proven": False}, 0.0),
        ({"isaac_path_requested": True, "allow_cold_isaac_image_pull": True,
          "template_image_cache_proven": True}, 0.0),
        ({"isaac_path_requested": False, "allow_cold_isaac_image_pull": True,
          "template_image_cache_proven": False}, 0.0),
    ],
)
def test_download_preference_applies_only_when_a_cold_isaac_pull_is_admitted(
    preflight, expected
) -> None:
    assert vpa._cold_pull_download_speed_floor_mbps(preflight, opted_in=True) == expected
    # Opt-in: without the launch asking, never (whatever the defaults say).
    assert vpa._cold_pull_download_speed_floor_mbps(preflight) == 0.0
    assert vpa._cold_pull_download_speed_floor_mbps(preflight, opted_in=False) == 0.0


def test_offer_selection_manifest_records_download_speeds_and_the_floor(tmp_path: Path) -> None:
    offers = [_speed_offer(1, 0.40, 120.0), _speed_offer(2, 0.55, 900.0), _speed_offer(3, 0.5)]
    selected = _select_offer(offers, max_hourly_rate=0.80, prefer_min_download_mbps=_COLD_PULL_FLOOR)

    manifest = _offer_selection_manifest(
        generated_at="2026-11-13T00:00:00Z",
        status_code=200,
        offers=offers,
        selected_offer=selected,
        max_hourly_rate=0.80,
        min_gpu_ram_mb=0,
        require_known_supported_isaac_driver=False,
        excluded_machine_ids=[],
        allowed_machine_ids=[],
        machine_avoidlist_path=tmp_path / "avoid.json",
        avoidlist_status=None,
        blockers=[],
        prefer_min_download_mbps=_COLD_PULL_FLOOR,
    )

    assert manifest["download_speed_floor_mbps"] == 500.0
    assert manifest["download_speed_preference_applied"] is True
    assert manifest["selected_offer_download_speed_mbps"] == 900.0
    assert manifest["selected_offer_meets_download_speed_floor"] is True
    assert manifest["selected_offer"]["provider_download_speed_mbps"] == 900.0
    assert [item["provider_download_speed_mbps"] for item in manifest["considered_offers"]] == [
        120.0, 900.0, None
    ]
    # Existing keys stay.
    for key in ("selected_offer", "considered_offers", "excluded_machine_ids", "blockers",
                "preferred_gpu_keywords", "prefer_isaac_rt", "raw_secret_values_recorded"):
        assert key in manifest

    # The floor recorded is the floor in force: none when the preference is off.
    off = _offer_selection_manifest(
        generated_at="2026-11-13T00:00:00Z", status_code=200, offers=offers,
        selected_offer=selected, max_hourly_rate=0.80, min_gpu_ram_mb=0,
        require_known_supported_isaac_driver=False, excluded_machine_ids=[],
        allowed_machine_ids=[], machine_avoidlist_path=tmp_path / "avoid.json",
        avoidlist_status=None, blockers=[],
    )
    assert off["download_speed_floor_mbps"] is None
    assert off["download_speed_preference_applied"] is False
    assert off["selected_offer_meets_download_speed_floor"] is None
    assert off["selected_offer_download_speed_mbps"] == 900.0


def _run_cold_pull_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_isaac_smoke: bool,
    log_text: str = "Error response from daemon: No such container: C.7001\n",
    refuse_first_create: bool = False,
    **adapter_kwargs: object,
) -> tuple[dict, list[str], Path]:
    secret = _configure_live_gates(tmp_path, monkeypatch)
    monkeypatch.setenv(vpa.VAST_HEARTBEAT_NO_PROGRESS_SECONDS_ENV, "2")
    monkeypatch.setenv(vpa.VAST_CREATE_STALE_OFFER_RETRY_ATTEMPTS_ENV, "1")
    monkeypatch.setattr(vpa.time, "sleep", lambda *_args, **_kwargs: None)
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 1.0
        return clock["now"]

    created: list[str] = []

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["api_key"] == secret
        method, path = kwargs["method"], kwargs["path"]
        if method == "GET" and path == "/instances/":
            return 200, {"instances": []}
        if method == "POST":
            return 200, {"offers": [_speed_offer(25706, 0.40, 95.0),
                                    _speed_offer(60701, 0.41),
                                    _speed_offer(4242, 0.62, 1800.0),
                                    _speed_offer(4343, 0.70, 1500.0)]}
        if method == "PUT" and path.startswith("/asks/"):
            created.append(path)
            if refuse_first_create and len(created) == 1:
                raise urllib.error.HTTPError(
                    f"https://vast.invalid/api/v0{path}", 400, "bad request", {},
                    BytesIO(b'{"success":false,"error":"invalid_args",'
                            b'"msg":"error 404/3603: no_such_ask Instance type is not available"}'),
                )
            return 200, {"success": True, "new_contract": 7001}
        if method == "GET" and path == "/instances/7001/":
            return 200, _created_instance_detail("running", dph_total=0.4)
        if method == "PUT" and path == "/instances/request_logs/7001/":
            return 200, {"success": True, "result_url": "https://logs.example/cold-pull"}
        if method == "DELETE" and path == "/instances/7001/":
            return 200, {"success": True}
        raise AssertionError(kwargs)

    monkeypatch.setattr(vpa.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_a, **_k: log_text)
    job = tmp_path / "cold-pull"
    result = run_vast_provider_adapter(
        job_dir=job,
        mode="live-startup-probe",
        paid_resource_admission_grant=_paid_grant(),
        allow_vast_api_call=True,
        allow_instance_launch=True,
        enable_isaac_smoke=enable_isaac_smoke,
        max_hourly_rate=0.80,
        poll_interval_seconds=0,
        startup_timeout_seconds=1200,
        session_max_live_minutes=None,
        **adapter_kwargs,
    )
    return result, created, job


def test_cold_pull_launch_rents_the_fast_machine_and_records_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, created, job = _run_cold_pull_launch(
        tmp_path, monkeypatch, enable_isaac_smoke=True, prefer_fast_cold_pull_download=True
    )

    assert created == ["/asks/4242/"]
    offer = _read_json(job / "vast_offer_selection_manifest.json")
    assert offer["download_speed_preference_applied"] is True
    assert offer["selected_offer_download_speed_mbps"] == 1800.0
    assert offer["selected_offer_meets_download_speed_floor"] is True
    assert [o["provider_download_speed_mbps"] for o in offer["considered_offers"]] == [
        95.0, None, 1800.0, 1500.0
    ]
    assert result["status"] == "failed"


def test_launch_without_a_cold_isaac_pull_selects_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _result, created, job = _run_cold_pull_launch(tmp_path, monkeypatch, enable_isaac_smoke=False)

    assert created == ["/asks/25706/"]
    offer = _read_json(job / "vast_offer_selection_manifest.json")
    assert offer["download_speed_preference_applied"] is False
    assert offer["download_speed_floor_mbps"] is None
    assert offer["selected_offer_download_speed_mbps"] == 95.0
    assert offer["selected_offer_meets_download_speed_floor"] is None


@pytest.mark.parametrize(
    "launch",
    [
        {"enable_isaac_smoke": True},  # an Isaac launch that did not opt in
        {"enable_isaac_smoke": True, "use_vast_template_image": True,
         "vast_template_hash_id": "tmpl-hash-1"},  # a template-image launch
        {"enable_isaac_smoke": True, "use_vast_template_image": True,
         "vast_template_hash_id": "tmpl-hash-1", "prefer_fast_cold_pull_download": False},
    ],
)
def test_launches_that_do_not_opt_in_select_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch: dict
) -> None:
    _result, created, job = _run_cold_pull_launch(tmp_path, monkeypatch, **launch)

    assert created == ["/asks/25706/"]
    offer = _read_json(job / "vast_offer_selection_manifest.json")
    assert offer["download_speed_preference_applied"] is False
    assert offer["download_speed_floor_mbps"] is None


def test_only_the_scene_configuration_launch_opts_into_the_speed_preference() -> None:
    import blueprint_pipeline

    root = Path(blueprint_pipeline.__file__).parent
    callers = sorted(
        path.name for path in root.rglob("*.py")
        if "prefer_fast_cold_pull_download=" in path.read_text(encoding="utf-8")
        and path.name != "vast_provider_adapter.py"
    )
    assert callers == ["task_evaluation_scene_configuration_vast.py"]


def test_reselection_after_a_create_refusal_keeps_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[dict] = []
    real_write_json = vpa.write_json

    def recording_write_json(path, payload, *args, **kwargs):  # type: ignore[no-untyped-def]
        if Path(path).name == "vast_offer_selection_manifest.json":
            written.append(json.loads(json.dumps(payload)))
        return real_write_json(path, payload, *args, **kwargs)

    monkeypatch.setattr(vpa, "write_json", recording_write_json)
    _result, created, _job = _run_cold_pull_launch(
        tmp_path, monkeypatch, enable_isaac_smoke=True, refuse_first_create=True,
        prefer_fast_cold_pull_download=True,
    )

    assert created == ["/asks/4242/", "/asks/4343/"]  # the next fast machine
    reselection = [m for m in written if m["blockers"] == ["vast_create_stale_offer_retry"]]
    assert reselection
    for manifest in reselection:
        assert manifest["download_speed_floor_mbps"] == 500.0
        assert manifest["download_speed_preference_applied"] is True
    assert written[-1]["selected_offer_download_speed_mbps"] == 1500.0


def test_successful_heartbeat_phase_row_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _result, _created, job = _run_cold_pull_launch(
        tmp_path, monkeypatch, enable_isaac_smoke=False,
        log_text="BLUEPRINT_VAST_HEARTBEAT_OK\nRTX 4090, 580.95.05, 24564 MiB\n"
                 "BLUEPRINT_VAST_GPU_SANITY_OK\n",
    )
    rows = [
        json.loads(line)
        for line in (job / "vast_runtime_phase_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    row = next(r for r in rows if r["phase"] == "vast_heartbeat_completed_or_blocked")
    assert row["status"] == "completed"
    assert set(row) == {"schema_version", "generated_at", "phase", "status", "blockers",
                        "proof_effect", "instance_id", "warnings"}


def test_startup_no_progress_ending_is_readable_from_the_phase_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _created, job = _run_cold_pull_launch(tmp_path, monkeypatch, enable_isaac_smoke=False)

    assert result["blockers"][0] == "vast_heartbeat_no_log_progress_timeout"
    rows = [
        json.loads(line)
        for line in (job / "vast_runtime_phase_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    row = next(r for r in rows if r["phase"] == "vast_heartbeat_completed_or_blocked")
    assert row["status"] == "blocked"
    assert row["break_reason"] == "no_log_progress_timeout"
    assert row["instance_final_status"] == "running"
    assert row["terminal_startup_error"] is None
    assert row["no_progress_timeout_seconds"] == 2
    assert isinstance(row["wait_elapsed_seconds"], float) and row["wait_elapsed_seconds"] > 0
    startup = _read_json(job / "vast_startup_probe_manifest.json")
    assert row["wait_elapsed_seconds"] == startup["container_log_result"]["wait_elapsed_seconds"]
    text = json.dumps(row)
    for forbidden in ("daemon", "No such container", "logs.example", "http", "secret-vast-key"):
        assert forbidden not in text


@pytest.mark.parametrize("elapsed", [float("nan"), float("inf"), "soon", None])
def test_heartbeat_wait_end_summary_records_a_non_finite_elapsed_as_null(elapsed) -> None:
    summary = vpa._heartbeat_wait_end_summary(
        {"break_reason": "no_log_progress_timeout", "wait_elapsed_seconds": elapsed},
        no_progress_timeout_seconds=1800,
    )
    assert summary["wait_elapsed_seconds"] is None


def test_heartbeat_wait_end_summary_keeps_only_plain_words() -> None:
    summary = vpa._heartbeat_wait_end_summary(
        {
            "break_reason": "vast_gpu_cdi_device_unresolvable",
            "instance_final_status": "Error response from daemon: https://x/y?key=1",
            "terminal_startup_error": "vast_gpu_cdi_device_unresolvable",
            "wait_elapsed_seconds": 1251.0,
        },
        no_progress_timeout_seconds=1800,
    )
    assert summary == {
        "break_reason": "vast_gpu_cdi_device_unresolvable",
        "instance_final_status": None,
        "terminal_startup_error": "vast_gpu_cdi_device_unresolvable",
        "wait_elapsed_seconds": 1251.0,
        "no_progress_timeout_seconds": 1800,
    }


# ---------------------------------------------------------------------------
# The start-up wait on the real wait function, with a fake clock
# ---------------------------------------------------------------------------

_SCENE_KIND = "task_evaluation_scene_configuration"
_SCENE_TTL_SECONDS = 27_000  # 450 minutes


def _real_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    kind: str,
    status_at: object,
    log_at: object,
    output_at: object = None,
    no_progress_seconds: int = 1800,
) -> tuple[dict, float]:
    """Drive ``_request_logs_and_fetch`` as the adapter does, on a fake clock."""

    clock = {"now": 0.0}
    monkeypatch.setattr(vpa.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vpa.time, "sleep", lambda seconds: clock.__setitem__(
        "now", clock["now"] + max(0.0, float(seconds))))

    def fake_api_json(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["path"] == "/instances/request_logs/7001/"
        return 200, {"success": True, "result_url": "https://logs.example/wait"}

    def liveness(**_kwargs):  # type: ignore[no-untyped-def]
        status = status_at(clock["now"])  # type: ignore[operator]
        if status is None:
            return {"observed": False, "status": "unknown", "exited": False,
                    "probe_error": "provider_instance_unreadable"}
        return {"observed": True, "status": status, "exited": False, "probe_error": None}

    monkeypatch.setattr(vpa, "_api_json", fake_api_json)
    monkeypatch.setattr(vpa, "_fetch_text", lambda *_a, **_k: log_at(clock["now"]))  # type: ignore[operator]
    monkeypatch.setattr(vpa, "_instance_liveness", liveness)
    max_wait = min(_SCENE_TTL_SECONDS, 450 * 60)
    result = vpa._request_logs_and_fetch(
        instance_id=7001,
        api_key="k",
        output_log_path=tmp_path / "wait.log",
        secret_values=[],
        max_wait_seconds=max_wait,
        retry_interval_seconds=30,
        success_markers=["BLUEPRINT_VAST_HEARTBEAT_OK"],
        container_missing_retry_attempts=vpa.bounded_container_missing_retry_attempts(
            max_wait_seconds=max_wait,
            retry_interval_seconds=30,
            max_missing_seconds=vpa._container_missing_max_seconds(kind),
        ),
        no_progress_seconds=no_progress_seconds,
        output_probe=(
            None if output_at is None else (lambda: bool(output_at(clock["now"])))  # type: ignore[operator]
        ),
    )
    return result, clock["now"]


_NO_CONTAINER = "Error response from daemon: No such container: C.7001\n"


def test_scene_configuration_container_missing_bound_matches_its_cold_pull() -> None:
    assert vpa._container_missing_max_seconds(_SCENE_KIND) == 1800
    assert vpa._container_missing_max_seconds("paired_target_native_import") == 1800
    assert vpa._container_missing_max_seconds("isaac") == 720
    assert vpa._container_missing_max_seconds("adp_simready_isaac") == 720


def test_running_cold_pull_with_no_container_for_25_minutes_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, ended = _real_wait(
        tmp_path, monkeypatch, kind=_SCENE_KIND,
        status_at=lambda _t: "running",
        log_at=lambda t: _NO_CONTAINER if t < 25 * 60 else "BLUEPRINT_VAST_HEARTBEAT_OK\n",
    )
    assert result["break_reason"] == "success_marker_found"
    assert 25 * 60 <= ended < 27 * 60


def test_running_no_container_still_ends_at_the_old_bound_for_another_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, ended = _real_wait(
        tmp_path, monkeypatch, kind="isaac",
        status_at=lambda _t: "running",
        log_at=lambda t: _NO_CONTAINER if t < 25 * 60 else "BLUEPRINT_VAST_HEARTBEAT_OK\n",
    )
    assert result["break_reason"] == "terminal_container_missing"
    assert 720 <= ended < 1000


def test_machine_that_never_produces_a_container_still_ends_at_30_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, ended = _real_wait(
        tmp_path, monkeypatch, kind=_SCENE_KIND,
        status_at=lambda _t: "running", log_at=lambda _t: _NO_CONTAINER,
    )
    # Unchanging daemon text is not progress, so the 1800 s no-progress limit
    # ends it first (60 container-missing readings would take longer).
    assert result["break_reason"] == "no_log_progress_timeout"
    assert 1800 <= ended < 1900
    assert vpa._log_result_saw_container_missing(result)


def test_starting_machine_with_empty_logs_ends_at_the_no_progress_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) Provider says still starting, empty log text, output probe "not yet":
    # no container can be producing output, so the output channel does not
    # defer the no-progress limit.
    result, ended = _real_wait(
        tmp_path, monkeypatch, kind=_SCENE_KIND,
        status_at=lambda _t: "loading", log_at=lambda _t: "", output_at=lambda _t: False,
    )
    assert result["break_reason"] == "no_log_progress_timeout"
    assert result["no_progress_timeout_reached"] is True
    assert 1800 <= ended < 1900


@pytest.mark.parametrize("status", ["running", None])  # (b) started; (c) liveness unreadable
def test_started_or_unreadable_machine_with_a_dark_log_keeps_todays_deferral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status
) -> None:
    result, ended = _real_wait(
        tmp_path, monkeypatch, kind=_SCENE_KIND,
        status_at=lambda _t: status, log_at=lambda _t: "",
        output_at=lambda t: t >= 3000,
    )
    assert result["break_reason"] == "provider_output_observed"
    assert result["no_progress_timeout_reached"] is False
    assert ended >= 3000


@pytest.mark.parametrize("log_text", ["", _NO_CONTAINER])
def test_never_started_machine_ends_with_the_dead_machine_blockers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_text: str
) -> None:
    from blueprint_pipeline.task_evaluation_scene_capacity_recovery import (
        DEAD_MACHINE_PROOF_BLOCKERS,
    )

    monkeypatch.setattr(vpa, "_provider_output_probe", lambda _url: (lambda: False))
    monkeypatch.setattr(vpa, "_instance_liveness", lambda **_k: {
        "observed": True, "status": "loading", "exited": False, "probe_error": None})
    result, _created, job = _run_cold_pull_launch(
        tmp_path, monkeypatch, enable_isaac_smoke=False, log_text=log_text,
    )

    assert result["blockers"] == ["vast_heartbeat_no_log_progress_timeout"]
    assert set(result["blockers"]) <= DEAD_MACHINE_PROOF_BLOCKERS
    startup = _read_json(job / "vast_startup_probe_manifest.json")
    assert startup["container_log_result"]["break_reason"] == "no_log_progress_timeout"
    assert startup["blockers"] == (
        ["vast_heartbeat_no_log_progress_timeout", "vast_heartbeat_output_missing_success_marker"]
    )


@pytest.mark.parametrize("mode", ["dry-run", "template-discovery", "live-startup-probe"])
def test_retired_joint_agent_kind_is_refused_before_any_provider_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # The joint-agent lane's launch wrapper and guards are gone; a stored
    # bundle of that kind must not start a paid machine through the adapter.
    monkeypatch.delenv(vpa.VAST_API_GATE_ENV, raising=False)
    monkeypatch.delenv(vpa.VAST_INSTANCE_LAUNCH_GATE_ENV, raising=False)

    def no_network(*_args, **_kwargs):
        raise AssertionError("provider network call attempted")

    monkeypatch.setattr(vpa.urllib.request, "urlopen", no_network)
    hook_calls: list[str] = []
    job_dir = tmp_path / "job"

    with pytest.raises(ValueError, match="provider_bundle_kind_retired:adp_joint_agent"):
        vpa.run_vast_provider_adapter(
            job_dir=job_dir,
            mode=mode,
            allow_vast_api_call=True,
            allow_instance_launch=True,
            enable_blueprint_bundle=True,
            provider_bundle_kind="adp_joint_agent",
            pre_provider_mutation_hook=lambda: hook_calls.append("hook") or {},
        )

    assert hook_calls == []
    assert not job_dir.exists()


def test_retired_joint_agent_kind_stays_readable_in_stored_record_readers() -> None:
    from blueprint_pipeline.wam_provider_output import RUNTIME_RESULT_FILENAMES

    assert "adp_joint_agent" in vpa.VAST_PROVIDER_BUNDLE_KINDS
    assert "adp_joint_agent" in vpa.RETIRED_LAUNCH_BUNDLE_KINDS
    assert "adp_joint_agent_result.json" in RUNTIME_RESULT_FILENAMES


@pytest.mark.parametrize("mode", ["dry-run", "template-discovery", "live-startup-probe"])
def test_retired_simready_isaac_kind_is_refused_before_any_provider_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # The exact SimReady Isaac lane's launch wrapper, attempt-authority issuer
    # and profile builder are gone; a stored bundle of that kind must not start
    # a paid machine through the adapter.
    monkeypatch.delenv(vpa.VAST_API_GATE_ENV, raising=False)
    monkeypatch.delenv(vpa.VAST_INSTANCE_LAUNCH_GATE_ENV, raising=False)

    def no_network(*_args, **_kwargs):
        raise AssertionError("provider network call attempted")

    monkeypatch.setattr(vpa.urllib.request, "urlopen", no_network)
    hook_calls: list[str] = []
    job_dir = tmp_path / "job"

    with pytest.raises(ValueError, match="provider_bundle_kind_retired:adp_simready_isaac"):
        vpa.run_vast_provider_adapter(
            job_dir=job_dir,
            mode=mode,
            allow_vast_api_call=True,
            allow_instance_launch=True,
            enable_blueprint_bundle=True,
            enable_isaac_smoke=True,
            provider_bundle_kind="adp_simready_isaac",
            pre_provider_mutation_hook=lambda: hook_calls.append("hook") or {},
        )

    assert hook_calls == []
    assert not job_dir.exists()


def test_retired_simready_isaac_kind_stays_readable_in_stored_record_readers() -> None:
    from blueprint_pipeline.same_goal_spend_reconciliation import SUPPORTED_LANES

    assert "adp_simready_isaac" in vpa.VAST_PROVIDER_BUNDLE_KINDS
    assert "adp_simready_isaac" in vpa.RETIRED_LAUNCH_BUNDLE_KINDS
    # Stored SimReady terminal results still reconcile against billing.
    assert "simready_isaac" in SUPPORTED_LANES
