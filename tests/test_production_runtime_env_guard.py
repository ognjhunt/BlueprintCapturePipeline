"""The production runtime guard: the fail-closed flags, importable entrypoints and the running source tree."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blueprint_pipeline import production_runtime_env_guard as guard

READY = {
    "BLUEPRINT_LAUNCH_PROOF_MODE": "production",
    "PRIVACY_PIPELINE_ENABLED": "true",
    "PRIVACY_FAIL_CLOSED": "true",
    "PIPELINE_SYNC_REQUIRED": "true",
    "RETRIEVAL_REQUIRE_PRIVACY_SAFE_VIDEO": "true",
}


def _build(env=None, **kwargs):
    return guard.build_production_runtime_env_guard(READY if env is None else env,
                                                    import_module=lambda name: object(), **kwargs)


def test_a_complete_production_environment_is_ready():
    report = _build()
    assert report["schema_version"] == guard.SCHEMA_VERSION == "blueprint.production_runtime_env_guard.v2"
    assert report["status"] == "ready" and report["blockers"] == []
    assert report["runtime_source_identity"]["status"] == "not_configured"
    assert set(report["check_durations_seconds"]) == {"control_plane_entrypoints", "runtime_source_identity"}


@pytest.mark.parametrize("flag", guard.REQUIRED_TRUE_FLAGS)
@pytest.mark.parametrize("value", [None, "", "false", "0", "no"])
def test_each_privacy_and_sync_flag_must_be_on(flag, value):
    env = {**READY}
    if value is None:
        env.pop(flag)
    else:
        env[flag] = value
    report = _build(env)
    assert report["status"] == "blocked" and f"missing_or_false_{flag}" in report["blockers"]


@pytest.mark.parametrize("mode", [None, "", "staging", "development"])
def test_only_production_mode_is_ready(mode):
    env = {**READY}
    env.pop("BLUEPRINT_LAUNCH_PROOF_MODE")
    if mode is not None:
        env["BLUEPRINT_LAUNCH_PROOF_MODE"] = mode
    assert "missing_BLUEPRINT_LAUNCH_PROOF_MODE_production" in _build(env)["blockers"]


def test_an_entrypoint_that_cannot_be_imported_blocks_and_every_failure_is_named():
    def importer(name):
        if name.endswith(("pubsub_handoff_listener", "website_tick")):
            raise ModuleNotFoundError(name)
        return object()

    report = guard.build_production_runtime_env_guard(READY, import_module=importer)
    assert report["status"] == "blocked"
    assert sorted(report["blockers"]) == [
        "control_plane_entrypoint_not_importable:blueprint_pipeline.pubsub_handoff_listener",
        "control_plane_entrypoint_not_importable:blueprint_pipeline.website_tick"]
    assert report["control_plane_entrypoints"]["importable"] is False


def test_the_running_source_must_be_the_checkout_the_host_names(tmp_path):
    import blueprint_pipeline

    loaded = Path(blueprint_pipeline.__file__).resolve().parent.parent
    report = _build({**READY, guard.RUNTIME_SOURCE_REPO_ENV: str(loaded.parent)})
    assert report["status"] == "ready" and report["runtime_source_identity"]["status"] == "passed"
    other = _build({**READY, guard.RUNTIME_SOURCE_REPO_ENV: str(tmp_path)})
    assert other["status"] == "blocked" and "runtime_source_root_outside_configured_repo" in other["blockers"]


def test_every_control_plane_entrypoint_really_imports_here():
    report = guard.build_production_runtime_env_guard(READY)
    assert report["control_plane_entrypoints"]["failed"] == []


def test_main_prints_the_report_and_exits_nonzero_when_blocked(monkeypatch, capsys):
    for name in (*READY, guard.RUNTIME_SOURCE_REPO_ENV):
        monkeypatch.delenv(name, raising=False)
    assert guard.main([]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "blocked"
    for name, value in READY.items():
        monkeypatch.setenv(name, value)
    assert guard.main([]) == 0
    assert "status=ready" in capsys.readouterr().out
