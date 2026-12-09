"""The operator door's configuration: safe defaults, strict overrides."""

# Covers (for impacted-test selection):
#   deploy/operator-door/operator_door/__init__.py
#   deploy/operator-door/operator_door/config.py

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "operator-door"))

from operator_door.config import DoorConfig, DoorConfigError, load_config  # noqa: E402


def test_defaults_load_without_a_config_file(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.json")
    assert isinstance(config, DoorConfig)
    assert config.listen_host == "127.0.0.1"
    assert config.listen_port == 8767
    assert "/var/lib/blueprint" in config.read_roots
    assert "/etc/blueprint/provider-secrets" in config.hidden_paths


def test_defaults_hide_every_known_secret_location() -> None:
    hidden = set(DoorConfig().hidden_paths)
    assert {
        "/etc/blueprint/provider-secrets",
        "/etc/blueprint/credentials",
        "/etc/blueprint/secrets",
        "/var/lib/blueprint/spend-authority-home",
        "/var/lib/blueprint/pipeline-control-plane/agent-execution-rollout",
        "/var/lib/blueprint/pipeline-control-plane/episode-interpreter-service-account.json",
        "/etc/blueprint-operator-door",
    } <= hidden


def test_override_replaces_only_named_keys(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"listen_port": 9001, "max_list_entries": 10}), encoding="utf-8")
    config = load_config(path)
    assert config.listen_port == 9001
    assert config.max_list_entries == 10
    assert config.listen_host == "127.0.0.1"


def test_override_lists_become_tuples(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"read_roots": ["/srv/a", "/srv/b"]}), encoding="utf-8")
    assert load_config(path).read_roots == ("/srv/a", "/srv/b")


def test_unknown_keys_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"listen_prot": 1}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match="door_config_unknown_key:listen_prot"):
        load_config(path)


@pytest.mark.parametrize("key", ["read_roots", "hidden_paths"])
def test_roots_and_hidden_paths_must_be_absolute(tmp_path: Path, key: str) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({key: ["relative/path"]}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match=f"door_config_path_not_absolute:{key}"):
        load_config(path)


def test_listener_must_stay_on_loopback(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"listen_host": "0.0.0.0"}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match="door_config_listener_not_loopback"):
        load_config(path)


def test_wrong_value_types_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"listen_port": "8767"}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match="door_config_type:listen_port"):
        load_config(path)


def test_derived_spool_paths_follow_the_state_root(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"state_root": str(tmp_path / "state")}), encoding="utf-8")
    config = load_config(path)
    assert config.spool_root == str(tmp_path / "state" / "requests")
    assert config.audit_path == str(tmp_path / "state" / "audit" / "audit.jsonl")


def test_github_deploy_key_lives_in_a_root_only_directory() -> None:
    config = DoorConfig()
    assert config.github_deploy_key == "/etc/blueprint-operator-door/deploy-key/github"
    assert config.github_known_hosts == "/etc/blueprint-operator-door/deploy-key/known_hosts"


@pytest.mark.parametrize("key", ["github_deploy_key", "github_known_hosts", "source_clone", "token_file", "state_root"])
def test_single_paths_must_be_absolute(tmp_path: Path, key: str) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({key: "relative/path"}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match=f"door_config_path_not_absolute:{key}"):
        load_config(path)


def test_capacity_summary_defaults_to_the_controller_report_and_must_be_absolute(tmp_path: Path) -> None:
    assert DoorConfig().capacity_summary == "/var/lib/blueprint/pipeline-control-plane/capacity/summary.json"
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"capacity_summary": str(tmp_path / "summary.json")}), encoding="utf-8")
    assert load_config(path).capacity_summary == str(tmp_path / "summary.json")
    path.write_text(json.dumps({"capacity_summary": "capacity/summary.json"}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match="door_config_path_not_absolute:capacity_summary"):
        load_config(path)


def test_source_clone_override_stays_directly_under_trusted_config_tools_root(tmp_path: Path) -> None:
    path = tmp_path / "door.json"
    path.write_text(json.dumps({"source_clone": "/mnt/blueprint-work/scratch"}), encoding="utf-8")
    with pytest.raises(DoorConfigError, match="door_config_source_clone_outside_trusted_root"):
        load_config(path)
    path.write_text(json.dumps({"source_clone": "/opt/blueprint/control-plane-config-tools/alternate"}),
                    encoding="utf-8")
    assert load_config(path).source_clone == "/opt/blueprint/control-plane-config-tools/alternate"


def test_experiment_flags_default_off_and_their_paths_are_derived() -> None:
    from operator_door.config import config_from_mapping

    config = config_from_mapping({"state_root": "/state"})
    assert config.experiment_creation_enabled is False and config.experiment_retirement_enabled is False
    assert config.experiment_record_store == "/state/requests/experiment-records"
    assert config.experiment_authority_root == "/state/experiment-authority"


@pytest.mark.parametrize("field", ["experiment_creation_enabled", "experiment_retirement_enabled"])
@pytest.mark.parametrize("bad", [0, 1, "true", None])
def test_experiment_enablement_requires_actual_bool(field, bad) -> None:
    from operator_door.config import config_from_mapping

    with pytest.raises(DoorConfigError):
        config_from_mapping({field: bad})


def test_checkpoint_cache_and_gc_environment_keys_still_load() -> None:
    # An older door.json may set these; experiment_gc_environment_file is still read by the spool runner.
    from operator_door.config import config_from_mapping

    config = config_from_mapping({
        "state_root": "/state",
        "needed_checkpoint_cache_creation_enabled": True,
        "needed_checkpoint_cache_inventory_file": "/srv/inventory.json",
        "experiment_gc_environment_file": "/srv/gc.env",
    })
    assert config.needed_checkpoint_cache_creation_enabled is True
    assert config.needed_checkpoint_cache_inventory_file == "/srv/inventory.json"
    assert config.experiment_gc_environment_file == "/srv/gc.env"
    assert config.needed_checkpoint_cache_record_store == "/state/requests/needed-checkpoint-cache-records"
    assert config.needed_checkpoint_cache_registration_root == "/state/needed-checkpoint-cache-registration"
    assert config.needed_checkpoint_cache_authority_root == "/state/needed-checkpoint-cache-registration/authority"
    with pytest.raises(DoorConfigError):
        config_from_mapping({"experiment_gc_environment_file": "relative.env"})
