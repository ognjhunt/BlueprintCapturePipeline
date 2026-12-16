"""The chain look-ahead finds every plumbing blocker at once, under each unit's own sandbox."""

from __future__ import annotations

import json
import hashlib
import os
import shlex
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from blueprint_pipeline import task_evaluation_production_chain_preflight as preflight

GIB = 1024**3
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def isolate_probe_import_path(monkeypatch):
    # The script probe intentionally selects its release's source tree. Its
    # temporary fake package must not reach another test's fresh interpreter.
    monkeypatch.setattr(sys, "path", list(sys.path))


def _package(tmp_path: Path) -> Path:
    src = tmp_path / "release" / "src"
    package = src / "blueprint_pipeline"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "worker.py").write_text(
        'import os\nfrom blueprint_pipeline.queue import enqueue\n'
        'QUEUE = "/var/lib/blueprint/pipeline-control-plane/task-evaluation-launches"\n'
        'def tick():\n    from . import ledger\n    root = os.environ.get("BLUEPRINT_SPEND_AUTHORITY_ROOT")\n',
        encoding="utf-8",
    )
    (package / "queue.py").write_text(
        'CHILD = "/var/lib/blueprint/pipeline-control-plane/sam31-preparation-executions/"\n'
        'def enqueue():\n    return CHILD\n',
        encoding="utf-8",
    )
    (package / "ledger.py").write_text(
        'import os\nHOME_ROOT = os.environ.get("BLUEPRINT_LEDGER_ROOT") or "/var/lib/blueprint/spend-authority"\n'
        'SCHEMA = "BLUEPRINT_NOT_AN_ENV_NAME"\n',
        encoding="utf-8",
    )
    (package / "unrelated.py").write_text('X = "/etc/blueprint/unrelated"\n', encoding="utf-8")
    return src


def test_declaring_read_only_does_not_hide_an_unreadable_directory(tmp_path, monkeypatch):
    def denied(_):
        raise PermissionError(13, "not readable")
    monkeypatch.setattr(preflight.os, "scandir", denied)
    verdict = preflight.path_probe(str(tmp_path))
    assert verdict["status"] == "unreadable"
    assert preflight._severity_for_directory(verdict, storage_class="ledger", in_rw=False, declared_ro=True) == "blocker"


def test_import_closure_follows_absolute_relative_and_lazy_imports_only(tmp_path: Path) -> None:
    src = _package(tmp_path)

    closure = preflight.import_closure(src, "blueprint_pipeline.worker")

    assert set(closure) == {
        "blueprint_pipeline",
        "blueprint_pipeline.worker",
        "blueprint_pipeline.queue",
        "blueprint_pipeline.queue.enqueue",
        "blueprint_pipeline.ledger",
    } - {"blueprint_pipeline.queue.enqueue"}
    assert "blueprint_pipeline.unrelated" not in closure
    sources = {name: path.read_text(encoding="utf-8") for name, path in closure.items()}
    roots = preflight.literal_roots(sources)
    assert roots == {
        "/var/lib/blueprint/pipeline-control-plane/sam31-preparation-executions": ["blueprint_pipeline.queue"],
        "/var/lib/blueprint/pipeline-control-plane/task-evaluation-launches": ["blueprint_pipeline.worker"],
        "/var/lib/blueprint/spend-authority": ["blueprint_pipeline.ledger"],
    }
    names = preflight.environment_names_read(sources)
    assert set(names) == {"BLUEPRINT_SPEND_AUTHORITY_ROOT", "BLUEPRINT_LEDGER_ROOT"}


def test_path_probe_names_the_errno_and_the_missing_ancestor(tmp_path: Path) -> None:
    writable = tmp_path / "writable"
    writable.mkdir()
    assert preflight.path_probe(str(writable))["status"] == "writable"
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        verdict = preflight.path_probe(str(locked))
    finally:
        locked.chmod(0o700)
    if os.getuid() != 0:
        assert verdict["status"] == "permission_denied" and verdict["errno"] == 13
    missing = preflight.path_probe(str(tmp_path / "absent" / "deeper"))
    assert missing["status"] == "missing_creatable" and missing["nearest_ancestor"] == str(tmp_path)
    text = tmp_path / "config.json"
    text.write_text("{}", encoding="utf-8")
    assert preflight.path_probe(str(text))["status"] == "readable"


def test_severity_follows_storage_class_and_the_unit_declared_intent() -> None:
    read_only = {"status": "read_only"}
    assert preflight._severity_for_directory(read_only, storage_class="work", in_rw=False) == "blocker"
    assert preflight._severity_for_directory(read_only, storage_class="work", in_rw=False, declared_ro=True) == "info"
    # ReadOnlyPaths inside a ReadWritePaths tree is still the operator's intent.
    assert preflight._severity_for_directory(read_only, storage_class="cache", in_rw=True, declared_ro=True) == "info"
    assert preflight._severity_for_directory(read_only, storage_class="container", in_rw=False) == "info"
    # Root-owned container and release trees are never written; naming them is not a blocker.
    assert preflight._severity_for_directory({"status": "permission_denied"}, storage_class="container", in_rw=True) == "info"
    assert preflight._severity_for_directory({"status": "permission_denied"}, storage_class="release", in_rw=True) == "info"
    assert preflight._severity_for_directory(read_only, storage_class=None, in_rw=True) == "blocker"
    assert preflight._severity_for_directory(read_only, storage_class=None, in_rw=False) == "warning"
    missing = {"status": "missing_not_creatable:read_only"}
    assert preflight._severity_for_directory(missing, storage_class="ledger", in_rw=False) == "warning"
    assert preflight._severity_for_directory({"status": "writable"}, storage_class="work", in_rw=True) == "ok"
    assert preflight._severity_for_directory({"status": "unreadable"}, storage_class=None, in_rw=False) == "blocker"


def test_sandbox_replay_uses_only_the_directives_the_unit_configured(tmp_path: Path) -> None:
    env_file = tmp_path / "unit.env"
    env_file.write_text("BLUEPRINT_FROM_FILE=/var/lib/blueprint/from-file\nQUOTED='v w'\n", encoding="utf-8")
    props = {
        "User": ["blueprint"],
        "Group": ["blueprint"],
        "ProtectSystem": ["strict"],
        "ProtectHome": ["yes"],
        "PrivateTmp": ["yes"],
        "UMask": ["0077"],
        "ReadWritePaths": ["/var/lib/blueprint/a -/var/lib/blueprint/b"],
        "ReadOnlyPaths": ["/etc/blueprint/profiles"],
        "CapabilityBoundingSet": ["cap_chown cap_dac_override"],
        "SystemCallFilter": ["~@mount @privileged"],
        "Environment": ['BLUEPRINT_A=1 "BLUEPRINT_JSON=[\\"s3://x/\\"]"'],
        "EnvironmentFiles": [f"{env_file} (ignore_errors=yes)"],
    }
    directives = {"User", "ProtectSystem", "ProtectHome", "PrivateTmp", "UMask", "ReadWritePaths", "ReadOnlyPaths", "SystemCallFilter", "Environment", "EnvironmentFile"}

    command = preflight.systemd_run_command(
        unit="blueprint-x.service",
        props=props,
        directives=directives,
        python="/usr/bin/python3",
        script=tmp_path / "probe.py",
        module="blueprint_pipeline.worker",
        release=tmp_path / "release",
        active_sha="a" * 40,
    )

    joined = " ".join(command)
    assert command[0] == "systemd-run" and "--wait" in command and "--pipe" in command
    assert "-p User=blueprint" in joined and "-p ProtectSystem=strict" in joined
    assert "-p ReadWritePaths=/var/lib/blueprint/a -/var/lib/blueprint/b" in joined
    assert "-p SystemCallFilter=~@mount @privileged" in joined
    # Not configured by the unit, so not replayed: Group and CapabilityBoundingSet.
    assert "Group=" not in joined and "CapabilityBoundingSet" not in joined
    assert f"-p EnvironmentFile=-{env_file}" in joined
    assert "--setenv=BLUEPRINT_A=1" in command and '--setenv=BLUEPRINT_JSON=["s3://x/"]' in command
    assert command[-4:] == ["--active-sha", "a" * 40, "--read-write-paths=/var/lib/blueprint/a -/var/lib/blueprint/b", "--read-only-paths=/etc/blueprint/profiles"]
    effective = preflight.effective_environment(props)
    assert effective["BLUEPRINT_FROM_FILE"] == "/var/lib/blueprint/from-file"
    assert effective["QUOTED"] == "v w" and effective["BLUEPRINT_A"] == "1"


def test_readable_by_follows_discretionary_access_and_root_bypasses_it(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("x", encoding="utf-8")
    secret.chmod(0o000)
    try:
        assert preflight.readable_by(secret, 0, 0) is True
        if os.getuid() != 0:
            assert preflight.readable_by(secret, os.getuid(), os.getgid()) is False
        secret.chmod(0o400)
        assert preflight.readable_by(secret, os.getuid(), os.getgid()) is True
    finally:
        secret.chmod(0o600)
    assert preflight.readable_by(tmp_path / "absent", 0, 0) is False


def test_disk_admission_projection_reports_every_refused_role(tmp_path: Path, monkeypatch) -> None:
    total = 154 * GIB
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _p: Usage(total, total - int(9.67 * GIB), int(9.67 * GIB)))
    monkeypatch.setattr(preflight, "DISK_RESERVATION_ROOT", tmp_path / "reservations")

    [finding] = preflight.disk_admission_check({})

    assert finding["severity"] == "blocker" and finding["code"] == "disk_admission_projection"
    assert finding["refused_roles"] == ["episode_compilation", "launch_activation", "launch_dispatch", "launch_preparation"]
    assert finding["free_needed_for_one_role_gib"] == 10.0 and finding["free_needed_for_whole_chain_gib"] == 16.0
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _p: Usage(total, 0, 60 * GIB))
    [healthy] = preflight.disk_admission_check({})
    assert healthy["severity"] == "info" and "refused_roles" not in healthy


def test_disk_admission_projection_shares_the_ledgers_floor_footprints_and_liveness(
    tmp_path: Path, monkeypatch
) -> None:
    from blueprint_pipeline import control_plane_disk_budget as disk_budget

    ledger = tmp_path / "reservations"
    for role in ("launch_preparation", "episode_compilation", "launch_activation",
                 "launch_dispatch", "policy_canary_dispatch"):
        for _ in range(10):
            assert disk_budget.record_footprint_sample(
                reservation_root=ledger, role=role, observed_bytes=400 * 1024**2, reserved_bytes=2 * GIB)
    device = tmp_path.stat().st_dev
    entries = {"live": {"device": device, "pid": os.getpid()},
               "other-device": {"device": -5, "pid": os.getpid()},
               "dead-pid": {"device": device, "pid": -1}}
    for name, entry in entries.items():
        (ledger / f"{name}.json").write_text(
            json.dumps({**entry, "expected_bytes": GIB, "expires_at_epoch": 1e12}), encoding="utf-8")
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_DISK_FLOOR_BYTES", str(10 * GIB))
    total = 154 * GIB
    monkeypatch.setattr(preflight, "DISK_TARGET_ROOT", tmp_path)
    monkeypatch.setattr(preflight, "DISK_RESERVATION_ROOT", ledger)
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _p: Usage(total, total - 14 * GIB, 14 * GIB))

    [finding] = preflight.disk_admission_check({})

    # The operator's floor override, the ledger's own liveness (device and pid),
    # and the measured footprints each role will actually reserve.
    assert finding["floor_gib"] == 10.0
    assert finding["reserved_gib"] == 1.0 and finding["live_reservations"] == 1
    assert finding["available_gib"] == 3.0
    assert finding["severity"] == "info" and "refused_roles" not in finding
    assert finding["free_needed_for_one_role_gib"] == round((10 * GIB + 500 * 1024**2) / GIB, 2)
    assert finding["free_needed_for_whole_chain_gib"] == round((10 * GIB + 4 * 500 * 1024**2) / GIB, 2)
    assert finding["required_workspace_basis"] == "measured_p95"






def test_probe_imports_from_the_release_src_root_not_the_package_directory(tmp_path: Path, monkeypatch) -> None:
    """Run as a script, the probe's own directory led sys.path; a bare-name import in
    the closure then resolved a package module as top-level and its relative imports
    failed.  Six production units reported a false entry_module_import_failed."""
    import sys as _sys

    _package(tmp_path)
    package_dir = str(Path(preflight.__file__).resolve().parent)
    monkeypatch.setattr(_sys, "path", [package_dir, *_sys.path])
    args = preflight.argparse.Namespace(
        unit="blueprint-x.service",
        module="blueprint_pipeline.worker",
        release=str(tmp_path / "release"),
        active_sha="a" * 40,
        read_write_paths="",
        read_only_paths="",
    )
    preflight.run_probe(args)
    assert package_dir not in _sys.path
    assert _sys.path[0] == str(tmp_path / "release" / "src")


def test_probe_reports_roots_the_closure_names_with_their_writability(tmp_path: Path, monkeypatch) -> None:
    _package(tmp_path)
    monkeypatch.setenv("BLUEPRINT_SPEND_AUTHORITY_ROOT", str(tmp_path / "spend"))
    (tmp_path / "spend").mkdir()
    monkeypatch.setenv("BLUEPRINT_INPUT_FILE", str(tmp_path / "input.json"))
    (tmp_path / "input.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("BLUEPRINT_LEDGER_ROOT", raising=False)
    args = preflight.argparse.Namespace(
        unit="blueprint-x.service",
        module="blueprint_pipeline.worker",
        release=str(tmp_path / "release"),
        active_sha="a" * 40,
        read_write_paths=str(tmp_path / "spend"),
        read_only_paths="",
    )

    report = preflight.run_probe(args)

    paths = report["paths"]
    assert paths[str(tmp_path / "spend")]["status"] == "writable"
    assert paths[str(tmp_path / "input.json")]["status"] == "readable"
    assert "/var/lib/blueprint/pipeline-control-plane/sam31-preparation-executions" in paths
    assert "BLUEPRINT_LEDGER_ROOT" in report["environment_names_read_but_unset"]
    assert "BLUEPRINT_SPEND_AUTHORITY_ROOT" not in report["environment_names_read_but_unset"]
    assert report["closure_size"] == 4
    assert json.dumps(report, default=str)








def test_history_records_one_bounded_line_per_run(tmp_path: Path) -> None:
    report = {"generated_at": "2026-09-05T17:00:00Z", "active_sha": "a" * 40, "warning_count": 3}
    blockers = [{"code": "disk_admission_projection"}, {"code": "sam31_provider_profile_bound_to_other_release"}, {"code": "disk_admission_projection"}]
    row = preflight.append_history(tmp_path / "preflight" / "history.jsonl", report, blockers=blockers)
    preflight.append_history(tmp_path / "preflight" / "history.jsonl", report, blockers=[])
    lines = (tmp_path / "preflight" / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert row["blocker_count"] == 3
    assert row["blocker_codes"] == ["disk_admission_projection", "sam31_provider_profile_bound_to_other_release"]
    assert json.loads(lines[1])["blocker_count"] == 0










def _probe_argv(command: list[str]) -> list[str]:
    """The argv the probe subcommand actually receives, from ``probe`` onward.

    ``systemd_run_command`` appends ``-- <python> <script> probe ...`` so the
    real subparser sees everything after ``python`` and ``script``.
    """

    tail = command[command.index("--") + 1 :]
    assert tail[2] == "probe", tail[:3]
    return tail[2:]


def test_sandbox_probe_paths_survive_the_real_parser_even_with_leading_dash(tmp_path: Path) -> None:
    """systemd path directives may start with ``-`` (optional path).  Serialised
    as a separate ``--read-only-paths`` ``-/x`` pair, argparse read the value as
    another option and failed the probe with ``expected one argument`` — exactly
    what blocked the live intake and gpu-spend-guard units.  The ``--opt=value``
    form keeps every value one argv element through the real parser."""

    parser = preflight.build_parser()
    # (read_only, read_write, read_only tokens once the probe shlex-splits it, read_write tokens)
    cases = {
        "empty": ("", "", [], []),
        "leading_dash": (
            "-/var/lib/blueprint/pipeline-control-plane/release-retention",
            "/var/lib/blueprint",
            ["-/var/lib/blueprint/pipeline-control-plane/release-retention"],
            ["/var/lib/blueprint"],
        ),
        "leading_dash_and_second_path": (
            "-/var/lib/blueprint/a /var/lib/blueprint/b",
            "-/etc/blueprint/x /etc/blueprint/y",
            ["-/var/lib/blueprint/a", "/var/lib/blueprint/b"],
            ["-/etc/blueprint/x", "/etc/blueprint/y"],
        ),
        "space_containing": (
            '"/var/lib/blue print"',
            "/var/lib/blueprint",
            ["/var/lib/blue print"],
            ["/var/lib/blueprint"],
        ),
        "multiple_plain": (
            "/var/lib/blueprint/a /var/lib/blueprint/b",
            "/etc/blueprint/profiles",
            ["/var/lib/blueprint/a", "/var/lib/blueprint/b"],
            ["/etc/blueprint/profiles"],
        ),
    }
    for label, (read_only, read_write, ro_tokens, rw_tokens) in cases.items():
        props = {"ReadOnlyPaths": [read_only], "ReadWritePaths": [read_write]}
        command = preflight.systemd_run_command(
            unit="blueprint-x.service",
            props=props,
            directives=set(),
            python="/usr/bin/python3",
            script=tmp_path / "probe.py",
            module="blueprint_pipeline.worker",
            release=tmp_path / "release",
            active_sha="a" * 40,
        )
        probe_argv = _probe_argv(command)
        # Each path is exactly one argv element, so a leading dash or an embedded
        # space never spills into another token or trips the parser.
        assert f"--read-only-paths={read_only}" in probe_argv, label
        assert f"--read-write-paths={read_write}" in probe_argv, label
        namespace = parser.parse_args(probe_argv)  # the real argparse; must not raise SystemExit
        assert namespace.read_only_paths == read_only, label
        assert namespace.read_write_paths == read_write, label
        # The probe tokenises with shlex; multi-path, optional-path and space
        # semantics must survive the round trip unchanged.
        assert shlex.split(namespace.read_only_paths or "") == ro_tokens, label
        assert shlex.split(namespace.read_write_paths or "") == rw_tokens, label


def test_git_safe_directory_value_env_names_pairs_key_and_value() -> None:
    environ = {
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "/opt/blueprint/task-evaluation-control-plane-releases/" + "c" * 40,
        "GIT_CONFIG_KEY_1": "http.sslVerify",
        "GIT_CONFIG_VALUE_1": "false",
        "GIT_CONFIG_KEY_2": " safe.directory ",
        "GIT_CONFIG_VALUE_2": "/opt/blueprint/task-evaluation-control-plane-releases/" + "d" * 40,
        "PATH": "/usr/bin",
    }
    assert preflight._git_safe_directory_value_env_names(environ) == {"GIT_CONFIG_VALUE_0", "GIT_CONFIG_VALUE_2"}
    assert preflight._git_safe_directory_value_env_names({}) == set()


def test_probe_reclassifies_safe_directory_release_waiver_but_keeps_real_binding(tmp_path: Path, monkeypatch) -> None:
    """An old-release path reached through a git ``safe.directory`` env waiver is
    a trust declaration, not a runtime binding, so it must be an ``info`` finding.
    A genuine code-literal binding to another release stays a blocker."""

    src = tmp_path / "release" / "src"
    package = src / "blueprint_pipeline"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "worker.py").write_text(
        "from blueprint_pipeline import binding\ndef tick():\n    return binding.OLD_RELEASE\n",
        encoding="utf-8",
    )
    real_binding_sha = "b" * 40
    (package / "binding.py").write_text(
        f'OLD_RELEASE = "/opt/blueprint/task-evaluation-control-plane-releases/{real_binding_sha}/src"\n',
        encoding="utf-8",
    )
    waiver_sha = "c" * 40
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "safe.directory")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", f"/opt/blueprint/task-evaluation-control-plane-releases/{waiver_sha}")

    args = preflight.argparse.Namespace(
        unit="blueprint-x.service",
        module="blueprint_pipeline.worker",
        release=str(tmp_path / "release"),
        active_sha="a" * 40,
        read_write_paths="",
        read_only_paths="",
    )
    report = preflight.run_probe(args)
    findings = report["findings"]

    # The real binding (named as a code literal) is still a blocker.
    binding_blockers = [
        f for f in findings if f["code"] == "path_bound_to_other_release" and f["bound_sha"] == real_binding_sha
    ]
    assert len(binding_blockers) == 1
    assert binding_blockers[0]["severity"] == "blocker"
    assert binding_blockers[0]["source"] == "code_literal"

    # The safe.directory waiver is preserved but reclassified to info.
    waiver = [f for f in findings if f["code"] == "git_safe_directory_names_other_release"]
    assert len(waiver) == 1
    assert waiver[0]["severity"] == "info"
    assert waiver[0]["bound_sha"] == waiver_sha
    assert waiver[0]["source"] == "env:GIT_CONFIG_VALUE_0"

    # The waiver is never counted as a binding blocker.
    assert not any(
        f["code"] == "path_bound_to_other_release" and f["bound_sha"] == waiver_sha for f in findings
    )


# --- 2026-09-12 seams: queue routing, robot binding, spend-refresh lock, camera calibration ---

def _controls_fixture(tmp_path, monkeypatch, *, robot_binding_id=None):
    import json
    from blueprint_pipeline import task_evaluation_scene_intake as intake
    from tests.test_task_evaluation_controls_autoprovision import setup as controls_setup
    monkeypatch.setenv(intake.CLIENTS_ENV, "webapp")
    kwargs = controls_setup(tmp_path, robot_binding_id=robot_binding_id)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(kwargs["catalog"]), encoding="utf-8")
    for key in ("controls_root", "intent_root", "profile_dir"):
        Path(kwargs[key]).mkdir(parents=True, exist_ok=True)
    cfg = {"scene_root": str(kwargs["scene_root"]), "preparation_queue_root": str(kwargs["preparation_queue_root"]),
           "controls_root": str(kwargs["controls_root"]), "intent_root": str(kwargs["intent_root"]),
           "profile_dir": str(kwargs["profile_dir"]), "robot_catalog_path": str(catalog_path),
           "trusted_clients": ["webapp"]}
    cfg_path = tmp_path / "controls-autoprovision.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    progression_path = tmp_path / "scene-progression.json"
    progression_path.write_text(json.dumps({"preparation_queue_root": str(kwargs["preparation_queue_root"]),
                                            "intent_root": str(kwargs["scene_root"])}), encoding="utf-8")
    monkeypatch.setattr(preflight, "SCENE_PROGRESSION_CONFIG_PATH", progression_path)
    directory = kwargs["link_path"].parent
    intent = intake._read(directory / "intent.json", "intent_digest")
    return kwargs, cfg, cfg_path, progression_path, directory, intent






def _calibration(root: Path, robot_sha: str, tmp_path: Path, *, tamper: bool = False) -> Path:
    import json
    from blueprint_pipeline.decision_evidence_contracts import canonical_digest

    def reference(name, payload):
        path = tmp_path / name
        path.write_bytes(payload)
        path.chmod(0o640)
        return {"path": str(path), "sha256": "sha256:" + hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}

    document = {"schema_version": preflight.CAMERA_CALIBRATION_SCHEMA, "source_robot_asset_sha256": robot_sha,
                "camera_start_binding": reference("camera-start-binding.json", b'{"binding": 1}\n'),
                "native_reference_gate": reference("native-reference-gate.json", b'{"gate": 1}\n')}
    document["calibration_digest"] = canonical_digest(document, digest_field="calibration_digest")
    root.mkdir(parents=True, exist_ok=True)
    path = root / (robot_sha.removeprefix("sha256:") + ".json")
    path.write_text(json.dumps(document), encoding="utf-8")
    path.chmod(0o640)
    if tamper:
        Path(document["native_reference_gate"]["path"]).write_bytes(b'{"gate": 2}\n')
    return path








def test_disk_admission_projection_refuses_an_unreadable_reservation_ledger(tmp_path: Path, monkeypatch) -> None:
    if os.geteuid() == 0:
        return  # root reads a mode-0000 ledger anyway
    ledger = tmp_path / "reservations"
    ledger.mkdir()
    monkeypatch.setattr(preflight, "DISK_TARGET_ROOT", tmp_path)
    monkeypatch.setattr(preflight, "DISK_RESERVATION_ROOT", ledger)
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda _p: Usage(154 * GIB, 0, 80 * GIB))
    ledger.chmod(0)
    try:
        [finding] = preflight.disk_admission_check({})
    finally:
        ledger.chmod(0o770)
    assert finding["severity"] == "blocker" and finding["code"] == "disk_reservations_unreadable"
