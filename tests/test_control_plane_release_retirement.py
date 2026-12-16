"""Deploy retires the release and runtime trees it supersedes, and nothing a live lease needs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from blueprint_pipeline.control_plane_release_leases import (
    ProtectionSources,
    collect_release_protections,
)
from blueprint_pipeline.control_plane_release_retirement import (
    EXECUTE_ACK,
    RETIRING_DIRECTORY,
    ControlPlaneReleaseRetirementError,
    apply_release_retirement_plan,
    build_release_retirement_plan,
    delete_retiring_trees,
)


DAY = 86_400.0
A, C, D, E, F = ("a" * 40, "c" * 40, "d" * 40, "e" * 40, "f" * 40)


def _tree(root: Path, commit: str, *, mtime: float, receipt: bool = False) -> Path:
    directory = root / commit
    directory.mkdir(parents=True)
    payload = directory / "payload.bin"
    payload.write_bytes(b"x" * 128)
    for path in (payload, directory):
        os.utime(path, (mtime, mtime))
    if receipt:
        receipt_path = root / f"{commit}.publication.v1.json"
        receipt_path.write_text("{}", encoding="utf-8")
        os.utime(receipt_path, (mtime, mtime))
    return directory


def _write_json(path: Path, value: object, *, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _sources(tmp_path: Path, *, config_files: tuple[Path, ...] = ()) -> ProtectionSources:
    del config_files
    control_plane = tmp_path / "pipeline-control-plane"
    control_plane.mkdir(exist_ok=True)
    return ProtectionSources(control_plane_root=control_plane)


def _host(tmp_path: Path, *, now: float) -> dict:
    releases = tmp_path / "releases"
    runtimes = tmp_path / "system-runtimes"
    _tree(releases, A, mtime=now - 1 * DAY)
    _tree(releases, F, mtime=now - 3_600)  # young
    _tree(releases, D, mtime=now - 2 * DAY)
    _tree(releases, E, mtime=now - 10 * DAY)
    (releases / "README.txt").write_text("not a release", encoding="utf-8")
    for component in ("splat-render", "scene-configuration"):
        _tree(runtimes / component, A, mtime=now - 1 * DAY, receipt=True)
        _tree(runtimes / component, E, mtime=now - 10 * DAY, receipt=True)
    active = tmp_path / "active"
    active.symlink_to(releases / A, target_is_directory=True)
    sources = _sources(tmp_path)
    return {
        "releases": releases,
        "runtimes": runtimes,
        "active": active,
        "sources": sources,
        "protections": collect_release_protections(sources, now=now, migrate=False),
    }


def _retiring_roots(host: dict) -> list[Path]:
    return [
        host["releases"],
        host["runtimes"] / "splat-render",
        host["runtimes"] / "scene-configuration",
    ]


def _plan(host: dict, *, now: float, **overrides: object) -> dict:
    arguments: dict[str, object] = {
        "release_root": host["releases"],
        "runtime_root": host["runtimes"],
        "active_link": host["active"],
        "current_commit": A,
        "protections": host["protections"],
        "keep_last": 3,
        "now": lambda: now,
    }
    arguments.update(overrides)
    return build_release_retirement_plan(**arguments)  # type: ignore[arg-type]


def test_plan_protects_active_current_referenced_recent_and_young_commits(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)

    plan = _plan(host, now=now)

    assert plan["status"] == "dry_run"
    assert plan["active_commit"] == A
    assert plan["protected_commits"] == {
        A: ["active_release", "current_deploy", "keep_last"],
        D: ["keep_last"],
        F: ["keep_last"],
    }
    assert plan["unmanaged_children"] == ["README.txt"]
    # Nothing protects a tree beyond the active release, the newest few and the young ones.
    assert [row["commit"] for row in plan["candidates"]] == [E]
    assert sorted(Path(path).name for path in plan["candidates"][0]["paths"]) == sorted(
        [E, E, E, f"{E}.publication.v1.json", f"{E}.publication.v1.json"]
    )
    assert plan["candidate_bytes"] == 3 * 128 + 2 * 2
    assert plan["evidence_roots_touched"] is False


def test_plan_blocks_without_a_proven_active_release_or_valid_inputs(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)

    broken_link = tmp_path / "broken"
    broken_link.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    unproven = _plan(host, now=now, active_link=broken_link)
    assert unproven["status"] == "blocked" and unproven["candidates"] == []
    assert unproven["alerts"] == ["release_retirement_blocked:release_retirement_active_link_invalid"]

    with pytest.raises(
        ControlPlaneReleaseRetirementError, match="release_retirement_apply_not_authorized"
    ):
        apply_release_retirement_plan(
            unproven, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
        )
    with pytest.raises(ControlPlaneReleaseRetirementError, match="release_retirement_input_invalid"):
        _plan(host, now=now, current_commit="not-a-commit")
    for protections in ({}, {**host["protections"], "schema_version": "grep.v0"},
                        {**host["protections"], "leases": [{"commit": "tree", "kind": "x"}]}):
        with pytest.raises(
            ControlPlaneReleaseRetirementError, match="release_retirement_input_invalid"
        ):
            _plan(host, now=now, protections=protections)


def test_apply_removes_only_planned_trees_and_re_proves_the_active_release(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    plan = _plan(host, now=now)

    with pytest.raises(ControlPlaneReleaseRetirementError, match="apply_not_authorized"):
        apply_release_retirement_plan(
            plan, ack="wrong", active_link=host["active"], release_root=host["releases"]
        )

    # The active link moved to a candidate after the plan: that commit survives.
    host["active"].unlink()
    host["active"].symlink_to(host["releases"] / E, target_is_directory=True)
    moved = apply_release_retirement_plan(
        plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
    )
    assert moved["renamed"] == [] and moved["skipped"] == [{"commit": E, "reason": "protected_at_apply"}]
    assert (host["releases"] / E).is_dir()

    host["active"].unlink()
    host["active"].symlink_to(host["releases"] / A, target_is_directory=True)
    receipt = apply_release_retirement_plan(
        plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
    )
    assert receipt["status"] == "applied"
    assert receipt["active_commit"] == A
    assert receipt["renamed_count"] == 5 and receipt["skipped"] == []
    assert not (host["releases"] / E).exists()
    deletion = delete_retiring_trees(_retiring_roots(host))
    assert deletion["deleted_bytes"] == 3 * 128 + 2 * 2 and deletion["failed"] == []
    for component in ("splat-render", "scene-configuration"):
        assert not (host["runtimes"] / component / E).exists()
        assert not (host["runtimes"] / component / f"{E}.publication.v1.json").exists()
        assert (host["runtimes"] / component / A).is_dir()
    for kept in (A, D, F):
        assert (host["releases"] / kept).is_dir()
    assert (host["releases"] / "README.txt").is_file()






def test_a_release_a_live_paid_run_still_uses_is_never_retired(tmp_path: Path) -> None:
    """Deploys no longer wait out runs in flight, so those runs pin their own tree."""
    now = 5_000_000.0
    host = _host(tmp_path, now=now)

    plan = _plan(host, now=now, in_use_commits=[E])

    assert plan["protected_commits"][E] == ["in_use_by_live_process"]
    assert plan["candidates"] == []


def _commits(count: int) -> list[str]:
    return [f"{index + 1:040x}" for index in range(count)]






def test_in_use_is_rechecked_at_apply_and_covers_runtime_trees(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    runtime_only = "1" * 40
    for component in ("splat-render", "scene-configuration"):
        _tree(host["runtimes"] / component, runtime_only, mtime=now - 10 * DAY, receipt=True)

    plan = _plan(host, now=now, in_use_commits=[runtime_only])
    assert plan["protected_commits"][runtime_only] == ["in_use_by_live_process"]
    assert [row["commit"] for row in plan["candidates"]] == [E]

    # A process started on E after the plan was built: nothing of E is removed.
    probes: list[str] = []
    busy = apply_release_retirement_plan(
        plan,
        ack=EXECUTE_ACK,
        active_link=host["active"],
        release_root=host["releases"],
        in_use_now=lambda: probes.append("probe") or {E},
    )
    assert probes == ["probe"]
    assert busy["renamed"] == []
    assert busy["skipped"] == [{"commit": E, "reason": "in_use_at_apply"}]

    def unavailable() -> set[str]:
        raise OSError("process table unreadable")

    failed = apply_release_retirement_plan(
        plan,
        ack=EXECUTE_ACK,
        active_link=host["active"],
        release_root=host["releases"],
        in_use_now=unavailable,
    )
    assert failed["renamed"] == []
    assert failed["skipped"] == [{"commit": E, "reason": "in_use_check_failed:OSError"}]
    assert (host["releases"] / E).is_dir()
    for component in ("splat-render", "scene-configuration"):
        assert (host["runtimes"] / component / E).is_dir()
        assert (host["runtimes"] / component / f"{E}.publication.v1.json").is_file()

    idle = apply_release_retirement_plan(
        plan,
        ack=EXECUTE_ACK,
        active_link=host["active"],
        release_root=host["releases"],
        in_use_now=set,
    )
    assert idle["renamed_count"] == 5 and idle["skipped"] == []




def test_cli_apply_never_retires_a_tree_a_live_process_uses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from blueprint_pipeline.control_plane_release_retirement import main

    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    sources = host["sources"]
    proc = tmp_path / "proc" / "4242"
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"python\0" + f"--root={host['releases'] / E}/src".encode())
    arguments = [
        "--release-root", str(host["releases"]), "--runtime-root", str(host["runtimes"]),
        "--active-link", str(host["active"]), "--current-commit", A,
        "--control-plane-root", str(sources.control_plane_root),
        "--proc-root", str(tmp_path / "proc"), "--minimum-age-seconds", "0",
        "--apply", "--ack", EXECUTE_ACK,
    ]

    assert main(arguments) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["plan"]["protected_commits"][E] == ["in_use_by_live_process"]
    assert (host["releases"] / E / "payload.bin").is_file()
    # Holding the publishers' lock, the CLI never walks trees to size them.
    assert printed["plan"]["candidate_bytes"] is None

    # A dry run takes no lock, so it may measure.
    dry_run = [argument for argument in arguments if argument not in {"--apply", "--ack", EXECUTE_ACK}]
    assert main([*dry_run, "--no-migrate"]) == 0
    assert json.loads(capsys.readouterr().out)["candidate_bytes"] == 0


def test_publisher_lock_roots_are_distinct_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import blueprint_pipeline.control_plane_release_retirement as retirement

    sources = _sources(tmp_path)
    control_plane = sources.control_plane_root.resolve()
    # On the host the deploy state root is the control-plane root: one lock.
    assert retirement.publisher_lock_roots(sources, sources.control_plane_root) == (control_plane,)
    # Two spellings of one directory (a bind mount, a case-insensitive name)
    # are one inode, and locking it twice would deadlock the deploy.
    alias = tmp_path / "state-alias"
    alias.mkdir()
    identity = retirement._directory_identity
    monkeypatch.setattr(
        retirement,
        "_directory_identity",
        lambda path: identity(control_plane if Path(path) == alias.resolve() else path),
    )
    assert retirement.publisher_lock_roots(sources, alias) == (control_plane,)
    # A root that does not exist yet keeps its own entry (and fails to lock).
    assert retirement.publisher_lock_roots(sources, tmp_path / "absent") == tuple(
        sorted([(tmp_path / "absent").resolve(), control_plane])
    )


def test_apply_moves_trees_aside_and_deletion_measures_them(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    plan = _plan(host, now=now)

    receipt = apply_release_retirement_plan(
        plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
    )

    # Apply only renames, atomically and within each managed root.
    assert receipt["renamed_count"] == 5
    for row in receipt["renamed"]:
        original, staged = Path(row["path"]), Path(row["staged_path"])
        assert row["commit"] == E and not original.exists()
        assert staged.parent == original.parent / RETIRING_DIRECTORY
        assert staged.name.startswith(original.name + "-")
    assert (host["releases"] / RETIRING_DIRECTORY).is_dir()
    # A later plan never mistakes the staging directory for a tree or a stranger.
    replanned = _plan(host, now=now)
    assert replanned["unmanaged_children"] == ["README.txt"]
    assert E not in replanned["protected_commits"] and replanned["candidates"] == []

    deletion = delete_retiring_trees(_retiring_roots(host))

    assert sorted(Path(row["path"]).name.split("-")[0] for row in deletion["deleted"]) == sorted(
        [E, E, E, f"{E}.publication.v1.json", f"{E}.publication.v1.json"]
    )
    assert deletion["deleted_bytes"] == 3 * 128 + 2 * 2 and deletion["failed"] == []
    for root in _retiring_roots(host):
        assert not (root / RETIRING_DIRECTORY).exists()
    assert (host["releases"] / A).is_dir()


def test_an_interrupted_apply_keeps_its_partial_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import blueprint_pipeline.control_plane_release_retirement as retirement

    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    plan = _plan(host, now=now)
    stage = retirement._stage_aside
    staged: list[Path] = []

    def fail_second(path: Path, token: str) -> Path:
        if staged:
            raise RuntimeError("interrupted")
        staged.append(stage(path, token))
        return staged[-1]

    monkeypatch.setattr(retirement, "_stage_aside", fail_second)
    with pytest.raises(RuntimeError) as raised:
        apply_release_retirement_plan(
            plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
        )

    partial = raised.value.release_retirement_receipt  # type: ignore[attr-defined]
    assert partial["status"] == "interrupted"
    assert [row["staged_path"] for row in partial["renamed"]] == [str(staged[0])]
    assert staged[0].exists()


def test_retired_bytes_count_only_inodes_whose_last_link_goes(tmp_path: Path) -> None:
    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    old = now - 10 * DAY
    # E's runtime hardlinks weights that A's runtime still uses (as every
    # scene-configuration runtime shares its model weights): deleting E frees
    # none of those bytes.
    kept = host["runtimes"] / "scene-configuration" / A / "weights.bin"
    kept.write_bytes(b"w" * 1000)
    retired_runtime = host["runtimes"] / "scene-configuration" / E
    os.link(kept, retired_runtime / "weights.bin")
    for path in (retired_runtime / "weights.bin", retired_runtime):
        os.utime(path, (old, old), follow_symlinks=False)

    plan = _plan(host, now=now)
    assert [row["commit"] for row in plan["candidates"]] == [E]
    assert plan["candidate_bytes"] == 3 * 128 + 2 * 2

    apply_release_retirement_plan(
        plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
    )
    deletion = delete_retiring_trees(_retiring_roots(host))

    assert deletion["deleted_bytes"] == 3 * 128 + 2 * 2
    assert deletion["shared_bytes"] == 1000
    assert kept.read_bytes() == b"w" * 1000


def test_a_full_disk_falls_back_to_deleting_the_candidate_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    import blueprint_pipeline.control_plane_release_retirement as retirement

    now = 5_000_000.0
    host = _host(tmp_path, now=now)
    plan = _plan(host, now=now)

    def disk_full(_staging: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    # Retirement exists for a full disk; not even the staging entry fits.
    monkeypatch.setattr(retirement, "_ensure_staging_directory", disk_full)
    receipt = apply_release_retirement_plan(
        plan, ack=EXECUTE_ACK, active_link=host["active"], release_root=host["releases"]
    )

    assert receipt["renamed"] == [] and receipt["skipped"] == []
    fallback = receipt["direct_delete_fallback"]
    assert {row["commit"] for row in fallback} == {E} and len(fallback) == 5
    assert sum(row["bytes"] for row in fallback) == 3 * 128 + 2 * 2
    assert not (host["releases"] / E).exists()
    for component in ("splat-render", "scene-configuration"):
        assert not (host["runtimes"] / component / E).exists()
        assert (host["runtimes"] / component / A).is_dir()
    assert not (host["releases"] / RETIRING_DIRECTORY).exists()
