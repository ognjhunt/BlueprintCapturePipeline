# Covers: src/blueprint_pipeline/control_plane_storage_gc.py
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from blueprint_pipeline import control_plane_storage_gc as gc_module
from blueprint_pipeline.control_plane_storage_gc import (
    ControlPlaneStorageGCError,
    EXECUTE_ACK,
    RUN_ACK,
    apply_gc_manifest,
    build_gc_manifest,
    run_storage_gc,
)


@pytest.fixture(autouse=True)
def isolated_disk_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_DISK_RESERVATION_ROOT", str(tmp_path / "disk-reservations"))


def _blob(root, payload: bytes):
    digest = hashlib.sha256(payload).hexdigest()
    path = root / digest
    path.write_bytes(payload)
    os.utime(path, (10, 10))
    return path












def test_gc_only_selects_old_unreferenced_verified_blobs(tmp_path) -> None:
    root = tmp_path / "sha256"
    root.mkdir()
    unreferenced = _blob(root, b"unreferenced")
    linked = _blob(root, b"linked")
    os.link(linked, tmp_path / "projection")
    young = _blob(root, b"young")
    os.utime(young, (95, 95))
    corrupt = root / ("f" * 64)
    corrupt.write_bytes(b"wrong digest")
    os.utime(corrupt, (10, 10))

    manifest = build_gc_manifest(
        content_store_roots=[root],
        minimum_age_seconds=20,
        now=lambda: 100,
    )

    assert manifest["candidate_count"] == 1
    assert manifest["candidate_bytes"] == len(b"unreferenced")
    assert manifest["candidates"][0]["digest"].endswith(unreferenced.name)
    assert manifest["retained_counts"] == {
        "linked": 1,
        "young": 1,
        "unsafe_or_unverified": 1,
    }
    assert manifest["evidence_roots_scanned"] is False


def test_gc_apply_requires_ack_and_rechecks_link_count(tmp_path) -> None:
    root = tmp_path / "sha256"
    root.mkdir()
    candidate = _blob(root, b"candidate")
    manifest = build_gc_manifest(
        content_store_roots=[root], minimum_age_seconds=0, now=lambda: 100
    )
    with pytest.raises(
        ControlPlaneStorageGCError,
        match="control_plane_storage_gc_apply_not_authorized",
    ):
        apply_gc_manifest(manifest, ack="wrong")

    os.link(candidate, tmp_path / "late-projection")
    changed = apply_gc_manifest(manifest, ack=EXECUTE_ACK)
    assert changed["candidate_count"] == manifest["candidate_count"]
    assert changed["candidate_bytes"] == manifest["candidate_bytes"]
    assert changed["removed_count"] == 0
    assert changed["skipped"] == [
        {"digest": "sha256:" + candidate.name, "reason": "candidate_changed"}
    ]
    assert candidate.exists()


def test_gc_apply_removes_only_manifest_candidates(tmp_path) -> None:
    root = tmp_path / "sha256"
    root.mkdir()
    candidate = _blob(root, b"candidate")
    manifest = build_gc_manifest(
        content_store_roots=[root], minimum_age_seconds=0, now=lambda: 100
    )

    result = apply_gc_manifest(manifest, ack=EXECUTE_ACK)

    assert result["removed_count"] == 1
    assert result["removed_bytes"] == len(b"candidate")
    assert result["evidence_removed"] is False
    assert not candidate.exists()


def test_gc_rejects_non_sha256_or_symlink_roots(tmp_path) -> None:
    unsafe = tmp_path / "evidence"
    unsafe.mkdir()
    with pytest.raises(
        ControlPlaneStorageGCError,
        match="control_plane_storage_gc_root_unsafe",
    ):
        build_gc_manifest(content_store_roots=[unsafe])

    safe = tmp_path / "safe" / "sha256"
    safe.mkdir(parents=True)
    alias = tmp_path / "sha256"
    alias.symlink_to(safe, target_is_directory=True)
    with pytest.raises(
        ControlPlaneStorageGCError,
        match="control_plane_storage_gc_root_unsafe",
    ):
        build_gc_manifest(content_store_roots=[alias])



def _noclass(*_args, **_kwargs) -> None:
    return None






















RUNNING_COMMIT = "a" * 40
STALE_COMMIT = "b" * 40


def test_latest_gc_report_is_readable_by_the_operator_door_after_each_tick(tmp_path) -> None:
    report_dir = tmp_path / "storage-gc"
    report_dir.mkdir(mode=0o700)
    path = report_dir / "latest.json"

    for status in ("dry_run", "applied"):
        gc_module._write_report(path, {"status": status})
        assert report_dir.stat().st_mode & 0o777 == 0o755
        assert path.stat().st_mode & 0o777 == 0o644
        assert json.loads(path.read_text(encoding="utf-8")) == {"status": status}


def test_report_reclaims_a_directory_owned_by_the_previous_service_user(tmp_path, monkeypatch) -> None:
    path = tmp_path / "storage-gc" / "latest.json"
    path.parent.mkdir(mode=0o700)
    original_fchmod = os.fchmod
    calls: list[tuple[int, int]] = []

    def previous_owner_blocks_chmod(fd: int, mode: int) -> None:
        if not calls:
            raise PermissionError("old service user owns report directory")
        original_fchmod(fd, mode)

    def change_owner(fd: int, uid: int, gid: int) -> None:
        calls.append((uid, gid))

    monkeypatch.setattr(os, "fchmod", previous_owner_blocks_chmod)
    monkeypatch.setattr(os, "fchown", change_owner)
    gc_module._write_report(path, {"status": "dry_run"})

    assert calls == [(os.geteuid(), -1)]
    assert path.parent.stat().st_mode & 0o777 == 0o755
    assert path.stat().st_mode & 0o777 == 0o644


def test_report_publication_stays_bound_to_checked_directory(tmp_path, monkeypatch) -> None:
    report_dir = tmp_path / "storage-gc"
    report_dir.mkdir()
    moved_dir = tmp_path / "moved-storage-gc"
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_report = other_dir / "latest.json"
    other_report.write_text('and keep this report', encoding="utf-8")
    original_fchmod = os.fchmod
    retargeted = False

    def retarget_after_directory_check(fd: int, mode: int) -> None:
        nonlocal retargeted
        original_fchmod(fd, mode)
        if stat.S_ISDIR(os.fstat(fd).st_mode) and not retargeted:
            report_dir.rename(moved_dir)
            report_dir.symlink_to(other_dir, target_is_directory=True)
            retargeted = True

    monkeypatch.setattr(os, "fchmod", retarget_after_directory_check)
    with pytest.raises(ControlPlaneStorageGCError, match="storage_gc_report_directory_retargeted"):
        gc_module._write_report(report_dir / "latest.json", {"status": "dry_run"})

    assert retargeted
    assert other_report.read_text(encoding="utf-8") == 'and keep this report'
    assert json.loads((moved_dir / "latest.json").read_text(encoding="utf-8")) == {
        "status": "dry_run"
    }










def _scratch(root: Path, name: str, *, age: float, now: float, directory: bool = True) -> Path:
    path = root / name
    if directory:
        (path / "sub").mkdir(parents=True)
        (path / "sub" / "probe.bin").write_bytes(b"x" * 64)
    else:
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"y" * 32)
    stamp = now - age
    for item in [path, *(path.rglob("*") if directory else [])]:
        os.utime(item, (stamp, stamp))
    return path


def test_scratch_is_reaped_by_idle_age_alone_and_touched_trees_survive(tmp_path) -> None:
    root = tmp_path / "engineering"
    now = 5_000_000.0
    idle = _scratch(root, "old-probe", age=4 * 86400, now=now)
    recent = _scratch(root, "fresh-probe", age=3600, now=now)
    idle_file = _scratch(root, "old.log", age=4 * 86400, now=now, directory=False)

    manifest = gc_module.build_scratch_manifest(
        scratch_roots=[root], minimum_age_seconds=3 * 86400, now=lambda: now, classifier=_noclass
    )

    assert sorted(row["name"] for row in manifest["candidates"]) == ["old-probe", "old.log"]
    assert manifest["retained_counts"] == {"recent": 1, "unsafe": 0}
    (idle / "sub" / "probe.bin").write_bytes(b"still in use")
    with pytest.raises(ControlPlaneStorageGCError, match="scratch_apply_not_authorized"):
        gc_module.apply_scratch_manifest(manifest, ack="wrong")
    receipt = gc_module.apply_scratch_manifest(manifest, ack=gc_module.SCRATCH_ACK, now=lambda: now)
    assert receipt["candidate_count"] == manifest["candidate_count"]
    assert receipt["candidate_bytes"] == manifest["candidate_bytes"]
    assert [row["name"] for row in receipt["removed"]] == ["old.log"]
    assert receipt["skipped"] == [{"name": "old-probe", "reason": "candidate_changed"}]
    assert idle.exists() and recent.exists() and not idle_file.exists()
    with pytest.raises(ControlPlaneStorageGCError, match="scratch_window_invalid"):
        gc_module.build_scratch_manifest(scratch_roots=[root], minimum_age_seconds=-1, classifier=_noclass)
































# --- scene workspace retirement ---------------------------------------------------------------------






































def test_a_tick_runs_both_phases_dry_by_default_and_applies_only_with_its_acknowledgement(tmp_path) -> None:
    store_root = tmp_path / "content" / "sha256"
    store_root.mkdir(parents=True)
    old_blob = _blob(store_root, b"an old unreferenced blob")
    scratch = tmp_path / "scratch"
    now = 5_000_000.0
    old = _scratch(scratch, "old-probe", age=4 * 86400, now=now)

    def run(**kwargs):
        return run_storage_gc(content_store_roots=[store_root, tmp_path / "absent"], scratch_roots=[scratch],
                              now=lambda: now, classifier=_noclass, **kwargs)

    dry = run()
    assert dry["status"] == "dry_run" and dry["skipped_roots"] == [str(tmp_path / "absent")]
    assert old_blob.exists() and old.exists()
    with pytest.raises(ControlPlaneStorageGCError, match="apply_not_authorized"):
        run(apply=True, ack="wrong")
    assert old_blob.exists() and old.exists()
    applied = run(apply=True, ack=RUN_ACK)
    assert applied["status"] == "applied" and "phase_errors" not in applied
    assert not old.exists() and not old_blob.exists()
    assert applied["report_digest"].startswith("sha256:")


def test_a_failing_phase_never_stops_the_other(tmp_path, monkeypatch) -> None:
    scratch = tmp_path / "scratch"
    now = 5_000_000.0
    _scratch(scratch, "old-probe", age=4 * 86400, now=now)
    store_root = tmp_path / "content" / "sha256"
    store_root.mkdir(parents=True)

    def broken(**_kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(gc_module, "build_gc_manifest", broken)
    report = run_storage_gc(content_store_roots=[store_root], scratch_roots=[scratch], now=lambda: now,
                            classifier=_noclass)
    assert report["phase_errors"] == {"content_store": "RuntimeError"}
    assert [row["name"] for row in report["scratch_directories"]["candidates"]] == ["old-probe"]
