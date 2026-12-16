"""Conservative reclamation for control-plane content and scratch, on a timer.

One tick (``run_storage_gc``) runs two phases. Every phase plans before it
mutates, and a tick applies nothing unless it runs with ``--apply`` and its
typed acknowledgement:

* **Content-store blobs**: only direct children of an explicitly supplied
  ``sha256`` directory are ever eligible.  A blob is reclaimable when its name
  is its SHA-256 digest, it is an ordinary non-symlink file, its link count is
  exactly one, its bytes still match its name, and it is older than the grace
  period.
* **Scratch directories** (``scratch`` class) idle longer than their window
  are reaped by age alone: nothing references them.

The queue, pin, evidence-offload, scene-workspace and replay-cache phases went
with the launch lanes (2026-12-16). What those lanes left on disk is reclaimed
only on the owner's approval (``owner_approved_deletion``), never here.

Each phase runs isolated: an exception is recorded under its report key and the
remaining phases still run. Evidence-hot roots, release worktrees, and runtime
trees are never candidates here; release trees are retired by the deploy that
supersedes them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .control_plane_storage_roots import DEFAULT_MINIMUM_AGE_SECONDS, require_storage_class
from .decision_evidence_contracts import canonical_digest


SCHEMA_VERSION = "control_plane_storage_gc.v1"
EXECUTE_ACK = "reap-unreferenced-content"
RUN_SCHEMA_VERSION = "control_plane_storage_gc_run.v1"
RUN_ACK = "reclaim-control-plane-storage"
CONTENT_STORE_ROOTS_ENV = "BLUEPRINT_CONTROL_PLANE_GC_CONTENT_STORE_ROOTS"
SCRATCH_ROOTS_ENV = "BLUEPRINT_CONTROL_PLANE_GC_SCRATCH_ROOTS"
SCRATCH_MINIMUM_AGE_ENV = "BLUEPRINT_CONTROL_PLANE_GC_SCRATCH_MINIMUM_AGE_SECONDS"
# Scratch: diagnostics and engineering trees nothing references.  Reaped by
# idle age alone; three days keeps any investigation's window open.
SCRATCH_SCHEMA_VERSION = "control_plane_scratch_manifest.v1"
SCRATCH_RECEIPT_SCHEMA_VERSION = "control_plane_scratch_receipt.v1"
SCRATCH_ACK = "reap-idle-scratch"
DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS = 72 * 60 * 60
REPORT_ROOT_ENV = "BLUEPRINT_CONTROL_PLANE_GC_REPORT_ROOT"
_DIGEST_NAME = re.compile(r"[0-9a-f]{64}\Z")


class ControlPlaneStorageGCError(RuntimeError):
    """A storage root or requested mutation was unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_gc_manifest(
    *,
    content_store_roots: Sequence[str | Path],
    minimum_age_seconds: int = DEFAULT_MINIMUM_AGE_SECONDS,
    now: Callable[[], float] = time.time,
) -> dict[str, Any]:
    if (
        not content_store_roots
        or not isinstance(minimum_age_seconds, int)
        or isinstance(minimum_age_seconds, bool)
        or minimum_age_seconds < 0
    ):
        raise ControlPlaneStorageGCError("control_plane_storage_gc_input_invalid")
    roots: list[Path] = []
    candidates: list[dict[str, Any]] = []
    retained: dict[str, int] = {
        "linked": 0,
        "young": 0,
        "unsafe_or_unverified": 0,
    }
    observed_at = now()
    for raw_root in content_store_roots:
        raw = Path(raw_root).expanduser()
        if raw.is_symlink():
            raise ControlPlaneStorageGCError(
                "control_plane_storage_gc_root_unsafe"
            )
        root = raw.resolve(strict=True)
        if not root.is_dir() or root.name != "sha256" or root in roots:
            raise ControlPlaneStorageGCError(
                "control_plane_storage_gc_root_unsafe"
            )
        roots.append(root)
        for path in sorted(root.iterdir()):
            try:
                stat = path.lstat()
            except OSError:
                retained["unsafe_or_unverified"] += 1
                continue
            if (
                path.is_symlink()
                or not path.is_file()
                or _DIGEST_NAME.fullmatch(path.name) is None
            ):
                retained["unsafe_or_unverified"] += 1
                continue
            if stat.st_nlink != 1:
                retained["linked"] += 1
                continue
            age = max(0.0, observed_at - stat.st_mtime)
            if age < minimum_age_seconds:
                retained["young"] += 1
                continue
            if _sha256(path) != path.name:
                retained["unsafe_or_unverified"] += 1
                continue
            candidates.append(
                {
                    "root": str(root),
                    "digest": "sha256:" + path.name,
                    "size_bytes": stat.st_size,
                    "age_seconds": int(age),
                    "observed_link_count": stat.st_nlink,
                }
            )
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "dry_run",
        "minimum_age_seconds": minimum_age_seconds,
        "root_count": len(roots),
        "candidate_count": len(candidates),
        "candidate_bytes": sum(row["size_bytes"] for row in candidates),
        "candidates": candidates,
        "retained_counts": retained,
        "evidence_roots_scanned": False,
        "release_or_worktree_roots_scanned": False,
        "manifest_digest": "",
    }
    manifest["manifest_digest"] = canonical_digest(
        manifest, digest_field="manifest_digest"
    )
    return manifest


def apply_gc_manifest(
    manifest: dict[str, Any], *, ack: str
) -> dict[str, Any]:
    if (
        ack != EXECUTE_ACK
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("manifest_digest")
        != canonical_digest(manifest, digest_field="manifest_digest")
    ):
        raise ControlPlaneStorageGCError(
            "control_plane_storage_gc_apply_not_authorized"
        )
    removed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in manifest.get("candidates") or []:
        root = Path(str(row.get("root") or ""))
        digest = str(row.get("digest") or "").removeprefix("sha256:")
        path = root / digest
        try:
            stat = path.lstat()
            safe = (
                root.name == "sha256"
                and path.parent == root
                and _DIGEST_NAME.fullmatch(path.name) is not None
                and not path.is_symlink()
                and path.is_file()
                and stat.st_nlink == 1
                and stat.st_size == row.get("size_bytes")
                and _sha256(path) == digest
            )
            if not safe:
                raise OSError("candidate changed after dry run")
            path.unlink()
            removed_size = stat.st_size
        except OSError:
            skipped.append(
                {"digest": "sha256:" + digest, "reason": "candidate_changed"}
            )
        else:
            removed.append(
                {"digest": "sha256:" + digest, "size_bytes": removed_size}
            )
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "applied",
        "source_manifest_digest": manifest["manifest_digest"],
        "candidate_count": manifest["candidate_count"],
        "candidate_bytes": manifest["candidate_bytes"],
        "removed_count": len(removed),
        "removed_bytes": sum(row["size_bytes"] for row in removed),
        "removed": removed,
        "skipped": skipped,
        "evidence_removed": False,
        "release_or_worktree_removed": False,
        "result_digest": "",
    }
    result["result_digest"] = canonical_digest(
        result, digest_field="result_digest"
    )
    return result


def _tree_census(directory: Path) -> tuple[float, int, int]:
    """The newest mtime, the bytes and the number of files under ``directory``, never through a link."""

    latest = directory.lstat().st_mtime
    size = count = 0
    for root, directories, files in os.walk(directory):
        directories[:] = [name for name in directories if not (Path(root) / name).is_symlink()]
        for name in files:
            try:
                metadata = (Path(root) / name).lstat()
            except OSError:
                continue
            latest = max(latest, metadata.st_mtime)
            size += metadata.st_size
            count += 1
    return latest, size, count


def _tree_snapshot(directory: Path) -> tuple[float, int]:
    latest, size, _files = _tree_census(directory)
    return latest, size








def _existing(paths: Sequence[str | Path]) -> tuple[list[Path], list[str]]:
    present: list[Path] = []
    absent: list[str] = []
    for raw in paths:
        path = Path(raw).expanduser()
        (present if path.is_dir() else absent).append(path if path.is_dir() else str(path))
    return present, absent








def _make_writable_and_retry(function: Any, target: str, _error: Any) -> None:
    os.chmod(target, 0o700 if os.path.isdir(target) else 0o600)
    function(target)


def build_scratch_manifest(
    *,
    scratch_roots: Sequence[str | Path],
    minimum_age_seconds: int = DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS,
    now: Callable[[], float] = time.time,
    classifier: Callable[..., Any] = require_storage_class,
) -> dict[str, Any]:
    """List idle children of scratch roots, without mutating anything.

    Scratch holds diagnostics and engineering trees that no queue, pin, or
    receipt references, so a child idle longer than the window is reaped by
    age alone.  Anything touched since is kept.
    """

    if (
        not isinstance(minimum_age_seconds, int)
        or isinstance(minimum_age_seconds, bool)
        or minimum_age_seconds < 0
    ):
        raise ControlPlaneStorageGCError("control_plane_storage_gc_scratch_window_invalid")
    observed_at = float(now())
    candidates: list[dict[str, Any]] = []
    retained = {"recent": 0, "unsafe": 0}
    roots: list[str] = []
    for raw_root in scratch_roots:
        root = Path(raw_root).expanduser()
        classifier(str(root), expected="scratch", code="control_plane_storage_gc_scratch_root_class")
        if root.is_symlink() or not root.is_dir():
            continue
        roots.append(str(root))
        for child in sorted(root.iterdir()):
            if child.name.startswith("."):
                continue
            if child.is_symlink():
                retained["unsafe"] += 1
                continue
            try:
                if child.is_dir():
                    latest, size = _tree_snapshot(child)
                    kind = "directory"
                else:
                    metadata = child.lstat()
                    latest, size, kind = metadata.st_mtime, metadata.st_size, "file"
            except OSError:
                retained["unsafe"] += 1
                continue
            idle_seconds = observed_at - latest
            if idle_seconds < minimum_age_seconds:
                retained["recent"] += 1
                continue
            candidates.append(
                {
                    "root": str(root),
                    "name": child.name,
                    "kind": kind,
                    "size_bytes": size,
                    "idle_seconds": int(idle_seconds),
                }
            )
    manifest: dict[str, Any] = {
        "schema_version": SCRATCH_SCHEMA_VERSION,
        "status": "dry_run",
        "minimum_age_seconds": minimum_age_seconds,
        "observed_at_epoch": observed_at,
        "roots": roots,
        "candidate_count": len(candidates),
        "candidate_bytes": sum(row["size_bytes"] for row in candidates),
        "candidates": candidates,
        "retained_counts": retained,
        "manifest_digest": "",
    }
    manifest["manifest_digest"] = canonical_digest(manifest, digest_field="manifest_digest")
    return manifest


def apply_scratch_manifest(
    manifest: Mapping[str, Any], *, ack: str, now: Callable[[], float] = time.time
) -> dict[str, Any]:
    """Remove every scratch candidate that is still idle; keep anything touched since."""

    if (
        ack != SCRATCH_ACK
        or manifest.get("schema_version") != SCRATCH_SCHEMA_VERSION
        or manifest.get("manifest_digest")
        != canonical_digest(dict(manifest), digest_field="manifest_digest")
    ):
        raise ControlPlaneStorageGCError("control_plane_storage_gc_scratch_apply_not_authorized")
    minimum_age = int(manifest.get("minimum_age_seconds") or 0)
    removed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in manifest.get("candidates") or []:
        root = Path(str(row.get("root") or ""))
        name = str(row.get("name") or "")
        path = root / name
        kind = row.get("kind")
        if (
            not name
            or "/" in name
            or name.startswith(".")
            or path.is_symlink()
            or (kind == "directory") != path.is_dir()
            or (kind == "file") != path.is_file()
        ):
            skipped.append({"name": name, "reason": "candidate_changed"})
            continue
        try:
            latest = _tree_snapshot(path)[0] if kind == "directory" else path.lstat().st_mtime
            if float(now()) - latest < minimum_age:
                skipped.append({"name": name, "reason": "candidate_changed"})
                continue
            if kind == "directory":
                shutil.rmtree(path, onerror=_make_writable_and_retry)
            else:
                path.unlink()
            if os.path.lexists(path):
                raise OSError("scratch_remove_incomplete")
        except OSError as exc:
            skipped.append({"name": name, "reason": f"remove_failed:{type(exc).__name__}"})
            continue
        removed.append({"name": name, "root": str(root), "kind": kind, "size_bytes": row.get("size_bytes")})
    result: dict[str, Any] = {
        "schema_version": SCRATCH_RECEIPT_SCHEMA_VERSION,
        "status": "applied",
        "source_manifest_digest": manifest["manifest_digest"],
        "candidate_count": manifest["candidate_count"],
        "candidate_bytes": manifest["candidate_bytes"],
        "removed_count": len(removed),
        "removed_bytes": sum(int(row.get("size_bytes") or 0) for row in removed),
        "removed": removed,
        "skipped": skipped,
        "evidence_removed": False,
        "result_digest": "",
    }
    result["result_digest"] = canonical_digest(result, digest_field="result_digest")
    return result


















def _isolated(report: dict[str, Any], key: str, phase: Callable[[], Any]) -> None:
    try:
        report[key] = phase()
    except Exception as exc:  # noqa: BLE001 - one phase never stops the others
        report.setdefault("phase_errors", {})[key] = type(exc).__name__


def run_storage_gc(
    *,
    content_store_roots: Sequence[str | Path] = (),
    scratch_roots: Sequence[str | Path] = (),
    apply: bool = False,
    ack: str = "",
    content_minimum_age_seconds: int = DEFAULT_MINIMUM_AGE_SECONDS,
    scratch_minimum_age_seconds: int = DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS,
    now: Callable[[], float] = time.time,
    classifier: Callable[..., Any] = require_storage_class,
) -> dict[str, Any]:
    """One timer tick: content-store blobs, then scratch directories. Every phase is isolated."""

    if apply and ack != RUN_ACK:
        raise ControlPlaneStorageGCError("control_plane_storage_gc_apply_not_authorized")
    observed_at = float(now())

    def clock() -> float:
        return observed_at  # one observation per tick

    report: dict[str, Any] = {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": "applied" if apply else "dry_run",
        "observed_at_epoch": observed_at,
        "apply": apply,
        "skipped_roots": [],
    }
    content_present, absent = _existing(content_store_roots)
    report["skipped_roots"].extend(absent)
    if content_present:
        def content_phase() -> Any:
            blobs = build_gc_manifest(
                content_store_roots=content_present,
                minimum_age_seconds=content_minimum_age_seconds,
                now=clock,
            )
            return apply_gc_manifest(blobs, ack=EXECUTE_ACK) if apply else blobs

        _isolated(report, "content_store", content_phase)
    scratch_present, absent = _existing(scratch_roots)
    report["skipped_roots"].extend(absent)
    if scratch_present:
        def scratch_phase() -> Any:
            scratch = build_scratch_manifest(
                scratch_roots=scratch_present,
                minimum_age_seconds=scratch_minimum_age_seconds,
                now=clock,
                classifier=classifier,
            )
            return apply_scratch_manifest(scratch, ack=SCRATCH_ACK, now=clock) if apply else scratch

        _isolated(report, "scratch_directories", scratch_phase)
    report["report_digest"] = canonical_digest(report, digest_field="report_digest")
    return report


def _split_env(name: str) -> list[str]:
    return [item for item in str(os.getenv(name) or "").split(":") if item]


def _env_int(name: str, default: int | None) -> int | None:
    raw = str(os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ControlPlaneStorageGCError(
            f"control_plane_storage_gc_environment_int_invalid:{name}"
        ) from exc


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    # The door runs without root privileges. Repair directories created by older
    # ticks under the service's 0077 umask before publishing the secret-free report.
    parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            os.fchmod(parent_fd, 0o755)
        except PermissionError:
            # The root unit has CAP_CHOWN but not CAP_FOWNER, so take ownership before chmod.
            os.fchown(parent_fd, os.geteuid(), -1)
            os.fchmod(parent_fd, 0o755)
        temporary = f".gc-report-{secrets.token_hex(12)}"
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=parent_fd,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fchmod(stream.fileno(), 0o644)
            os.replace(temporary, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
        published_parent = os.stat(path.parent, follow_symlinks=False)
        bound_parent = os.fstat(parent_fd)
        if (published_parent.st_dev, published_parent.st_ino) != (bound_parent.st_dev, bound_parent.st_ino):
            raise ControlPlaneStorageGCError("storage_gc_report_directory_retargeted")
    finally:
        os.close(parent_fd)


def _run_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="control_plane_storage_gc run")
    parser.add_argument("--content-store-root", action="append", default=None)
    parser.add_argument("--scratch-root", action="append", default=None)
    parser.add_argument(
        "--scratch-minimum-age-seconds",
        type=int,
        default=_env_int(SCRATCH_MINIMUM_AGE_ENV, DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS),
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--ack", default="")
    parser.add_argument("--report-out", default=None)
    args = parser.parse_args(argv)
    report = run_storage_gc(
        content_store_roots=args.content_store_root or _split_env(CONTENT_STORE_ROOTS_ENV),
        scratch_roots=args.scratch_root or _split_env(SCRATCH_ROOTS_ENV),
        apply=args.apply,
        ack=args.ack,
        scratch_minimum_age_seconds=args.scratch_minimum_age_seconds,
    )
    if args.report_out:
        _write_report(Path(args.report_out).expanduser(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    # The whole report is written first; a failed phase still fails the unit so it is seen.
    return 1 if report.get("phase_errors") else 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "run":
        return _run_main(arguments[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content-store-root", action="append", required=True)
    parser.add_argument(
        "--minimum-age-seconds",
        type=int,
        default=DEFAULT_MINIMUM_AGE_SECONDS,
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--ack", default="")
    args = parser.parse_args(argv)
    manifest = build_gc_manifest(
        content_store_roots=args.content_store_root,
        minimum_age_seconds=args.minimum_age_seconds,
    )
    result = (
        apply_gc_manifest(manifest, ack=args.ack) if args.apply else manifest
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


__all__ = [
    "ControlPlaneStorageGCError",
    "EXECUTE_ACK",
    "RUN_ACK",
    "SCHEMA_VERSION",
    "SCRATCH_ACK",
    "apply_gc_manifest",
    "apply_scratch_manifest",
    "build_gc_manifest",
    "build_scratch_manifest",
    "main",
    "run_storage_gc",
]


if __name__ == "__main__":
    raise SystemExit(main())
