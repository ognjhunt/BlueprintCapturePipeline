"""Copies of one withdrawn site that lanes since deleted may have left on this host, found by what they name.

Older jobs ran lanes the Pipeline no longer has (beta policy screening, the native G1 scene packets, the
robot team scene halves with their registry rows, packet queue and robot-free probe). Their data stays on the
host until it is deleted, and a withdrawal must still reach it. This module does that without any lane's code:
it looks at the roots those lanes wrote to (``RETIRED_LANE_ROOTS``, with the paths they used), splits each root
into entries (``unit_depth`` levels down, and one more below a queue's own folders), and binds an entry to the
site when its records name the site's scene id, a capture id or a scene intent of the site, or when its name is
the capture key the team worker filed one of the site's captures under (``capture_key``). An entry that also
names another site is unresolved and stops the apply, as a run does.

What goes: every file of a bound entry except the money records beside it. A file whose name says it is a
spend, reservation, settlement, budget, admission, ledger, teardown, avoid-list or hold record stays: those
carry amounts and ids, not capture bytes, and money is never deleted by a withdrawal. Each is named in the
plan and the receipt. A link or special file is unresolved. The s3 URIs a bound entry's records name that lie in
the artifact bucket are listed in the plan, so the deletion removes their versions with the others.

Retired lanes' own money that was still unsettled when the lane went is not waited on here: nothing settles it
any more. Reading is bounded and streamed; the root may be missing (nothing to do).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_PREFIX = "website_withdrawal_deletion_"
#: ``(holder, root, unit_depth)``: where each deleted lane kept its copies of a site's data.
RETIRED_LANE_ROOTS = (
    ("beta_policy_screening_queue", "/var/lib/blueprint/pipeline-control-plane/beta-policy-screening", 2),
    ("beta_policy_screening_work", "/mnt/blueprint-work/beta-policy-screening-work", 1),
    ("native_g1_site_registrations", "/var/lib/blueprint/pipeline-control-plane/native-g1-site-registrations", 1),
    ("team_scene_halves", "/var/lib/blueprint/task-evaluation-inputs/team-scene-halves", 1),
    ("team_scene_packet_queue", "/var/lib/blueprint/pipeline-control-plane/team-scene-packets", 2),
    ("rigid_probe_queue", "/var/lib/blueprint/pipeline-control-plane/rigid-robot-free-probes", 2),
    ("rigid_probe_work", "/mnt/blueprint-work/rigid-robot-free-probe-work", 1),
)
#: The team registry's file; its derived-profile rows are one file per capture key under ``derived_profiles.root``.
TEAM_REGISTRY = "/etc/blueprint/team-evaluation-registry.json"
_QUEUE_FOLDERS = frozenset({"pending", "processing", "processed", "holds", "status", "done", "jobs", "settled",
                            "superseded", "attempts"})
_MONEY = re.compile(r"(spend|reserv|settle|budget|admission|ledger|teardown|avoid|hold)", re.IGNORECASE)
_RECORDS = (".json", ".jsonl")
_MAX_RECORD_BYTES = 256 * 1024 * 1024
_S3_URI = re.compile(rb"s3://[A-Za-z0-9._-]+/[A-Za-z0-9._~!$&'()*+,;=:@%/-]+")


def capture_key(capture_root: Path) -> str:
    """The name the team worker filed a capture's half and registry row under (``team_scene_capture_root``)."""
    return hashlib.sha256(str(capture_root).encode()).hexdigest()[:32]


def _registry_derived_root(registry: Path) -> Path | None:
    try:
        value = json.loads(Path(registry).read_bytes())
        root = value["derived_profiles"]["root"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return Path(root) if isinstance(root, str) and Path(root).is_absolute() else None


def configured_roots(registry: Path | str = TEAM_REGISTRY) -> list[tuple[str, Path, int]]:
    roots = [(holder, Path(path), depth) for holder, path, depth in RETIRED_LANE_ROOTS]
    derived = _registry_derived_root(Path(registry))
    if derived is not None:
        roots.append(("team_registry_derived_profiles", derived, 1))
    return roots


def _entries(root: Path, depth: int, unresolved: list[dict[str, Any]]) -> list[Path]:
    """The entries to judge: the root's children, and for a queue root the children of its own folders."""
    try:
        children = sorted(root.iterdir())
    except OSError:
        unresolved.append({"path": str(root), "reason": _PREFIX + "root_unreadable"})
        return []
    entries: list[Path] = []
    for child in children:
        if child.is_symlink():
            unresolved.append({"path": str(child), "reason": _PREFIX + "unsafe_entry"})
        elif depth > 1 and child.is_dir() and child.name in _QUEUE_FOLDERS:
            entries.extend(_entries(child, depth - 1, unresolved))
        else:
            entries.append(child)
    return entries


def _walk(entry: Path) -> list[Path]:
    """Every regular file of an entry; anything else but a plain directory refuses."""
    from .website_capture_withdrawal_deletion import WithdrawalDeletionError
    info = os.lstat(entry)
    if stat.S_ISREG(info.st_mode):
        return [entry]
    if not stat.S_ISDIR(info.st_mode):
        raise WithdrawalDeletionError(_PREFIX + "unsafe_entry")
    files: list[Path] = []

    def unreadable(error: OSError) -> None:
        raise WithdrawalDeletionError(_PREFIX + "record_unreadable") from error

    for base, directories, names in os.walk(entry, onerror=unreadable):
        for name in (*directories, *names):
            path = Path(base) / name
            mode = os.lstat(path).st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise WithdrawalDeletionError(_PREFIX + "unsafe_entry")
            if stat.S_ISREG(mode):
                files.append(path)
    return sorted(files)


def _inventory_digest(files: Sequence[Path]) -> str:
    from .decision_evidence_contracts import canonical_digest
    rows = []
    for path in files:
        info = os.lstat(path)
        rows.append([str(path), info.st_size, info.st_ino, info.st_mtime_ns])
    return canonical_digest({"rows": rows})


class _Bytes:
    def __init__(self, raw: bytes):
        self.raw, self.offset = raw, 0

    def read(self, size: int) -> bytes:
        chunk = self.raw[self.offset:self.offset + size]
        self.offset += len(chunk)
        return chunk


def plan_retired_lanes(identity: Mapping[str, str], intents: Sequence[str], *, site: Path,
                       unresolved: list[dict[str, Any]], roots: Sequence[tuple[str, Path, int]] | None = None,
                       registry: Path | str = TEAM_REGISTRY, bucket: str | None = None) -> dict[str, Any]:
    """The entries of the deleted lanes' roots that belong to the site, and the money records that stay."""
    from .website_capture_withdrawal_deletion import WithdrawalDeletionError, _Scan
    captures = site / "captures"
    capture_ids = {identity["capture_id"]} | ({path.name for path in captures.iterdir() if path.is_dir()}
                                              if captures.is_dir() and not captures.is_symlink() else set())
    keys = {capture_key((captures / name).resolve()) for name in capture_ids}
    seeds = {identity["scene_id"], *capture_ids, *intents}
    vocabulary = {token.encode() for token in (*seeds, *keys)}
    section: dict[str, Any] = {"entries": [], "kept_money_records": [], "object_uris": []}
    for holder, root, depth in (configured_roots(registry) if roots is None else roots):
        root = Path(root)
        if not root.exists() and not root.is_symlink():
            continue
        if root.is_symlink() or not root.is_dir():
            unresolved.append({"path": str(root), "reason": _PREFIX + "root_unsafe"})
            continue
        for entry in _entries(root, depth, unresolved):
            scan = _Scan(vocabulary - {entry.name.encode()}, identity["request_id"])
            uris: set[str] = set()
            try:
                files = _walk(entry)
                for path in files:
                    if path.name.endswith(_RECORDS):
                        if os.lstat(path).st_size > _MAX_RECORD_BYTES:
                            raise WithdrawalDeletionError(_PREFIX + "record_unreadable")
                        data = path.read_bytes()
                        scan.feed(_Bytes(data))
                        uris.update(match.decode() for match in _S3_URI.findall(data)
                                    if bucket is not None and match.decode().startswith(f"s3://{bucket}/"))
            except (WithdrawalDeletionError, OSError) as error:
                unresolved.append({"path": str(entry), "reason": str(error) if isinstance(error, WithdrawalDeletionError)
                                   else _PREFIX + "record_unreadable"})
                continue
            if not (entry.name in keys or entry.name in seeds or scan.named):
                continue
            if scan.other_sites:
                unresolved.append({"path": str(entry), "reason": _PREFIX + "run_names_another_site"})
                continue
            money = [path for path in files if _MONEY.search(path.name)]
            section["entries"].append({
                "holder": holder, "root": str(root), "path": str(entry),
                "files": [str(path) for path in files if path not in money],
                "inventory_digest": _inventory_digest(files)})
            section["kept_money_records"].extend(str(path) for path in money)
            section["object_uris"].extend(sorted(uris))
    section["object_uris"] = sorted(set(section["object_uris"]))
    return section


def apply_retired_lanes(section: Mapping[str, Any]) -> dict[str, Any]:
    """Delete the planned files (never the money records), each entry only if it is exactly as planned."""
    from .website_capture_withdrawal_deletion import WithdrawalDeletionError
    deleted: list[str] = []
    for row in section["entries"]:
        entry = Path(row["path"])
        if not os.path.lexists(entry):
            continue
        current = _walk(entry)
        if _inventory_digest(current) != row["inventory_digest"]:
            raise WithdrawalDeletionError(_PREFIX + "run_changed")
        for name in row["files"]:
            Path(name).unlink(missing_ok=True)
            deleted.append(name)
        # Empty folders go; a folder that still holds a money record stays with it.
        for base, directories, _ in os.walk(entry, topdown=False):
            for directory in directories:
                try:
                    os.rmdir(Path(base) / directory)
                except OSError:
                    pass
        try:
            os.rmdir(entry)
        except OSError:
            pass
    return {"files": deleted}


def remaining(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if section.get("kept_money_records"):
        rows.append({"holder": "retired_lane_money_records", "paths": sorted(section["kept_money_records"]),
                     "reason": "kept: spend, reservation, settlement, budget, admission, ledger, teardown and hold "
                               "records carry amounts and ids, not capture bytes, and money is never deleted"})
    return rows


def incomplete(section: Mapping[str, Any]) -> list[dict[str, Any]]:
    return []
