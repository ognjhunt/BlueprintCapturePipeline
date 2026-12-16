"""Secret-free projection of the existing root-owned production preflight.

No environments, paths from jobs, command lines, remote responses or customer
content enter this projection. The private report is retained with mode 0600.
This module does not run a preflight or grant filesystem/runtime authority.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pwd
import re
import stat
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "task_evaluation_production_chain_preflight_summary.v1"
MAX_SUMMARY_BYTES = 128 * 1024
_SHA = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_UNIT = re.compile(r"blueprint-[a-z0-9-]{1,100}\.(?:service|timer|path)")
_PUBLIC_UNITS = frozenset(
    "blueprint-" + name + ".service" for name in (
        "pipeline-intake", "pubsub-handoff-listener", "website-tick", "gpu-spend-guard",
        "provider-billing-reconciler", "control-plane-storage-gc",
    )
)
# Only code-owned enum values are published. Unrecognized codes remain in the
# private report and have a generic operational next action in this projection.
_CODES = frozenset("""
active_release_link_unresolvable active_release_name_not_commit closure_reads_home_under_protect_home
configured_file_missing configured_file_unreadable_by_service disk_admission_configuration_invalid
disk_admission_projection disk_reservations_unreadable disk_usage_unreadable entry_module_import_failed
entry_module_unrecognised environment_file_missing git_safe_directory_names_other_release
input_installed_under_other_release_prefix intake_health_route_not_ok intake_health_route_unreachable
path_bound_to_other_release release_worktree_head_unreadable release_worktree_identity_drift
root_resolver_failed root_resolver_unset root_resolves_under_protected_home sandbox_probe_failed
service_account_missing ssh_identity_permissions_refused_by_ssh unit_execution_hold_present
unit_intentionally_held unit_failed_state unit_not_found unit_not_loaded unit_trigger_inactive
unit_trigger_not_required unit_required_failed unit_successful_oneshot path_read_only
path_permission_denied path_error path_writable_unlink_failed path_unreadable path_dangling_symlink
path_stat_failed
""".split())


class PreflightSummaryError(ValueError):
    """A sanitized reason; never includes report bytes or filesystem content."""


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _action(code: str) -> tuple[str, str, str]:
    if "held" in code or "hold" in code:
        return "intentional_hold", "task_owner", "await_existing_owner_release"
    if "path" in code or "root" in code or "file" in code:
        return "filesystem", "operator", "inspect_selected_route_access_contract"
    if "trigger" in code or "unit" in code:
        return "service", "operator", "inspect_required_trigger_or_invocation"
    if "source" in code or "release" in code or "digest" in code:
        return "identity", "operator", "reconcile_exact_release_and_source_binding"
    if "credit" in code or "spend" in code or "disk" in code:
        return "capacity", "operator", "inspect_existing_capacity_or_funding_state"
    return "diagnostic", "operator", "inspect_retained_preflight_cause"


def build_safe_summary(report: Mapping[str, Any], *, raw_report_bytes: bytes) -> dict[str, Any]:
    if not isinstance(report, Mapping) or report.get("schema_version") != "task_evaluation_production_chain_preflight.v1":
        raise PreflightSummaryError("preflight_report_schema_invalid")
    if not _SHA.fullmatch(str(report.get("active_sha") or "")):
        raise PreflightSummaryError("preflight_report_release_invalid")
    timestamp = report.get("generated_at")
    try:
        observed = dt.datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except (ValueError, TypeError):
        raise PreflightSummaryError("preflight_report_timestamp_invalid") from None
    try:
        decoded = json.loads(raw_report_bytes)
        # JSON has no tuples: the chain's (path, ignore_errors) pairs come back
        # as lists, so compare both sides as the JSON they serialize to.
        same_document = json.dumps(decoded, sort_keys=True) == json.dumps(report, sort_keys=True)
    except (ValueError, TypeError, UnicodeError):
        raise PreflightSummaryError("preflight_report_bytes_invalid") from None
    if not same_document:
        raise PreflightSummaryError("preflight_report_bytes_mismatch")
    units = report.get("units")
    if not isinstance(units, Mapping) or len(units) > 128 or not isinstance(report.get("host_findings"), list):
        raise PreflightSummaryError("preflight_report_shape_invalid")
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    counts = {key: 0 for key in ("blocker", "warning", "info")}

    def add(scope: str, row: Any) -> None:
        if not isinstance(row, Mapping) or row.get("severity") not in counts:
            raise PreflightSummaryError("preflight_finding_shape_invalid")
        severity = row["severity"]
        raw_code = row.get("code")
        code = raw_code if isinstance(raw_code, str) and raw_code in _CODES else "unclassified_finding"
        counts[severity] += 1
        category, owner, action = _action(code)
        group = grouped.setdefault((severity, code), {
            "severity": severity, "code": code, "count": 0, "units": [],
            "category": category, "owner": owner, "next_action": action,
        })
        group["count"] += 1
        if scope not in group["units"]:
            group["units"].append(scope)

    for row in report["host_findings"]:
        add("host", row)
    config_digests = {}
    unknown_units = 0
    for name, unit in units.items():
        if not isinstance(unit, Mapping) or not isinstance(unit.get("findings"), list):
            raise PreflightSummaryError("preflight_unit_shape_invalid")
        # No arbitrary unit names or per-job identifiers are exposed.
        scope = name if isinstance(name, str) and name in _PUBLIC_UNITS else "unrecognized_unit"
        for row in unit["findings"]:
            add(scope, row)
        digest = str(unit.get("configuration_sha256") or "")
        if _DIGEST.fullmatch(digest):
            config_digests[scope] = digest
        coverage = unit.get("coverage")
        if not isinstance(coverage, Mapping) or coverage.get("status") != "selected_route_contract":
            unknown_units += 1
    route = report.get("lane") if report.get("lane") in {"diagnostic", "beta_rigid"} else "unknown"
    result = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": timestamp,
        "observed_at_epoch": observed,
        "active_sha": report["active_sha"],
        "report_sha256": hashlib.sha256(raw_report_bytes).hexdigest(),
        "configuration_sha256": hashlib.sha256(_json_bytes(config_digests)).hexdigest(),
        "lane": route,
        "coverage": {"status": "selected_route_contract" if route == "beta_rigid" and not unknown_units else "unknown_or_partial",
                     "unit_count": len(units), "unknown_units": unknown_units},
        "counts": counts,
        "findings": sorted(grouped.values(), key=lambda row: (row["severity"], row["code"])),
        "proof_boundary": "selected_route_plumbing_only",
    }
    result["summary_sha256"] = hashlib.sha256(_json_bytes(result)).hexdigest()
    if len(_json_bytes(result)) > MAX_SUMMARY_BYTES:
        raise PreflightSummaryError("preflight_summary_too_large")
    return result


def _check_directory_links(directories: list[tuple[int | None, str, int]]) -> None:
    for parent_fd, name, child_fd in directories[1:]:
        linked = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        opened = os.fstat(child_fd)
        if not stat.S_ISDIR(linked.st_mode) or (linked.st_dev, linked.st_ino) != (opened.st_dev, opened.st_ino):
            raise PreflightSummaryError("preflight_summary_directory_identity_changed")


@contextmanager
def _summary_parent(path: Path):
    """Anchor every component to an open directory, including a new public leaf."""
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise PreflightSummaryError("preflight_summary_path_invalid")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    directories: list[tuple[int | None, str, int]] = []
    try:
        root_fd = os.open("/", flags)
        directories.append((None, "/", root_fd))
        parts = path.parent.parts[1:]
        for index, name in enumerate(parts):
            parent_fd = directories[-1][2]
            try:
                descriptor = os.open(name, flags, dir_fd=parent_fd)
            except FileNotFoundError:
                if index != len(parts) - 1:
                    raise PreflightSummaryError("preflight_summary_parent_missing") from None
                os.mkdir(name, mode=0o755, dir_fd=parent_fd)
                descriptor = os.open(name, flags, dir_fd=parent_fd)
            directories.append((parent_fd, name, descriptor))
        _check_directory_links(directories)
        yield directories[-1][2], directories
    except OSError:
        raise PreflightSummaryError("preflight_summary_symlink_or_directory_refused") from None
    finally:
        for _parent, _name, descriptor in reversed(directories):
            os.close(descriptor)


def write_safe_summary(path: Path, summary: Mapping[str, Any], *, private_parent: Path | None = None,
                       reader_ids: tuple[int, int] | None = None) -> None:
    """Publish only a schema-allowlisted summary, atomically; never chmod raw data."""
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise PreflightSummaryError("preflight_summary_schema_invalid")
    data = _json_bytes(summary)
    if len(data) > MAX_SUMMARY_BYTES:
        raise PreflightSummaryError("preflight_summary_too_large")
    if reader_ids is None:
        try:
            account = pwd.getpwnam("blueprint")
        except KeyError:
            raise PreflightSummaryError("preflight_summary_reader_identity_unknown") from None
        reader_ids = (account.pw_uid, account.pw_gid)
    with _summary_parent(path) as (directory_fd, directories):
        if private_parent is not None:
            if private_parent != path.parent.parent or private_parent == Path("/") or len(directories) < 3:
                raise PreflightSummaryError("preflight_summary_private_parent_unsafe")
            private_fd = directories[-2][2]
            info = os.fstat(private_fd)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o022:
                raise PreflightSummaryError("preflight_summary_private_parent_unsafe")
            os.fchmod(private_fd, 0o711)
        info = os.fstat(directory_fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise PreflightSummaryError("preflight_summary_parent_unsafe")
        os.fchmod(directory_fd, 0o755)
        uid, gid = reader_ids
        for _parent, _name, descriptor in directories:
            info = os.fstat(descriptor)
            bit = 0o100 if info.st_uid == uid else (0o010 if info.st_gid == gid else 0o001)
            if not stat.S_IMODE(info.st_mode) & bit:
                raise PreflightSummaryError("preflight_summary_ancestor_not_traversable")
        try:
            target = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            target = None
        if target is not None and not stat.S_ISREG(target.st_mode):
            raise PreflightSummaryError("preflight_summary_symlink_or_file_refused")
        _check_directory_links(directories)
        temporary = f".preflight-summary-{uuid.uuid4().hex}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory_fd)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                _check_directory_links(directories)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                os.fchmod(stream.fileno(), 0o644)
            _check_directory_links(directories)
            os.replace(temporary, path.name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            os.fsync(directory_fd)
            _check_directory_links(directories)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
