"""Fail-closed environment guard for production runtime units."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import parse_bool

RUNTIME_SOURCE_REPO_ENV = "BLUEPRINT_PIPELINE_REPO"
PRODUCTION_MODE = "production"

SCHEMA_VERSION = "blueprint.production_runtime_env_guard.v2"

_PLACEHOLDER_MARKERS = ("REPLACE_WITH", "<chosen-", "<verified-", "<authorized-")

REQUIRED_TRUE_FLAGS = (
    "PRIVACY_PIPELINE_ENABLED",
    "PRIVACY_FAIL_CLOSED",
    "PIPELINE_SYNC_REQUIRED",
    "RETRIEVAL_REQUIRE_PRIVACY_SAFE_VIDEO",
)

# Every module a control-plane host executes. An entrypoint that cannot be
# imported cannot admit, reconcile or guard spend, so each is imported here
# before a unit starts. A test pins this tuple against `deploy/systemd/*.service`
# so a new unit cannot ship an unchecked entrypoint.
CONTROL_PLANE_ENTRYPOINTS = (
    "blueprint_pipeline.control_plane_capacity_controller",
    "blueprint_pipeline.control_plane_release_lifecycle",
    "blueprint_pipeline.control_plane_state_backup",
    "blueprint_pipeline.control_plane_storage_gc",
    "blueprint_pipeline.live_pipeline_intake_service",
    "blueprint_pipeline.owner_approved_deletion",
    "blueprint_pipeline.production_runtime_env_guard",
    "blueprint_pipeline.provider_billing_reconciler",
    "blueprint_pipeline.pubsub_handoff_listener",
    "blueprint_pipeline.task_evaluation_production_chain_preflight",
    "blueprint_pipeline.unit_failure_notifier",
    "blueprint_pipeline.website_capture_withdrawal_automatic",
    "blueprint_pipeline.website_tick",
)

ENTRYPOINT_REMEDIATION = (
    "Install the control-plane dependency set from the deployed checkout: "
    'pip install -e ".[runtime]"'
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_control_plane_entrypoints(
    import_module: Callable[[str], Any],
) -> tuple[dict[str, Any], list[str]]:
    """Import every control-plane entrypoint and report all failures.

    Every module is attempted even after one fails, so a single missing
    dependency does not hide the rest behind it.
    """
    failed: list[dict[str, Any]] = []
    for module in CONTROL_PLANE_ENTRYPOINTS:
        try:
            import_module(module)
        except BaseException as exc:  # noqa: BLE001 - any import failure blocks
            failed.append({
                "module": module,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    detail = {
        "checked": list(CONTROL_PLANE_ENTRYPOINTS),
        "importable": not failed,
        "failed": failed,
        "remediation": ENTRYPOINT_REMEDIATION,
    }
    blockers = [f"control_plane_entrypoint_not_importable:{item['module']}" for item in failed]
    return detail, blockers


def _check_runtime_source_identity(
    source: Mapping[str, str], package: Any | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Prove the code that is running is the code this host says it runs.

    A stale ``PYTHONPATH`` silently pins every service to an old checkout no
    matter which release is deployed, and the deploy has no reason to notice: it
    updates the release tree and the active symlink, both correctly. On
    2026-08-16 production imported a months-old release whose URI allowlist
    predated ``r2://``, so freshly published launch profiles were rejected as
    invalid and intake could not restart. Every component was behaving
    correctly on the code it had, which is exactly why nothing named the cause.
    """

    configured = str(source.get(RUNTIME_SOURCE_REPO_ENV) or "").strip()
    module = sys.modules[__name__.rsplit(".", 1)[0]] if package is None else package
    module_file = getattr(module, "__file__", None)
    loaded_root = (
        Path(module_file).resolve().parent.parent if module_file else None
    )
    detail: dict[str, Any] = {
        "configured_repo": configured,
        "loaded_source_root": str(loaded_root) if loaded_root else None,
    }
    if not configured:
        # Nothing to diverge from: a host that never names a source repo is not
        # claiming to run one, so this reports rather than blocks. The defect
        # being caught is disagreement, not absence.
        return {**detail, "status": "not_configured"}, []
    if loaded_root is None:
        return {**detail, "status": "blocked"}, ["runtime_source_root_unresolved"]
    expected = (Path(configured).expanduser().resolve() / "src")
    if loaded_root != expected:
        return {
            **detail,
            "expected_source_root": str(expected),
            "status": "blocked",
        }, ["runtime_source_root_outside_configured_repo"]
    return {**detail, "expected_source_root": str(expected), "status": "passed"}, []


def build_production_runtime_env_guard(
    env: Mapping[str, str] | None = None,
    import_module: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    source = os.environ if env is None else env
    blockers: list[str] = []
    mode = str(source.get("BLUEPRINT_LAUNCH_PROOF_MODE") or "").strip().lower()
    if mode != PRODUCTION_MODE:
        blockers.append("missing_BLUEPRINT_LAUNCH_PROOF_MODE_production")

    flag_status: dict[str, dict[str, Any]] = {}
    for name in REQUIRED_TRUE_FLAGS:
        raw = source.get(name)
        enabled = parse_bool(raw, default=False)
        flag_status[name] = {
            "configured": raw is not None and str(raw).strip() != "",
            "enabled": enabled,
        }
        if not enabled:
            blockers.append(f"missing_or_false_{name}")

    durations: dict[str, float] = {}

    def timed(name: str, check: Callable[[], tuple[Any, list[str]]]) -> Any:
        started = time.monotonic()
        try:
            detail, check_blockers = check()
        finally:
            durations[name] = round(time.monotonic() - started, 3)
        blockers.extend(check_blockers)
        return detail

    entrypoints = timed(
        "control_plane_entrypoints",
        lambda: _check_control_plane_entrypoints(
            importlib.import_module if import_module is None else import_module
        ),
    )

    runtime_source = timed(
        "runtime_source_identity", lambda: _check_runtime_source_identity(source)
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "status": "ready" if not blockers else "blocked",
        "blockers": blockers,
        "launch_proof_mode": mode or None,
        "required_true_flags": flag_status,
        "control_plane_entrypoints": entrypoints,
        "runtime_source_identity": runtime_source,
        "check_durations_seconds": durations,
        "claim_boundary": (
            "This guard verifies production fail-closed runtime posture, that "
            "every control-plane entrypoint imports, and that the running code "
            "is the checkout this host names. It is not proof of deployed "
            "health, Pub/Sub message consumption, WebApp forwarding, buyer "
            "delivery, simulation success or live provider success."
        ),
    }




def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the full guard report.")
    args = parser.parse_args(argv)
    report = build_production_runtime_env_guard()
    if args.json or report["status"] != "ready":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        durations = " ".join(
            f"{name}={seconds}s" for name, seconds in report["check_durations_seconds"].items()
        )
        print(f"[production-runtime-env-guard] status=ready {durations}")
    return 0 if report["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
