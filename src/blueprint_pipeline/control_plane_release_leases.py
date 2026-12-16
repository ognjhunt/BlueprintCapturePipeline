"""What still needs a per-commit release tree, beyond the active release.

Until 2026-12-16 typed, expiring leases protected a release tree while a launch
queue envelope, a standing authorization, a retention binding or a configured
runtime still needed it. Those launch lanes are gone: nothing queues work that
runs a particular release, so no lease can exist. This module keeps the shape
the retirement plan reads (``collect_release_protections``) and reports no
protection of its own; a tree stays only while it is the active release, among
the newest ``keep_last``, younger than the minimum age, in use by a live
process, or holding files its commit cannot reproduce
(``control_plane_release_retirement``).

If a future unit needs a release to outlive its tick, add its typed protection
here as a new kind, with an owner, a reason and an expiry, and not a search of
files for commit-shaped text.

Nothing here deletes anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROTECTIONS_SCHEMA = "control_plane_release_protections.v1"
DEFAULT_CONTROL_PLANE_ROOT = Path("/var/lib/blueprint/pipeline-control-plane")
#: More trees than this held only by leases is itself worth a page.
LEASE_ALERT_THRESHOLD = 20
#: Protection that is a lease: it has an owner, a run and an expiry. None exist today.
LEASE_KINDS: tuple[str, ...] = ()
#: Protection that is current configuration, re-read on every deploy. None exists today.
CONFIG_KIND = "configured_runtime"


@dataclass(frozen=True)
class ProtectionSources:
    """Where typed release protection is read from on one host."""

    control_plane_root: Path = DEFAULT_CONTROL_PLANE_ROOT


DEFAULT_PROTECTION_SOURCES = ProtectionSources()


def collect_release_protections(
    sources: ProtectionSources,
    *,
    now: float,
    migrate: bool = False,
) -> dict[str, Any]:
    """The protections as ``control_plane_release_retirement`` reads them: none."""

    del sources, migrate
    return {
        "schema_version": PROTECTIONS_SCHEMA,
        "collected_at_epoch": now,
        "leases": [],
        "lapsed": [],
        "migrated": [],
        "renewed": [],
        "warnings": [],
        "blockers": [],
    }


__all__ = [
    "CONFIG_KIND",
    "DEFAULT_CONTROL_PLANE_ROOT",
    "DEFAULT_PROTECTION_SOURCES",
    "LEASE_ALERT_THRESHOLD",
    "LEASE_KINDS",
    "PROTECTIONS_SCHEMA",
    "ProtectionSources",
    "collect_release_protections",
]
