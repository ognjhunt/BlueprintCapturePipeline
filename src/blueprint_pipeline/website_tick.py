"""One timer tick for the website jobs that wait on the host.

    python -m blueprint_pipeline.website_tick --storage-root /var/lib/blueprint/pubsub-handoffs

Each pass re-reads its own rights per capture and never raises into the tick; a failure is counted and the next tick retries.

1. The silent company clip (``website_company_clip``): local ffmpeg on the
   retained video of every approved capture.
2. The simulation of a site that a deployment company asked for (SpAItial
   Proxima-1, ``website_simulation.tick``): the only pass that spends, and
   only after its gates and the job's reservation hold.

A hold, a deploy's quiesce (both stop the timer) or a new release ends the tick
between captures (``trigger_stop_reason``). The clip pass runs first, so a job
handed off a minute ago is shown to companies without waiting behind a
simulation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

TRIGGER_UNIT = "blueprint-website-tick.timer"
HOLD_RECORD = Path("/var/lib/blueprint-operator-door/requests/holds/blueprint-website-tick.timer.json")
RELEASE_ENV = "BLUEPRINT_TASK_EVALUATION_CONTROL_PLANE_REPO"


def trigger_stop_reason(*, unit: str = TRIGGER_UNIT, hold_record: Path = HOLD_RECORD,
                        release_env: str = RELEASE_ENV) -> Callable[[], str | None]:
    """Why the tick must not start another pass: a hold, a stopped timer or a new release.

    A hold and a deploy's quiesce both stop the timer, so a tick continues only
    while its timer is active, no hold record exists and the release it started
    from is still the active one (a finished deploy re-arms the timer). A check
    that cannot be made stops it.
    """

    def release() -> str | None:
        link = os.getenv(release_env, "").strip()
        return os.path.realpath(link) if link else None

    started = release()

    def reason() -> str | None:
        if os.path.lexists(hold_record):
            return "operator_hold"
        if release() != started:
            return "release_changed"
        try:
            code = subprocess.run(["systemctl", "is-active", "--quiet", unit], capture_output=True,
                                  timeout=10, check=False).returncode
        except (OSError, subprocess.SubprocessError):
            code = None
        # is-active exits 3 for a unit that is not active; anything else is an unanswered question.
        return None if code == 0 else "trigger_inactive" if code == 3 else "trigger_state_unknown"

    return reason


def company_clip_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None) -> dict[str, int]:
    """The silent clip approved deployment companies watch (``website_company_clip``).

    Local ffmpeg on retained clips; it pays for nothing and never touches a job. It stops between
    captures for a hold, a quiesce or a new release (``stop_reason``) and keeps to its own time budget.
    A failure is counted, never raised into the tick, and retried by the next one.
    """

    try:
        from .website_company_clip import tick as publish_company_clips
        return publish_company_clips(storage_root, stop_reason=stop_reason)
    except Exception as error:  # noqa: BLE001 - clips are optional; never stops the unit's other passes
        logger.warning("website_company_clip_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def simulation_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None) -> dict[str, int]:
    """The Proxima simulation of each capture a company asked for (``website_simulation``).

    One step per capture per tick; it spends only after its gates hold and the job's reservation is made. A
    failure is counted, never raised into the tick, and retried by the next one.
    """

    try:
        from .website_simulation import tick as advance_simulations
        return advance_simulations(storage_root, stop_reason=stop_reason)
    except Exception as error:  # noqa: BLE001 - never stops the unit's other passes
        logger.warning("website_simulation_tick_failed type=%s", type(error).__name__)
        return {"tick_failed": 1}


def run_tick(storage_root: Path, stop_reason: Callable[[], str | None] | None = None) -> dict[str, int]:
    """Every pass, with each pass's counts under its own prefix."""

    counts: dict[str, int] = {}
    counts.update({"company_clip_" + key: value for key, value in company_clip_tick(storage_root, stop_reason).items()})
    counts.update({"simulation_" + key: value for key, value in simulation_tick(storage_root, stop_reason).items()})
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--storage-root", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    counts = run_tick(args.storage_root, trigger_stop_reason())
    print(json.dumps(counts, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
