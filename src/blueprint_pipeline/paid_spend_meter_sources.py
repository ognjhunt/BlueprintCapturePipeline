"""Read this host's meter sources into one per-job view (``paid_spend_meter``).

The chokepoint imports ``paid_spend_meter`` on every paid admission, so the
readers of existing ledgers live here: the journal, folded with the WebApp overhead the capacity tick observed. Reads only.

    python -m blueprint_pipeline.paid_spend_meter_sources [--job <request id>]
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import Any

from .paid_spend_meter import (
    job_key,
    journal_rows,
    meter_root,
    meter_view,
    month_of,
    overhead_rows,
    public_view,
    read_journal,
)








def collect_meter_view(*, now: float, overhead: Mapping[str, Any] | None = None,
                       environ: Mapping[str, str] | None = None,
                       bills: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The meter for this month from every source this host records.

    ``overhead`` is the capacity tick's reading of the WebApp's own agent runs (``observe_webapp_overhead``), metered as named overhead.
    ``bills``: when each provider's bill was last read (``paid_spend_meter.covered_by_bill``). The view names how
    far each journal file of the month was read (``journal.read_bytes``), for the admissions after it.
    """

    env = os.environ if environ is None else environ
    marks: dict[str, int] = {}
    events, journal_gaps = read_journal(meter_root(env), marks=marks)
    month = month_of(now)
    marks = {name: end for name, end in marks.items() if name.startswith(month + "/")}
    # The beta policy screening lane's own ledger is no longer read: the lane is gone, nothing settles its
    # holds, and the provider's bill (the account report) carries what it really cost.
    gaps = [*journal_gaps]
    if overhead is not None and overhead.get("status") != "observed":
        gaps.append("paid_spend_meter_webapp_overhead_unobserved")
    elif overhead is not None and overhead.get("complete") is not True:
        gaps.append("paid_spend_meter_webapp_overhead_partial")
    return meter_view([*journal_rows(events), *overhead_rows(overhead)], now=now, gaps=gaps, bills=bills,
                      journal_marks=marks)


def main(argv: list[str] | None = None, *, now: float | None = None) -> int:
    import argparse

    from .account_monthly_spend import current_overhead, read_provider_observation

    parser = argparse.ArgumentParser(description="Print this month's per-job metered spend (reads only).")
    parser.add_argument("--job", default=None, help="show one job (WebApp request id)")
    args = parser.parse_args(argv)
    moment = time.time() if now is None else float(now)
    observation = read_provider_observation()
    view = public_view(collect_meter_view(now=moment, overhead=current_overhead(observation, now=moment)))
    if args.job:
        view["jobs"] = [row for row in view["jobs"] if row["job_id"] == job_key(args.job)]
    print(json.dumps(view, indent=2, sort_keys=True))
    return 0


__all__ = ["collect_meter_view"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
