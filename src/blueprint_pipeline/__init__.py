"""Packet factory for a job's video: intake, company clip, simulation request, withdrawal and spend caps.

Keeping ``__init__`` side-effect free is a runtime contract: console/module
entrypoints must not be imported before ``python -m`` executes them.
"""

from __future__ import annotations

__version__ = "2.0.0"

__all__ = ["__version__"]
