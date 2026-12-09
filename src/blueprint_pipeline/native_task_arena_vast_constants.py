"""Vast placement constants shared by the native Arena lanes.

They live apart from ``native_task_arena_vast`` so that the rigid robot-free probe lane can read them
without loading that module's retired control-search bundles.
"""

from __future__ import annotations

DEFAULT_KEY_PREFIX = "blueprint/arm-decision-proof-v1/native-task-arena"
NO_POLICY_PREFERRED_GPU_KEYWORDS = ("L40S", "RTX 6000 Ada", "RTX 4090")
# Runtime layers and evidence are served from Blueprint's US object store.
# A soft geolocation preference selected Chile and North Macedonia twice,
# consuming most of a 30-minute render probe before the 4.09 GB layer arrived.
# Keep every native-task allocation in the same country as those immutable
# inputs; the state-level regex remains a ranking preference inside this hard
# boundary.
NATIVE_TASK_ARENA_ALLOWED_GEOLOCATION_COUNTRY_CODES = ("US",)

__all__ = [
    "DEFAULT_KEY_PREFIX",
    "NATIVE_TASK_ARENA_ALLOWED_GEOLOCATION_COUNTRY_CODES",
    "NO_POLICY_PREFERRED_GPU_KEYWORDS",
]
