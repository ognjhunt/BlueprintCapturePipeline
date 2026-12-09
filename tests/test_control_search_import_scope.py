"""The scripted check and the launch activation worker load no retired control-search module.

The arena control-search kinds are refused by the allocator; their bundles, workers, the placement CLI, the
warm executor and configured-controls autostart must stay off the scripted check's path and the activation
worker so they can be cut without touching either.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "blueprint_pipeline"

SCRIPTED_CHECK_MODULES = (
    "rigid_robot_free_probe_runner",
    "paid_resource_allocator",
    "native_task_arena_allocator_dispatch",
    "rigid_robot_free_probe_lane",
    "rigid_robot_free_probe_bundle",
    "native_task_arena_bundle",
    "vast_provider_adapter",
    "rigid_robot_free_probe_worker",
)
ACTIVATION_MODULES = ("task_evaluation_launch_activation_worker",)

CONTROL_SEARCH_MODULES = frozenset({
    "native_task_arena_controls_bundle",
    "native_task_arena_construction_bundle",
    "native_task_arena_destination_qualification_bundle",
    "native_task_arena_controls_worker",
    "native_task_arena_construction_worker",
    "native_task_arena_destination_qualification_worker",
    "native_task_arena_authority_bundle_loader",
    "native_task_arena_vast",
    "task_evaluation_robot_placement_agent_cli",
    "task_evaluation_robot_placement_warm_executor",
    "task_evaluation_configured_controls_autostart",
})


def _run_time_imports(module: str) -> set[str]:
    """Every package module ``module`` imports, including inside its functions."""

    tree = ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module:
                names.add(node.module)
            else:
                names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # The same modules named in full: ``from blueprint_pipeline.x import y``.
            if node.module == "blueprint_pipeline":
                names.update(alias.name for alias in node.names)
            elif node.module.startswith("blueprint_pipeline."):
                names.add(node.module.split(".", 1)[1])
        elif isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[1] for alias in node.names
                         if alias.name.startswith("blueprint_pipeline."))
    return {name for name in names if (PACKAGE / f"{name}.py").is_file()}


def _loaded_after_import(modules: set[str]) -> set[str]:
    script = (
        "import importlib, json, sys\n"
        f"for name in {sorted(modules)!r}:\n"
        "    importlib.import_module('blueprint_pipeline.' + name)\n"
        "print(json.dumps(sorted(m.split('.', 1)[1] for m in sys.modules if m.startswith('blueprint_pipeline.'))))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(PACKAGE.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def test_scripted_check_and_its_run_time_imports_load_no_control_search_module():
    modules = set(SCRIPTED_CHECK_MODULES)
    for module in SCRIPTED_CHECK_MODULES:
        modules |= _run_time_imports(module)
    assert not modules & CONTROL_SEARCH_MODULES
    loaded = _loaded_after_import(modules)
    assert set(SCRIPTED_CHECK_MODULES) <= loaded
    assert not loaded & CONTROL_SEARCH_MODULES


def test_launch_activation_worker_loads_no_control_search_module():
    loaded = _loaded_after_import(set(ACTIVATION_MODULES))
    assert "task_evaluation_launch_activation_worker" in loaded
    assert not loaded & CONTROL_SEARCH_MODULES
