"""A path the selector, the workflows or the CI manifests name must exist.

A sentinel naming a deleted test makes pytest under xdist collect nothing (exit 5), and a stale
suite entry fails a CI step far from the change that deleted the file. These checks fail in the
change that removes the file instead.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from blueprint_pipeline import impacted_test_selection as selection

ROOT = Path(__file__).resolve().parents[1]
PATH_IN_TEXT = re.compile(
    r"(?<![\w/.-])((?:tests|scripts|src|deploy|docs|\.github|doctrine)/[\w./-]+\.[A-Za-z0-9]+)(?:::[\w\[\]-]+)?"
)


def _defines(path: Path, name: str) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("sentinel", selection.SENTINEL_TESTS)
def test_every_sentinel_test_exists(sentinel: str) -> None:
    relative, _, node = sentinel.partition("::")
    path = ROOT / relative
    assert path.is_file(), f"{sentinel}: {relative} does not exist"
    if node:
        assert _defines(path, node.split("[", 1)[0]), f"{sentinel}: {relative} defines no such test"


def test_every_file_the_selector_hard_codes_exists() -> None:
    named = {
        *selection.CROSS_CUTTING_FILES,
        *selection.SUPPLY_CHAIN_INPUT_FILES,
        *selection.POLICY_ONLY_FILES,
        selection.WIDE_LANE_WORKFLOW,
        selection.DURATION_BASELINE,
    }
    assert [path for path in sorted(named) if not (ROOT / path).is_file()] == []
    assert [prefix for prefix, _ in selection.IMPORT_ROOTS if not (ROOT / prefix).is_dir()] == []
    assert [prefix for prefix in selection.POLICY_ONLY_PREFIXES if not (ROOT / prefix).is_dir()] == []


def test_every_path_the_workflows_name_exists() -> None:
    missing = []
    for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for match in PATH_IN_TEXT.finditer(workflow.read_text(encoding="utf-8")):
            if not (ROOT / match.group(1)).exists():
                missing.append(f"{workflow.name}: {match.group(1)}")
    assert missing == []


def test_the_duration_baseline_names_only_existing_test_files() -> None:
    baseline = json.loads((ROOT / selection.DURATION_BASELINE).read_text(encoding="utf-8"))
    assert [row["path"] for row in baseline["files"] if not (ROOT / row["path"]).is_file()] == []
    assert baseline["test_count"] == sum(row["test_count"] for row in baseline["files"])


def test_the_interpreter_matrix_suite_names_existing_files() -> None:
    matrix = json.loads((ROOT / "docs/CI_PYTHON_INTERPRETER_MATRIX.json").read_text(encoding="utf-8"))
    suite = matrix["compatibility_ci"]["suite"]
    assert [entry for entry in suite if not (ROOT / entry).is_file()] == []


NODE_ID = re.compile(r"(?<![\w/.-])(tests/[\w./-]+\.py)((?:::[\w\[\]\-.,=]+)+)")


def _node_ids() -> list[tuple[str, str, str]]:
    found = []
    for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for match in NODE_ID.finditer(workflow.read_text(encoding="utf-8")):
            found.append((workflow.name, match.group(1), match.group(2)))
    return found


def _defines_node(path: Path, parts: list[str]) -> bool:
    """``test_name``, or ``Class`` then ``method``, defined in the file."""
    scope: list[ast.stmt] = ast.parse(path.read_text(encoding="utf-8")).body
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
        found = [node for node in scope if isinstance(node, kinds) and node.name == part]
        if not found:
            return False
        scope = found[0].body
    return True


def test_the_workflows_name_test_node_ids() -> None:
    assert _node_ids(), "no node id found: the pattern no longer matches the workflows"


def test_every_test_node_id_in_the_workflows_is_defined() -> None:
    missing = []
    for workflow, relative, suffix in _node_ids():
        parts = [re.sub(r"\[.*\]$", "", part) for part in suffix.split("::")[1:]]
        path = ROOT / relative
        if not path.is_file() or not _defines_node(path, parts):
            missing.append(f"{workflow}: {relative}{suffix}")
    assert missing == []
