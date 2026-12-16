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


PACKAGE = ROOT / "src/blueprint_pipeline"
FROM_TEXT = re.compile(r"\bfrom\s+blueprint_pipeline((?:\.\w+)*)\s+import\s+(\([^)]*\)|[^\n;]+)")
IMPORT_TEXT = re.compile(r"\bimport\s+blueprint_pipeline((?:\.\w+)+)")


#: Modules these tests write into a throwaway package as the source of a probe; they are not the real package's.
SYNTHETIC_IMPORTS = {
    ("tests/test_task_evaluation_production_chain_preflight.py", "queue"),
    ("tests/test_task_evaluation_production_chain_preflight.py", "binding"),
}


def _module_file(parts: list[str]) -> Path | None:
    base = PACKAGE.joinpath(*parts)
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _defined_names(path: Path) -> set[str]:
    """Top-level names of a module, following ``from .x import *``; ``None``-like open set when it is dynamic."""
    source = path.read_text(encoding="utf-8")
    if "__getattr__" in source:
        return {"*"}  # a module that answers any attribute by itself
    names: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and any(a.name == "*" for a in node.names) and path.is_relative_to(PACKAGE):
            target = _module_file([*path.relative_to(PACKAGE).with_suffix("").parts[:-1], *(node.module or "").split(".")])
            if target is not None:
                names |= _defined_names(target)
        if isinstance(node, ast.ImportFrom) and node.level == 2 and any(a.name == "*" for a in node.names):
            target = _module_file((node.module or "").split("."))
            if target is not None:
                names |= _defined_names(target)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):  # a conditional definition
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.ClassDef)):
                    names.add(inner.name)
                elif isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    names.add(inner.id)
                elif isinstance(inner, (ast.Import, ast.ImportFrom)):
                    names.update((alias.asname or alias.name).split(".")[0] for alias in inner.names)
    return names


def _imports_in(path: Path) -> list[tuple[list[str], list[str]]]:
    """(module parts below blueprint_pipeline, names imported) for each import, strings included."""
    source = path.read_text(encoding="utf-8")
    found: list[tuple[list[str], list[str]]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None
    texts: list[str] = []
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "blueprint_pipeline":
                found.append(((node.module or "").split(".")[1:], [alias.name for alias in node.names if alias.name != "*"]))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "blueprint_pipeline" and "." in alias.name:
                        found.append((alias.name.split(".")[1:], []))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "blueprint_pipeline" in node.value:
                texts.append(node.value)
    else:
        texts.append(source)
    for text in texts:
        for match in FROM_TEXT.finditer(text):
            names = [re.sub(r"\s+as\s+\w+$", "", item.split("#")[0].strip()) for item in match.group(2).strip("()").split(",")]
            found.append(([part for part in match.group(1).split(".") if part], [n for n in names if n and n != "*"]))
        for match in IMPORT_TEXT.finditer(text):
            found.append(([part for part in match.group(1).split(".") if part], []))
    return found


def test_every_blueprint_pipeline_import_in_the_tests_resolves() -> None:
    """Tests that only run as root or in CI (and imports inside their probe scripts) are checked here."""
    stale = []
    count = 0
    for test in sorted((ROOT / "tests").rglob("*.py")):
        for parts, names in _imports_in(test):
            count += 1
            where = f"{test.relative_to(ROOT)}: blueprint_pipeline{''.join('.' + p for p in parts)}"
            module = _module_file(parts) if parts else PACKAGE / "__init__.py"
            if (str(test.relative_to(ROOT)), parts[0] if parts else (names or [""])[0]) in SYNTHETIC_IMPORTS:
                continue
            if module is None:
                stale.append(where)
                continue
            known = _defined_names(module)
            for name in names:
                is_submodule = module.name == "__init__.py" and _module_file([*parts, name]) is not None
                if name not in known and "*" not in known and not is_submodule:
                    stale.append(f"{where} import {name}")
    assert count > 100, "the import scan found almost nothing"
    assert stale == []


def test_every_tests_module_a_test_imports_exists() -> None:
    """``from tests.x import y`` (a helper another test file owns) needs that file to exist and define it."""
    stale = []
    for test in sorted((ROOT / "tests").rglob("*.py")):
        for node in ast.walk(ast.parse(test.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "tests":
                target = ROOT.joinpath(*node.module.split(".")).with_suffix(".py")
                if not target.is_file():
                    stale.append(f"{test.relative_to(ROOT)}: {node.module}")
                    continue
                known = _defined_names(target)
                stale.extend(
                    f"{test.relative_to(ROOT)}: {node.module}.{a.name}"
                    for a in node.names if a.name not in known and "*" not in known
                )
    assert stale == []
