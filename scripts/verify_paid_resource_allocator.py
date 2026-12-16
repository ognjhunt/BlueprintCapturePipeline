#!/usr/bin/env python3
"""Reject a paid call that nothing classified, or that skips ``paid_resource_admission``.

Money is a hard stop. The Pipeline's one paid reconstruction call is SpAItial's
``create_world``; the other paid surfaces are object-storage writes. Every file
under ``src`` and ``scripts`` (recursively) that can spend is found here and must be
listed and classified in two manifests:

* ``docs/architecture/paid-resource-mutation-surfaces.json``: files with a direct
  paid-mutation signal (provider create calls, S3 writes and deletes, presigned
  write authority, Cloud Run job mutation, SpAItial ``create_world``).
* ``scripts/paid_api_call_sites.json``: API-priced call sites, keyed
  ``path::scope::signal``. A ``paid_admitted`` site must take or check a
  ``paid_resource_admission`` admission; a ``not_paid`` site says why it is free.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTATION_SURFACE_MANIFEST = ROOT / "docs/architecture/paid-resource-mutation-surfaces.json"
API_CALL_SITE_TABLE = ROOT / "scripts/paid_api_call_sites.json"
SHARED_ADMISSION = ROOT / "src/blueprint_pipeline/paid_resource_admission.py"
#: Files allowed to call ``require_paid_resource_admission`` / ``build_paid_lane_admission``.
APPROVED_ADMISSION_ISSUERS = {"src/blueprint_pipeline/website_task_context.py"}
APPROVED_LANE_ADMISSION_BUILDERS: set[str] = set()
#: A function that takes or checks an admission names one of these.
ADMISSION_CHECKS = frozenset({"require_paid_resource_admission", "require_paid_resource_admission_grant"})
PRODUCTION_SCAN_EXCLUSIONS = {"scripts/verify_paid_resource_allocator.py"}
SURFACE_CLASSIFICATIONS = {
    "canonical_adapter",
    "metered_object_storage_data_plane",
    "admitted_provider_call",
    "provider_client_behind_admission",
}
#: Classifications a file with a direct paid-mutation signal may carry.
DIRECT_MUTATOR_CLASSIFICATIONS = SURFACE_CLASSIFICATIONS
API_CALL_SITE_CLASSES = frozenset({"paid_admitted", "not_paid"})

_API_HOSTS = {
    "openai": re.compile(r"https://api\.openai\.com(?![\w.-])"),
    "gemini": re.compile(r"https://generativelanguage\.googleapis\.com(?![\w.-])"),
    "world_labs": re.compile(r"https://api\.(?:atlas-beta\.)?worldlabs\.ai(?![\w.-])"),
    "meta_sam": re.compile(r"https://api\.meta\.ai(?![\w.-])"),
    "anthropic": re.compile(r"https://api\.anthropic\.com(?![\w.-])"),
    "spaitial": re.compile(r"https://api\.spaitial\.ai(?![\w.-])"),
    "nvidia_nim": re.compile(r"https://integrate\.api\.nvidia\.com(?![\w.-])"),
    "deepinfra": re.compile(r"https://api\.deepinfra\.com(?![\w.-])"),
    "runpod_serverless": re.compile(r"https://api\.runpod\.ai(?![\w.-])"),
}
#: Calls that open a priced client or reach a provider wrapper.
_API_CALLS = {
    "OpenAI": ("openai", "openai_client_construction"),
    "AsyncOpenAI": ("openai", "openai_client_construction"),
    "AzureOpenAI": ("openai", "openai_client_construction"),
    "Codex": ("openai", "openai_codex_client_construction"),
    "run_codex_cli_operator": ("openai", "openai_codex_cli"),
    "OpenAIProvider": ("openai", "openai_agents_provider"),
    "OpenAIResponsesModel": ("openai", "openai_agents_provider"),
    "OpenAIChatCompletionsModel": ("openai", "openai_agents_provider"),
    "Anthropic": ("anthropic", "anthropic_client_construction"),
    "AsyncAnthropic": ("anthropic", "anthropic_client_construction"),
    "_file_based_openai_api_key": ("openai", "openai_credentials"),
    "atlas_api_config": ("world_labs", "world_labs_atlas_credentials"),
    "_worldlabs_api_request": ("world_labs", "world_labs_marble_request"),
    "meta_api_key": ("meta_sam", "meta_sam_credentials"),
    # SpAItial: ``create_world`` is the paid call; constructing the client opens the rest.
    "create_world": ("spaitial", "spaitial_create_world"),
    "SpaitialClient": ("spaitial", "spaitial_client_construction"),
}
_API_SDK_IMPORTS = {
    "openai": {"OpenAI", "AsyncOpenAI", "AzureOpenAI"},
    "openai_codex": {"Codex"},
    "anthropic": {"Anthropic", "AsyncAnthropic"},
    "google.genai": {"Client"},
}
_API_SDK_IMPORT_TEXT = re.compile(
    r"from\s+(?:openai|openai_codex|anthropic|google\.genai|google)\s+import|import\s+google\.genai"
)
#: Text every signal needs; a module without any of it is not parsed.
_API_PREFILTER = (
    "OpenAI", "openai.com", "Codex", "genai", "generativelanguage", "worldlabs.ai", "atlas_api_config",
    "_worldlabs_api_request", "meta_api_key", "api.meta.ai", "Runner", "_file_based_openai_api_key",
    "anthropic", "Anthropic", "codex", "nvidia.com", "deepinfra.com", "runpod.ai", "--skip-git-repo-check",
    "spaitial", "Spaitial", "create_world", "/worlds",
)


def _all_calls(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                calls.add(target.id)
            elif isinstance(target, ast.Attribute):
                calls.add(target.attr)
    return calls


def _direct_paid_mutation_signals(source: str) -> set[str]:
    signals: set[str] = set()
    runpod_api_named = "RUNPOD_REST_API_BASE" in source or bool(
        re.search(r"https://api\.runpod\.io(?:[/:\"']|$)", source)
    )
    runpod_post_named = 'method="POST"' in source or '"method": "POST"' in source
    if (
        re.search(r"[\"']POST[\"']\s*,\s*(?:f)?[\"']/pods", source)
        or ('path="/pods"' in source and 'method="POST"' in source)
        or (runpod_api_named and "/pods" in source and runpod_post_named)
    ):
        signals.add("runpod_pod_create")
    if re.search(r"[\"']POST[\"']\s*,\s*[\"']/networkvolumes", source):
        signals.add("runpod_volume_create")
    if re.search(r"https://api\.digitalocean\.com(?:[/:\"']|$)", source) and (
        'method="POST", path="/droplets"' in source
        or '"POST", "/v2/droplets"' in source
        or '"POST", "/droplets"' in source
    ):
        signals.add("digitalocean_droplet_create")
    if re.search(r"method=[\"']PUT[\"']\s*,\s*\n?\s*path=f?[\"']/asks/", source):
        signals.add("vast_instance_create")
    if "instance-operations/launch" in source and '"method": "POST"' in source:
        signals.add("lambda_instance_create")
    if ".run_instances(" in source:
        signals.add("aws_instance_create")
    if re.search(r"https://compute\.googleapis\.com(?:[/:\"']|$)", source) and re.search(
        r"_call\([\"']POST[\"'].{0,160}/instances", source
    ):
        signals.add("gcp_instance_create")
    if any(
        call in source
        for call in (".upload_file(", ".delete_object(", ".delete_objects(", ".copy_object(", ".upload_part_copy(")
    ):
        signals.add("s3_object_write_or_delete")
    # A presigned PUT, POST, part upload or delete is write authority held by whoever has the URL.
    if "generate_presigned_post(" in source or (
        "generate_presigned_url(" in source
        and re.search(r"[\"'](?:put_object|upload_part|delete_object)[\"']", source)
    ):
        signals.add("s3_presigned_write_authority")
    # Starting, creating-and-starting or cancelling a Cloud Run job execution, by any client.
    if (
        re.search(r"run\.googleapis\.com", source) and re.search(r":(?:run|cancel)(?![A-Za-z0-9_])", source)
    ) or re.search(
        r"\bgoogle\.cloud(?:\.|\s+import\s+)run_v2\b"
        r"|\b(?:JobsClient|ExecutionsClient|RunJobRequest)\b"
        r"|discovery\.build\(\s*[\"']run[\"']"
        r"|\b(?:start|run)(?:ExecutionToken|_execution_token)\b"
        r"|gcloud\b[\s\S]{0,200}?\brun\W+jobs\W+"
        r"(?:execute|create|deploy|replace|update|executions\W+cancel)\b",
        source,
    ) or (
        re.search(r"\bgoogleapiclient\b", source) and re.search(r"(?<![\w.])build\(\s*[\"']run[\"']", source)
    ):
        signals.add("gcp_cloud_run_job_mutation")
    if "api.parallel.ai/v1beta/findall/runs" in source and re.search(
        r"(?:method\s*=\s*['\"]POST['\"]|\.post\s*\()", source
    ):
        signals.add("parallel_findall_paid_mutation")
    # SpAItial's paid call: the client's POST /worlds, or any caller of create_world.
    if re.search(r"[\"']POST[\"']\s*,\s*[\"']/worlds[\"']", source) or re.search(r"\.create_world\s*\(", source):
        signals.add("spaitial_world_create")
    return signals


def _unclassified_direct_mutators(source_by_path: dict[str, str], known_paths: set[str]) -> set[str]:
    return {
        path for path, source in source_by_path.items()
        if _direct_paid_mutation_signals(source) and path not in known_paths
    }


def _production_python_paths(root: Path = ROOT) -> list[Path]:
    paths = [*root.glob("src/**/*.py"), *root.glob("scripts/**/*.py")]
    return sorted(
        path for path in paths if path.relative_to(root).as_posix() not in PRODUCTION_SCAN_EXCLUSIONS
    )


def _verify_mutation_surface_contract() -> list[str]:
    blockers: list[str] = []
    try:
        manifest = json.loads(MUTATION_SURFACE_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["paid_resource_mutation_surface_manifest_unreadable"]
    if manifest.get("schema_version") != "paid_resource_mutation_surfaces.v1":
        blockers.append("paid_resource_mutation_surface_manifest_schema_invalid")
    allowlist = manifest.get("issuer_allowlist") or {}
    if set(allowlist.get("require_paid_resource_admission") or []) != APPROVED_ADMISSION_ISSUERS:
        blockers.append("paid_resource_admission_issuer_allowlist_changed")
    if set(allowlist.get("build_paid_lane_admission") or []) != APPROVED_LANE_ADMISSION_BUILDERS:
        blockers.append("paid_lane_admission_builder_allowlist_changed")

    rows = manifest.get("surfaces")
    rows = rows if isinstance(rows, list) else []
    by_path: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            blockers.append("paid_resource_mutation_surface_row_invalid")
            continue
        relative = row["path"]
        if relative in by_path:
            blockers.append("paid_resource_mutation_surface_duplicate:" + relative)
            continue
        by_path[relative] = row
        if row.get("classification") not in SURFACE_CLASSIFICATIONS:
            blockers.append("paid_resource_mutation_surface_class_invalid:" + relative)
        path = ROOT / relative
        if not path.is_file():
            blockers.append("paid_resource_mutation_surface_missing:" + relative)
            continue
        source = path.read_text(encoding="utf-8")
        for marker in row.get("required_markers") or []:
            if not isinstance(marker, str) or marker not in source:
                blockers.append("paid_resource_mutation_surface_marker_missing:" + relative)

    issuers: set[str] = set()
    builders: set[str] = set()
    direct: dict[str, set[str]] = {}
    for path in _production_python_paths():
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        if "require_paid_resource_admission" in source or "build_paid_lane_admission" in source:
            calls = _all_calls(path)
            if "require_paid_resource_admission" in calls:
                issuers.add(relative)
            if "build_paid_lane_admission" in calls:
                builders.add(relative)
        signals = _direct_paid_mutation_signals(source)
        if signals:
            direct[relative] = signals
    # website_simulation hands the admission check to ``h.admit or require_paid_resource_admission``:
    # a reference, not a call, so the issuer set is the callers only and the reference is checked below.
    if issuers != APPROVED_ADMISSION_ISSUERS:
        blockers.append("paid_resource_admission_issuer_set_mismatch")
    if builders != APPROVED_LANE_ADMISSION_BUILDERS:
        blockers.append("paid_lane_admission_builder_set_mismatch")
    for relative in sorted(set(direct) - set(by_path)):
        blockers.append("unclassified_paid_resource_mutation_surface:" + relative)
    for relative in sorted(direct):
        row = by_path.get(relative)
        if row is not None and row.get("classification") not in DIRECT_MUTATOR_CLASSIFICATIONS:
            blockers.append("direct_paid_mutator_classification_invalid:" + relative)
    return blockers


def _codex_cli_argv(elements: list[ast.expr]) -> bool:
    """An argv that runs the Codex CLI."""

    for index, element in enumerate(elements):
        text = ast.unparse(element)
        if isinstance(element, ast.Constant) and element.value == "--skip-git-repo-check":
            return True
        if isinstance(element, ast.Constant) and isinstance(element.value, str) and "@openai/codex" in element.value:
            return True
        if (index + 1 < len(elements) and "codex" in text.lower()
                and isinstance(elements[index + 1], ast.Constant) and elements[index + 1].value == "exec"):
            return True
    return False


def _posts_to_worlds(call: ast.Call) -> bool:
    """A call with the literal arguments ``"POST", "/worlds"``: SpAItial's billed create."""

    constants = [arg.value for arg in call.args if isinstance(arg, ast.Constant)]
    return constants[:2] == ["POST", "/worlds"]


def _api_call_sites(relative: str, source: str) -> dict[str, tuple[str, int]]:
    """Each API-priced call site in one module: ``path::scope::signal`` -> (provider, first line)."""

    if not any(text in source for text in _API_PREFILTER):
        return {}
    tree = ast.parse(source, filename=relative)
    aliases: dict[str, str] = {}
    genai_modules = {"genai"}
    imports_sdk = _API_SDK_IMPORT_TEXT.search(source) is not None
    for node in ast.walk(tree) if imports_sdk else ():
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _API_SDK_IMPORTS.get(node.module or "", ()):
                    aliases[alias.asname or alias.name] = alias.name
                if node.module == "google" and alias.name == "genai":
                    genai_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "google.genai" and alias.asname:
                    genai_modules.add(alias.asname)
    sites: dict[str, tuple[str, int]] = {}

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = (*scope, child.name)
            hit = None
            if isinstance(child, ast.Call):
                target = child.func
                if isinstance(target, ast.Name):
                    name = aliases.get(target.id, target.id)
                    hit = _API_CALLS.get(name)
                    if name == "Client" and target.id in aliases:
                        hit = ("gemini", "gemini_client_construction")
                elif isinstance(target, ast.Attribute):
                    if target.attr in {"Client", "GenerativeModel"} and ast.unparse(target.value) in {
                        *genai_modules, "google.genai"
                    }:
                        hit = ("gemini", "gemini_client_construction")
                    else:
                        hit = _API_CALLS.get(target.attr)
            if hit is None and isinstance(child, ast.Call) and _posts_to_worlds(child):
                hit = ("spaitial", "spaitial_worlds_post")
            if hit is not None:
                pass
            elif (isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name)
                  and child.value.id == "Runner" and child.attr.startswith("run")):
                hit = ("openai", "openai_agents_sdk_runner")
            elif isinstance(child, (ast.List, ast.Tuple)) and _codex_cli_argv(child.elts):
                hit = ("openai", "openai_codex_cli")
            elif isinstance(child, ast.Constant) and isinstance(child.value, str) and "https://" in child.value:
                for provider, pattern in _API_HOSTS.items():
                    if pattern.search(child.value):
                        hit = (provider, provider + "_api_url")
            if hit is not None:
                key = f"{relative}::{'.'.join(scope) or '<module>'}::{hit[1]}"
                sites.setdefault(key, (hit[0], child.lineno))
            visit(child, inner)

    visit(tree, ())
    return sites


def _repository_api_call_sites(root: Path = ROOT) -> dict[str, tuple[str, int]]:
    sites: dict[str, tuple[str, int]] = {}
    for path in _production_python_paths(root):
        sites.update(_api_call_sites(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")))
    return sites


def _functions(tree: ast.AST) -> dict[str, ast.AST]:
    return {
        node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _function_reaches_admission(source: str, name: str) -> bool | None:
    """Whether ``name`` takes an ``admission`` argument, or reaches an admission check by name.

    ``None``: no such function. Names are followed through same-module functions, and a bare
    reference counts (``check = hook or require_paid_resource_admission``).
    """

    try:
        functions = _functions(ast.parse(source))
    except SyntaxError:
        return None
    if name not in functions:
        return None
    reached: set[str] = set()
    pending = [name]
    while pending:
        current = pending.pop()
        if current in reached or current not in functions:
            continue
        reached.add(current)
        node = functions[current]
        arguments = node.args  # type: ignore[attr-defined]
        if any(arg.arg == "admission" for arg in [*arguments.args, *arguments.kwonlyargs]):
            return True
        for child in ast.walk(node):
            used = child.id if isinstance(child, ast.Name) else child.attr if isinstance(child, ast.Attribute) else None
            if used in ADMISSION_CHECKS:
                return True
            if used:
                pending.append(used)
    return False


def _create_world_calls_without_admission(source: str) -> list[int]:
    """Lines of ``create_world(...)`` calls that pass no ``admission=``."""

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
            if name == "create_world" and not any(item.arg == "admission" for item in node.keywords):
                lines.append(node.lineno)
    return lines


def _api_call_site_blockers(
    sites: dict[str, tuple[str, int]], table: dict, root: Path = ROOT, *, exact: bool = True
) -> list[str]:
    """Every API-priced call site is classified; paid ones take or check an admission."""

    if table.get("schema_version") != "paid_api_call_sites.v1" or not isinstance(table.get("sites"), dict):
        return ["paid_api_call_site_table_invalid"]
    rows: dict = table["sites"]
    how = (f"classify it in {API_CALL_SITE_TABLE.relative_to(ROOT).as_posix()} as paid_admitted"
           " (with via, the function making the call, which takes or checks a paid_resource_admission"
           " admission) or not_paid (with reason)")
    blockers: list[str] = []
    for key, (_provider, line) in sorted(sites.items()):
        row = rows.get(key)
        if not isinstance(row, dict):
            blockers.append(f"unclassified_paid_api_call_site:{key} (line {line}): {how}")
            continue
        kind = row.get("class")
        if kind not in API_CALL_SITE_CLASSES:
            blockers.append(f"paid_api_call_site_class_invalid:{key}: {how}")
        elif kind == "not_paid":
            if not str(row.get("reason") or "").strip():
                blockers.append(f"paid_api_call_site_not_paid_reason_missing:{key}")
        else:
            path, _, name = str(row.get("via") or "").partition("::")
            try:
                source = (root / path).read_text(encoding="utf-8")
            except OSError:
                source = ""
            reaches = _function_reaches_admission(source, name) if name else None
            if reaches is None:
                blockers.append(f"paid_api_call_site_via_missing:{key}")
            elif not reaches:
                blockers.append(f"paid_api_call_site_admission_missing:{key}: {path}::{name} neither takes an"
                                " admission nor reaches require_paid_resource_admission")
            if key.endswith("::spaitial_create_world") and _create_world_calls_without_admission(source):
                blockers.append(f"spaitial_create_world_without_admission:{key}")
    if exact:
        blockers.extend(f"stale_paid_api_call_site_row:{key}" for key in sorted(set(rows) - set(sites)))
    return blockers


def _verify_api_call_sites() -> list[str]:
    try:
        table = json.loads(API_CALL_SITE_TABLE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["paid_api_call_site_table_unreadable"]
    return _api_call_site_blockers(_repository_api_call_sites(), table)


def verify() -> list[str]:
    blockers = [*_verify_mutation_surface_contract(), *_verify_api_call_sites()]
    try:
        admission = SHARED_ADMISSION.read_text(encoding="utf-8")
    except OSError:
        return sorted({*blockers, "paid_resource_admission_module_missing"})
    for entry in ("require_paid_resource_admission", "require_paid_resource_admission_grant"):
        if f"def {entry}(" not in admission:
            blockers.append(f"paid_resource_admission_entry_missing:{entry}")
    return sorted(set(blockers))


def main() -> int:
    blockers = verify()
    if blockers:
        for blocker in blockers:
            print(blocker, file=sys.stderr)
        return 2
    print("paid_resource_allocator_verification=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
