"""Look ahead at the production task-evaluation chain before anything is submitted or paid for.

Four consecutive production submissions on 2026-09-05 were blocked by facts that
were knowable before the first one: an operator binding the preparation worker
reads was unset; the preparation unit's sandbox had no write path for the SAM
child queue its driver enqueues into; the SAM execution unit's sandbox had no
write path for the spend-authority ledger the paid allocator consumes; and free
disk sat below the floor every admission reservation requires.  Each cost a
redeploy-resubmit cycle to learn one fact.

This asks those questions first, for every unit in the chain, under each unit's
own sandbox and as its own user.  It rents nothing, submits nothing, and mutates
nothing beyond a probe file it creates and removes in each directory it tests.

Two roles:

``run`` (root, on the control-plane host) reads each deployed unit's effective
properties from systemd, replays the unit's sandbox in a transient unit around
the ``probe`` role, and adds the host-level chain checks: release identity,
owner intents, publisher-source and SAM bindings, hand-off configuration,
credential files, disk admission.

``probe`` (inside the sandbox, as the unit user) computes the import closure of
the unit's entry module from the release tree, resolves every production root
that closure names -- literal roots, environment-derived roots, the code's own
root resolvers -- and reports whether the unit can actually write there, plus
the environment names the closure reads that the unit leaves unset.

Findings are complete, not first-failure: the value is in learning all of it at
once.  Passing here proves the chain's plumbing binds; it proves nothing about
what a GPU run would produce.
"""

from __future__ import annotations

import argparse
import ast
import grp
import hashlib
import importlib
import json
import os
import pwd
import re
import shlex
import shutil
import stat
import subprocess
import sys
import textwrap
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Sandbox probes also run this file directly, without a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blueprint_pipeline.production_preflight_summary import PreflightSummaryError, build_safe_summary, write_safe_summary

SCHEMA_VERSION = "task_evaluation_production_chain_preflight.v1"
RELEASE_LINK = Path("/opt/blueprint/task-evaluation-control-plane")
RELEASES_ROOT = Path("/opt/blueprint/task-evaluation-control-plane-releases")
DEFAULT_PYTHON = "/opt/blueprint/BlueprintCapturePipeline/.venv/bin/python"
SERVICE_ACCOUNT = "blueprint"
PACKAGE = "blueprint_pipeline"
INTAKE_HEALTH_URL = "http://127.0.0.1:8765/api/live-pipeline/health"
DISK_RESERVATION_ROOT = Path("/var/lib/blueprint/pipeline-control-plane/disk-reservations")
DISK_TARGET_ROOT = Path("/var/lib/blueprint")
GIB = 1024**3

CHAIN_UNITS: tuple[str, ...] = (
    "blueprint-pipeline-intake.service",
    "blueprint-pubsub-handoff-listener.service",
    "blueprint-website-tick.service",
    "blueprint-gpu-spend-guard.service",
    "blueprint-provider-billing-reconciler.service",
    "blueprint-control-plane-storage-gc.service",
)


# Directives replayed onto the transient probe unit when the deployed unit (or
# one of its drop-ins) sets them.  Values come from the merged ``systemctl show``
# view so drop-ins are included.
SANDBOX_DIRECTIVES: tuple[str, ...] = (
    "User", "Group", "SupplementaryGroups", "WorkingDirectory", "UMask",
    "ProtectSystem", "ProtectHome", "PrivateTmp", "PrivateDevices", "PrivateUsers",
    "PrivateNetwork", "NoNewPrivileges", "ProtectProc", "ProcSubset",
    "RestrictAddressFamilies", "SystemCallFilter", "SystemCallArchitectures",
    "RestrictNamespaces", "LockPersonality", "MemoryDenyWriteExecute",
    "RestrictRealtime", "RestrictSUIDSGID", "ProtectKernelTunables",
    "ProtectKernelModules", "ProtectKernelLogs", "ProtectControlGroups",
    "ProtectClock", "ProtectHostname", "CapabilityBoundingSet", "ReadWritePaths",
    "ReadOnlyPaths", "InaccessiblePaths", "BindPaths", "BindReadOnlyPaths",
    "TemporaryFileSystem", "ExecPaths", "NoExecPaths",
)
ROOT_LITERAL = re.compile(r'"(/(?:var/lib|var/log|etc|run|opt|srv)/blueprint[^"\s]*)"')
ENV_NAME = re.compile(r'"((?:BLUEPRINT|VAST|PIPELINE|OPENAI|DOCKER|GOOGLE)_[A-Z0-9_]+)"')
SHA_IN_PATH = re.compile(r"(?<![0-9a-f])([0-9a-f]{40})(?![0-9a-f])")
SHA8_IN_INPUT = re.compile(r"-([0-9a-f]{8})-20[0-9]{6}")
WRITTEN_STORAGE_CLASSES = frozenset(
    {"work", "ledger", "cache", "evidence_hot", "evidence_cold", "staging", "scene_workspace"}
)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _finding(severity: str, code: str, **detail: Any) -> dict[str, Any]:
    row = {"severity": severity, "code": code}
    row.update({key: value for key, value in detail.items() if value is not None})
    return row


# --------------------------------------------------------------------------- #
# Source analysis (runs inside the probe, against the release tree)
# --------------------------------------------------------------------------- #


def _module_path(src: Path, name: str) -> Path | None:
    relative = Path(*name.split("."))
    for candidate in (src / relative.with_suffix(".py"), src / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def import_closure(src: Path, entry: str, entry_path: Path | None = None) -> dict[str, Path]:
    """Conservative discovery, including lazy imports; this conveys no path authority."""

    found: dict[str, Path] = {}
    pending: list[tuple[str, Path | None]] = [(entry, entry_path)]
    while pending:
        name, path = pending.pop()
        if name in found:
            continue
        path = path or _module_path(src, name)
        if path is None:
            continue
        found[name] = path
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        is_package = path.name == "__init__.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == PACKAGE:
                        pending.append((alias.name, None))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if not name.startswith(PACKAGE):
                        continue
                    base = name if is_package else name.rpartition(".")[0]
                    for _ in range(node.level - 1):
                        base = base.rpartition(".")[0]
                    target = f"{base}.{node.module}" if node.module else base
                else:
                    target = node.module or ""
                if target.split(".")[0] != PACKAGE:
                    continue
                pending.append((target, None))
                for alias in node.names:
                    pending.append((f"{target}.{alias.name}", None))
    return found


def literal_roots(sources: Mapping[str, str]) -> dict[str, list[str]]:
    roots: dict[str, set[str]] = {}
    for name, text in sources.items():
        for match in ROOT_LITERAL.finditer(text):
            roots.setdefault(match.group(1).rstrip("/"), set()).add(name)
    return {path: sorted(modules) for path, modules in sorted(roots.items())}


def _reads_environment(text: str, start: int) -> bool:
    """True when the quoted name at ``start`` is the argument of an environment read.

    Same line: ``os.environ.get("NAME"``, ``getenv("NAME"``, ``environ["NAME"]`` or a
    ``*_ENV = "NAME"`` constant.  A read split over two lines has only whitespace
    before the name, so the previous line is consulted then.
    """

    line_start = text.rfind("\n", 0, start) + 1
    prefix = text[line_start:start]
    if not prefix.strip():
        previous_start = text.rfind("\n", 0, max(0, line_start - 1)) + 1
        prefix = text[previous_start:line_start]
    return "environ" in prefix or "getenv" in prefix or re.search(r"_ENV\s*=\s*$", prefix.rstrip()) is not None


def environment_names_read(sources: Mapping[str, str]) -> dict[str, list[str]]:
    """Environment names the closure reads, keyed to the modules that read them."""

    names: dict[str, set[str]] = {}
    for name, text in sources.items():
        for match in ENV_NAME.finditer(text):
            if _reads_environment(text, match.start()):
                names.setdefault(match.group(1), set()).add(name)
    return {key: sorted(value) for key, value in sorted(names.items())}


# --------------------------------------------------------------------------- #
# Filesystem probes
# --------------------------------------------------------------------------- #


def _owner(st: os.stat_result) -> dict[str, Any]:
    try:
        user = pwd.getpwuid(st.st_uid).pw_name
    except KeyError:
        user = str(st.st_uid)
    try:
        group = grp.getgrgid(st.st_gid).gr_name
    except KeyError:
        group = str(st.st_gid)
    return {"owner": user, "group": group, "mode": f"{stat.S_IMODE(st.st_mode):04o}"}


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def write_probe(directory: Path) -> dict[str, Any]:
    """Create and remove one exclusive file; report the errno when that fails."""

    marker = directory / f".production-chain-preflight-{os.getpid()}"
    try:
        descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except OSError as exc:
        status = {30: "read_only", 13: "permission_denied"}.get(exc.errno or 0, "error")
        return {"status": status, "errno": exc.errno, "strerror": exc.strerror}
    os.close(descriptor)
    try:
        os.unlink(marker)
    except OSError as exc:
        return {"status": "writable_unlink_failed", "errno": exc.errno, "strerror": exc.strerror}
    return {"status": "writable"}


def path_probe(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    try:
        st = path.lstat()
    except FileNotFoundError:
        ancestor = _existing_ancestor(path)
        verdict: dict[str, Any] = {"exists": False, "nearest_ancestor": str(ancestor)}
        if ancestor.is_dir():
            parent = write_probe(ancestor)
            verdict["status"] = (
                "missing_creatable" if parent["status"] == "writable" else f"missing_not_creatable:{parent['status']}"
            )
        else:
            verdict["status"] = "missing_not_creatable:ancestor_not_directory"
        return verdict
    except OSError as exc:
        return {"exists": None, "status": "stat_failed", "errno": exc.errno, "strerror": exc.strerror}
    verdict = {"exists": True, **_owner(st)}
    if stat.S_ISLNK(st.st_mode):
        verdict["symlink"] = True
        try:
            st = path.stat()
        except OSError as exc:
            verdict["status"] = "dangling_symlink"
            verdict["errno"] = exc.errno
            return verdict
    if stat.S_ISDIR(st.st_mode):
        verdict["kind"] = "directory"
        try:
            with os.scandir(path) as entries:
                next(entries, None)
            verdict["directory_readable"] = True
        except OSError as exc:
            verdict.update(status="unreadable", directory_readable=False, errno=exc.errno)
            return verdict
        verdict.update(write_probe(path))
        return verdict
    verdict["kind"] = "file"
    try:
        with path.open("rb") as stream:
            stream.read(1)
    except OSError as exc:
        verdict["status"] = "unreadable"
        verdict["errno"] = exc.errno
        verdict["strerror"] = exc.strerror
        return verdict
    verdict["status"] = "readable"
    return verdict


# --------------------------------------------------------------------------- #
# Probe role (inside the unit's sandbox)
# --------------------------------------------------------------------------- #


def _classify(path_text: str) -> str | None:
    try:
        module = importlib.import_module(f"{PACKAGE}.control_plane_storage_roots")
        root = module.classify_path(path_text)
    except Exception:  # noqa: BLE001 - classification is advisory
        return None
    return None if root is None else str(root.storage_class)


def _json_paths(value: str) -> list[str]:
    try:
        parsed = json.loads(value)
    except ValueError:
        return []
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str) and node.startswith("/"):
            found.append(node)
        elif isinstance(node, Mapping):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(parsed)
    return found


def _severity_for_directory(
    verdict: Mapping[str, Any], *, storage_class: str | None, in_rw: bool, declared_ro: bool = False
) -> str:
    status = str(verdict.get("status") or "")
    if status == "writable" or status == "readable":
        return "ok"
    if status in {"read_only", "permission_denied", "error", "writable_unlink_failed"}:
        if declared_ro:
            # ReadOnlyPaths is the more specific declaration and systemd honours it
            # over an enclosing ReadWritePaths entry: read-only is the operator's intent.
            return "info"
        if storage_class in {"container", "release"}:
            # A container or release tree is never written by a unit; the code
            # names it only to derive children.  Root ownership there is by design.
            return "info"
        if in_rw or storage_class in WRITTEN_STORAGE_CLASSES:
            return "blocker"
        return "warning"
    if status.startswith("missing_not_creatable"):
        return "warning" if storage_class in WRITTEN_STORAGE_CLASSES or in_rw else "info"
    if status == "missing_creatable":
        return "info"
    if status in {"unreadable", "dangling_symlink", "stat_failed"}:
        return "blocker"
    return "info"


def _in_read_write_paths(path_text: str, read_write: Sequence[str]) -> bool:
    candidate = Path(path_text)
    for entry in read_write:
        root = Path(entry.lstrip("-+"))
        if candidate == root or root in candidate.parents:
            return True
    return False


ADMISSION_IDENTITY_REPLAY = textwrap.dedent(
    """
    import json, sys
    from blueprint_pipeline import paid_resource_allocator as allocator
    blockers, observed = allocator._source_checkout_blockers(sys.argv[1])
    _, identity = allocator._control_plane_checkout_blockers()
    print(json.dumps({
        "blockers": list(blockers), "observed_commit": observed,
        "release_promotion_eligible": identity.get("release_promotion_eligible"),
        "evidence_grade_ceiling": identity.get("evidence_grade_ceiling"),
    }))
    """
)




def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    release = Path(args.release)
    src = release / "src"
    # Run as a script, Python puts this file's own directory (the package
    # directory) first on sys.path.  A bare-name import anywhere in the closure
    # then resolves a package module as a top-level one and its relative imports
    # fail with "no known parent package", which is a probe artefact, not a
    # unit defect.  Import the way the units do: from the release's src root.
    package_dir = Path(__file__).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != package_dir
    ]
    sys.path.insert(0, str(src))
    read_write = shlex.split(args.read_write_paths or "")
    read_only = shlex.split(args.read_only_paths or "")
    active_sha = args.active_sha or ""
    try:
        user = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        user = str(os.getuid())
    umask = os.umask(0)
    os.umask(umask)
    report: dict[str, Any] = {
        "unit": args.unit,
        "entry": args.module,
        "user": user,
        "uid": os.getuid(),
        "home": os.environ.get("HOME"),
        "umask": f"{umask:04o}",
        "python": sys.executable,
        "findings": [],
        "paths": {},
    }
    findings: list[dict[str, Any]] = report["findings"]
    report["coverage"] = {"status": "diagnostic_only", "route": "diagnostic"}

    entry_path = None
    if args.module.endswith(".py"):
        entry_path = release / args.module
    closure = import_closure(src, args.module, entry_path)
    if getattr(args, "worker_module", None):
        closure.update(import_closure(src, args.worker_module))
    report["closure_size"] = len(closure)
    sources = {}
    for name, path in closure.items():
        try:
            sources[name] = path.read_text(encoding="utf-8")
        except OSError:
            continue

    if args.module.startswith(f"{PACKAGE}."):
        try:
            importlib.import_module(args.module)
            report["import"] = "ok"
        except BaseException as exc:  # noqa: BLE001 - any import-time failure is the finding
            report["import"] = f"{type(exc).__name__}: {exc}"[:400]
            findings.append(_finding("blocker", "entry_module_import_failed", module=args.module, error=report["import"]))

    seen: dict[str, dict[str, Any]] = report["paths"]

    def examine(path_text: str, *, source: str, modules: Sequence[str] = (), git_safe_directory: bool = False) -> None:
        path_text = path_text.rstrip("/") or "/"
        row = seen.get(path_text)
        if row is None:
            verdict = path_probe(path_text)
            storage_class = _classify(path_text)
            in_rw = _in_read_write_paths(path_text, read_write)
            declared_ro = _in_read_write_paths(path_text, read_only)
            row = {**verdict, "storage_class": storage_class, "in_read_write_paths": in_rw, "declared_read_only": declared_ro, "sources": []}
            row["severity"] = _severity_for_directory(verdict, storage_class=storage_class, in_rw=in_rw, declared_ro=declared_ro)
            seen[path_text] = row
        row["sources"].append({"source": source, "modules": list(modules)} if modules else {"source": source})
        sha = SHA_IN_PATH.search(path_text)
        if active_sha and sha and sha.group(1) != active_sha and "task-evaluation-control-plane-releases" in path_text:
            if git_safe_directory:
                # A git ``safe.directory`` waiver names another release only to
                # trust that checkout for git, not because this unit's runtime is
                # bound to it.  Keep the finding visible, but as information.
                findings.append(_finding("info", "git_safe_directory_names_other_release", path=path_text, source=source, bound_sha=sha.group(1)))
            else:
                findings.append(_finding("blocker", "path_bound_to_other_release", path=path_text, source=source, bound_sha=sha.group(1)))
        sha8 = SHA8_IN_INPUT.search(path_text)
        if active_sha and sha8 and sha8.group(1) != active_sha[:8] and "/task-evaluation-inputs/" in path_text:
            # Per-release input directories are reused across releases by content
            # identity; the prefix is where the bytes were installed, not a binding.
            findings.append(_finding("info", "input_installed_under_other_release_prefix", path=path_text, source=source, installed_sha8=sha8.group(1)))

    for path_text, modules in literal_roots(sources).items():
        examine(path_text, source="code_literal", modules=modules)

    git_safe_directory_names = _git_safe_directory_value_env_names(os.environ)
    for name, value in sorted(os.environ.items()):
        git_safe_directory = name in git_safe_directory_names
        if value.startswith("/"):
            examine(value, source=f"env:{name}", git_safe_directory=git_safe_directory)
        elif value[:1] in "[{":
            for nested in _json_paths(value):
                examine(nested, source=f"env_json:{name}", git_safe_directory=git_safe_directory)

    resolvers = (
    )
    for module_name, function_name, call_args in resolvers:
        if module_name not in closure:
            continue
        try:
            module = importlib.import_module(module_name)
            resolved = getattr(module, function_name)(*call_args)
        except BaseException as exc:  # noqa: BLE001 - the resolver's refusal is the finding
            findings.append(_finding("blocker", "root_resolver_failed", resolver=f"{module_name}.{function_name}", error=f"{type(exc).__name__}: {exc}"[:300]))
            continue
        if resolved is None:
            findings.append(_finding("warning", "root_resolver_unset", resolver=f"{module_name}.{function_name}"))
            continue
        examine(str(resolved), source=f"resolver:{module_name.rsplit('.', 1)[-1]}.{function_name}", modules=[module_name])
        if str(resolved).startswith("/nonexistent") or str(resolved).startswith("/root/"):
            findings.append(_finding("blocker", "root_resolves_under_protected_home", resolver=f"{module_name}.{function_name}", path=str(resolved)))

    home_users = sorted(name for name, text in sources.items() if "Path.home()" in text or "expanduser(" in text)
    if home_users:
        report["home_users"] = home_users
        home = os.environ.get("HOME") or ""
        if not home or home.startswith("/nonexistent") or not Path(home).is_dir():
            findings.append(_finding("warning", "closure_reads_home_under_protect_home", home=home or None, modules=home_users[:12]))

    unset = {name: modules for name, modules in environment_names_read(sources).items() if not str(os.environ.get(name) or "").strip()}
    report["environment_names_read_but_unset"] = unset

    for path_text, row in seen.items():
        if row["severity"] in {"blocker", "warning"}:
            findings.append(
                _finding(
                    row["severity"],
                    row.get("code") or f"path_{row.get('status')}",
                    path=path_text,
                    storage_class=row.get("storage_class"),
                    in_read_write_paths=row.get("in_read_write_paths"),
                    owner=row.get("owner"),
                    mode=row.get("mode"),
                    errno=row.get("errno"),
                    sources=[entry["source"] for entry in row["sources"]][:6],
                    modules=sorted({m for entry in row["sources"] for m in entry.get("modules", [])})[:8] or None,
                )
            )
    return report


# --------------------------------------------------------------------------- #
# Run role (root on the host)
# --------------------------------------------------------------------------- #


def _systemctl(*args: str) -> str:
    completed = subprocess.run(["systemctl", "--no-pager", *args], capture_output=True, text=True, check=False)
    return completed.stdout


def unit_properties(unit: str) -> dict[str, list[str]]:
    props: dict[str, list[str]] = {}
    for line in _systemctl("show", unit).splitlines():
        key, sep, value = line.partition("=")
        if sep:
            props.setdefault(key, []).append(value)
    return props


def configured_directives(unit: str) -> set[str]:
    names: set[str] = set()
    for line in _systemctl("cat", unit).splitlines():
        stripped = line.strip()
        key, sep, _ = stripped.partition("=")
        if sep and key and not key.startswith("#") and not key.startswith("["):
            names.add(key)
    return names


def _first(props: Mapping[str, list[str]], key: str) -> str:
    values = props.get(key) or [""]
    return values[0]


def _git_safe_directory_value_env_names(environ: Mapping[str, str]) -> set[str]:
    """Environment names that carry a git ``safe.directory`` value.

    A unit hands git its recent release checkouts through the
    ``GIT_CONFIG_COUNT``/``GIT_CONFIG_KEY_<i>``/``GIT_CONFIG_VALUE_<i>`` protocol
    so git waives its ownership refusal in those trees.  A ``safe.directory``
    value that names another release only trusts that checkout for git; it does
    not bind the unit's runtime to that release the way a code literal or a root
    resolver would.  A path finding whose source is one of these should stay
    visible but be informational, not a binding blocker.
    """

    names: set[str] = set()
    for key, value in environ.items():
        match = re.fullmatch(r"GIT_CONFIG_KEY_(\d+)", key)
        if match and value.strip() == "safe.directory":
            names.add(f"GIT_CONFIG_VALUE_{match.group(1)}")
    return names


def entry_module(props: Mapping[str, list[str]]) -> str | None:
    for text in props.get("ExecStart", []):
        match = re.search(r"-m (blueprint_pipeline\.[a-z0-9_]+)|(scripts/[a-z0-9_]+\.py)", text)
        if match:
            return match.group(1) or match.group(2)
    return None


def wrapped_worker(props: Mapping[str, list[str]]) -> str | None:
    for text in props.get("ExecStart", []):
        match = re.search(r"--worker (blueprint_pipeline\.[a-z0-9_]+)", text)
        if match:
            return match.group(1)
    return None


def environment_files(props: Mapping[str, list[str]]) -> list[tuple[str, bool]]:
    files: list[tuple[str, bool]] = []
    for text in props.get("EnvironmentFiles", []):
        match = re.match(r"(\S+) \(ignore_errors=(yes|no)\)", text.strip())
        if match:
            files.append((match.group(1), match.group(2) == "yes"))
    return files


def unit_environment(props: Mapping[str, list[str]]) -> dict[str, str]:
    for text in props.get("Environment", []):
        pairs = shlex.split(text)
        env = {}
        for pair in pairs:
            key, sep, value = pair.partition("=")
            if sep:
                env[key] = value
        return env
    return {}


def _parse_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return env
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[key.strip()] = value
    return env


def effective_environment(props: Mapping[str, list[str]]) -> dict[str, str]:
    """The unit's environment as systemd assembles it: files override Environment=."""

    env = dict(unit_environment(props))
    for path_text, _ignore in environment_files(props):
        env.update(_parse_env_file(Path(path_text)))
    return env


def systemd_run_command(
    *,
    unit: str,
    props: Mapping[str, list[str]],
    directives: set[str],
    python: str,
    script: Path,
    module: str,
    release: Path,
    active_sha: str,
    worker_module: str | None = None,
) -> list[str]:
    slug = re.sub(r"[^a-z0-9]+", "-", unit.removesuffix(".service"))[:40]
    command = [
        "systemd-run", "--wait", "--pipe", "--collect", "--quiet", "--service-type=exec",
        f"--unit=production-chain-preflight-{slug}-{os.getpid()}", "-p", "TimeoutStartSec=300",
    ]
    for name in SANDBOX_DIRECTIVES:
        if name not in directives and name != "User":
            continue
        value = _first(props, name)
        if not value:
            continue
        command.extend(["-p", f"{name}={value}"])
    for path_text, ignore in environment_files(props):
        command.extend(["-p", f"EnvironmentFile={'-' if ignore else ''}{path_text}"])
    for key, value in unit_environment(props).items():
        command.append(f"--setenv={key}={value}")
    command.append(f"--setenv=BLUEPRINT_PRODUCTION_CHAIN_PREFLIGHT_UNIT={unit}")
    # systemd path directives may begin with ``-`` (an optional path that is
    # silently skipped when absent).  Passed as a separate ``--read-only-paths``
    # ``-/x`` pair, argparse reads the leading-dash value as another option and
    # fails the probe with ``expected one argument`` (this blocked the live
    # intake and gpu-spend-guard units, whose ReadOnlyPaths is optional).  The
    # ``--opt=value`` form keeps each value one argv element, so empty,
    # space-joined multi-path and space-containing values all survive intact.
    command.extend(
        [
            "--", python, str(script), "probe", "--unit", unit, "--module", module, "--release", str(release),
            "--active-sha", active_sha,
            f"--read-write-paths={_first(props, 'ReadWritePaths')}",
            f"--read-only-paths={_first(props, 'ReadOnlyPaths')}",
        ]
    )
    if worker_module:
        command.extend(["--worker-module", worker_module])
    return command


def _service_ids(account: str) -> tuple[int, int] | None:
    try:
        record = pwd.getpwnam(account)
    except KeyError:
        return None
    return record.pw_uid, record.pw_gid


def _account_groups(uid: int, gid: int) -> set[int]:
    """The primary group and every supplementary group of the account ``uid`` (``/etc/group``), as the kernel
    gives a unit's process; the primary alone when the account is unknown."""

    try:
        return {gid, *os.getgrouplist(pwd.getpwuid(uid).pw_name, gid)}
    except (KeyError, OSError):
        return {gid}


def _permits(st: os.stat_result, uid: int, groups: set[int], bits: tuple[int, int, int]) -> bool:
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == uid:
        return bool(mode & bits[0])
    return bool(mode & (bits[1] if st.st_gid in groups else bits[2]))


def readable_by(path: Path, uid: int, gid: int, *, traverse: bool = False) -> bool:
    """Discretionary read access as the kernel grants it by mode bits: root bypasses them; otherwise the owner's
    bits, then the group's for the account's primary or any supplementary group, then other's.  ``traverse`` also
    requires search on every parent directory.  POSIX ACLs and a unit's own sandbox are not modelled."""

    try:
        st = path.stat()
        if uid == 0:
            return True
        groups = _account_groups(uid, gid)
        if traverse and not all(_permits(os.stat(parent), uid, groups, (stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH))
                                for parent in path.absolute().parents):
            return False
    except OSError:
        return False
    return _permits(st, uid, groups, (stat.S_IRUSR, stat.S_IRGRP, stat.S_IROTH))


def writable_by(path: Path, uid: int, gid: int) -> bool:
    """Discretionary write access for a non-root service account by mode bits.

    Callers pass the service uid/gid (never 0), so the root bypass in
    ``readable_by`` does not apply and this reports what the ``blueprint`` account
    can actually do to the directory under the real sandbox.
    """

    try:
        st = path.stat()
    except OSError:
        return False
    if uid == 0:
        return True
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == uid:
        return bool(mode & stat.S_IWUSR)
    if st.st_gid == gid:
        return bool(mode & stat.S_IWGRP)
    return bool(mode & stat.S_IWOTH)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def active_release() -> tuple[Path | None, str, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    try:
        release = RELEASE_LINK.resolve(strict=True)
    except OSError:
        findings.append(_finding("blocker", "active_release_link_unresolvable", link=str(RELEASE_LINK)))
        return None, "", findings
    sha = release.name
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        findings.append(_finding("blocker", "active_release_name_not_commit", release=str(release)))
    git_pointer = release / ".git"
    head = ""
    try:
        text = git_pointer.read_text(encoding="utf-8").strip() if git_pointer.is_file() else ""
        gitdir = text.partition("gitdir:")[2].strip()
        if gitdir:
            head = (Path(gitdir) / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        head = ""
    if head and head != sha:
        findings.append(_finding("blocker", "release_worktree_identity_drift", release=str(release), head=head))
    if not head:
        findings.append(_finding("warning", "release_worktree_head_unreadable", release=str(release)))
    return release, sha, findings
















def credential_file_checks(units: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for unit_name, unit in units.items():
        ids = _service_ids(unit.get("user") or "root")
        if ids is None:
            continue
        uid, gid = ids
        for name, value in sorted(unit.get("effective_environment", {}).items()):
            if not (name.endswith("_FILE") or name.endswith("_PATH")) or not value.startswith("/"):
                continue
            if (unit_name, value) in seen:
                continue
            seen.add((unit_name, value))
            path = Path(value)
            if not path.exists():
                severity = "blocker" if name.endswith("_FILE") and ("SECRET" in name or "KEY" in name or "IDENTITY" in name or "CREDENTIAL" in name or "PAT" in name) else "warning"
                findings.append(_finding(severity, "configured_file_missing", unit=unit_name, env=name, path=value))
                continue
            if path.is_file() and not readable_by(path, uid, gid):
                findings.append(_finding("blocker", "configured_file_unreadable_by_service", unit=unit_name, env=name, path=value, **_owner(path.stat())))
            if "SSH_IDENTITY" in name and path.is_file():
                mode = stat.S_IMODE(path.stat().st_mode)
                if mode & 0o077 or path.stat().st_uid != uid:
                    findings.append(_finding("blocker", "ssh_identity_permissions_refused_by_ssh", unit=unit_name, path=value, **_owner(path.stat())))
    return findings


















# Every unit that can allocate Vast (it reaches the adapter); a lane checks the ones it selects.
PAID_ALLOCATION_UNITS: tuple[str, ...] = tuple(f"blueprint-{name}.service" for name in (
    "task-evaluation-launch-dispatcher",
    "rigid-robot-free-probe-runner",
    "pubsub-handoff-listener"))






def disk_admission_check(units: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    # The same floor, liveness rules and measured footprints the ledger itself
    # applies, so a projected refusal is the refusal the chain will meet.
    from . import control_plane_disk_budget as disk_budget
    from .control_plane_capacity_evidence import chain_footprints, footprint_basis

    findings: list[dict[str, Any]] = []
    try:
        usage = shutil.disk_usage(DISK_TARGET_ROOT)
        device = disk_budget.target_device(DISK_TARGET_ROOT)
    except OSError as exc:
        return [_finding("blocker", "disk_usage_unreadable", path=str(DISK_TARGET_ROOT), errno=exc.errno)]
    try:
        floor = disk_budget.floor_bytes(int(usage.total))
        footprints = chain_footprints(DISK_RESERVATION_ROOT)
    except disk_budget.ControlPlaneDiskBudgetError as exc:
        return [_finding("blocker", "disk_admission_configuration_invalid", blocker=str(exc))]
    try:
        reserved, live = disk_budget.live_reservations(DISK_RESERVATION_ROOT, device=device, now=time.time())
    except disk_budget.ControlPlaneDiskBudgetError as exc:
        return [_finding("blocker", "disk_reservations_unreadable", blocker=str(exc))]
    available = max(0, int(usage.free) - floor - reserved)
    refused = sorted(role for role, row in footprints.items() if row["bytes"] > available)
    chain_need = sum(row["bytes"] for row in footprints.values())
    findings.append(
        _finding(
            "blocker" if refused else ("warning" if chain_need > available else "info"),
            "disk_admission_projection",
            free_gib=round(usage.free / GIB, 2),
            floor_gib=round(floor / GIB, 2),
            reserved_gib=round(reserved / GIB, 2),
            live_reservations=live,
            available_gib=round(available / GIB, 2),
            refused_roles=refused or None,
            free_needed_for_one_role_gib=round((floor + footprints["launch_preparation"]["bytes"]) / GIB, 2),
            free_needed_for_whole_chain_gib=round((floor + chain_need) / GIB, 2),
            required_workspace_basis=footprint_basis(footprints),
        )
    )
    return findings


def _verified_false_conditions(props: Mapping[str, list[str]]) -> set[int]:
    """Only an observed failed direct false command establishes this hold.

    ExecCondition arguments and successful/missing exit records cannot grant
    an intentional-hold classification to an otherwise failed required unit.
    """
    if _first(props, "Result") != "exec-condition" or _first(props, "ActiveState") == "failed":
        return set()
    indices = set()
    for index, condition in enumerate(props.get("ExecCondition", [])):
        for record in re.findall(r"\{([^{}]*)\}", condition):
            fields = {}
            for name in ("path", "code", "status", "ignore_errors"):
                match = re.search(r"(?:^|;)\s*" + name + r"=([^;]*?)(?=;|$)", record)
                if match:
                    fields[name] = match.group(1).strip()
            status_text = fields.get("status", "")
            if (fields.get("path") in {"/bin/false", "/usr/bin/false"}
                    and fields.get("code") == "exited" and status_text.isdecimal()
                    and 1 <= int(status_text) <= 254 and fields.get("ignore_errors") != "yes"):
                indices.add(index)
    return indices


def unit_health_checks(units: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for unit_name, unit in units.items():
        props = unit["properties"]
        state = _first(props, "ActiveState")
        result = _first(props, "Result")
        # A skipped ExecCondition (``exec-condition``) is a condition unit working as designed, not a failure.
        hold_conditions = _verified_false_conditions(props)
        held = bool(hold_conditions)
        if state == "failed" or result not in {"success", "", "exec-condition"}:
            findings.append(_finding("warning", "unit_failed_state", unit=unit_name, active_state=state, result=result, exec_main_status=_first(props, "ExecMainStatus")))
        if _first(props, "LoadState") != "loaded":
            findings.append(_finding("blocker", "unit_not_loaded", unit=unit_name, load_state=_first(props, "LoadState")))
        for index, condition in enumerate(props.get("ExecCondition", [])):
            if index in hold_conditions:
                # An ExecCondition that always fails is an operator hold on the
                # unit; the chain stalls there without any queue evidence.
                drop_ins = [p for p in (_first(props, "DropInPaths") or "").split() if p]
                findings.append(_finding("blocker", "unit_execution_hold_present", unit=unit_name, exec_condition=condition[:160], drop_ins=drop_ins or None))
        for trigger in (_first(props, "TriggeredBy") or "").split():
            trigger_state = _first(unit_properties(trigger), "ActiveState")
            if trigger_state != "active":
                required = True
                findings.append(_finding("info" if held or not required else "blocker", "unit_trigger_inactive" if required else "unit_trigger_not_required", unit=unit_name, trigger=trigger, active_state=trigger_state))
    return findings


def intake_check() -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    try:
        with urllib.request.urlopen(  # nosec B310 - fixed loopback http literal
            INTAKE_HEALTH_URL, timeout=10
        ) as response:
            status = response.status
    except Exception as exc:  # noqa: BLE001
        findings.append(_finding("blocker", "intake_health_route_unreachable", url=INTAKE_HEALTH_URL, error=str(exc)[:200]))
        return findings
    if status != 200:
        findings.append(_finding("blocker", "intake_health_route_not_ok", url=INTAKE_HEALTH_URL, status=status))
    return findings


def append_history(path: Path, report: Mapping[str, Any], *, blockers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Append one bounded line per run so blocker drift is visible over time."""

    row = {
        "generated_at": report.get("generated_at"),
        "active_sha": report.get("active_sha"),
        "blocker_count": len(blockers),
        "warning_count": report.get("warning_count"),
        "blocker_codes": sorted({str(f.get("code")) for f in blockers}),
    }
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
    return row






def run_chain(args: argparse.Namespace) -> int:
    if os.geteuid() != 0:
        print("run must execute as root on the control-plane host", file=sys.stderr)
        return 3
    report: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "generated_at": _now(), "units": {}, "host_findings": []}
    release, active_sha, findings = active_release()
    report["active_release"] = str(release) if release else None
    report["active_sha"] = active_sha
    report["host_findings"].extend(findings)
    ids = _service_ids(SERVICE_ACCOUNT)
    if ids is None:
        report["host_findings"].append(_finding("blocker", "service_account_missing", account=SERVICE_ACCOUNT))
        ids = (0, 0)
    script = Path(args.probe_script or __file__).resolve()
    units: dict[str, dict[str, Any]] = report["units"]
    selected = list(args.unit) if args.unit else list(CHAIN_UNITS)
    for unit_name in selected:
        props = unit_properties(unit_name)
        if not props or _first(props, "LoadState") == "not-found":
            units[unit_name] = {"properties": props, "findings": [_finding("blocker", "unit_not_found", unit=unit_name)], "user": None}
            continue
        module = entry_module(props)
        env = effective_environment(props)
        entry: dict[str, Any] = {
            "properties": props,
            "user": _first(props, "User") or "root",
            "entry_module": module,
            "environment_files": environment_files(props),
            "effective_environment": env,
            "read_write_paths": _first(props, "ReadWritePaths").split(),
            "findings": [],
        }
        units[unit_name] = entry
        entry["configuration_sha256"] = hashlib.sha256(json.dumps({"properties": props, "environment": env}, sort_keys=True).encode()).hexdigest()
        entry["coverage"] = {"status": "unknown", "reason": "sandbox_not_observed"}
        if module is None:
            entry["findings"].append(_finding("warning", "entry_module_unrecognised", unit=unit_name))
            continue
        if release is None or args.skip_sandbox:
            continue
        python = env.get("BLUEPRINT_TASK_EVALUATION_CONTROL_PLANE_PYTHON") or DEFAULT_PYTHON
        command = systemd_run_command(
            unit=unit_name, props=props, directives=configured_directives(unit_name), python=python, script=script,
            module=module, release=release, active_sha=active_sha,
            worker_module=wrapped_worker(props),
        )
        entry["sandbox_command_directives"] = [item for item in command if item.startswith(tuple(f"{d}=" for d in SANDBOX_DIRECTIVES))]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
        stdout = completed.stdout.strip()
        try:
            probe = json.loads(stdout[stdout.index("{") :]) if "{" in stdout else None
        except ValueError:
            probe = None
        if probe is None:
            entry["findings"].append(
                _finding("blocker", "sandbox_probe_failed", unit=unit_name, returncode=completed.returncode, stderr=completed.stderr.strip()[-600:], stdout=stdout[-300:])
            )
            continue
        entry["probe"] = probe
        entry["coverage"] = probe.get("coverage", {"status": "unknown"})
        entry["findings"].extend(probe.get("findings", []))

    report["host_findings"].extend(credential_file_checks(units))
    report["host_findings"].extend(disk_admission_check(units))
    report["host_findings"].extend(unit_health_checks(units))
    report["host_findings"].extend(intake_check())

    # Effective environments carry secrets by reference only, but strip values
    # whose names say secret before anything is written or printed.
    for entry in units.values():
        entry["effective_environment"] = {
            key: ("<redacted>" if re.search(r"SECRET|TOKEN|PASSWORD|API_KEY(?!_FILE|_ID)", key) else value)
            for key, value in entry.get("effective_environment", {}).items()
        }
        entry.pop("properties", None)

    blockers = [(None, f) for f in report["host_findings"] if f["severity"] == "blocker"]
    warnings = [(None, f) for f in report["host_findings"] if f["severity"] == "warning"]
    for unit_name, entry in units.items():
        blockers.extend((unit_name, f) for f in entry.get("findings", []) if f["severity"] == "blocker")
        warnings.extend((unit_name, f) for f in entry.get("findings", []) if f["severity"] == "warning")
    report["blocker_count"] = len(blockers)
    report["warning_count"] = len(warnings)
    summary_error = None
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        raw_report_bytes = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()
        # Raw environments/references remain private even with a permissive
        # interactive umask. The public projection has an independent schema.
        if path.is_symlink():
            raise PreflightSummaryError("preflight_raw_report_symlink_refused")
        path.write_bytes(raw_report_bytes)
        path.chmod(0o600)
        try:
            summary = build_safe_summary(report, raw_report_bytes=raw_report_bytes)
            write_safe_summary(path.parent / "public" / "summary.json", summary, private_parent=path.parent)
        except PreflightSummaryError as error:
            summary_error = str(error)
        except OSError:
            summary_error = "preflight_safe_summary_io_failed"
    if getattr(args, "history_out", None):
        append_history(Path(args.history_out), report, blockers=[f for _s, f in blockers])
        Path(args.history_out).chmod(0o600)

    def line(scope: str | None, finding: Mapping[str, Any]) -> str:
        detail = {k: v for k, v in finding.items() if k not in {"severity", "code"}}
        text = json.dumps(detail, sort_keys=True, default=str)
        return f"  [{scope or 'host'}] {finding['code']} {text[:420]}"

    print(f"production chain preflight @ {report['generated_at']} active={active_sha[:12]} units={len(units)}")
    print(f"BLOCKERS ({len(blockers)}):")
    for scope, finding in blockers:
        print(line(scope, finding))
    print(f"WARNINGS ({len(warnings)}):")
    for scope, finding in warnings:
        print(line(scope, finding))
    if summary_error:
        print(summary_error)
    if args.show_unset:
        for unit_name, entry in units.items():
            unset = entry.get("probe", {}).get("environment_names_read_but_unset", {})
            if unset:
                print(f"  [{unit_name}] read-but-unset: {', '.join(sorted(unset))[:900]}")
    return 2 if blockers or summary_error else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="role", required=True)
    run = sub.add_parser("run", help="root: probe every chain unit under its own sandbox and run the host checks")
    run.add_argument("--unit", action="append", help="restrict to these units (repeatable)")
    run.add_argument("--json-out")
    run.add_argument("--history-out")
    run.add_argument("--probe-script", help="path of this file as visible inside the sandboxes")
    run.add_argument("--skip-sandbox", action="store_true")
    run.add_argument("--show-unset", action="store_true")
    run.set_defaults(func=run_chain)
    probe = sub.add_parser("probe", help="inside a sandbox: report what this unit can reach")
    probe.add_argument("--unit", required=True)
    probe.add_argument("--module", required=True)
    probe.add_argument("--worker-module")
    probe.add_argument("--release", required=True)
    probe.add_argument("--active-sha", default="")
    probe.add_argument("--read-write-paths", default="")
    probe.add_argument("--read-only-paths", default="")
    probe.set_defaults(func=lambda ns: print(json.dumps(run_probe(ns), sort_keys=True, default=str)) or 0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
