"""The simulation package a deployment company downloads, and its 3D view: made from SpAItial's exports.

One zip per job (``zip_spaitial_mujoco_isaac_urdf_glb_success_rule``, at most 512 MiB) and one ``scene.glb`` for
the site's 3D view (at most 256 MiB). The plan is ``docs/architecture/proxima-only-pipeline.md``, "The package a
company downloads" and "Wire contract".

```
README.txt          what is in it, how to open each, the flags (Blueprint's own fixed text)
success_rule.json   the site's numeric criteria, neutral only (never the site's own words)
objects.json        SpAItial's per-object estimates as it returned them, nothing added
mujoco/             simulation_mujoco.zip, unpacked
isaac_sim/          simulation_isaac_usd.zip, unpacked      (the first to go when the zip is over the limit)
urdf/               simulation_urdf.zip, unpacked           (the second)
glb/                segmented_scene.zip, unpacked
```

Over the limit the zip loses ``isaac_sim/`` first, then ``urdf/``, each flagged and named in the README; still over
it is ``SceneTooLarge`` (the job ends ``simulation_scene_too_large``). The job's object is never claimed
(``job_object_not_identified`` is always a flag): Proxima-1 separates every filmed object and names none.

Everything that leaves the host goes through the shared outbound scan (``outbound_file_scan``): a file kind the
writer knows (USD, usdz, PNG, JPEG) is written again by ``outbound_file_writer`` and never copied, then the whole
staged tree and the 3D view are scanned for ids, keys, host paths, links and the site's identity. A finding
refuses the package (``PackageRefused``, privacy: fail closed).

The store is the kept ``website_company_simulation_store`` (manifest, lock, reader); the bytes go to the private
artifact store and the WebApp is told through the signed ``company-simulation`` operation. Nothing here pays.
"""
from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from . import company_share_permission as permission
from . import website_company_simulation_store as store
from .common import write_json
from .decision_evidence_contracts import canonical_digest, cross_runtime_canonical_digest

logger = logging.getLogger(__name__)

PACKAGE_SCHEMA = "website_company_simulation.v2"
ACCEPTANCE_SCHEMA = "website_company_simulation_acceptance.v1"
FORMAT = "zip_spaitial_mujoco_isaac_urdf_glb_success_rule"
BUILDER_REVISION = "website_simulation_package_builder.v1"
MAX_PACKAGE_BYTES = store.MAX_PACKAGE_BYTES
MAX_VIEWER_BYTES = store.MAX_VIEWER_BYTES
#: The flags a company may be told, exactly the WebApp's list (``COMPANY_SIMULATION_FLAGS``), in its order.
FLAGS = ("intrinsics_estimated", "job_object_not_identified", "isaac_sim_dropped_for_size", "urdf_dropped_for_size",
         "viewer_too_large")
#: Export type -> the folder of the package it is unpacked into, in the order they are dropped for size (last first).
FOLDERS = {"mujoco": "mujoco", "isaac-usd": "isaac_sim", "urdf": "urdf", "segmented-glb": "glb"}
DROPPED_FOR_SIZE = ("isaac_sim", "urdf")  # the order they go
DROP_FLAGS = {"isaac_sim": "isaac_sim_dropped_for_size", "urdf": "urdf_dropped_for_size"}
TOP_LEVEL_FILES = ("README.txt", "success_rule.json", "objects.json")
#: What one unpacked export may be: a bound on what a zip can inflate to, whatever its own header says.
MAX_UNPACKED_BYTES = 4 * 1024 * 1024 * 1024
MAX_MEMBERS = 20_000
MAX_JSON_BYTES = 16 * 1024 * 1024
_MEMBER_PART = re.compile(r"[A-Za-z0-9._+() @=,-]{1,200}")
_TASK_FAMILY = re.compile(r"[a-z][a-z0-9_]{0,63}")
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
_ACCOUNT_KEYS = frozenset({"accepted_by", "account_id", "user_id", "uid", "owner_id", "owner_uid", "created_by",
                           "capture_owner_user_id"})
_KEY_KEYS = frozenset({"delivery_key", "producer_delivery_key", "upload_token", "token", "session_token"})
_RIGHTS_REFUSALS = permission.RIGHTS_REFUSALS


class PackageRefused(ValueError):
    """The package may not leave: something in it names the site or the host, or a file cannot be written safely."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


class SceneTooLarge(ValueError):
    """The zip is over the limit even without ``isaac_sim/`` and ``urdf/`` (``simulation_scene_too_large``)."""


class CompanySimulationBusy(RuntimeError):
    """Another pass (or withdrawal deletion) holds this capture's simulation lock."""


# --- the files Blueprint writes itself --------------------------------------------------------------------------

def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def success_rule(criteria: Any, task_family: Any) -> dict[str, Any]:
    """The neutral numbers of the site's success criteria, and nothing else.

    From the task context's ``success_criteria`` only ``successRate`` (percent), ``cycleTimeSeconds`` and
    ``unknown`` are read, and only as numbers and a boolean; ``successDefinition`` is the site's own sentence and
    never goes in. ``task_family`` goes in only as a short lower-case code.
    """
    source = criteria if isinstance(criteria, Mapping) else {}
    unknown = source.get("unknown")
    return {"schema_version": "website_company_simulation_success_rule.v1",
            "task_family": task_family if isinstance(task_family, str) and _TASK_FAMILY.fullmatch(task_family) else None,
            "criteria": {"success_rate_percent": _number(source.get("successRate")),
                         "cycle_time_seconds": _number(source.get("cycleTimeSeconds")),
                         "unknown": unknown if isinstance(unknown, bool) else True},
            "note": "Numbers the site gave for the job, as given. They are not a result and not a promise."}


def objects_record(properties: Any, curation: Any) -> dict[str, Any]:
    """SpAItial's per-object estimates as it returned them (``properties``: materials, masses, dimensions;
    ``curation``: roles and rationale), wrapped and attributed, never merged, completed or guessed."""
    return {"schema_version": "website_company_simulation_objects.v1", "source": "spaitial_proxima_1",
            "note": "Estimates made by the reconstruction provider from the video. Blueprint added nothing.",
            "properties": properties, "curation": curation}


def readme(*, folders: Sequence[str], flags: Sequence[str], viewer: bool) -> str:
    """Blueprint's fixed text: what the folders are, how to open each, what the flags mean. No site text."""
    lines = [
        "SIMULATION OF THE SITE",
        "",
        "This is a simulation of the place the site filmed, made from that video. It is an estimate. Nobody ran a",
        "robot in it, and it does not show that any robot can do the job.",
        "",
        "Everything is in metres.",
        "",
        "What is in this download",
        "",
        "  README.txt         this file",
        "  success_rule.json  the numbers the site gave for what counts as done (no free text)",
        "  objects.json       the per-object estimates the reconstruction provider returned: role, mass,",
        "                     material, dimensions. They are estimates, as returned.",
    ]
    described = {
        "mujoco": ["  mujoco/            the scene as MJCF for MuJoCo 3 or later: open the scene.xml inside it"],
        "isaac_sim": ["  isaac_sim/         the scene as OpenUSD with PhysX, for NVIDIA Isaac Sim"],
        "urdf": ["  urdf/              one .urdf file for each object, and scene_layout.json that places them"],
        "glb": ["  glb/               the room as one GLB and each object as its own GLB"],
    }
    for folder in ("mujoco", "isaac_sim", "urdf", "glb"):
        if folder in folders:
            lines += described[folder]
    lines.append("")
    if viewer:
        lines += ["The 3D view on the job's page shows the same scene as one GLB.", ""]
    notes = {
        "job_object_not_identified": ("The job's object is not marked. The reconstruction separates every filmed object "
                                      "into its own body and names none, so this download does not say which body is "
                                      "the one the job moves."),
        "intrinsics_estimated": ("The camera's field of view was not in the video's own data, so it was estimated. "
                                 "Sizes may be off by a few percent."),
        "isaac_sim_dropped_for_size": ("isaac_sim/ is not in this download: with it the download would have been over "
                                       "its size limit. mujoco/, urdf/ and glb/ hold the same scene."),
        "urdf_dropped_for_size": ("urdf/ is not in this download: with it the download would have been over its "
                                  "size limit. mujoco/ and glb/ hold the same scene."),
        "viewer_too_large": "The 3D view of the scene is not available: its file is too large to show in a browser.",
    }
    present = [flag for flag in FLAGS if flag in flags]
    if present:
        lines += ["Read this first", ""]
        for flag in present:
            lines += [f"  - {notes[flag]}"]
        lines.append("")
    return "\n".join(lines) + "\n"


# --- unpacking an export ----------------------------------------------------------------------------------------

def _safe_member(name: str) -> PurePosixPath:
    pure = PurePosixPath(name)
    if (not name or name.startswith("/") or "\\" in name or "\x00" in name or pure.is_absolute()
            or any(part in ("", ".", "..") or not _MEMBER_PART.fullmatch(part) for part in pure.parts)):
        raise PackageRefused("website_company_simulation_member_name_invalid")
    return pure


def unpack_export(archive_path: Path, target: Path) -> list[str]:
    """Unpack one SpAItial export zip into ``target``: safe names only, no links, bounded in size and number.

    A file of a kind ``outbound_file_writer`` knows is written again (never copied); every other file is copied in
    as it came, and the scan reads it afterwards. Returns the relative names written.
    """
    from .outbound_file_writer import USD_LAYER_SUFFIXES, WriteRefused, write_file
    written: list[str] = []
    rewritten = USD_LAYER_SUFFIXES | {".usdz", ".png", ".jpg", ".jpeg"}
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if len(members) > MAX_MEMBERS or sum(info.file_size for info in members) > MAX_UNPACKED_BYTES:
                raise PackageRefused("website_company_simulation_export_too_large_to_unpack")
            target.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="outbound-write-", dir=target.parent) as scratch:
                for info in members:
                    if info.is_dir():
                        continue
                    if stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 0x1:
                        raise PackageRefused("website_company_simulation_member_not_a_plain_file")
                    pure = _safe_member(info.filename)
                    destination = target.joinpath(*pure.parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        raise PackageRefused("website_company_simulation_member_name_repeated")
                    suffix = destination.suffix.lower()
                    if suffix in rewritten:
                        raw = Path(scratch) / "member"
                        written_bytes = 0
                        with archive.open(info) as source, raw.open("wb") as out:
                            while chunk := source.read(1 << 20):
                                written_bytes += len(chunk)
                                if written_bytes > MAX_UNPACKED_BYTES:
                                    raise PackageRefused("website_company_simulation_export_too_large_to_unpack")
                                out.write(chunk)
                        raw_named = Path(scratch) / ("member" + suffix)
                        raw.replace(raw_named)
                        try:
                            write_file(raw_named, destination, scratch=Path(scratch))
                        except WriteRefused as error:
                            raise PackageRefused("website_company_simulation_file_cannot_be_written",
                                                 error.detail) from None
                        except ImportError:
                            raise PackageRefused("website_company_simulation_usd_reader_unavailable") from None
                        finally:
                            raw_named.unlink(missing_ok=True)
                    else:
                        copied = 0
                        with archive.open(info) as source, destination.open("wb") as out:
                            while chunk := source.read(1 << 20):
                                copied += len(chunk)
                                if copied > MAX_UNPACKED_BYTES:
                                    raise PackageRefused("website_company_simulation_export_too_large_to_unpack")
                                out.write(chunk)
                    written.append(pure.as_posix())
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError) as error:
        raise PackageRefused("website_company_simulation_export_unreadable", type(error).__name__) from None
    if not written:
        raise PackageRefused("website_company_simulation_export_empty")
    return sorted(written)


# --- what must never leave --------------------------------------------------------------------------------------

def _read(path: Path) -> dict[str, Any]:
    return permission.read_json(Path(path))


def _walk_values(value: Any, keys: frozenset[str]) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in keys and isinstance(item, str):
                yield item
            else:
                yield from _walk_values(item, keys)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_values(item, keys)


def secret_literals(capture_root: Path) -> list[tuple[str, str]]:
    """The job's own ids, account ids and keys, each with the kind printed in a finding (never the value)."""
    root = Path(capture_root)
    identity = permission.capture_identity(root)
    records = [_read(root / name) for name in (
        "capture_descriptor.json", "raw/manifest.json", "raw/capture_upload_complete.json",
        "pipeline_staging_manifest.json", "pipeline_job_ledger.json", "pipeline/website_task_context.json")]
    found = [(identity[key], "a job id") for key in ("request_id", "scene_id", "capture_id")]
    core = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", identity["request_id"])
    if core:
        found += [(core.group(0), "a job id"), (core.group(0).replace("-", ""), "a job id")]
    for record in records:
        found += [(value, "a job id") for value in _walk_values(record, frozenset({"site_submission_id", "intent_id",
                                                                                     "scene_intent_id", "site_id"}))]
        found += [(value, "an account id") for value in _walk_values(record, _ACCOUNT_KEYS)]
        found += [(value, "a delivery key") for value in _walk_values(record, _KEY_KEYS)]
    # Short words ("system", "operator") are roles, not ids: an id here is at least eight characters.
    return [(value, kind) for value, kind in found if len(value) >= 8 and not re.fullmatch(r"[a-z_]+", value)]


def scan_literals(capture_root: Path) -> list[tuple[bytes, str]]:
    """Everything the outbound scan looks for in this job's files: its ids and keys, and the site's identity."""
    from .outbound_file_scan import capture_site_identity, literal_forms
    return [*literal_forms(secret_literals(capture_root)), *capture_site_identity(capture_root)]


# --- building ---------------------------------------------------------------------------------------------------

@dataclass
class BuiltPackage:
    """A package built and scanned: where its zip (and 3D view) are, and what the record says about them."""

    path: Path
    digest: str
    size_bytes: int
    files: list[str]
    flags: list[str]
    viewer: dict[str, Any] | None
    viewer_path: Path | None
    folders: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    return permission.sha256_file(path)


def _zip_tree(staging: Path, output: Path, include: Sequence[str]) -> int:
    """The staged tree's top-level entries in ``include`` as one deflated zip: sorted, fixed times, plain files."""
    names = sorted(path.relative_to(staging).as_posix() for path in staging.rglob("*")
                   if path.is_file() and path.relative_to(staging).parts[0] in include)
    partial = output.with_name(output.name + ".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in names:
            info = zipfile.ZipInfo(name, date_time=_ZIP_EPOCH)
            info.compress_type, info.create_system, info.external_attr = zipfile.ZIP_DEFLATED, 3, 0o100644 << 16
            info.file_size = (staging / name).stat().st_size
            with (staging / name).open("rb") as stream, archive.open(info, "w", force_zip64=True) as member:
                shutil.copyfileobj(stream, member, 8 << 20)
    os.replace(partial, output)
    return output.stat().st_size


def _scan(staging: Path, literals: Sequence[tuple[bytes, str]], scratch: Path) -> None:
    from .outbound_file_scan import scan_tree
    findings = scan_tree(staging, literals, scratch=scratch, words_except=("README.txt",))
    if findings:
        raise PackageRefused("website_company_simulation_file_names_the_site", findings[0].sentence())


def build_package(*, work: Path, output: Path, exports: Mapping[str, Path | None], properties: Any, curation: Any,
                  success_criteria: Any, task_family: Any, bundle_flags: Sequence[str] = (),
                  scene_glb: Path | None = None, viewer_too_large: bool = False,
                  literals: Sequence[tuple[bytes, str]] = (), max_bytes: int = MAX_PACKAGE_BYTES,
                  max_viewer_bytes: int = MAX_VIEWER_BYTES) -> BuiltPackage:
    """Stage, write, scan and zip the package to ``output``.

    ``exports`` maps each export type to its downloaded zip, or None when it was too large to fetch (it is then
    dropped and flagged when it is ``isaac-usd`` or ``urdf``; ``mujoco`` or ``segmented-glb`` missing is
    ``SceneTooLarge``). Raises ``PackageRefused`` (a finding, an unsafe member, a file that cannot be written) or
    ``SceneTooLarge``. Writes only under ``work`` and to ``output``.
    """
    flags = {"job_object_not_identified"}
    flags.update(flag for flag in bundle_flags if flag in FLAGS)
    if viewer_too_large:
        flags.add("viewer_too_large")
    staging, scratch = Path(work) / "package", Path(work) / "scan"
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(scratch, ignore_errors=True)
    staging.mkdir(parents=True, mode=0o750)
    scratch.mkdir(parents=True, mode=0o700)
    present: list[str] = []
    for kind, folder in FOLDERS.items():
        archive = exports.get(kind)
        if archive is None:
            if folder in DROP_FLAGS:
                flags.add(DROP_FLAGS[folder])
                continue
            raise SceneTooLarge(kind)
        unpack_export(Path(archive), staging / folder)
        present.append(folder)
    for name, value in (("success_rule.json", success_rule(success_criteria, task_family)),
                        ("objects.json", objects_record(properties, curation))):
        (staging / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (staging / "README.txt").write_text("", encoding="utf-8")
    _scan(staging, literals, scratch)

    viewer_info: dict[str, Any] | None = None
    viewer_path: Path | None = None
    if scene_glb is not None and not viewer_too_large:
        glb = Path(scene_glb)
        size = glb.stat().st_size
        if size > max_viewer_bytes:
            flags.add("viewer_too_large")
        else:
            from .outbound_file_scan import scan_file
            finding = scan_file(glb, "scene.glb", list(literals), scratch)
            if finding:
                raise PackageRefused("website_company_simulation_file_names_the_site", finding.sentence())
            viewer_path = glb
            viewer_info = {"format": "glb", "content_type": store.VIEWER_CONTENT_TYPE, "digest": _sha256(glb),
                           "size_bytes": size}

    dropped = [folder for folder in DROPPED_FOR_SIZE if folder not in present]
    keep = [*TOP_LEVEL_FILES, *present]
    size = 0
    while True:
        ordered_flags = [flag for flag in FLAGS if flag in flags]
        (staging / "README.txt").write_text(readme(folders=present, flags=ordered_flags, viewer=viewer_info is not None),
                                            encoding="utf-8")
        size = _zip_tree(staging, Path(output), keep)
        if size <= max_bytes:
            break
        droppable = next((folder for folder in DROPPED_FOR_SIZE if folder in present), None)
        if droppable is None:
            Path(output).unlink(missing_ok=True)
            raise SceneTooLarge("package")
        present.remove(droppable)
        keep.remove(droppable)
        flags.add(DROP_FLAGS[droppable])
        dropped.append(droppable)
        shutil.rmtree(staging / droppable, ignore_errors=True)
    ordered_flags = [flag for flag in FLAGS if flag in flags]
    top = [name for name in TOP_LEVEL_FILES] + [f"{folder}/" for folder in present]
    return BuiltPackage(path=Path(output), digest=_sha256(Path(output)), size_bytes=size, files=top,
                        flags=ordered_flags, viewer=viewer_info, viewer_path=viewer_path, folders=present)


# --- the record the WebApp keeps --------------------------------------------------------------------------------

def simulation_revision(*, world_request_id: str, built: BuiltPackage) -> str:
    """What makes a package this one: the builder, the world it came from and the bytes it holds."""
    return canonical_digest({"builder": BUILDER_REVISION, "format": FORMAT, "world_request_id": world_request_id,
                             "package_digest": built.digest, "viewer_digest": (built.viewer or {}).get("digest")})


def package_record(*, identity: Mapping[str, str], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What the WebApp may store: the package's identity, never a path, object key or person."""
    built, basis = manifest["package"], manifest["permission"]
    value = {"schema_version": PACKAGE_SCHEMA, "capture_id": identity["capture_id"],
             "simulation_revision": manifest["simulation_revision"], "state": "ready", "format": FORMAT,
             "content_type": store.CONTENT_TYPE, "digest": built["digest"], "size_bytes": built["size_bytes"],
             "files": list(built["files"]), "permission_basis": basis["permission_basis"],
             "statement_version": basis["statement_version"], "updated_at_epoch": int(manifest["built_at_epoch"]),
             "object_included": False, "viewer": manifest.get("viewer"), "flags": list(built["flags"])}
    value["simulation_digest"] = cross_runtime_canonical_digest(value)
    return value


# --- storing and publishing -------------------------------------------------------------------------------------

@contextmanager
def package_lock(capture_root: Path) -> Iterator[None]:
    directory = Path(capture_root).joinpath(*store.DIRECTORY)
    if not directory.parent.is_dir() or directory.parent.is_symlink():
        raise ValueError("website_company_simulation_capture_changed")  # a retired capture is never re-created
    directory.mkdir(mode=0o750, exist_ok=True)
    descriptor = os.open(directory / store.LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("website_company_simulation_lock_unsafe")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CompanySimulationBusy("website_company_simulation_busy") from None
        yield


def archive_package(path: Path, *, identity: Mapping[str, str]) -> dict[str, Any]:
    """The private artifact store only, never the legacy fallback, with its bytes proven."""
    from .artifact_object_store import (
        publish_configured_scene_artifact,
        verify_dedicated_artifact_store,
    )
    verify_dedicated_artifact_store()
    filename = store.package_filename(identity["capture_id"], identity["request_id"])
    reference = publish_configured_scene_artifact(path=path, artifact_kind=store.ARTIFACT_KIND, filename=filename)
    return {"uri": reference["uri"], "digest": reference["digest"], "size_bytes": reference["size_bytes"],
            "filename": filename}


def archive_viewer(path: Path, *, identity: Mapping[str, str]) -> dict[str, Any]:
    from .artifact_object_store import (
        publish_configured_scene_artifact,
        verify_dedicated_artifact_store,
    )
    verify_dedicated_artifact_store()
    filename = store.viewer_filename(identity["capture_id"], identity["request_id"])
    reference = publish_configured_scene_artifact(path=path, artifact_kind=store.VIEWER_ARTIFACT_KIND,
                                                  filename=filename)
    return {"uri": reference["uri"], "digest": reference["digest"], "size_bytes": reference["size_bytes"],
            "filename": filename}


def deliver_record(record: Mapping[str, Any], *, identity: Mapping[str, str]) -> None:
    """Tell the WebApp through the signed ``company-simulation`` operation; it must answer with this record's digests."""
    from .website_task_context import website_webapp_request
    acceptance = website_webapp_request(capture_id=identity["capture_id"], operation="company-simulation", payload={
        "request_id": identity["request_id"], "scene_id": identity["scene_id"], "simulation": dict(record)})
    if (acceptance.get("schema_version") != ACCEPTANCE_SCHEMA or acceptance.get("accepted") is not True
            or acceptance.get("simulation_revision") != record["simulation_revision"]
            or acceptance.get("simulation_digest") != record["simulation_digest"]):
        raise ValueError("website_company_simulation_acceptance_invalid")


def _viewer_pending(manifest: Mapping[str, Any]) -> bool:
    record = manifest.get("viewer_archive")
    return isinstance(record, Mapping) and record.get("retraction") == "pending" and isinstance(record.get("uri"), str)


def retraction_pending(manifest: Mapping[str, Any]) -> bool:
    return permission.retraction_pending(manifest) or _viewer_pending(manifest)


def take_back(manifest: dict[str, Any], manifest_path: Path, retract: Callable[[str], None]) -> bool:
    """The package and its 3D view taken back, each retraction recorded before its deletion (retried if it fails)."""
    done = permission.take_back(manifest, manifest_path, retract)
    viewer = manifest.get("viewer_archive")
    if isinstance(viewer, Mapping) and isinstance(viewer.get("uri"), str) and not viewer.get("retracted"):
        manifest["viewer_archive"] = {**viewer, "retraction": "pending"}
        write_json(manifest_path, manifest)
        try:
            retract(viewer["uri"])
        except Exception as error:  # noqa: BLE001 - storage errors retry on the next pass
            manifest["viewer_archive"] = {**manifest["viewer_archive"], "retraction_error": permission.reason_code(error)}
            write_json(manifest_path, manifest)
            return False
        manifest["viewer_archive"] = {**{key: value for key, value in manifest["viewer_archive"].items()
                                         if key not in ("retraction", "retraction_error")}, "retracted": True}
        write_json(manifest_path, manifest)
    return done


def _hidden(record: Any) -> bool:
    return not isinstance(record, Mapping) or permission.hidden(record)


def published(manifest: Mapping[str, Any], built_digest: str, viewer_digest: str | None) -> bool:
    """The manifest holds this package archived, visible and delivered."""
    archive = manifest.get("archive") or {}
    delivered = manifest.get("delivered") or {}
    viewer_ok = viewer_digest is None or (isinstance(manifest.get("viewer_archive"), Mapping)
                                          and manifest["viewer_archive"].get("digest") == viewer_digest
                                          and not _hidden(manifest["viewer_archive"]))
    return (manifest.get("schema_version") == store.MANIFEST_SCHEMA and archive.get("digest") == built_digest
            and not _hidden(archive) and viewer_ok
            and delivered.get("simulation_digest") == manifest.get("simulation_digest"))


def publish(root: Path, built: BuiltPackage, *, world_request_id: str, basis: Mapping[str, Any],
            now: Callable[[], float] = time.time,
            archive: Callable[..., dict[str, Any]] = archive_package,
            archive_view: Callable[..., dict[str, Any]] = archive_viewer,
            retract: Callable[[str], None] = permission.retract_object,
            deliver: Callable[..., None] = deliver_record,
            withdrawn: Callable[[Path], bool] | None = None,
            rights_still_hold: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Archive the package (and the 3D view), keep its manifest and deliver its record: once, idempotently.

    Returns ``{"status": ...}``: ``published``, ``current`` (already out), ``withdrawn``, ``refused`` (the
    WebApp refused it for rights; the archived copy is taken back) or ``failed`` (retried by the next pass, with a
    reason). Holds the capture's simulation lock throughout, so withdrawal deletion never races it.
    """
    from .website_capture_store import capture_withdrawn
    root = Path(root)
    identity = permission.capture_identity(root)
    gone = withdrawn or capture_withdrawn
    directory = root.joinpath(*store.DIRECTORY)
    manifest_path = directory / store.MANIFEST_FILE
    with package_lock(root):
        manifest = _read(manifest_path)
        if retraction_pending(manifest) and not take_back(manifest, manifest_path, retract):
            return {"status": "failed", "reason": "website_company_simulation_retraction_pending"}
        revision = simulation_revision(world_request_id=world_request_id, built=built)
        kept_package = directory / store.PACKAGE_FILE
        kept_viewer = directory / store.VIEWER_FILE
        if manifest.get("simulation_revision") == revision and published(
                manifest, built.digest, (built.viewer or {}).get("digest")):
            return {"status": "current", "simulation_revision": revision,
                    "simulation_digest": manifest.get("simulation_digest")}
        if gone(root):
            return {"status": "withdrawn"}
        if rights_still_hold is not None and not rights_still_hold():
            return {"status": "refused", "reason": "website_company_simulation_not_permitted"}
        directory.mkdir(mode=0o750, exist_ok=True)
        shutil.copyfile(built.path, kept_package.with_name(kept_package.name + ".partial"))
        os.replace(kept_package.with_name(kept_package.name + ".partial"), kept_package)
        if built.viewer_path is not None:
            shutil.copyfile(built.viewer_path, kept_viewer.with_name(kept_viewer.name + ".partial"))
            os.replace(kept_viewer.with_name(kept_viewer.name + ".partial"), kept_viewer)
        else:
            kept_viewer.unlink(missing_ok=True)
        manifest = {"schema_version": store.MANIFEST_SCHEMA, **identity, "simulation_revision": revision,
                    "permission": dict(basis), "built_at_epoch": int(now()), "archive": None, "viewer_archive": None,
                    "delivered": None, "world_request_id": world_request_id,
                    "package": {"format": FORMAT, "content_type": store.CONTENT_TYPE, "digest": built.digest,
                                "size_bytes": built.size_bytes, "files": list(built.files), "flags": list(built.flags),
                                "path": store.PACKAGE_FILE},
                    "viewer": built.viewer}
        record = package_record(identity=identity, manifest=manifest)
        manifest["simulation_digest"] = record["simulation_digest"]
        write_json(manifest_path, manifest)
        manifest["archive"] = archive(kept_package, identity=identity)
        if manifest["archive"]["digest"] != built.digest:
            raise ValueError("website_company_simulation_archive_mismatch")
        write_json(manifest_path, manifest)
        if built.viewer_path is not None:
            manifest["viewer_archive"] = archive_view(kept_viewer, identity=identity)
            if manifest["viewer_archive"]["digest"] != (built.viewer or {}).get("digest"):
                raise ValueError("website_company_simulation_archive_mismatch")
            write_json(manifest_path, manifest)
        # A withdrawal that landed during the upload takes the copies back at once.
        if gone(root):
            take_back(manifest, manifest_path, retract)
            return {"status": "withdrawn"}
        try:
            deliver(record, identity=identity)
        except Exception as error:  # noqa: BLE001 - classified: the archive stands only with rights
            reason = permission.reason_code(error)
            if _RIGHTS_REFUSALS.search(str(error)):
                take_back(manifest, manifest_path, retract)
                manifest["refused_by_webapp"] = {"simulation_revision": revision, "reason": reason,
                                                 "at_epoch": int(now())}
                write_json(manifest_path, manifest)
                return {"status": "refused", "reason": reason}
            manifest["last_delivery_error"] = reason
            write_json(manifest_path, manifest)
            return {"status": "failed", "reason": reason}
        manifest["delivered"] = {"simulation_digest": record["simulation_digest"], "at_epoch": int(now())}
        manifest.pop("last_delivery_error", None)
        manifest.pop("refused_by_webapp", None)
        write_json(manifest_path, manifest)
        return {"status": "published", "simulation_revision": revision, "simulation_digest": record["simulation_digest"]}


def keep_or_take_back(root: Path, *, basis_holds: Callable[[], bool],
                      retract: Callable[[str], None] = permission.retract_object) -> str:
    """For a package that is out: ``kept`` while its basis holds, else the copies are taken back (``taken_back``).
    ``none`` when no package is archived. A retraction that fails is retried by the next call."""
    root = Path(root)
    manifest_path = root.joinpath(*store.DIRECTORY) / store.MANIFEST_FILE
    if not manifest_path.is_file():
        return "none"
    with package_lock(root):
        manifest = _read(manifest_path)
        if not manifest:
            return "none"
        if retraction_pending(manifest):
            take_back(manifest, manifest_path, retract)
            return "taken_back"
        if _hidden(manifest.get("archive")) and _hidden(manifest.get("viewer_archive")):
            return "none"
        if basis_holds():
            return "kept"
        take_back(manifest, manifest_path, retract)
        return "taken_back"


__all__ = [
    "FLAGS",
    "FORMAT",
    "PACKAGE_SCHEMA",
    "BuiltPackage",
    "CompanySimulationBusy",
    "PackageRefused",
    "SceneTooLarge",
    "build_package",
    "keep_or_take_back",
    "objects_record",
    "package_record",
    "publish",
    "readme",
    "scan_literals",
    "simulation_revision",
    "success_rule",
    "unpack_export",
]
