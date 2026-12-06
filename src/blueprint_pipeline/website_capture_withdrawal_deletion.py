"""Operator withdrawal deletion across every copy of one site the Pipeline itself controls.

Beta journey step: site withdrawal (consent revoked after a site's capture was
prepared and evaluated). Retention follows the Pipeline's real policy (raw
capture is retained, nothing is deleted automatically), but an operator-run
withdrawal deletion must be complete for what the Pipeline controls. The
earlier local cleanup covered only ``scenes/site-<id>/``; launch runs, their
evidence, the B2 offload and the scene workspace archive kept every byte.

``plan`` (the default; deletes nothing) resolves, for one acknowledged withdrawal:

- the scene directory (and ``.retiring-<scene>-*`` leftovers of a workspace
  retirement) and the workspace retirement receipt with its B2 archive. A
  receipt moved aside or a receipt temporary (``.<scene>.retired.v1.json.*``)
  is not deleted and neither is the archive it names: each is an unresolved row
  (``website_withdrawal_deletion_moved_aside_retirement_receipt``), so nothing
  is applied until that archive has its own reviewed handling;
- every run directory, offload pointer and residue pointer under the run roots
  (the ``evidence_cold`` roots and the intent-keyed scene preparation outputs by
  default) that names the site: its scene id or capture id, a scene intent whose
  website source registration (or, for a navigation job, whose intake outbox in the
  site's capture) names the site, or a run already bound (a team run naming its
  source launch). A run is bound only by its own records.
  Offloaded runs are judged by their pointer and retained receipts (one naming
  only another site is that site's), or, with ``scan_offloaded_archives``, by
  the records inside their archive, read through the existing client. One that
  names no site and whose sealed evidence-offload pointer says it left the host
  more than ``PREDATES_SITE_MARGIN_SECONDS`` before the site's earliest record
  there (``_site_earliest_record``) cannot hold the site's data: it is kept,
  listed with both times in ``offloaded_runs_older_than_site``, and is not
  undetermined. The first plan that judges one writes the site's earliest
  record once in the withdrawal journal (``site_earliest_record.json``), so a
  plan deletes nothing but is not read-only. An entry of an indexed root whose
  records name no site is judged by the same record and margin, from the
  times of every directory and file in it and the stamp in its name
  (``website_withdrawal_site_index.lookup``, ``older_than_site``);
- every B2 object those pointers and the bound runs' registered remote result
  artifacts name, with each object version and delete marker listed through
  the existing artifact store client, every archived Atlas preview of the
  site's walkthrough and every published web-sized scene preview the site's job
  page showed (``website_scene_preview``), every silent company clip of its
  video (``website_company_clip``) and every simulation package deployment
  companies download (``website_company_simulation``) and every archive of its
  slimmed Atlas files (``website_scene_workspace_slimming``), each found by its
  name, so also after workspace retirement;
- every beta policy screening attempt of a campaign bound to the site by the
  screening ledger, and the provider output archives its promotion receipts name
  (``website_capture_withdrawal_screening``): one whose money is final and whose
  staged objects are proven absent is deleted; one still active, reserved,
  unsettled or with unproven staged objects is deferred with a typed reason until
  a later run. Ledger rows, and so the site budget, are never touched;
- the service's own G1 site registration row and status, and the ``native-g1/``
  scene packets prepared from the site's team scene halves
  (``website_capture_withdrawal_native_g1``);
- the site's compiled team scene halves and every record pointing at them: the
  team registry's derived-profile rows, the team scene packet queue's requests
  and statuses, and the rigid probe queue's entries
  (``website_capture_withdrawal_team_scene``). A probe job's bundles, probe
  inputs and run outputs are deleted once its money is final, and its money
  records stay (``website_capture_withdrawal_rigid_probe``); a job still waiting
  on its money is named as remaining;
- every file under ``scenes/site-<id>/`` through the existing local cleanup. For a
  navigation job (a scene kept as filmed) that is everything its handoff writes in the
  capture's workspace: ``navigation_task_spec.json``, ``navigation_scene_assets.json``
  with its authored appearance and collision USDs, and the scene-inputs record's root
  with its packet, staged scene and G1 USD copies, robot-free probe receipt, and the
  website navigation intake's outbox and intake receipt (``website_navigation_intake``). The
  team registry's derived row naming that record is the team scene section's, which
  refuses a row whose record lies outside the site directory;
- with a source bucket, the existing exact GCS plan for ``scenes/site-<id>/``.

The plan reads every run's JSON records once (streamed, any size), so it runs on a
quiet host: by hand, or in its own bounded unit (``website_capture_withdrawal_automatic``,
one site per hourly pass, nothing while a paid stage is live). The unit keeps what each run's
records name between plans (``website_withdrawal_run_scan_cache``) and reads again only the runs
that changed; a plan that runs out of its time reading stops at a run's edge and the next pass goes
on from what was kept. Anything it cannot resolve fails
closed into ``unresolved`` (a link or special
file in a run, an unreadable record, a run that also names another site, an
offloaded run whose binding is unknown, an object outside the artifact bucket or
also named by an unbound run), and ``apply`` refuses while any remain. ``apply``
needs the exact plan digest and an explicit authorization; it re-resolves and
refuses if anything changed, deletes object versions first and proves their
absence by a complete listing, then removes local copies, and seals a receipt
naming what was deleted and what remains: provider copies it cannot delete,
Pipeline roots it does not cover, and the retained audit and lineage metadata.
"""
from __future__ import annotations

import base64
import fcntl
import json
import os
import re
import shutil
import stat
import tarfile
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from . import website_capture_withdrawal as withdrawal
from . import website_capture_withdrawal_native_g1 as native_g1
from . import website_capture_withdrawal_screening as screening
from . import website_capture_withdrawal_team_scene as team_scene
from . import website_capture_withdrawal_provider_copies as provider_copy
from . import website_capture_withdrawal_unclaimed as unclaimed
from . import website_withdrawal_site_index as site_index
from .control_plane_storage_roots import roots_of_class
from .decision_evidence_contracts import canonical_digest, cross_runtime_canonical_digest
# The object-version client and the typed refusal live in a light module (re-exported, the same objects).
from .b2_object_versions import B2ObjectVersions, WithdrawalDeletionError

PLAN_SCHEMA = "website_capture_withdrawal_deletion_plan.v1"
RECEIPT_SCHEMA = "website_capture_withdrawal_deletion_receipt.v1"
_CONTROL_PLANE = Path("/var/lib/blueprint/pipeline-control-plane")
_INPUTS = Path("/var/lib/blueprint/task-evaluation-inputs")
DEFAULT_RUN_ROOTS = (*(Path(root) for root in roots_of_class("evidence_cold")),
                     _INPUTS / "completed-scene-preparation")
DEFAULT_INTENT_ROOT = _CONTROL_PLANE / "task-evaluation-scene-intents"
DEFAULT_BINDING_ROOT = _CONTROL_PLANE / "website-source-bindings"
# Pipeline-controlled roots this deletion does not scan; the receipt names each one present.
UNCOVERED_ROOTS = tuple(_INPUTS / name for name in (
    "completed-scene-preparation-inputs", "sam31-preparations", "compiled-episodes", "prepared-references",
    "task-evaluation-terminal-results", "scene-object-discovery-outputs")) + tuple(
    _CONTROL_PLANE / name for name in ("result-artifact-cache", "capture-reconstruction-derived",
                                       "scene-configuration-diagnostics"))
PROVIDER_COPIES = (
    {"holder": "gpu_and_remote_cpu_providers", "reason": "bundles reached provider hosts; teardown is recorded "
     "per run, provider-side storage erasure is not observable"},
    {"holder": "model_and_reconstruction_providers", "reason": "capture-derived uploads made during preparation "
     "follow each provider's retention terms"},
    {"holder": "object_store_provider_physical_erasure", "reason": "object versions are deleted through the API; "
     "the provider's physical erasure is not observable"},
    {"holder": "webapp_and_delivered_copies", "reason": "WebApp records and copies delivered to robot teams are "
     "outside the Pipeline"},
)
# Why each one stays uncovered: what control_plane_storage_roots says it holds. No per-site
# binding on disk has been verified for any of them, so none is scanned yet.
UNCOVERED_ROOT_HOLDS = {
    "completed-scene-preparation-inputs": "mixed owner-scoped materialized preparation work and a shared "
                                          "content-addressed store",
    "sam31-preparations": "reproducible SAM preparation artifacts",
    "compiled-episodes": "compiled episodes and a shared adapter member store",
    "prepared-references": "materialized references and a shared content store",
    "task-evaluation-terminal-results": "sealed terminal result indexes and lineage",
    "scene-object-discovery-outputs": "scene object discovery outputs",
    "result-artifact-cache": "a download cache rehydrated from verified remote artifacts under read leases",
    "capture-reconstruction-derived": "derived reconstruction bytes",
    "scene-configuration-diagnostics": "sealed diagnostic bundles with their own retention tool",
}
# Every data class the beta retention policy names (docs/beta_data_retention_policy_2026-07-09.json,
# ``data_classes``) and what this deletion does about it; a receipt names each one.
POLICY_COPY_CLASSES = {
    "raw_capture_truth": {
        "covered": ("the site's local capture files under scenes/site-<id>/",
                    "the site's capture source bucket prefix scenes/site-<id>/ (with a source bucket)"),
        "not_covered": "targets/ objects are not keyed by the site's scene id and are not scanned"},
    "temporary_processing": {
        "covered": (),
        "not_covered": "bucket prefixes tmp/, staging/ and debug/ are not scanned; the policy deletes them "
                       "after 14 days unless a legal hold overrides"},
    "buyer_eval_hosted_artifacts": {
        "covered": (),
        "not_covered": "bucket prefixes buyer_delivery/, marketplace/, hosted_sessions/ and robot_eval_jobs/ "
                       "and copies delivered to robot teams are not scanned; the policy deletes them after "
                       "365 days unless a contract hold overrides"},
    "local_output_snapshots": {
        "covered": (),
        "not_covered": "repo-local output/ snapshots are not scanned; the output retention tool ages them out"},
    "local_robot_eval_jobs_cache": {
        "covered": (),
        "not_covered": "the repo-root robot_eval_jobs/ cache is not scanned; the policy deletes it after 30 days"},
}
POINTER_SUFFIXES = (".offloaded.v1.json", ".residue.v1.json", ".residue-restore.v1.json")
#: A run's own working records that name no copy anywhere: removed with the run, never read, so a torn or
#: unreadable one can never stop a withdrawal (``scene_run_restore``'s attempt record).
RUN_RECORD_SUFFIXES = (".restore.v1.json",)


def _restore_leftover_names(run: str) -> frozenset[str]:
    """``scene_run_restore``'s own files for ``run``: its record, its lock and the record's temporary. A
    symlink with one of these names is removed itself (``os.unlink``, never followed); any other symlink
    leftover still refuses the withdrawal (``unsafe_entry``)."""
    return frozenset({run + ".restore.v1.json", f".{run}.restore.lock", f".{run}.restore-state.tmp"})
# Each sidecar's writer seals it: (schemas, digest field, the field naming its run).
_POINTER_SEALS = {
    ".offloaded.v1.json": ({"control_plane_evidence_offload_pointer.v1"}, "pointer_digest", "directory"),
    ".residue.v1.json": ({"control_plane_result_residue_pointer.v1"}, "pointer_digest", "run"),
    ".residue-restore.v1.json": ({"control_plane_result_residue_restore_receipt.v1",
                                  "control_plane_evidence_restore_receipt.v1"}, "receipt_digest", "run"),
}
REGISTRATION_SCHEMA = "website_scene_source_registration.v1"
_SCANNED_SUFFIXES = (".json", ".jsonl")
_TOKEN = re.compile(rb"[A-Za-z0-9._-]+")
_ID = rb"[A-Za-z0-9][A-Za-z0-9._-]{0,119}"
_OTHER_SITE = re.compile(rb"scenes(?:/|\\/)+site-(" + _ID + rb")(?![A-Za-z0-9._-])"
                         rb"|\"(?:scene_id|sceneId)\"\s*:\s*\"site-(" + _ID + rb")\""
                         # A launch receipt names its scene this way; an offload pointer retains that receipt.
                         rb"|\"scene_identity\"\s*:\s*\{\s*\"id\"\s*:\s*\"site-(" + _ID + rb")\""
                         rb"|(?<![A-Za-z0-9._-])walkthrough-(" + _ID + rb")(?![A-Za-z0-9._-])")
_PROVIDER = re.compile(rb"\"provider(?:_name|_kind)?\"\s*:\s*\"([A-Za-z0-9][A-Za-z0-9._-]{0,63})\"")
_CHUNK, _OVERLAP = 1024 * 1024, 4096
# Run names shorter than this never bind another run: generic names would bind by accident.
_MIN_CLOSURE_NAME = 12


def _require(value: Any, code: str) -> None:
    if not value:
        raise WithdrawalDeletionError("website_withdrawal_deletion_" + code)


class _Scan:
    """What one run's records name: vocabulary tokens, other sites and providers."""

    def __init__(self, vocabulary: set[bytes], request_id: str):
        self.vocabulary, self.request_id = vocabulary, request_id.encode()
        self.named: set[str] = set()
        self.other_sites: set[str] = set()
        self.providers: set[str] = set()

    def feed(self, stream: BinaryIO) -> None:
        tail = b""
        while True:
            chunk = stream.read(_CHUNK)
            window, final = tail + chunk, not chunk
            if window:
                self._window(window, final)
            if final:
                return
            tail = window[-_OVERLAP:]

    def _window(self, window: bytes, final: bool) -> None:
        # A match touching the window's end is incomplete; the overlap carries it whole.
        for match in _TOKEN.finditer(window):
            if (final or match.end() < len(window)) and match.group() in self.vocabulary:
                self.named.add(match.group().decode())
        for match in _OTHER_SITE.finditer(window):
            if final or match.end() < len(window):
                site = next(group for group in match.groups() if group is not None)
                # ``site-<id>.retired.v1.json`` or ``walkthrough-<id>.mov`` still name this site.
                if site != self.request_id and not site.startswith(self.request_id + b"."):
                    self.other_sites.add(site.decode())
        for match in _PROVIDER.finditer(window):
            self.providers.add(match.group(1).decode())

    def absorb(self, facts: Any) -> None:
        """A run's kept facts (``website_withdrawal_run_scan_cache.Facts``), read as feeding its records reads them."""
        self.named.update(token.decode() for token in facts.tokens & self.vocabulary)
        self.other_sites.update(site.decode() for site in facts.sites
                                if site != self.request_id and not site.startswith(self.request_id + b"."))
        self.providers.update(provider.decode() for provider in facts.providers)


def _regular(path: Path) -> os.stat_result:
    info = os.lstat(path)
    _require(stat.S_ISREG(info.st_mode), "unsafe_entry")
    return info


def _json(path: Path) -> dict[str, Any]:
    _regular(path)
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        raise WithdrawalDeletionError("website_withdrawal_deletion_record_unreadable") from None
    _require(isinstance(value, dict), "record_unreadable")
    return value


def _site_identity(capture_root: Path) -> tuple[Path, dict[str, str]]:
    site = withdrawal._site(capture_root)
    request_id = site.name[5:]
    try:
        receipt = withdrawal.inspect_withdrawal(capture_root=Path(capture_root))
    except FileNotFoundError:
        raise WithdrawalDeletionError("website_withdrawal_deletion_tombstone_required") from None
    return site, {"request_id": request_id, "scene_id": site.name, "capture_id": f"walkthrough-{request_id}",
                  "tombstone_digest": receipt["tombstone_digest"], "legal_hold": receipt["legal_hold"]}


def _site_own_ids(identity: Mapping[str, Any]) -> set[str]:
    """The ids an indexed entry may name and still be only this site's: its scene, its capture, and its
    configured scene, which a website submission names ``<scene id>-configured``
    (``website_native_submission``, ``output_identity``). An entry is the site's only if it also names the
    scene, the capture or one of the site's intents."""

    return {identity["scene_id"], identity["capture_id"], identity["scene_id"] + "-configured"}


def _lineage_intents(identity: Mapping[str, str], site: Path, intent_root: Path | None,
                     binding_root: Path | None, unresolved: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Scene intents whose website source registration, or navigation intake outbox, names the site.

    A navigation job's website intake (``website_navigation_intake``) has no source registration: its
    outbox, beside its record in the site's own capture, names the request its intent was staged under.
    """

    request_digests, registrations = set(), []
    # The navigation intake's outbox, as an earlier release wrote it beside the site's capture.
    OUTBOX_FILENAME = "website_navigation_intake_outbox.v1.json"
    OUTBOX_SCHEMA = "blueprint.website_navigation_intake_outbox.v1"
    for path in sorted(site.glob(f"captures/*/pipeline/website_scene_preparation/**/{OUTBOX_FILENAME}")):
        try:
            value = _json(path)
        except WithdrawalDeletionError as error:
            unresolved.append({"path": str(path), "reason": str(error)})
            continue
        if (value.get("schema_version") != OUTBOX_SCHEMA
                or value.get("outbox_digest") != canonical_digest(value, digest_field="outbox_digest")):
            unresolved.append({"path": str(path), "reason": "website_withdrawal_deletion_navigation_outbox_unsealed"})
            continue
        request_digests.add(value.get("request_digest"))
    if binding_root is not None and binding_root.is_dir():
        for path in sorted(binding_root.glob("*.json")):
            try:
                value = _json(path)
            except WithdrawalDeletionError as error:
                unresolved.append({"path": str(path), "reason": str(error)})
                continue
            # Only a sealed registration may seed deletion lineage; a stale or
            # corrupted one could name another intent and widen the deletion.
            if (value.get("schema_version") != REGISTRATION_SCHEMA
                    or value.get("registration_digest") != canonical_digest(value, digest_field="registration_digest")):
                unresolved.append({"path": str(path), "reason": "website_withdrawal_deletion_registration_unsealed"})
                continue
            source = value.get("capture_source") if isinstance(value.get("capture_source"), dict) else {}
            references = [str(ref.get("path")) for ref in (value.get("references") or {}).values()
                          if isinstance(ref, dict)]
            if (source.get("scene_id") == identity["scene_id"]
                    or any(Path(ref).is_relative_to(site) for ref in references)):
                request_digests.add(value.get("request_digest"))
                registrations.append(str(path))
    intents = []
    if intent_root is not None and intent_root.is_dir():
        for directory in sorted(intent_root.iterdir()):
            if not directory.name.startswith("scene-") or not (directory / "intent.json").exists():
                continue
            try:
                intent = _json(directory / "intent.json")
                digest = cross_runtime_canonical_digest(intent["request"])
            except (WithdrawalDeletionError, KeyError, TypeError, ValueError):
                unresolved.append({"path": str(directory / "intent.json"),
                                   "reason": "website_withdrawal_deletion_record_unreadable"})
                continue
            if digest in request_digests:
                intents.append(directory.name)
    return {"intents": intents, "registrations": registrations}


def _inventory(directory: Path) -> list[list[Any]]:
    def unreadable(error: OSError) -> None:
        # A directory that is gone inventories as empty; anything inside it that cannot be listed refuses.
        if not (isinstance(error, FileNotFoundError) and error.filename == os.fspath(directory)):
            raise WithdrawalDeletionError("website_withdrawal_deletion_record_unreadable") from error

    rows = []
    for root, directories, files in os.walk(directory, onerror=unreadable):
        for name in sorted((*directories, *files)):
            path = Path(root) / name
            info = os.lstat(path)
            _require(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode), "unsafe_entry")
            if stat.S_ISREG(info.st_mode):
                rows.append([path.relative_to(directory).as_posix(), info.st_size, info.st_ino, info.st_mtime_ns])
    return sorted(rows)


def _scan_files(paths: Iterable[Path], scan: _Scan) -> None:
    for path in paths:
        _regular(path)
        with path.open("rb") as stream:
            scan.feed(stream)


def _sealed_pointer(path: Path, run: str) -> dict[str, Any]:
    """A sidecar its writer sealed, bound to this run; anything else could name another run's objects."""

    value = _json(path)
    schemas, field, name = next(seal for suffix, seal in _POINTER_SEALS.items() if path.name.endswith(suffix))
    _require(value.get("schema_version") in schemas
             and value.get(field) == canonical_digest(value, digest_field=field)
             and value.get(name) == run, "pointer_unsealed")
    return value


def _pointer_records(pointer: Mapping[str, Any]) -> list[bytes]:
    """The pointer and the receipt bytes it retains are its only local record of an offloaded run."""

    raw = [json.dumps(pointer).encode()]
    for encoded in (pointer.get("retained_receipt_bytes") or {}).values():
        try:
            raw.append(base64.b64decode(str(encoded), validate=True))
        except ValueError:
            raise WithdrawalDeletionError("website_withdrawal_deletion_record_unreadable") from None
    return raw


def _pointer_uri(pointer: Mapping[str, Any]) -> str | None:
    archive = pointer.get("archive") if isinstance(pointer.get("archive"), dict) else {}
    uri = pointer.get("uri") or archive.get("uri")
    return str(uri) if uri else None


#: How long before the site's earliest record on the host an offloaded run must have left it to be cleared. A
#: pointer's ``offloaded_at_epoch`` is the start of the clean-up tick that archived the run (the storage clean-up
#: passes one clock per tick), so its archive can hold files written until the tick ended; the clean-up unit
#: stops a tick at 3 hours (``TimeoutStartSec=3h``), and the margin must stay longer than that. Equal falls on the
#: safe side.
PREDATES_SITE_MARGIN_SECONDS = 6 * 3600
PREDATES_SITE_REASON = "website_withdrawal_deletion_offloaded_run_predates_site"
_JOB_LEDGER = ("pipeline_job_ledger.json", "pipeline_job_ledger.v1")


def _zoned_epoch(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


def _site_earliest_record(site: Path, identity: Mapping[str, str]) -> dict[str, Any]:
    """The earliest time the host recorded anything of the site, or why it cannot say (``epoch`` None).

    The minimum of: every capture's job ledger ``started_at`` and the start of every attempt in its history
    (the handoff listener writes it at its first lease claim for the capture and carries it unchanged into
    every later revision, so a restore keeps it), and the modification time of the site directory and of
    everything under it. More traces can only move it earlier. Nothing is known when a capture has no
    readable ledger of the listener's schema with a zoned ``started_at``, or when the scene workspace was
    retired (its ledger was removed with it, and one written by a later delivery would start late).
    A retirement is seen by its receipt under its own name, by a receipt moved aside or a receipt temporary
    (``.<scene>.retired.v1.json.*``: the retention code moves the receipt aside when a later delivery made
    a new workspace, ``receipt_workspace_mismatch``, and a restore does the same), by a ``.retiring-``
    leftover, or by an ``attempt_history`` row with source ``scene_retirement_receipt`` (the listener
    writes it into a ledger it starts after a retirement that ended for lost authority).
    """

    def unavailable(reason: str) -> dict[str, Any]:
        return {"epoch": None, "ledger_epoch": None, "earliest_mtime_epoch": None, "unavailable_reason": reason}

    scenes, scene = site.parent, identity["scene_id"]
    if (os.path.lexists(scenes / f"{scene}.retired.v1.json") or any(scenes.glob(f".retiring-{scene}-*"))
            or any(scenes.glob(f".{scene}.retired.v1.json.*"))):
        return unavailable("site_workspace_retired")
    filename, schema = _JOB_LEDGER
    ledger_times: list[float] = []
    born_again = False
    try:
        captures = sorted((site / "captures").iterdir())
        for capture in captures:
            _require(not capture.is_symlink() and capture.is_dir(), "unsafe_entry")
            ledger = _json(capture / filename)
            started = _zoned_epoch(ledger.get("started_at"))
            _require(ledger.get("schema_version") == schema and started is not None, "record_unreadable")
            history = ledger.get("attempt_history") or []
            _require(isinstance(history, list), "record_unreadable")
            born_again = born_again or any(isinstance(row, dict) and row.get("source") == "scene_retirement_receipt"
                                           for row in history)
            ledger_times.append(started)
            ledger_times.extend(at for row in history if isinstance(row, dict)
                                for at in map(_zoned_epoch, (row.get("started_at"), row.get("reopened_at")))
                                if at is not None)
        _require(ledger_times, "record_unreadable")
    except (WithdrawalDeletionError, OSError):
        return unavailable("site_job_ledger_unreadable")
    if born_again:
        # The ledger was started after the workspace was retired: the site's first life began earlier.
        return unavailable("site_workspace_retired")

    def unreadable(error: OSError) -> None:
        raise error

    try:
        earliest = os.lstat(site).st_mtime
        for root, directories, files in os.walk(site, onerror=unreadable):
            for name in (*directories, *files):
                earliest = min(earliest, os.lstat(Path(root) / name).st_mtime)
    except OSError:
        return unavailable("site_tree_unreadable")
    return {"epoch": min(min(ledger_times), earliest), "ledger_epoch": min(ledger_times),
            "earliest_mtime_epoch": earliest, "unavailable_reason": None}


SITE_RECORD_SCHEMA = "website_withdrawal_site_earliest_record.v1"
SITE_RECORD_FILENAME = "site_earliest_record.json"


def _site_record(site: Path, identity: Mapping[str, str]) -> dict[str, Any]:
    """``_site_earliest_record``, kept in the withdrawal journal so a plan after the apply still has it.

    The apply removes the site's files, its job ledger with them, and the journal stays. The first plan
    that can read the ledger seals what it found there (written once, bound to the tombstone); every later
    plan takes the earlier of that and what it reads now. With neither, nothing is known.
    """

    fresh = _site_earliest_record(site, identity)
    path = site / "website_withdrawal" / SITE_RECORD_FILENAME
    kept = None
    if os.path.lexists(path):
        try:
            value = _json(path)
            _require(value.get("schema_version") == SITE_RECORD_SCHEMA
                     and value.get("scene_id") == identity["scene_id"]
                     and value.get("tombstone_digest") == identity["tombstone_digest"]
                     and type(value.get("epoch")) in (int, float)
                     and value.get("digest") == canonical_digest(value, digest_field="digest"), "record_unreadable")
            kept = float(value["epoch"])
        except (WithdrawalDeletionError, OSError):
            kept = None  # never trusted; what is read now still counts
    elif fresh["epoch"] is not None:
        value = {"schema_version": SITE_RECORD_SCHEMA, "scene_id": identity["scene_id"],
                 "tombstone_digest": identity["tombstone_digest"],
                 **{key: fresh[key] for key in ("epoch", "ledger_epoch", "earliest_mtime_epoch")}}
        value["digest"] = canonical_digest(value, digest_field="digest")
        withdrawal._persist(path, value)
        kept = float(fresh["epoch"])
    known = [epoch for epoch in (fresh["epoch"], kept) if epoch is not None]
    return {**fresh, "journal_epoch": kept, "epoch": min(known) if known else None,
            "unavailable_reason": None if known else fresh["unavailable_reason"]}


def _offloaded_before(unit: Mapping[str, Any], site_epoch: float | None) -> float | None:
    """When a pointer-only run left the host, if that was more than the margin before ``site_epoch``; else None.

    Only an evidence offload pointer counts: its writer archives the whole run directory, seals the pointer
    and removes the directory. Its time is the start of the clean-up tick, so the archive can hold files written
    up to the tick's 3-hour limit later (``PREDATES_SITE_MARGIN_SECONDS``).
    Every pointer of the run must be one, sealed (``_sealed_pointer`` has checked), ``offloaded``, with a
    finite positive time; the run has no directory and no leftover beside it.
    """

    if site_epoch is None or unit["directory"] is not None or unit["leftovers"] or not unit["pointers"]:
        return None
    times = []
    for path, pointer in zip(unit["pointers"], unit["pointer_values"]):
        at = pointer.get("offloaded_at_epoch")
        if (not Path(path).name.endswith(".offloaded.v1.json") or pointer.get("status") != "offloaded"
                or type(at) not in (int, float) or not 0 < at < float("inf")):
            return None
        times.append(float(at))
    latest = max(times)
    return latest if latest + PREDATES_SITE_MARGIN_SECONDS < site_epoch else None


def _remote_artifact_uris(run: Path) -> list[str]:
    directory = run / "artifacts/result_delivery/remote_artifacts"
    return sorted(str(_json(path).get("uri")) for path in directory.glob("*.json")) if directory.is_dir() else []


class _Units:
    """Every run under the run roots: its directory, sidecar pointers and dot leftovers."""

    def __init__(self, roots: Sequence[Path], unresolved: list[dict[str, Any]]):
        self.units: dict[tuple[str, str], dict[str, Any]] = {}
        for root in roots:
            if not root.exists():
                continue
            if root.is_symlink() or not root.is_dir():
                unresolved.append({"path": str(root), "reason": "website_withdrawal_deletion_root_unsafe"})
                continue
            dots = []
            try:
                children = sorted(root.iterdir())
            except OSError:
                # A root this user cannot list is unresolved, never skipped, so apply refuses.
                unresolved.append({"path": str(root), "reason": "website_withdrawal_deletion_root_unreadable"})
                continue
            for child in children:
                name = child.name
                pointer = next((suffix for suffix in POINTER_SUFFIXES if name.endswith(suffix)), None)
                record = next((suffix for suffix in RUN_RECORD_SUFFIXES if name.endswith(suffix)), None)
                if name.startswith("."):
                    dots.append(child)
                elif record is not None and pointer is None:
                    self._unit(root, name[: -len(record)])["leftovers"].append(child)
                elif pointer is not None:
                    self._unit(root, name[: -len(pointer)])["pointers"].append(child)
                elif child.is_symlink() or not child.is_dir():
                    continue  # not a run; the roots hold only run directories and their sidecars
                else:
                    self._unit(root, name)["directory"] = child
            # Offload staging and pointer temporaries are named ``.<run>.<purpose>``.
            for child in dots:
                owners = [name for (unit_root, name) in self.units
                          if unit_root == str(root) and child.name.startswith(f".{name}.")]
                if owners:
                    self.units[(str(root), max(owners, key=len))]["leftovers"].append(child)

    def _unit(self, root: Path, name: str) -> dict[str, Any]:
        return self.units.setdefault((str(root), name), {
            "root": str(root), "name": name, "directory": None, "pointers": [], "leftovers": [],
            "pointer_values": [], "inventory": [], "remote_uris": [], "judged_by": "unjudged"})


def _scan_unit(unit: dict[str, Any], scan: _Scan, *, object_store: Any, scan_archives: bool,
               seeds: set[str], cache: Any = None) -> str:
    """``scanned``, ``offloaded_pointer`` or ``offloaded_archive``; raises when it cannot judge the run.

    With ``cache`` (``website_withdrawal_run_scan_cache.RunScanCache``) a run directory's records are
    read only when they changed since a plan last read them; the answer is the same.
    """

    directory = unit["directory"]
    pointers = [_sealed_pointer(path, unit["name"]) for path in unit["pointers"]]
    for pointer in pointers:
        for raw in _pointer_records(pointer):
            scan.feed(_Bytes(raw))
    unit["pointer_values"] = pointers
    for path in unit["leftovers"]:
        _require(not path.is_symlink() or path.name in _restore_leftover_names(unit["name"]), "unsafe_entry")
    if directory is not None:
        unit["inventory"] = _inventory(directory)
        records = [row[0] for row in unit["inventory"] if row[0].endswith(_SCANNED_SUFFIXES)]
        if cache is None:
            _scan_files((directory / record for record in records), scan)
        else:
            scan.absorb(cache.facts(unit["root"], unit["name"], directory, records))
        unit["remote_uris"] = _remote_artifact_uris(directory)
        return "scanned"
    if not pointers:
        return "leftovers_only"
    if not scan_archives or scan.other_sites or scan.named & seeds:
        return "offloaded_pointer"  # the local record already decides, or the archive may not be read
    for pointer in pointers:
        uri = _pointer_uri(pointer)
        _require(uri and object_store is not None, "offloaded_archive_unreachable")
        try:
            with tarfile.open(fileobj=object_store.open(uri), mode="r|") as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith(_SCANNED_SUFFIXES):
                        scan.feed(archive.extractfile(member))
        except WithdrawalDeletionError:
            raise
        except Exception:  # noqa: BLE001 - provider errors vary; never echo them
            raise WithdrawalDeletionError("website_withdrawal_deletion_offloaded_archive_unreadable") from None
    return "offloaded_archive"


class _Bytes:
    def __init__(self, raw: bytes):
        self.raw, self.offset = raw, 0

    def read(self, size: int) -> bytes:
        chunk = self.raw[self.offset:self.offset + size]
        self.offset += len(chunk)
        return chunk


def _scene_workspace(site: Path, identity: Mapping[str, str], unresolved: list[dict[str, Any]]) -> dict[str, Any]:
    scenes = site.parent
    receipt_path = scenes / f"{identity['scene_id']}.retired.v1.json"
    leftovers = sorted(scenes.glob(f".retiring-{identity['scene_id']}-*"))
    for path in leftovers:
        if path.is_symlink() or not path.is_dir():
            unresolved.append({"path": str(path), "reason": "website_withdrawal_deletion_unsafe_entry"})
    value: dict[str, Any] = {"receipt": None, "archive_uri": None,
                             "retiring_leftovers": [str(path) for path in leftovers if path.is_dir()
                                                    and not path.is_symlink()]}
    if receipt_path.exists() or receipt_path.is_symlink():
        try:
            receipt = _json(receipt_path)
            _require(receipt.get("schema_version") == "website_scene_workspace_retired.v1"
                     and receipt.get("scene_id") == identity["scene_id"]
                     and receipt.get("receipt_digest") == canonical_digest(receipt, digest_field="receipt_digest"),
                     "scene_workspace_receipt_invalid")
        except WithdrawalDeletionError as error:
            unresolved.append({"path": str(receipt_path), "reason": str(error)})
        else:
            value["receipt"] = str(receipt_path)
            value["archive_uri"] = _pointer_uri(receipt)
    # A retirement receipt moved aside (a restore, or a workspace born again) or a receipt temporary still names
    # an archive of the site's workspace, and the plan does not delete it (that would need its own review). Until
    # it does, each such file stops the apply, named, with the archive it names when it can be read.
    for path in sorted(scenes.glob(f".{identity['scene_id']}.retired.v1.json.*")):
        row: dict[str, Any] = {"path": str(path), "reason": MOVED_ASIDE_RETIREMENT_RECEIPT_REASON}
        try:
            moved = _json(path) if path.is_file() and not path.is_symlink() else {}
            if moved.get("scene_id") == identity["scene_id"] and _pointer_uri(moved):
                row["archive_uri"] = _pointer_uri(moved)
        except (WithdrawalDeletionError, OSError, AttributeError, TypeError):
            pass  # unreadable: the row still stops the apply
        unresolved.append(row)
    return value


#: Why a plan with a moved-aside or temporary workspace retirement receipt of the site is unresolved.
MOVED_ASIDE_RETIREMENT_RECEIPT_REASON = "website_withdrawal_deletion_moved_aside_retirement_receipt"


def _atlas_preview_uris(object_store: Any, identity: Mapping[str, str],
                        unresolved: list[dict[str, Any]]) -> list[str]:
    """Original and same-job revision previews, including after workspace retirement."""
    from .task_evaluation_configured_scene_object_keys import LARGE_ARTIFACT_KEY_PREFIX
    from .website_atlas_preview_store import ARTIFACT_KIND, bundle_filename
    prefix = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/"
    if object_store is None:
        unresolved.append({"prefix": prefix, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
        return []
    try:
        return object_store.named(prefix, bundle_filename(identity["capture_id"]),
                                  continuation_request_id=identity["request_id"])
    except WithdrawalDeletionError as error:
        unresolved.append({"prefix": prefix, "reason": str(error)})
        return []


def _scene_preview_uris(object_store: Any, identity: Mapping[str, str],
                        unresolved: list[dict[str, Any]]) -> list[str]:
    """Every published scene preview of the walkthrough and its same-job updates, by name."""
    from .task_evaluation_configured_scene_object_keys import LARGE_ARTIFACT_KEY_PREFIX
    from .website_scene_preview import ARTIFACT_KIND, preview_filename
    prefix = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/"
    if object_store is None:
        unresolved.append({"prefix": prefix, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
        return []
    try:
        return object_store.named(prefix, preview_filename(identity["capture_id"], identity["request_id"]),
                                  continuation_request_id=identity["request_id"], suffix=".ply")
    except WithdrawalDeletionError as error:
        unresolved.append({"prefix": prefix, "reason": str(error)})
        return []


def _company_clip_uris(object_store: Any, identity: Mapping[str, str],
                       unresolved: list[dict[str, Any]]) -> list[str]:
    """Every archived company clip of the walkthrough and its same-job supplements, by name."""
    from .task_evaluation_configured_scene_object_keys import LARGE_ARTIFACT_KEY_PREFIX
    from .website_company_clip import ARTIFACT_KIND, clip_filename
    prefix = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/"
    if object_store is None:
        unresolved.append({"prefix": prefix, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
        return []
    try:
        return object_store.named(prefix, clip_filename(identity["capture_id"], identity["request_id"]),
                                  continuation_request_id=identity["request_id"], suffix=".mp4")
    except WithdrawalDeletionError as error:
        unresolved.append({"prefix": prefix, "reason": str(error)})
        return []


def _company_simulation_uris(object_store: Any, identity: Mapping[str, str],
                             unresolved: list[dict[str, Any]]) -> list[str]:
    """Every archived simulation package of the walkthrough and its same-job supplements, by name."""
    from .task_evaluation_configured_scene_object_keys import LARGE_ARTIFACT_KEY_PREFIX
    from .website_company_simulation import ARTIFACT_KIND, package_filename
    prefix = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/"
    if object_store is None:
        unresolved.append({"prefix": prefix, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
        return []
    try:
        return object_store.named(prefix, package_filename(identity["capture_id"], identity["request_id"]),
                                  continuation_request_id=identity["request_id"], suffix=".zip")
    except WithdrawalDeletionError as error:
        unresolved.append({"prefix": prefix, "reason": str(error)})
        return []


def _workspace_slim_uris(object_store: Any, identity: Mapping[str, str],
                         unresolved: list[dict[str, Any]]) -> list[str]:
    """Every archive of the walkthrough's slimmed Atlas files (``website_scene_workspace_slimming``), by name."""
    from .task_evaluation_configured_scene_object_keys import LARGE_ARTIFACT_KEY_PREFIX
    from .website_scene_workspace_slimming import ARTIFACT_KIND, archive_filename
    prefix = f"{LARGE_ARTIFACT_KEY_PREFIX}/{ARTIFACT_KIND}/sha256/"
    if object_store is None:
        unresolved.append({"prefix": prefix, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
        return []
    try:
        return object_store.named(prefix, archive_filename(identity["capture_id"], identity["request_id"]),
                                  continuation_request_id=identity["request_id"], suffix=".tar")
    except WithdrawalDeletionError as error:
        unresolved.append({"prefix": prefix, "reason": str(error)})
        return []


def plan_withdrawal_deletion(*, capture_root: Path, run_roots: Sequence[Path] = DEFAULT_RUN_ROOTS,
                             intent_root: Path | None = DEFAULT_INTENT_ROOT,
                             binding_root: Path | None = DEFAULT_BINDING_ROOT, object_store: Any = None,
                             cloud_storage: Any = None, scan_offloaded_archives: bool = False,
                             uncovered_roots: Sequence[Path] = UNCOVERED_ROOTS,
                             screening_queue_root: Path | None = screening.DEFAULT_QUEUE_ROOT,
                             screening_work_root: Path | None = screening.DEFAULT_WORK_ROOT,
                             native_g1_registration_root: Path | None = native_g1.DEFAULT_REGISTRATION_ROOT,
                             team_scene_halves_root: Path | None = native_g1.DEFAULT_HALVES_ROOT,
                             team_registry: Path | None = team_scene.DEFAULT_REGISTRY,
                             team_scene_packet_queue_root: Path | None = team_scene.DEFAULT_PACKET_QUEUE_ROOT,
                             rigid_probe_queue_root: Path | None = team_scene.DEFAULT_PROBE_QUEUE_ROOT,
                             rigid_probe_work_root: Path | None = team_scene.DEFAULT_PROBE_WORK_ROOT,
                             unclaimed_handoff_root: Path | None = None,
                             site_index_root: Path | None = None, provider_copies: bool = False,
                             provider_deleters: Mapping[str, Any] | None = None,
                             run_scan_cache: Path | None = None, scan_deadline: float | None = None
                             ) -> dict[str, Any]:
    """Resolve every Pipeline-controlled copy of the site; deletes nothing (the GCS plan is the existing one).

    A plan is not read-only: the first plan that judges an offloaded run by the site's earliest record writes
    ``site_earliest_record.json`` once in the site's withdrawal journal (``_site_record``), and with
    ``run_scan_cache`` it writes that cache.

    ``run_scan_cache`` keeps what each run's records name between plans
    (``website_withdrawal_run_scan_cache``), so a plan reads only the runs that changed; the plan
    is the same either way. ``scan_deadline`` (a ``time.monotonic`` value, with the cache only)
    ends the plan with ``ScanBudgetSpent`` before reading a run past it; what was read is kept.
    """

    site, identity = _site_identity(Path(capture_root))
    unresolved: list[dict[str, Any]] = []
    lineage = _lineage_intents(identity, site, intent_root, binding_root, unresolved)
    listed = len(unresolved)
    units = _Units([Path(root) for root in run_roots], unresolved).units
    roots_unlisted = {row["path"] for row in unresolved[listed:]}
    seeds = {identity["scene_id"], identity["capture_id"], *lineage["intents"]}
    vocabulary = {token.encode() for token in seeds} | {
        name.encode() for _, name in units if len(name) >= _MIN_CLOSURE_NAME}
    cache = None
    if run_scan_cache is not None:
        from . import website_withdrawal_run_scan_cache as run_scan

        # A word the kept facts cannot answer for: read every run, as without a cache.
        if all(run_scan.cacheable(word) for word in vocabulary):
            cache = run_scan.RunScanCache(Path(run_scan_cache), deadline=scan_deadline)
            for root in (str(Path(run_root)) for run_root in run_roots):
                if root not in roots_unlisted:
                    cache.prune(root, [name for unit_root, name in units if unit_root == root])
    facts: dict[tuple[str, str], _Scan] = {}
    for key, unit in units.items():
        scan = _Scan(vocabulary - {unit["name"].encode()}, identity["request_id"])
        try:
            unit["judged_by"] = _scan_unit(unit, scan, object_store=object_store,
                                           scan_archives=scan_offloaded_archives, seeds=seeds, cache=cache)
        except (WithdrawalDeletionError, OSError, tarfile.TarError) as error:
            reason = str(error) if isinstance(error, WithdrawalDeletionError) else "website_withdrawal_deletion_" \
                "record_unreadable"
            unit["judged_by"] = "unjudged"
            unresolved.append({"path": str(Path(unit["root"]) / unit["name"]), "reason": reason})
        facts[key] = scan
    # A run is bound by naming the site, a site intent, or a bound run; repeat to the fixed point.
    bound_names, bound = set(seeds), set()
    changed = True
    while changed:
        changed = False
        for key, unit in units.items():
            if key not in bound and (unit["name"] in seeds or facts[key].named & bound_names):
                bound.add(key)
                bound_names.add(unit["name"])
                changed = True
    runs, providers = [], set()
    # Offloaded runs whose local record names no site, cleared because they left the host before the site came.
    site_record: dict[str, Any] | None = None
    predating: list[dict[str, Any]] = []
    for key in sorted(units):
        unit, scan = units[key], facts[key]
        if key not in bound:
            # An offloaded run whose local record names only another site is that site's run.
            if unit["judged_by"] == "offloaded_pointer" and not scan.other_sites:
                if site_record is None:
                    site_record = _site_record(site, identity)
                left = _offloaded_before(unit, site_record["epoch"])
                if left is None:
                    unresolved.append({"path": str(Path(unit["root"]) / unit["name"]),
                                       "reason": "website_withdrawal_deletion_offloaded_run_binding_undetermined"})
                else:
                    # Not the site's: nothing is added to the deletion, the run only leaves the unresolved list.
                    predating.append({"path": str(Path(unit["root"]) / unit["name"]), "reason": PREDATES_SITE_REASON,
                                      "offloaded_at_epoch": left, "site_earliest_record_epoch": site_record["epoch"]})
            continue
        if scan.other_sites:
            unresolved.append({"path": str(Path(unit["root"]) / unit["name"]),
                               "reason": "website_withdrawal_deletion_run_names_another_site"})
        providers |= scan.providers
        uris = sorted({*unit["remote_uris"], *filter(None, map(_pointer_uri, unit["pointer_values"]))})
        runs.append({"root": unit["root"], "name": unit["name"],
                     "directory": str(unit["directory"]) if unit["directory"] else None,
                     "inventory_digest": canonical_digest({"rows": unit["inventory"]}),
                     "file_count": len(unit["inventory"]), "pointers": [str(path) for path in unit["pointers"]],
                     "leftovers": [str(path) for path in unit["leftovers"]], "object_uris": uris,
                     "judged_by": unit["judged_by"]})
    workspace = _scene_workspace(site, identity, unresolved)
    screened, foreign_uris = screening.plan_screening(identity, lineage["intents"], queue_root=screening_queue_root,
                                                      work_root=screening_work_root, unresolved=unresolved,
                                                      site_root=site)
    g1 = native_g1.plan_native_g1(identity, lineage["intents"], site=site, unresolved=unresolved,
                                  registration_root=native_g1_registration_root, halves_root=team_scene_halves_root)
    team = team_scene.plan_team_scene(
        identity, lineage["intents"], capture_ids=native_g1._site_capture_ids(site, identity),
        capture_keys=native_g1._site_capture_keys(site, identity), native_g1=g1, halves_root=team_scene_halves_root,
        registry=team_registry, packet_queue_root=team_scene_packet_queue_root,
        probe_queue_root=rigid_probe_queue_root, probe_work_root=rigid_probe_work_root, unresolved=unresolved,
        site_root=site)
    # Handoffs no run has claimed yet (the preparation retry's store): identifiers only, matched by scene and capture.
    unclaimed_section = unclaimed.plan_unclaimed(identity, root=unclaimed_handoff_root, unresolved=unresolved)
    uris = sorted({uri for run in runs for uri in run["object_uris"]}
                  | {uri for attempt in screened["attempts"] for uri in attempt["object_uris"]}
                  | ({workspace["archive_uri"]} if workspace["archive_uri"] else set())
                  | set(_atlas_preview_uris(object_store, identity, unresolved))
                  | set(_scene_preview_uris(object_store, identity, unresolved))
                  | set(_company_clip_uris(object_store, identity, unresolved))
                  | set(_company_simulation_uris(object_store, identity, unresolved))
                  | set(_workspace_slim_uris(object_store, identity, unresolved)))
    # A content-addressed object an unbound run also names is not this site's to delete.
    unbound_uris = set(foreign_uris)
    for key, unit in units.items():
        if key not in bound:
            unbound_uris.update(filter(None, map(_pointer_uri, unit["pointer_values"])))
            unbound_uris.update(unit["remote_uris"])
    objects = []
    for uri in uris:
        if uri in unbound_uris:
            unresolved.append({"uri": uri, "reason": "website_withdrawal_deletion_object_shared_with_unbound_run"})
            continue
        if object_store is None:
            unresolved.append({"uri": uri, "reason": "website_withdrawal_deletion_object_store_unconfigured"})
            continue
        try:
            objects.append({"uri": uri, "versions": object_store.versions(uri)})
        except WithdrawalDeletionError as error:
            unresolved.append({"uri": uri, "reason": str(error)})
    cloud = withdrawal.plan_cloud_cleanup(capture_root=Path(capture_root), storage=cloud_storage) \
        if cloud_storage is not None else None
    local = withdrawal._cleanup_files(site, site / "website_withdrawal")
    present_uncovered = sorted(str(root) for root in uncovered_roots if Path(root).exists())
    # The nine roots with no per-site binding, through their ownership index (website_withdrawal_site_index).
    indexed = None
    if site_index_root is not None:
        try:
            acknowledged = os.lstat(site / "website_withdrawal" / "tombstone.json").st_mtime
        except OSError:
            acknowledged = None
        if site_record is None:
            site_record = _site_record(site, identity)
        indexed = site_index.lookup(site_index_root, uncovered_roots, seeds=seeds,
                                    site_tokens=_site_own_ids(identity),
                                    acknowledged_at_epoch=acknowledged,
                                    site_earliest_record_epoch=site_record["epoch"],
                                    older_than_site_margin_seconds=PREDATES_SITE_MARGIN_SECONDS)
        for row in indexed:
            for entry in row["owned"]:
                try:
                    entry["inventory_digest"] = canonical_digest({"rows": _inventory(Path(entry["path"]))}) \
                        if Path(entry["path"]).is_dir() and not Path(entry["path"]).is_symlink() \
                        else canonical_digest({"rows": [[entry["name"], _regular(Path(entry["path"])).st_size]]})
                except (WithdrawalDeletionError, OSError) as error:
                    entry["inventory_digest"] = None
                    unresolved.append({"path": entry["path"], "reason": str(error)
                                       if isinstance(error, WithdrawalDeletionError)
                                       else "website_withdrawal_deletion_record_unreadable"})
    plan: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA, **{key: identity[key] for key in ("request_id", "scene_id", "capture_id",
                                                                       "tombstone_digest")},
        "legal_hold": identity["legal_hold"], "site_root": str(site),
        "scene_files": {"count": len(local), "digest": canonical_digest({"rows": [
            [row["path"], row["size"], row["inode"], row["mtime_ns"]] for row in local]})},
        "scene_workspace": workspace, "runs": runs, "screening": screened, "native_g1": g1, "team_scene": team,
        "unclaimed_handoffs": unclaimed_section,
        "objects": objects,
        "object_bucket": getattr(object_store, "bucket", None),
        "cloud_plan_digest": cloud["digest"] if cloud else None,
        "cloud_bucket": cloud["bucket"] if cloud else None,
        "lineage": lineage, "run_roots": [str(root) for root in run_roots],
        "providers_named_in_run_evidence": sorted(providers),
        "uncovered_pipeline_roots": present_uncovered,
        "indexed_roots": indexed,
        "provider_copies": provider_copy.plan_providers(site) if provider_copies else None,
        "unresolved": sorted(unresolved, key=lambda row: json.dumps(row, sort_keys=True)),
        "scan_offloaded_archives": bool(scan_offloaded_archives),
        "offloaded_runs_older_than_site": {"margin_seconds": PREDATES_SITE_MARGIN_SECONDS,
                                           "site_earliest_record": site_record, "runs": predating},
    }
    plan["digest"] = canonical_digest(plan, digest_field="digest")
    return plan


def _remaining(plan: Mapping[str, Any], cloud_deleted: bool) -> list[dict[str, Any]]:
    remaining = [dict(row) for row in PROVIDER_COPIES]
    if plan["providers_named_in_run_evidence"]:
        remaining.append({"holder": "providers_named_in_run_evidence", "names": plan["providers_named_in_run_evidence"],
                          "reason": "these providers received run inputs; the Pipeline cannot delete their copies"})
    if not cloud_deleted:
        remaining.append({"holder": "capture_source_bucket", "prefix": f"scenes/{plan['scene_id']}/",
                          "reason": "no source bucket was named for this deletion; use --bucket"})
    if plan.get("indexed_roots") is None:
        remaining.extend({"holder": "pipeline_root_not_covered", "path": path,
                          "reason": "not scanned by withdrawal deletion v1; may hold derived copies"
                                    + (f" ({UNCOVERED_ROOT_HOLDS[Path(path).name]}; no per-site binding on disk is "
                                       "verified for it)" if Path(path).name in UNCOVERED_ROOT_HOLDS else "")}
                         for path in plan["uncovered_pipeline_roots"])
    else:
        remaining.extend(site_index.blocking(plan["indexed_roots"]))
        remaining.extend(site_index.kept(plan["indexed_roots"]))
    if plan.get("provider_copies") is not None:
        remaining.extend({"holder": "not_deleted_at_provider", **row}
                         for row in plan["provider_copies"]["not_deleted_at_provider"])
    older = (plan.get("offloaded_runs_older_than_site") or {}).get("runs") or []
    if older:
        remaining.append({"holder": "offloaded_runs_older_than_site", "count": len(older),
                          "reason": "kept: offloaded runs whose sealed pointers name no site and say they left the "
                                    f"host more than {PREDATES_SITE_MARGIN_SECONDS // 3600} hours before the site's "
                                    "earliest record there; they cannot hold its data and are not this site's to "
                                    "delete (each is listed in offloaded_runs_older_than_site)"})
    remaining.append({"holder": "retained_audit_and_lineage_metadata",
                      "paths": [str(Path(plan["site_root"]) / "website_withdrawal"),
                                *plan["lineage"]["registrations"]],
                      "intents": plan["lineage"]["intents"],
                      "reason": "the withdrawal journal and source registrations/intents carry identifiers, "
                                "not capture bytes, and stay as audit"})
    remaining.extend(screening.remaining(plan["screening"]))
    remaining.extend(native_g1.remaining(plan["native_g1"]))
    remaining.extend(team_scene.remaining(plan["team_scene"]))
    remaining.extend(unclaimed.remaining(plan.get("unclaimed_handoffs") or {"root": None}))
    return remaining


def policy_copy_classes(plan: Mapping[str, Any], *, cloud_deleted: bool, applied: bool,
                        cloud_retained: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """Each retention-policy data class: what this deletion removes (or plans to) and what remains, and why.

    ``cloud_retained``: the source bucket's soft-deleted versions, still restorable until their purge times."""

    rows = []
    for name, row in POLICY_COPY_CLASSES.items():
        covered = list(row["covered"])
        remaining = [{"what": name, "reason": row["not_covered"]}]
        if name == "raw_capture_truth" and not cloud_deleted:
            covered = covered[:1]
            remaining.append({"what": f"scenes/{plan['scene_id']}/ in the capture source bucket",
                              "reason": "no source bucket was named for this deletion; use --bucket"})
        if name == "raw_capture_truth" and cloud_retained:
            remaining.append({"what": f"soft-deleted versions of scenes/{plan['scene_id']}/ in the capture source "
                                      "bucket",
                              "reason": "restorable at the provider until "
                                        f"{max(str(copy['hard_delete_time']) for copy in cloud_retained)}; nothing "
                                        "can remove them sooner"})
        rows.append({"class": name, "status": "removed_in_part" if covered else "remaining",
                     "removed" if applied else "planned_removal": covered, "remaining": remaining})
    return rows


def apply_withdrawal_deletion(*, capture_root: Path, expected_plan_digest: str,
                              authorize_complete_deletion: bool = False,
                              authorization: Mapping[str, Any] | None = None, **resolution: Any) -> dict[str, Any]:
    """Delete exactly a reviewed plan's copies; refuse anything unresolved, held or changed.

    ``authorization`` (optional) is sealed into the receipt as who authorized the deletion: the
    automatic pass (``website_capture_withdrawal_automatic``) names the owner's standing approval
    and its digest there. It never replaces ``authorize_complete_deletion`` or any refusal below.

    It holds every same-site Atlas preview lock throughout, so no preview step can
    publish a new copy between this plan's object listing and its deletion; a step
    in progress refuses (``atlas_preview_busy``) and the operator retries. Each
    capture's scene preview lock is held the same way (``scene_preview_busy``). It holds
    each capture's screening review-video retention lock the same way
    (``review_videos_busy``), so no video is copied in while the site is deleted,
    and the team scene packet queue's lock (``team_scene_packets_busy``), so no
    worker run compiles a half or writes a derived row or status meanwhile.
    The screening deletes come first, after their re-plan under the screening
    coordinator's ledger lock, which is released before any of them
    (``website_capture_withdrawal_screening.apply_screening``).
    """

    _require(authorize_complete_deletion is True, "explicit_authorization_required")
    from .website_atlas_preview_store import JOB_FILE, LOCK_FILE
    site = withdrawal._site(Path(capture_root))
    jobs = {path.parent for name in (JOB_FILE, LOCK_FILE)
            for path in site.glob(f"captures/*/pipeline/atlas/{name}")}
    with ExitStack() as locks:
        for job_dir in sorted(jobs):
            _require(not any(path.is_symlink() for path in (job_dir, *job_dir.parents)), "unsafe_entry")
            try:
                descriptor = os.open(job_dir / LOCK_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                _require(not (job_dir / JOB_FILE).exists(), "atlas_preview_lock_missing")
                continue
            except OSError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_atlas_preview_lock_unsafe") from None
            lock = locks.enter_context(os.fdopen(descriptor, "rb"))
            _require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "atlas_preview_lock_unsafe")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_atlas_preview_busy") from None
        from .website_scene_preview import DIRECTORY as SCENE_PREVIEW_DIRECTORY, LOCK_FILE as SCENE_PREVIEW_LOCK
        for path in sorted(site.glob(f"captures/*/{'/'.join(SCENE_PREVIEW_DIRECTORY)}/{SCENE_PREVIEW_LOCK}")):
            _require(not any(item.is_symlink() for item in (path, *path.parents)), "unsafe_entry")
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_scene_preview_lock_unsafe") from None
            lock = locks.enter_context(os.fdopen(descriptor, "rb"))
            _require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "scene_preview_lock_unsafe")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_scene_preview_busy") from None
        from .website_company_clip import DIRECTORY as CLIP_DIRECTORY, LOCK_FILE as CLIP_LOCK
        for path in sorted(site.glob(f"captures/*/{'/'.join(CLIP_DIRECTORY)}/{CLIP_LOCK}")):
            _require(not any(item.is_symlink() for item in (path, *path.parents)), "unsafe_entry")
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_company_clip_lock_unsafe") from None
            lock = locks.enter_context(os.fdopen(descriptor, "rb"))
            _require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "company_clip_lock_unsafe")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_company_clip_busy") from None
        from .website_company_simulation import DIRECTORY as SIMULATION_DIRECTORY, LOCK_FILE as SIMULATION_LOCK
        for path in sorted(site.glob(f"captures/*/{'/'.join(SIMULATION_DIRECTORY)}/{SIMULATION_LOCK}")):
            _require(not any(item.is_symlink() for item in (path, *path.parents)), "unsafe_entry")
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_company_simulation_lock_unsafe") from None
            lock = locks.enter_context(os.fdopen(descriptor, "rb"))
            _require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "company_simulation_lock_unsafe")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_company_simulation_busy") from None
        from .screening_retained_ledger import REVIEW_VIDEOS_DIRNAME as REVIEW_VIDEOS, REVIEW_VIDEOS_LOCK_NAME as REVIEW_LOCK
        for path in sorted(site.glob(f"captures/*/pipeline/{REVIEW_VIDEOS}/{REVIEW_LOCK}")):
            _require(not any(item.is_symlink() for item in (path, *path.parents)), "unsafe_entry")
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_review_videos_lock_unsafe") from None
            lock = locks.enter_context(os.fdopen(descriptor, "rb"))
            _require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "review_videos_lock_unsafe")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WithdrawalDeletionError("website_withdrawal_deletion_review_videos_busy") from None
        team_scene.hold_packet_queue(locks, resolution.get("team_scene_packet_queue_root",
                                                           team_scene.DEFAULT_PACKET_QUEUE_ROOT))
        return _apply_withdrawal_deletion(capture_root=capture_root, expected_plan_digest=expected_plan_digest,
                                          authorization=authorization, **resolution)


def _apply_withdrawal_deletion(*, capture_root: Path, expected_plan_digest: str,
                               authorization: Mapping[str, Any] | None = None, **resolution: Any) -> dict[str, Any]:
    _require(re.fullmatch(r"sha256:[0-9a-f]{64}", str(expected_plan_digest)), "plan_digest_invalid")
    plan = plan_withdrawal_deletion(capture_root=capture_root, **resolution)
    _require(plan["digest"] == expected_plan_digest, "plan_changed")
    _require(not plan["unresolved"], "unresolved_copies")
    _require(plan["legal_hold"] is False, "legal_hold")
    cloud_storage = resolution.get("cloud_storage")
    if cloud_storage is not None:
        # The bucket step comes last. An identity that may not delete there would leave the site half deleted
        # and the pass failing every hour, so it is checked before the first delete (2026-11-27: the unit's
        # shared key could only list and read the capture bucket).
        missing = cloud_storage.missing_permissions()
        _require(not missing, "capture_source_bucket_permission_missing:" + ",".join(missing))
    store, deleted = resolution.get("object_store"), {"objects": [], "runs": [], "files": []}
    # Screening first: if its attempts changed since the plan, nothing at all is deleted.
    screened = {uri for attempt in plan["screening"]["attempts"] for uri in attempt["object_uris"]}
    identity = {key: plan[key] for key in ("request_id", "scene_id", "capture_id")}
    removed, screening_objects = screening.apply_screening(
        plan["screening"], [row for row in plan["objects"] if row["uri"] in screened], store,
        lambda unresolved: screening.plan_screening(
            identity, plan["lineage"]["intents"], unresolved=unresolved, site_root=Path(plan["site_root"]),
            **{f"{name}_root": Path(plan["screening"][f"{name}_root"]) if plan["screening"][f"{name}_root"] else None
               for name in ("queue", "work")}))
    deleted["objects"].extend(screening_objects)
    for row in plan["objects"]:
        if row["uri"] in screened:
            continue
        for key, version in row["versions"]:
            store.delete(key, version)
        _require(store.versions(row["uri"]) == [], "object_versions_remaining")
        deleted["objects"].append({"uri": row["uri"], "versions_deleted": len(row["versions"])})
    for run in plan["runs"]:
        if run["directory"]:
            directory = Path(run["directory"])
            _require(canonical_digest({"rows": _inventory(directory)}) == run["inventory_digest"], "run_changed")
            shutil.rmtree(directory)
            deleted["runs"].append(run["directory"])
            if resolution.get("run_scan_cache") is not None:
                # What the plans kept of the run's records goes with it.
                from .website_withdrawal_run_scan_cache import RunScanCache

                RunScanCache(Path(resolution["run_scan_cache"])).forget(run["root"], run["name"])
        for path in (*run["leftovers"], *run["pointers"]):
            target = Path(path)
            if stat.S_ISLNK(os.lstat(target).st_mode) if os.path.lexists(target) else False:
                # Only a restore leftover's name gets here (``_scan_unit``): the link itself goes, its target never.
                os.unlink(target)
            elif target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            deleted["files"].append(path)
    g1_deleted = native_g1.apply_native_g1(plan["native_g1"])
    # After the G1 namespaces inside them: each half is then checked whole before it goes.
    team_deleted = team_scene.apply_team_scene(plan["team_scene"])
    deleted["unclaimed_handoffs"] = unclaimed.apply_unclaimed(plan["unclaimed_handoffs"])
    indexed_result = _apply_indexed(
        plan.get("indexed_roots") or [],
        seeds={plan["scene_id"], plan["capture_id"], *plan["lineage"]["intents"]},
        site_tokens=_site_own_ids(plan), journal=Path(plan["site_root"]) / "website_withdrawal")
    indexed_refused = indexed_result["refused"]
    deleted["indexed_root_entries"] = indexed_result["entries"]
    deleted["content_blobs"] = indexed_result["blobs"]
    # Recorded ids are already in the journal's ledger: a failed provider delete is retried by the next run.
    provider_results = (provider_copy.apply_providers(plan["provider_copies"], resolution.get("provider_deleters"))
                        if plan.get("provider_copies") is not None else None)
    workspace = plan["scene_workspace"]
    for path in workspace["retiring_leftovers"]:
        shutil.rmtree(path)
        deleted["files"].append(path)
    if workspace["receipt"]:
        Path(workspace["receipt"]).unlink()
        deleted["files"].append(workspace["receipt"])
    local_plan = withdrawal.plan_local_cleanup(capture_root=Path(capture_root))
    # The local cleanup deletes only the scene files the reviewed plan covered.
    _require(len(local_plan["files"]) == plan["scene_files"]["count"] and canonical_digest({"rows": [
        [row["path"], row["size"], row["inode"], row["mtime_ns"]] for row in local_plan["files"]]})
        == plan["scene_files"]["digest"], "scene_files_changed")
    local = withdrawal.apply_local_cleanup(capture_root=Path(capture_root), expected_plan_digest=local_plan["digest"],
                                           authorize_local_deletion=True)
    cloud_retained: list[dict[str, Any]] = []
    if cloud_storage is not None:
        withdrawal.apply_cloud_cleanup(capture_root=Path(capture_root), storage=cloud_storage,
                                       expected_plan_digest=plan["cloud_plan_digest"], authorize_cloud_deletion=True)
        # Deleted, yet the bucket's soft-delete policy keeps each version restorable until its purge time.
        cloud_retained = [{"provider": "google_cloud_storage", "kind": "soft_deleted_object",
                           "bucket": cloud_storage.bucket_name, **copy,
                           "reason": "the capture bucket's soft-delete policy keeps this deleted version restorable "
                                     "until hard_delete_time; nothing can remove it sooner, and Google Cloud "
                                     "Storage purges it then"}
                          for copy in withdrawal.cloud_soft_deleted_retention(capture_root=Path(capture_root),
                                                                              storage=cloud_storage)]
    remaining = _remaining(plan, cloud_storage is not None)
    if cloud_retained:
        remaining.append({"holder": "capture_source_bucket_soft_deleted", "copies": cloud_retained,
                          "reason": "deleted, but restorable at the provider until each copy's hard_delete_time"})
    if plan.get("provider_copies") is not None:
        remaining.extend(provider_copy.blocking(plan["provider_copies"], provider_results))
    incomplete = completion_blockers(plan, cloud_deleted=cloud_storage is not None, provider_results=provider_results)
    if indexed_refused:
        incomplete.append({"holder": "pipeline_root_entry_not_confirmed", "entries": indexed_refused,
                           "reason": "a fresh read of these entries did not show them to be only this site's; "
                                     "they were kept and the index reads them again"})
    if indexed_result["blobs_refused"]:
        incomplete.append({"holder": "content_blob_not_confirmed", "blobs": indexed_result["blobs_refused"],
                           "reason": "at deletion, these blobs had a referrer other than this site's entries, or "
                                     "had changed; they were kept and are planned again"})
    shared_blobs = [{key: blob.get(key) for key in ("path", "size", "referrers", "reason")}
                    for row in plan.get("indexed_roots") or [] for blob in (row.get("content_store") or {}).get(
                        "shared") or [] if blob["path"] not in set(indexed_result["blobs"])
                    and os.path.lexists(blob["path"])] + indexed_result["blobs_now_shared"]
    if shared_blobs:
        remaining.append({"holder": "content_blobs_shared", "blobs": shared_blobs,
                          "reason": "kept: another site, an entry of unknown owner or a link outside the root "
                                    "still refers to these blobs; once this site's entries are gone they are not "
                                    "this site's"})
    retention = (provider_copy.retention_remains(plan["provider_copies"])
                 if plan.get("provider_copies") is not None else []) + cloud_retained
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA, "plan_digest": plan["digest"],
        **{key: plan[key] for key in ("request_id", "scene_id", "capture_id", "tombstone_digest")},
        "deleted": {**deleted, "scene_files": len(local_plan["files"]),
                    "scene_local_cleanup_receipt_digest": local["local_cleanup_receipt_digest"],
                    "capture_source_bucket_prefix": f"scenes/{plan['scene_id']}/" if cloud_storage else None,
                    "beta_screening": screening.receipt_section(plan["screening"], removed, store,
                                                                screening_objects),
                    "native_g1": g1_deleted, "team_scene": team_deleted},
        "remaining": remaining,
        "policy_copy_classes": policy_copy_classes(plan, cloud_deleted=cloud_storage is not None, applied=True,
                                                   cloud_retained=cloud_retained),
        # A deferred screening attempt is covered but not yet deleted.
        "covered_copies_deleted": not plan["screening"]["deferred"],
        "pipeline_controlled_deletion_complete": (not plan["uncovered_pipeline_roots"] and cloud_storage is not None
                                                  and not screening.incomplete(plan["screening"])
                                                  and not native_g1.incomplete(plan["native_g1"])
                                                  and not team_scene.incomplete(plan["team_scene"])
                                                  and not unclaimed.remaining(plan["unclaimed_handoffs"])),
        "provider_copies_deleted": False, "physical_erasure_proven": False,
        "applied_at_iso": datetime.now(timezone.utc).isoformat(),
        # "complete": every root is indexed for this site and every copy found is gone, at the providers
        # too where they offer a delete; otherwise "incomplete" with each remaining holder and reason.
        "deletion_status": deletion_status(incomplete, retention),
        "incomplete_reasons": incomplete,
        "provider_retention_remains": retention,
        # Every shared store, every receipt: what was the site's, what is shared, and the blobs nobody refers to
        # (with those that predate the withdrawal and so may be a leftover of this site).
        "content_stores": [{"store": row["content_store"]["store"], "fully_read": row["content_store"]["complete"],
                            "site_blobs": len(row["content_store"]["site_blobs"]),
                            "shared_blobs": len(row["content_store"]["shared"]),
                            "unreferenced": row["content_store"]["unreferenced"]}
                           for row in plan.get("indexed_roots") or [] if row.get("content_store")],
    }
    if provider_results is not None:
        receipt["provider_copies"] = {
            "copies": [{key: row.get(key) for key in ("provider", "kind", "id", "status", "last_error", "attempts",
                                                      "answered_at")}
                       for row in provider_copy.plan_providers(Path(plan["site_root"]))["copies"]],
            "unknown": plan["provider_copies"]["unknown"],
            "not_deleted_at_provider": plan["provider_copies"]["not_deleted_at_provider"]}
    if plan.get("offloaded_runs_older_than_site") is not None:
        # Which runs the plan did not count as undetermined, and the two times it compared for each.
        receipt["offloaded_runs_older_than_site"] = plan["offloaded_runs_older_than_site"]
    if authorization is not None:
        receipt["authorization"] = json.loads(json.dumps(dict(authorization)))
    receipt["digest"] = canonical_digest(receipt, digest_field="digest")
    receipt_path = Path(plan["site_root"]) / "website_withdrawal" / "deletion_receipts" / f"{plan['digest'][7:]}.json"
    standing = _standing_receipt(receipt_path, plan)
    if standing is not None:
        # The same plan, applied again: its receipt stands. A new one under the same name would differ only in its
        # time, and the write-once receipt refuses that as a conflict.
        return standing
    withdrawal._persist(receipt_path, receipt)
    return receipt


def _standing_receipt(path: Path, plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sealed receipt already written for this plan digest, or None. Anything else there is left to ``_persist``."""

    if not path.is_file() or path.is_symlink():
        return None
    value = _read_json_object(path)
    if (value and value.get("schema_version") == RECEIPT_SCHEMA and value.get("plan_digest") == plan["digest"]
            and value.get("tombstone_digest") == plan["tombstone_digest"]
            and value.get("digest") == canonical_digest(value, digest_field="digest")):
        return value
    return None


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _apply_indexed(rows: Sequence[Mapping[str, Any]], *, seeds: set[str], site_tokens: set[str], journal: Path
                   ) -> dict[str, Any]:
    """Delete the site's indexed entries and its content blobs, each only after a fresh read from disk.

    The index is a cache: a nested record can change without the entry's own mtime changing, and a
    blob can gain a referrer. First every owned entry is read again (its records must name only this
    site, its files unchanged since the plan); an entry that fails is kept, queued for the index to
    read again, and reported. Then, while the confirmed entries still hold their links, each blob the
    plan found to be only the site's is written to the journal and deleted only if every one of its
    links is in those entries (``website_withdrawal_content_blobs``); blobs an interrupted earlier pass
    decided are finished the same way. Only then are the confirmed entries removed.
    """

    from . import website_withdrawal_content_blobs as content_blobs

    refused: list[dict[str, Any]] = []
    confirmed: list[Path] = []
    for row in rows:
        for entry in row["owned"]:
            path = Path(entry["path"])
            if not os.path.lexists(path):
                continue
            reason = None if entry.get("inventory_digest") is not None else "entry_unreadable_at_plan"
            if reason is None:
                reason = site_index.confirm_owned(path, seeds=seeds, site_tokens=site_tokens)
            if reason is None:
                try:
                    current = (canonical_digest({"rows": _inventory(path)}) if path.is_dir() and not path.is_symlink()
                               else canonical_digest({"rows": [[entry["name"], _regular(path).st_size]]}))
                except (WithdrawalDeletionError, OSError):
                    current = None
                reason = None if current == entry["inventory_digest"] else "entry_changed_since_plan"
            if reason is not None:
                site_index.mark_unscanned(Path(row["index_root"]), Path(row["root"]), entry["name"])
                refused.append({"path": str(path), "reason": reason})
                continue
            confirmed.append(path)
    site_blobs = [blob for row in rows for blob in (row.get("content_store") or {}).get("site_blobs") or []]
    content_blobs.record_decision(journal, site_blobs)
    blobs_deleted, blobs_refused, now_shared = content_blobs.apply_site_blobs(site_blobs, journal=journal,
                                                                              confirmed_entries=confirmed)
    deleted = []
    for path in confirmed:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        deleted.append(str(path))
    return {"entries": deleted, "refused": refused, "blobs": blobs_deleted, "blobs_refused": blobs_refused,
            "blobs_now_shared": now_shared}


COMPLETE = "complete"
COMPLETE_PROVIDER_RETENTION_REMAINS = "complete_provider_retention_remains"
INCOMPLETE = "incomplete"
# The statuses after which nothing this system can delete is left; passes end on either.
FINISHED_STATUSES = frozenset({COMPLETE, COMPLETE_PROVIDER_RETENTION_REMAINS})


def deletion_status(incomplete: Sequence[Mapping[str, Any]], retention: Sequence[Mapping[str, Any]]) -> str:
    """``complete``: nothing known remains, here or at any provider. ``complete_provider_retention_remains``:
    everything this system can delete is gone, and the copies in ``provider_retention_remains`` stay at their
    providers under the providers' own retention. ``incomplete``: something could still be deleted or read."""

    if incomplete:
        return INCOMPLETE
    return COMPLETE_PROVIDER_RETENTION_REMAINS if retention else COMPLETE


def completion_blockers(plan: Mapping[str, Any], *, cloud_deleted: bool,
                        provider_results: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """What this system could still delete or has not read; empty when nothing is. Copies a provider offers no
    delete for are not here: they make the status ``complete_provider_retention_remains``."""

    rows: list[dict[str, Any]] = []
    if plan.get("indexed_roots") is None:
        rows.extend({"holder": "pipeline_root_not_indexed", "path": path, "reason": "no ownership index was read"}
                    for path in plan["uncovered_pipeline_roots"])
    else:
        rows.extend(site_index.blocking(plan["indexed_roots"]))
    if not cloud_deleted:
        rows.append({"holder": "capture_source_bucket", "reason": "no source bucket was named for this deletion"})
    for name, module in (("screening", screening), ("native_g1", native_g1), ("team_scene", team_scene)):
        if module.incomplete(plan[name]):
            rows.append({"holder": "beta_screening" if name == "screening" else name,
                         "reason": "copies may remain; see remaining"})
    rows.extend(unclaimed.remaining(plan.get("unclaimed_handoffs") or {"root": None}))
    if plan.get("provider_copies") is None:
        rows.append({"holder": "provider_copies_not_checked", "reason": "provider copies were not looked up"})
    else:
        rows.extend(provider_copy.blocking(plan["provider_copies"], provider_results))
    return rows


def run_cli(args: Any) -> dict[str, Any]:
    """``delete``: a dry-run plan by default; ``--apply`` executes exactly the reviewed plan."""

    store = B2ObjectVersions.configured() if args.object_store else None
    cloud = withdrawal.GoogleWebsiteCleanupStorage(args.bucket) if args.bucket else None
    resolution = {"run_roots": tuple(args.run_root or DEFAULT_RUN_ROOTS), "intent_root": args.intent_root,
                  "binding_root": args.binding_root, "object_store": store, "cloud_storage": cloud,
                  "scan_offloaded_archives": args.scan_offloaded_archives,
                  "screening_queue_root": args.screening_queue_root, "screening_work_root": args.screening_work_root,
                  "native_g1_registration_root": args.native_g1_registration_root,
                  "team_scene_halves_root": args.team_scene_halves_root, "team_registry": args.team_registry,
                  "team_scene_packet_queue_root": args.team_scene_packet_queue_root,
                  "rigid_probe_queue_root": args.rigid_probe_queue_root,
                  "rigid_probe_work_root": args.rigid_probe_work_root,
                  "unclaimed_handoff_root": args.unclaimed_handoff_root,
                  "site_index_root": args.site_index_root, "provider_copies": args.provider_copies,
                  "provider_deleters": provider_copy.production_deleters() if args.provider_copies else None}
    if not args.apply:
        return {"mode": "dry_run", "plan": plan_withdrawal_deletion(capture_root=args.capture_root, **resolution)}
    return apply_withdrawal_deletion(capture_root=args.capture_root, expected_plan_digest=args.expected_plan_digest
                                     or "", authorize_complete_deletion=args.authorize_complete_deletion,
                                     **resolution)


def add_cli_arguments(parser: Any) -> None:
    parser.add_argument("--run-root", type=Path, action="append",
                        help="Run root to search (repeatable); defaults to the evidence_cold roots")
    parser.add_argument("--intent-root", type=Path, default=DEFAULT_INTENT_ROOT)
    parser.add_argument("--binding-root", type=Path, default=DEFAULT_BINDING_ROOT)
    parser.add_argument("--object-store", action="store_true",
                        help="Use the configured B2 artifact store client to list and delete object versions")
    parser.add_argument("--screening-queue-root", type=Path, default=screening.DEFAULT_QUEUE_ROOT,
                        help="Beta screening queue root holding the ledger and plans")
    parser.add_argument("--screening-work-root", type=Path, default=screening.DEFAULT_WORK_ROOT,
                        help="Beta screening work root holding attempt directories")
    parser.add_argument("--native-g1-registration-root", type=Path, default=native_g1.DEFAULT_REGISTRATION_ROOT,
                        help="The screening service's G1 site registration rows and their status")
    parser.add_argument("--team-scene-halves-root", type=Path, default=native_g1.DEFAULT_HALVES_ROOT,
                        help="Compiled team scene halves (each with its native-g1 G1 packets)")
    parser.add_argument("--team-registry", type=Path, default=team_scene.DEFAULT_REGISTRY,
                        help="The operator team registry whose derived_profiles.root holds the rows naming each half")
    parser.add_argument("--team-scene-packet-queue-root", type=Path, default=team_scene.DEFAULT_PACKET_QUEUE_ROOT,
                        help="The team scene packet queue holding each capture's requests and statuses")
    parser.add_argument("--rigid-probe-queue-root", type=Path, default=team_scene.DEFAULT_PROBE_QUEUE_ROOT,
                        help="The rigid robot-free probe queue holding each capture's probe entries and jobs")
    parser.add_argument("--rigid-probe-work-root", type=Path, default=team_scene.DEFAULT_PROBE_WORK_ROOT,
                        help="The rigid robot-free probe bulk volume holding each attempt's bundle and run output")
    parser.add_argument("--site-index-root", type=Path,
                        help="The ownership index of the roots with no per-site binding (the hourly unit keeps it "
                             "under its report root, site-index/)")
    parser.add_argument("--provider-copies", action="store_true",
                        help="Look up the site's provider copies and, with --apply, delete them at the provider")
    parser.add_argument("--unclaimed-handoff-root", type=Path, default=unclaimed.DEFAULT_ROOT,
                        help="The preparation retry's store of handoffs no run has claimed yet")
    parser.add_argument("--scan-offloaded-archives", action="store_true",
                        help="Read offloaded run archives whose pointer cannot show their site")
    parser.add_argument("--apply", action="store_true", help="Delete; without it the deletion is a dry run")
    parser.add_argument("--authorize-complete-deletion", action="store_true")



def main(argv: Any = None) -> None:
    """``python -m blueprint_pipeline.website_capture_withdrawal_deletion``: a dry run unless ``--apply``.

    Its own command, so the intake's withdrawal route (``website_capture_withdrawal``) never imports
    this module, which reaches the screening ledger and the paid launch path.
    """
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--expected-plan-digest")
    parser.add_argument("--bucket", help="Existing operator-authorized source bucket for an exact cloud plan")
    add_cli_arguments(parser)
    print(json.dumps(run_cli(parser.parse_args(argv)), indent=2))


__all__ = [
    "DEFAULT_RUN_ROOTS",
    "PLAN_SCHEMA",
    "RECEIPT_SCHEMA",
    "B2ObjectVersions",
    "WithdrawalDeletionError",
    "apply_withdrawal_deletion",
    "plan_withdrawal_deletion",
    "policy_copy_classes",
]


if __name__ == "__main__":
    main()
