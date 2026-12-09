"""Derive controls from authenticated scene intent and retained preparation.

This worker publishes admitted metadata and installs the canonical controls
intent. It never allocates a provider. Its catalog is service-owned configuration,
never a filesystem-path field accepted from a customer.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from . import task_evaluation_configured_controls_continuation_provisioning as producer
from . import task_evaluation_scene_intake as intake
from .decision_evidence_contracts import canonical_digest
from .project_spend_reconciliation import validate_project_spend_reconciliation
from .task_evaluation_configured_scene_object_store import (
    TaskEvaluationConfiguredSceneObjectStoreError as _StoreError,
)
from .task_evaluation_controls_byte_digests import asset_digest, payload_digest
from .task_evaluation_controls_context_contracts import (
    CATALOG_SCHEMA as CATALOG_SCHEMA,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    CONFIG_ENV as CONFIG_ENV,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    CONTENT_CATALOG_SCHEMA as CONTENT_CATALOG_SCHEMA,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    _json as _json,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    _require as _require,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    _scene_intent as _scene_intent,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    _seal as _seal,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_controls_context_contracts import (
    _sealed as _sealed,  # noqa: PLC0414 - compatibility reexport
)
from .task_evaluation_scene_preparation_link_contract import (
    LINK_SCHEMA,
    validate_preparation_link,
)


def resolve_robot_catalog(value: Mapping[str, Any], *, source_commit: str) -> dict[str, Any]:
    """Bind retained robot/runtime content to execution without rewriting the seed."""
    _require(value.get("catalog_digest") == canonical_digest(value, digest_field="catalog_digest"), "catalog_invalid")
    if value.get("schema_version") == CATALOG_SCHEMA:
        return dict(value)
    _require(value.get("schema_version") == CONTENT_CATALOG_SCHEMA
             and isinstance(value.get("bindings"), dict)
             and intake._COMMIT.fullmatch(source_commit) is not None, "content_catalog_invalid")
    bindings = {name: _resolve_binding(name, row, source_commit) for name, row in value["bindings"].items()}
    return _seal({"schema_version": CATALOG_SCHEMA, "bindings": bindings,
                  "source_content_catalog_digest": value["catalog_digest"]}, "catalog_digest")


def _resolve_binding(name: Any, row: Any, source_commit: str) -> dict[str, Any]:
    _require(intake._identifier(name) and isinstance(row, dict)
             and "expected_production_commit" not in row, "content_catalog_binding_invalid")
    _asset(row["robot_asset_usd"])
    _asset(row["embodiment_camera_template"])
    _require(payload_digest(Path(row["runtime_source_payload_dir"])) == row["runtime_digest"], "runtime_digest_mismatch")
    return {**row, "expected_production_commit": source_commit}


def resolve_usable_robot_catalog(value: Mapping[str, Any], *,
                                 source_commit: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Resolve the catalog, leaving out each binding whose retained bytes fail.

    The catalog itself must still be sealed and well formed. A binding whose
    robot USD, camera template or runtime payload is missing or changed is not
    in the returned catalog and is named, with its code, in the second value;
    only the scenes that need it are held. Every other binding stays usable.
    """
    _require(value.get("catalog_digest") == canonical_digest(value, digest_field="catalog_digest"), "catalog_invalid")
    if value.get("schema_version") == CATALOG_SCHEMA:
        return dict(value), {}
    _require(value.get("schema_version") == CONTENT_CATALOG_SCHEMA
             and isinstance(value.get("bindings"), dict)
             and intake._COMMIT.fullmatch(source_commit) is not None, "content_catalog_invalid")
    bindings: dict[str, Any] = {}
    unusable: dict[str, str] = {}
    for name, row in value["bindings"].items():
        try:
            bindings[name] = _resolve_binding(name, row, source_commit)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            code = str(exc) if isinstance(exc, ValueError) else "controls_autoprovision_asset_invalid"
            unusable[str(name)] = code
    return _seal({"schema_version": CATALOG_SCHEMA, "bindings": bindings,
                  "source_content_catalog_digest": value["catalog_digest"]}, "catalog_digest"), unusable


#: A scene whose robot binding has missing or changed retained bytes.
ROBOT_BINDING_UNAVAILABLE = "controls_autoprovision_robot_binding_unavailable"


def _needed_binding_id(directory: Path, intent: Mapping[str, Any]) -> str | None:
    """The binding this scene would use: the owner's explicit choice, else its assignment."""
    explicit = intent["request"]["task"].get("robot_binding_id")
    if explicit is not None:
        return str(explicit)
    from .task_evaluation_scene_robot_assignment import FILENAME
    path = directory / FILENAME
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = _json(path).get("robot_binding_id")
    except (ValueError, OSError, TypeError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def _owner_authority_live(directory: Path, intent: Mapping[str, Any]) -> bool:
    try:
        return (not (directory / "revoked.json").exists()
                and time.time() < intake.effective_execution_expiry(directory, intent))
    except (ValueError, OSError, KeyError, TypeError):
        return False


def build_preparation_link(**fields: Any) -> dict[str, Any]:
    value = {"schema_version": LINK_SCHEMA, **fields}
    value["link_digest"] = canonical_digest(value, digest_field="link_digest")
    return validate_preparation_link(value)


def _asset(row: Mapping[str, Any]) -> Path:
    path = Path(row["path"])
    _require(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents))
             and path.is_file(), "asset_invalid")
    _require(asset_digest(path) == row["digest"], "asset_invalid")
    return path


def provision_link(*, link_path: Path, scene_root: Path, preparation_queue_root: Path,
                   catalog: Mapping[str, Any], controls_root: Path, intent_root: Path,
                   profile_dir: Path, expected_production_commit: str,
                   trusted_clients: set[str], now: float | None = None,
                   provisioner: Callable[..., Mapping[str, Any]] | None = None,
                   installer: Callable[..., Mapping[str, Any]] | None = None,
                   service_group: str | None = "blueprint") -> dict[str, Any]:
    moment = time.time() if now is None else now
    link = validate_preparation_link(_sealed(link_path, "link_digest"))
    _require(link_path.parent == scene_root / link["intent_id"], "link_location_invalid")
    return _provision_validated_link(link=link, scene_root=scene_root,
        preparation_queue_root=preparation_queue_root, catalog=catalog, controls_root=controls_root,
        intent_root=intent_root, profile_dir=profile_dir,
        expected_production_commit=expected_production_commit, trusted_clients=trusted_clients,
        now=now, moment=moment, provisioner=provisioner, installer=installer,
        service_group=service_group)


def _provision_validated_link(*, link: Mapping[str, Any], scene_root: Path,
                   preparation_queue_root: Path, catalog: Mapping[str, Any], controls_root: Path,
                   intent_root: Path, profile_dir: Path, expected_production_commit: str,
                   trusted_clients: set[str], now: float | None, moment: float,
                   provisioner: Callable[..., Mapping[str, Any]] | None,
                   installer: Callable[..., Mapping[str, Any]] | None,
                   service_group: str | None) -> dict[str, Any]:
    directory = scene_root / link["intent_id"]
    intent = _scene_intent(directory / "intent.json")
    _require(intent.get("schema_version") == intake.INTENT_SCHEMA and
             intent.get("intent_id") == link["intent_id"] and
             intent.get("intent_digest") == link["intent_digest"] and
             intent.get("authenticated_issuer") in trusted_clients, "owner_intent_invalid")
    request = intake.validate_request(intent["request"], now=intent["accepted_at_epoch"])
    _require(not (directory / "revoked.json").exists(), "authority_revoked")
    _require(moment < intake.effective_execution_expiry(directory, intent), "authority_expired")
    _require(link["expected_production_commit"] == expected_production_commit, "release_mismatch")
    _require(link["task_id"] == request["task"]["task_id"], "task_mismatch")
    from .task_evaluation_scene_scope_restriction import preparation_only
    if preparation_only(directory=directory, intent=intent):
        return {"status": "scene_preparation_only", "intent_id": intent["intent_id"]}
    _require(catalog.get("schema_version") == CATALOG_SCHEMA and catalog.get("catalog_digest") ==
             canonical_digest(catalog, digest_field="catalog_digest"), "catalog_invalid")
    from .task_evaluation_scene_robot_assignment import resolve_controls_robot_binding
    binding, robot_assignment = resolve_controls_robot_binding(
        directory=directory, intent=intent, catalog=catalog, now=moment)
    _require(binding.get("expected_production_commit") == expected_production_commit, "runtime_release_mismatch")
    result_path = preparation_queue_root / "results" / link["result_filename"]
    if not result_path.exists():
        return {"status": "waiting_for_preparation_result", "intent_id": link["intent_id"]}
    result = _sealed(result_path, "result_digest")
    envelope = _sealed(preparation_queue_root / "materialized" / link["result_filename"], "envelope_digest")
    preparation = envelope["request"]
    _require(canonical_digest(preparation) == link["request_digest"] and
             envelope.get("request_digest") == link["request_digest"] and
             preparation.get("preparation_id") == link["preparation_id"] and
             preparation.get("team_namespace") == link["team_namespace"] and
             preparation["scene"]["identity"]["id"] == link["scene_id"] and
             preparation["task"]["identity"]["id"] == link["task_id"] and
             preparation.get("scene_intent_digest") == intent["intent_digest"], "preparation_identity_mismatch")
    _require(result.get("preparation_id") == link["preparation_id"] and
             result.get("source_commit") == expected_production_commit and
             result.get("team_namespace") == link["team_namespace"] and
             result.get("status") == "queued_for_production_scene_configuration", "preparation_result_invalid")
    key = link["request_digest"].removeprefix("sha256:")
    root = controls_root / link["intent_id"] / key
    _require(root.is_absolute() and not any(p.is_symlink() for p in (root, *root.parents)), "controls_root_unsafe")
    identity = {"link_digest": link["link_digest"], "catalog_binding_digest": canonical_digest({
        k: v for k, v in binding.items() if k not in {
            "project_spend_reconciliation", "project_spend_observed_at_epoch"}})}
    if robot_assignment is not None:
        identity["robot_assignment_digest"] = robot_assignment["assignment_digest"]
    retained_receipt = _retained_installed_receipt(root, identity)
    if retained_receipt is not None:
        # Live authority was re-checked above (revocation, expiry, release, catalog,
        # binding); the sealed receipt already proved the bytes, publications and the
        # registry install for exactly this identity. Re-deriving it every tick cost
        # the controls tick about five of its six minutes (2026-09-13).
        return retained_receipt
    # Reopen actual task/rights/camera references before reserving any exposure.
    preparation_context = producer._preparation_context(preparation_result_path=result_path,
        preparation_queue_root=preparation_queue_root, expected_production_commit=expected_production_commit)
    native_phases = producer.phase_names(preparation_context)
    robot = _asset(binding["robot_asset_usd"])
    cameras = _asset(binding["embodiment_camera_template"])
    runtime = Path(binding["runtime_source_payload_dir"])
    _require(payload_digest(runtime) == binding["runtime_digest"], "runtime_digest_mismatch")
    cap = binding.get("phase_hard_cap_usd", producer.DEFAULT_PHASE_HARD_CAP_USD)
    _require(intake._number(cap) and 0 < cap <= 50, "phase_cap_invalid")
    inference_cap = producer.DEFAULT_MAX_PLACEMENT_INFERENCE_COST_USD
    root.mkdir(parents=True, exist_ok=True, mode=0o750)
    # Serialize all retries, including recovery between publication and install.
    with intake._lock(root):
        retained_path = root / "autoprovision-inputs.json"
        if retained_path.exists():
            retained = _sealed(retained_path, "receipt_digest")
            _require(all(retained.get(k) == v for k, v in identity.items()), "retained_identity_conflict")
        else:
            if binding.get("project_spend_current_path"):
                current = _sealed(Path(binding["project_spend_current_path"]), "receipt_digest")
                _require(current.get("schema_version") == "task_evaluation_project_spend_current.v1", "project_spend_pointer_invalid")
                spend_path = _asset(current)
                observed = current["observed_at_epoch"]
            else:
                spend_path = _asset(binding["project_spend_reconciliation"])
                observed = binding["project_spend_observed_at_epoch"]
            spend = _sealed(spend_path, "receipt_digest")
            _require(spend.get("schema_version") == "adp_project_spend_reconciliation.v1" and
                     intake._number(observed) and 0 <= moment - observed <= 900, "project_spend_stale")
            validate_project_spend_reconciliation(spend_path)
            snapshot_path = root / "project-spend-snapshot.json"
            if snapshot_path.exists():
                _require(_sealed(snapshot_path, "receipt_digest") == spend, "spend_snapshot_conflict")
            else:
                intake.write_exclusive(snapshot_path, spend)
            retained = _seal({**identity, "issued_at_epoch": int(moment),
                "spend_path": str(snapshot_path), "spend_digest": producer._sha256(snapshot_path)}, "receipt_digest")
            intake.write_exclusive(retained_path, retained)
        _require(producer._sha256(Path(retained["spend_path"])) == retained["spend_digest"], "spend_changed")
        # A construction allocation and controls allocation are TWO holds. The
        # OpenAI placement call is a third hold, never hidden outside the cap.
        from .task_evaluation_scene_execution_authority import bind_scene_attempt
        scene_phase_attempts = {}
        for phase, provider, amount in [(p, "vast", cap) for p in native_phases] + [
                ("placement", "openai", inference_cap)]:
            attempt = intake.reserve_scene_attempt(queue_root=scene_root, intent_id=link["intent_id"],
                attempt_id="controls-" + key[:40] + "-" + phase,
                source_commit=expected_production_commit, runtime_digest=binding["runtime_digest"],
                input_digest=link["request_digest"], provider=provider, maximum_spend_usd=amount, now=moment)
            if phase in native_phases:
                scene_phase_attempts[phase] = bind_scene_attempt(attempt)
        issued = retained["issued_at_epoch"]
        # Derive text authority from the persisted authenticated record only.
        authority = "scene-intent:" + intent["intent_digest"]
        result = dict((provisioner or producer.provision_configured_controls_continuation)(
            expected_production_commit=expected_production_commit, preparation_result_path=result_path,
            preparation_queue_root=preparation_queue_root, robot_asset_usd_path=robot,
            runtime_source_payload_dir=runtime, embodiment_camera_template_path=cameras,
            project_spend_reconciliation_path=Path(retained["spend_path"]), controls_root=root,
            profile_dir=profile_dir, authorization_reference=authority,
            authorized_by=request["owner"]["user_id"], release_reference=authority,
            openai_project_id=binding["openai_project_id"], openai_api_key_id=binding["openai_api_key_id"],
            **producer.bounded_native_phase_budget(cap),
            authority_valid_seconds=int(intake.effective_execution_expiry(directory, intent) - issued),
            now=datetime.fromtimestamp(issued, timezone.utc),
            external_layer_bucket=(producer._live_external_layer_bucket() or binding.get("external_layer_bucket")),
            scene_phase_attempts=scene_phase_attempts, scene_intake_root=scene_root))
        _require(result.get("provider_mutation_performed") is False and
                 result.get("status") == "configured_controls_continuation_provisioned", "producer_result_invalid")
        # Check live authority again immediately before registry installation.
        _require(not (directory / "revoked.json").exists(), "authority_revoked")
        _require((time.time() if now is None else moment) < intake.effective_execution_expiry(directory, intent), "authority_expired")
        installed = dict((installer or producer.install_intent_into_registry)(
            intent_path=result["intent_path"], intent_root=intent_root,
            expected_production_commit=expected_production_commit, service_group=service_group))
        _require(installed.get("status") == "installed" and installed.get("intent_digest") ==
                 result["intent_digest"], "registry_readback_invalid")
        receipt = _seal({"schema_version": "task_evaluation_controls_autoprovision_receipt.v1",
            "status": "installed", **identity, "intent_id": intent["intent_id"],
            "owner_intent_digest": intent["intent_digest"], "policy_candidates": request["execution"]["policy_candidates"],
            "provisioning": result, "installation": installed,
            "provider_mutation_performed": False}, "receipt_digest")
        path = root / "autoprovision-receipt.json"
        if path.exists():
            _require(_sealed(path, "receipt_digest") == receipt, "receipt_conflict")
        else:
            intake.write_exclusive(path, receipt)
        return receipt


def _retained_installed_receipt(root: Path, identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sealed installed receipt for exactly this identity, or None when provisioning must run.

    The registry intent it installed is reopened by digest; a receipt whose install
    was removed or altered is not retained evidence and the full path runs again.
    """
    path = root / "autoprovision-receipt.json"
    if path.is_symlink() or not path.is_file():
        return None
    receipt = _sealed(path, "receipt_digest")
    _require(receipt.get("status") == "installed" and
             all(receipt.get(k) == v for k, v in identity.items()), "retained_identity_conflict")
    installation = receipt.get("installation")
    _require(isinstance(installation, Mapping) and installation.get("status") == "installed", "retained_identity_conflict")
    registry_path = Path(str(installation.get("registry_path") or ""))
    if not registry_path.is_absolute() or registry_path.is_symlink() or not registry_path.is_file():
        return None
    installed = _sealed(registry_path, "intent_digest")
    _require(installed.get("intent_digest") == installation.get("intent_digest") ==
             (receipt.get("provisioning") or {}).get("intent_digest"), "registry_readback_invalid")
    return receipt


def _nested_identity_id(value: Any) -> Any:
    identity = value.get("identity") if isinstance(value, Mapping) else None
    return identity.get("id") if isinstance(identity, Mapping) else None


def _configured_scene_preparation_link(*, intent: Mapping[str, Any], preparation_queue_root: Path,
                                       expected_production_commit: str) -> dict[str, Any] | None:
    """Derive the preparation link for a configured scene from queue truth alone.

    Every field is read back from the sealed preparation envelope whose
    ``scene_intent_digest`` matches this owner intent; the link is bound to the
    active deployed release and never hand-authored.  A scene whose only
    preparation targets a different release fails closed
    (``configured_scene_release_mismatch``); a scene with no preparation yet
    returns ``None`` so the caller can wait rather than fabricate one.
    """
    _require(isinstance(expected_production_commit, str)
             and intake._COMMIT.fullmatch(expected_production_commit) is not None, "release_identity_invalid")
    materialized = preparation_queue_root / "materialized"
    if not materialized.is_dir() or materialized.is_symlink():
        return None
    digest = intent["intent_digest"]
    at_release: list[tuple[Path, Mapping[str, Any], Mapping[str, Any]]] = []
    other_release = False
    for path in sorted(materialized.glob("*.json")):
        if path.is_symlink():
            continue
        try:
            envelope = _json(path)
        except (ValueError, OSError):
            continue
        request = envelope.get("request")
        if not isinstance(request, Mapping) or request.get("scene_intent_digest") != digest:
            continue
        commit = request.get("expected_production_commit")
        if not (isinstance(commit, str) and intake._COMMIT.fullmatch(commit) is not None):
            continue
        if commit != expected_production_commit:
            other_release = True
            continue
        at_release.append((path, envelope, request))
    if not at_release:
        # A preparation exists, but only for a superseded release: refuse rather
        # than leave the controls intent pinned to an older commit.
        _require(not other_release, "configured_scene_release_mismatch")
        return None
    _require(len(at_release) == 1, "configured_scene_preparation_ambiguous")
    path, envelope, request = at_release[0]
    request_digest = envelope.get("request_digest")
    _require(isinstance(request_digest, str) and intake._DIGEST.fullmatch(request_digest) is not None,
             "configured_scene_preparation_invalid")
    preparation_id = request.get("preparation_id")
    result_filename = str(preparation_id) + "-" + request_digest.removeprefix("sha256:") + ".json"
    _require(path.name == result_filename, "configured_scene_preparation_filename")
    return build_preparation_link(intent_id=intent["intent_id"], intent_digest=digest,
        preparation_id=preparation_id, request_digest=request_digest,
        expected_production_commit=expected_production_commit,
        team_namespace=request.get("team_namespace"),
        scene_id=_nested_identity_id(request.get("scene")),
        task_id=_nested_identity_id(request.get("task")), result_filename=result_filename)


def provision_configured_scene_controls(*, intent_id: str, scene_root: Path,
        preparation_queue_root: Path, catalog: Mapping[str, Any], controls_root: Path,
        intent_root: Path, profile_dir: Path, expected_production_commit: str,
        trusted_clients: set[str], now: float | None = None,
        provisioner: Callable[..., Mapping[str, Any]] | None = None,
        installer: Callable[..., Mapping[str, Any]] | None = None,
        service_group: str | None = "blueprint") -> dict[str, Any]:
    """Automatically provision and install the controls intent for a configured scene.

    The retained owner intent and the scene's own preparation envelope are the
    only inputs.  The preparation link is derived (never hand-authored) and
    bound to the ACTIVE deployed release; from there the canonical validated
    path runs unchanged, so every owner-authority, task-id, release, expiry and
    consent check is preserved.  It reserves nothing and installs nothing when
    the release does not match, the inputs are missing, or authority is absent.
    """
    moment = time.time() if now is None else now
    _require(intake._identifier(intent_id), "scene_identity_invalid")
    directory = scene_root / intent_id
    _require(not any(p.is_symlink() for p in (directory, *directory.parents)), "scene_root_unsafe")
    intent = _scene_intent(directory / "intent.json")
    _require(intent.get("intent_id") == intent_id, "scene_identity_invalid")
    link = _configured_scene_preparation_link(intent=intent,
        preparation_queue_root=preparation_queue_root,
        expected_production_commit=expected_production_commit)
    if link is None:
        return {"status": "waiting_for_preparation_result", "intent_id": intent_id}
    return _provision_validated_link(link=link, scene_root=scene_root,
        preparation_queue_root=preparation_queue_root, catalog=catalog, controls_root=controls_root,
        intent_root=intent_root, profile_dir=profile_dir,
        expected_production_commit=expected_production_commit, trusted_clients=trusted_clients,
        now=now, moment=moment, provisioner=provisioner, installer=installer,
        service_group=service_group)


def _configured_scene_key(intent_path: Path, preparation_queue_root: Path) -> list[str] | None:
    """Recover ``[team_namespace, scene_id, task_id]`` for a refused scene from
    its preparation envelope so the refusal stays scoped to its own identity
    rather than stopping every scene.  Any release is acceptable here: a
    stale-release scene must still be scoped, never global."""
    try:
        intent = _scene_intent(intent_path)
        digest = intent["intent_digest"]
    except (ValueError, OSError, KeyError, TypeError):
        return None
    materialized = preparation_queue_root / "materialized"
    if not materialized.is_dir() or materialized.is_symlink():
        return None
    for path in sorted(materialized.glob("*.json")):
        if path.is_symlink():
            continue
        try:
            request = _json(path).get("request")
        except (ValueError, OSError):
            continue
        if not isinstance(request, Mapping) or request.get("scene_intent_digest") != digest:
            continue
        key = [request.get("team_namespace"), _nested_identity_id(request.get("scene")),
               _nested_identity_id(request.get("task"))]
        if all(intake._identifier(item) for item in key):
            return [str(item) for item in key]
    return None


def _registered_terminal_adoption(*, config: Mapping[str, Any], intent_id: str,
                                  expected_production_commit: str) -> dict[str, Any] | None:
    """Reopen exact owner holds before letting an adopted terminal bypass old preparation."""
    from .task_evaluation_configured_controls_autostart import (
        validate_configured_controls_autostart_intent,
    )
    from .task_evaluation_scene_execution_authority import (
        bind_scene_attempt,
        scene_execution_authority_blockers,
    )
    scene_root = Path(config["scene_root"])
    owner_intent = _scene_intent(scene_root / intent_id / "intent.json")
    matches = []
    for path in Path(config["intent_root"]).glob("adoption-*.json"):
        candidate = _json(path)
        if candidate.get("expected_production_commit") != expected_production_commit:
            continue
        phases = candidate.get("phases") or {}
        constructor = phases.get("construction") or {}
        authorization_path = constructor.get("authorization_path")
        if not authorization_path:
            continue
        owner = _json(Path(authorization_path)).get("scene_owner_attempt") or {}
        if owner.get("scene_intent_digest") != owner_intent["intent_digest"]:
            continue
        candidate = validate_configured_controls_autostart_intent(candidate)
        _require(candidate["configuration_adoption"]["mode"] == "explicit_terminal_adoption",
                 "terminal_adoption_mode_invalid")
        for phase in candidate['phases']:
            authorization = _json(Path(candidate["phases"][phase]["authorization_path"]))
            phase_owner = authorization.get("scene_owner_attempt") or {}
            cap = _json(Path(candidate["phases"][phase]["launch_authority_path"]))["max_spend_usd"]
            _require(phase_owner.get("scene_intent_digest") == owner_intent["intent_digest"], "terminal_adoption_owner_mismatch")
            blockers = scene_execution_authority_blockers(phase_owner, source_commit=expected_production_commit,
                maximum_spend_usd=cap, provider="vast", queue_root=scene_root)
            _require(not blockers, "terminal_adoption_owner_authority_refused")
        if candidate.get('completed_placement_adoption') is not None:
            from .task_evaluation_completed_placement_adoption import validate_adoption
            validate_adoption(candidate['completed_placement_adoption'], expected_owner_digest=owner_intent['intent_digest'])
            matches.append({'status':'installed_terminal_adoption','intent_id':intent_id,'intent_path':str(path),
                'intent_digest':candidate['intent_digest'],'source_launch_id':candidate['configuration_adoption'].get('source_launch_id')})
            continue
        binding = owner["scene_attempt_binding"]
        placement_id = binding["attempt_id"].removesuffix("-construction") + "-placement"
        placement = intake._read(scene_root / intent_id / "attempts" / (placement_id + ".json"), "attempt_digest")
        _require(not scene_execution_authority_blockers(bind_scene_attempt(placement),
            source_commit=expected_production_commit, maximum_spend_usd=candidate["placement"]["max_inference_cost_usd"],
            provider="openai", queue_root=scene_root), "terminal_adoption_placement_authority_refused")
        matches.append({"status": "installed_terminal_adoption", "intent_id": intent_id,
                        "intent_path": str(path), "intent_digest": candidate["intent_digest"],
                        "source_launch_id": candidate["configuration_adoption"].get("source_launch_id")})
    _require(len(matches) <= 1, "terminal_adoption_ambiguous")
    return matches[0] if matches else None


def scene_preparation_queue_root(preparation_queue_root: Path, intent_id: str) -> Path:
    """The queue that holds this scene's preparations.

    Owned scene preparations land under ``<root>/<intent_id>/`` with their own
    ``materialized`` and ``results``. A configured root that already is one
    scene's queue keeps working unchanged, but pointing the worker at the
    parent serves every scene without a per-scene configuration change.
    """
    candidate = preparation_queue_root / intent_id
    if (candidate.is_dir() and not candidate.is_symlink()
            and any((candidate / name).is_dir() for name in ("materialized", "results"))):
        return candidate
    return preparation_queue_root


def process_config(config_path: str | Path, *, expected_production_commit: str) -> list[dict[str, Any]]:
    config = _json(Path(config_path))
    catalog = None
    unusable: dict[str, str] = {}
    scene_root = Path(config["scene_root"])
    owned_queue_root = Path(config["preparation_queue_root"])
    rows = []
    for intent_path in sorted(scene_root.glob("scene-*/intent.json")):
        if intent_path.parent.is_symlink():
            continue
        intent_id = intent_path.parent.name
        preparation_queue_root = scene_preparation_queue_root(owned_queue_root, intent_id)
        scene_config = {**config, "preparation_queue_root": str(preparation_queue_root)}
        intent = None
        try:
            from .task_evaluation_scene_scope_restriction import preparation_only
            intent = _scene_intent(intent_path)
            _require(intent.get('authenticated_issuer') in set(config['trusted_clients']), 'owner_intent_invalid')
            intake.validate_request(intent['request'], now=intent['accepted_at_epoch'])
            if preparation_only(directory=intent_path.parent, intent=intent):
                # The digest lets the activation pass leave this Website job to
                # its own scene progression tick (one writer of its state).
                rows.append({'status': 'scene_preparation_only', 'intent_id': intent_id,
                             'intent_digest': intent['intent_digest']})
                continue
            if catalog is None:
                catalog, unusable = resolve_usable_robot_catalog(
                    _sealed(Path(config['robot_catalog_path']), 'catalog_digest'),
                    source_commit=expected_production_commit)
            needed = _needed_binding_id(intent_path.parent, intent)
            if needed in unusable and _owner_authority_live(intent_path.parent, intent):
                # Only this scene is held, by name. Its owner authority is live,
                # so this is no owner refusal and needs no global stop; a scene
                # whose authority has ended still takes the path below.
                row = {"status": "controls_autoprovision_refused", "intent_id": intent_id,
                       "blocker": ROBOT_BINDING_UNAVAILABLE, "robot_binding_id": needed,
                       "robot_binding_blocker": unusable[needed]}
                key = _configured_scene_key(intent_path, preparation_queue_root)
                if key is not None:
                    row["blocked_scene_key"] = key
                rows.append(row)
                continue
            selected_evaluation = intent['request']['task'].get('evaluation_source') is not None
            if selected_evaluation:
                scene_config = config  # Source preparation belongs to its original owner queue.
            adopted = (None if selected_evaluation else _registered_terminal_adoption(
                config=scene_config, intent_id=intent_id, expected_production_commit=expected_production_commit))
            if adopted is None:
                from .task_evaluation_controls_terminal_adoption import (
                    provision_terminal_controls_adoption,
                )
                adopted = provision_terminal_controls_adoption(config=scene_config, catalog=catalog,
                    intent_id=intent_id, expected_production_commit=expected_production_commit)
            if adopted is not None:
                rows.append(adopted)
                continue
            rows.append(provision_configured_scene_controls(intent_id=intent_id, scene_root=scene_root,
                catalog=catalog, preparation_queue_root=preparation_queue_root,
                controls_root=Path(config["controls_root"]), intent_root=Path(config["intent_root"]),
                profile_dir=Path(config["profile_dir"]), expected_production_commit=expected_production_commit,
                trusted_clients=set(config["trusted_clients"]), service_group=config.get("service_group", "blueprint")))
        except (ValueError, OSError, KeyError, TypeError, producer.ConfiguredControlsProvisioningError,
                _StoreError) as exc:
            if str(exc) == "scene_robot_assignment_missing":
                # Scene construction is independent of a team's robot choice.
                # Do not provision controls or block the separately authorized
                # construction while the team has not selected its setup.
                rows.append({"status": "awaiting_robot_team_selection", "intent_id": intent_id})
                continue
            row = {"status": "controls_autoprovision_refused", "intent_id": intent_id, "blocker": str(exc)}
            if intent is not None and intent['request']['task'].get('evaluation_source') is not None:
                row['status'] = 'team_evaluation_refused'
                row['evaluation_run_id'] = intent['request']['submission_id']
                rows.append(row)
                continue
            key = _configured_scene_key(intent_path, preparation_queue_root)
            if key is not None:
                row["blocked_scene_key"] = key
            else:
                # A scene with no recoverable preparation scope cannot authorize
                # an older installed intent; only this unresolved case stops all.
                row["scope_unresolved"] = True
            rows.append(row)
    return rows


@dataclass
class ProgressionOwnerScope:
    """Scoped refusals shared by configuration activation and controls plans."""

    rows: list[dict[str, Any]]
    blocked_scene_keys: set[tuple[str, str, str]]
    unresolved: bool
    #: The OWNED preparation queue from the autoprovision config (where the owned
    #: scene preparations land). The scene-configuration activation selector must
    #: scan THIS queue, not the worker's CLI preparation_queue_root, or owned
    #: preparations are invisible to activation (A4). None -> legacy: fall back to
    #: the caller's context value.
    owned_preparation_queue_root: str | None = None
    #: Website (scene-preparation-only) intents. Their scene progression tick stages
    #: the activation and submits the launch, so this worker must not write them.
    scene_progression_intent_digests: set[str] = field(default_factory=set)

    def blocked_report(self, schema_version: str) -> dict[str, Any]:
        return {"schema_version": schema_version, "status": "blocked", "rows": self.rows,
                "provider_mutation_performed": False, "allocator_invoked": False}

    def configuration_activation_rows(self, *, intent_root: str | Path,
            configured_controls_intent_root: str | Path | None, profile_dir: str | Path | None,
            standing_authorization_dir: str | Path | None, context: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Apply the same owner refusals before the existing activation producer."""
        from . import task_evaluation_scene_configuration_activation_automation as activation
        return activation.progression_rows(
            intent_root=Path(intent_root).expanduser(),
            configured_controls_intent_root=configured_controls_intent_root,
            profile_dir=profile_dir, standing_authorization_dir=standing_authorization_dir,
            # A4: scan the OWNED preparation queue (from the autoprovision config)
            # for prepared scene configurations, not the worker's CLI queue.
            preparation_queue_root=(self.owned_preparation_queue_root or context["preparation_queue_root"]),
            activation_queue_root=context["activation_queue_root"], progression_root=context["progression_root"],
            repo_root=context.get("repo_root"), webapp_secret_file=context.get("webapp_secret_file"),
            webapp_endpoint=str(context.get("webapp_endpoint") or activation.DEFAULT_WEBAPP_ENDPOINT),
            **({"blocked_scene_keys": self.blocked_scene_keys} if self.blocked_scene_keys else {}),
            **({"scene_progression_intent_digests": self.scene_progression_intent_digests}
               if self.scene_progression_intent_digests else {}))

    def run_blocked(self, run_root: Path) -> bool:
        if not self.blocked_scene_keys:
            return False
        try:
            task = _json(run_root / "launch_profile.json").get("task_evaluation_run") or {}
            return tuple(str(task.get(k) or "") for k in ("team_namespace", "scene_id", "task_id")) in self.blocked_scene_keys
        except (ValueError, OSError, TypeError, AttributeError):
            return True

    def plan_blocker(self, path: Path, launch_root: Path) -> str | None:
        try:
            value = _json(path)
        except (ValueError, OSError, TypeError):
            return 'configured_controls_worker_plan_invalid'
        if value.get('evaluation_authority') is not None:
            from .task_evaluation_team_run_controller import plan_authority_blocker
            return plan_authority_blocker(value, launch_root)
        if not self.blocked_scene_keys:
            return None
        try:
            source_id = str(_json(path).get("source_launch_id") or "")
            if not source_id or Path(source_id).name != source_id or self.run_blocked(launch_root / source_id):
                return "configured_controls_owner_authority_refused"
        except (ValueError, OSError, TypeError):
            return "configured_controls_worker_plan_invalid"
        return None


def progression_owner_scope(expected_production_commit: str) -> ProgressionOwnerScope:
    """Provision before activation; omitted configuration preserves legacy lanes.

    Only corruption/configuration failures with unresolved ownership stop all
    scenes. Known expired/revoked scenes remain scoped to their own identity.
    """
    rows: list[dict[str, Any]] = []
    owned_preparation_queue_root: str | None = None
    config = os.getenv(CONFIG_ENV)
    if config:
        try:
            # A4: capture the OWNED preparation queue so the activation selector
            # scans where owned preparations land, not the worker's CLI queue.
            owned_preparation_queue_root = str(_json(Path(config))["preparation_queue_root"])
        except (ValueError, OSError, KeyError, TypeError):
            owned_preparation_queue_root = None
        try:
            rows.extend(process_config(config, expected_production_commit=expected_production_commit))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            rows.append({"status": "controls_autoprovision_refused", "blocker": str(exc)})
    keys = {tuple(row["blocked_scene_key"]) for row in rows if row.get("blocked_scene_key")}
    unresolved = any(row.get("scope_unresolved") or
        (row["status"] == "controls_autoprovision_refused" and not row.get("blocked_scene_key")
         and row.get("blocker") != ROBOT_BINDING_UNAVAILABLE) for row in rows)
    website = {str(row["intent_digest"]) for row in rows
               if row.get("status") == "scene_preparation_only" and row.get("intent_digest")}
    return ProgressionOwnerScope(rows, keys, unresolved,
                                 owned_preparation_queue_root=owned_preparation_queue_root,
                                 scene_progression_intent_digests=website)


def owner_authority_blocker(config_path: str | Path, *, scene_intent_digest: str,
                            now: float | None = None) -> str | None:
    """Reopen owner consent at queued dispatch; None means owner consent is live.

    This supplements, never replaces, exact attempt/cap/provider admission.
    Callers must require a digest on autonomous profiles, not downgrade missing
    bindings to legacy authority.
    """
    try:
        _require(isinstance(scene_intent_digest, str) and
                 intake._DIGEST.fullmatch(scene_intent_digest) is not None, "owner_digest_missing")
        config = _json(Path(config_path))
        moment = time.time() if now is None else now
        for path in Path(config["scene_root"]).glob("scene-*/intent.json"):
            intent = _scene_intent(path)
            if intent["intent_digest"] != scene_intent_digest:
                continue
            _require(intent.get("authenticated_issuer") in config["trusted_clients"], "owner_intent_invalid")
            intake.validate_request(intent["request"], now=intent["accepted_at_epoch"])
            _require(not (path.parent / "revoked.json").exists(), "authority_revoked")
            _require(moment < intake.effective_execution_expiry(path.parent, intent), "authority_expired")
            return None
        return "controls_autoprovision_owner_intent_missing"
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return str(exc)


def main() -> int:
    # Retired with control search (owner, 2026-12-09): it reserves controls rows and installs intents.
    from .task_evaluation_scene_intent_contracts import CONFIGURED_CONTROLS_RETIRED_BLOCKER
    raise SystemExit(CONFIGURED_CONTROLS_RETIRED_BLOCKER)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.getenv(CONFIG_ENV), required=not os.getenv(CONFIG_ENV))
    parser.add_argument("--expected-production-commit", required=True)
    args = parser.parse_args()
    rows = process_config(args.config, expected_production_commit=args.expected_production_commit)
    print(json.dumps({"rows": rows, "provider_mutation_performed": False}, sort_keys=True))
    return int(any(row["status"] == "controls_autoprovision_refused" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
