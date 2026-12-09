"""Robot catalog resolution, preparation links and the read-only adopted-controls lookup.

The configured-controls path is retired with control search (owner, 2026-12-09);
its provisioning worker, which reserved controls rows and installed intents, is
gone. What stays is read by kept code: the catalog resolver, the preparation-link
builder scene progression uses, and the lookup behind the stage-a refusal. Its
catalog is service-owned configuration, never a filesystem-path field accepted
from a customer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from . import task_evaluation_scene_intake as intake
from .decision_evidence_contracts import canonical_digest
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
