"""The simulation package: built from the exports, bounded in size, scanned, stored and delivered.

Hermetic: synthetic export zips (no USD), fake archive and delivery hooks.
"""
# Covers: src/blueprint_pipeline/website_simulation_package.py
# Covers: src/blueprint_pipeline/website_company_simulation_store.py
# Covers: src/blueprint_pipeline/provider_copy_deleters.py
# Covers: src/blueprint_pipeline/website_capture_withdrawal_provider_copies.py
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pytest

from blueprint_pipeline import website_simulation_package as package
from blueprint_pipeline.provider_copy_deleters import ProviderAnswer
from tests.test_website_simulation import (
    CAPTURE,
    SHARED,
    _capture,
    _glb,
    _write,
    _zip,
)


def _exports(tmp_path: Path, **sizes: int) -> dict[str, Path | None]:
    made: dict[str, Path | None] = {}
    for kind, name in (("mujoco", "scene.xml"), ("isaac-usd", "layout.dat"), ("urdf", "obj.urdf"),
                       ("segmented-glb", "room.glb")):
        data = os.urandom(sizes.get(kind, 100)) if kind != "segmented-glb" else _glb()
        path = tmp_path / f"{kind}.zip"
        path.write_bytes(_zip({name: data}))
        made[kind] = path
    return made


def _build(tmp_path: Path, **options):
    exports = options.pop("exports", None) or _exports(tmp_path)
    return package.build_package(work=tmp_path / "work", output=tmp_path / "out.zip", exports=exports,
                                 properties={"a": 1}, curation={"b": 2}, success_criteria={"successRate": 90},
                                 task_family="pick_and_place", **options)


def test_the_package_lists_its_top_level_entries_and_always_flags_the_object(tmp_path):
    built = _build(tmp_path)
    assert built.files == ["README.txt", "success_rule.json", "objects.json", "mujoco/", "isaac_sim/", "urdf/", "glb/"]
    assert built.flags == ["job_object_not_identified"]
    with zipfile.ZipFile(built.path) as archive:
        assert archive.testzip() is None
        assert "not marked" in archive.read("README.txt").decode()


def test_over_the_limit_isaac_goes_first_then_urdf(tmp_path):
    exports = _exports(tmp_path, isaac_usd=0)
    exports["isaac-usd"].write_bytes(_zip({"layout.dat": os.urandom(60_000)}))
    exports["urdf"].write_bytes(_zip({"obj.urdf": os.urandom(30_000)}))
    first = _build(tmp_path, exports=exports, max_bytes=75_000)
    assert "isaac_sim_dropped_for_size" in first.flags and "urdf_dropped_for_size" not in first.flags
    assert "isaac_sim/" not in first.files and "urdf/" in first.files
    second = _build(tmp_path, exports=exports, max_bytes=20_000)
    assert second.flags == ["job_object_not_identified", "isaac_sim_dropped_for_size", "urdf_dropped_for_size"]
    assert second.files == ["README.txt", "success_rule.json", "objects.json", "mujoco/", "glb/"]
    with zipfile.ZipFile(second.path) as archive:
        text = archive.read("README.txt").decode()
    assert "isaac_sim/ is not in this download" in text and "urdf/ is not in this download" in text


def test_still_too_large_without_them_is_scene_too_large(tmp_path):
    exports = _exports(tmp_path)
    exports["mujoco"].write_bytes(_zip({"scene.xml": os.urandom(50_000)}))
    with pytest.raises(package.SceneTooLarge):
        _build(tmp_path, exports=exports, max_bytes=10_000)
    assert not (tmp_path / "out.zip").exists()


def test_a_mujoco_export_that_could_not_be_fetched_is_scene_too_large(tmp_path):
    exports = _exports(tmp_path)
    exports["mujoco"] = None
    with pytest.raises(package.SceneTooLarge):
        _build(tmp_path, exports=exports)


def test_a_dropped_isaac_export_is_flagged_without_building_it(tmp_path):
    exports = _exports(tmp_path)
    exports["isaac-usd"] = None
    built = _build(tmp_path, exports=exports)
    assert "isaac_sim_dropped_for_size" in built.flags and "isaac_sim/" not in built.files


def test_the_viewer_is_the_scene_glb_or_flagged_when_too_large(tmp_path):
    glb = tmp_path / "scene.glb"
    glb.write_bytes(_glb())
    built = _build(tmp_path, scene_glb=glb)
    assert built.viewer["format"] == "glb" and built.viewer["content_type"] == "model/gltf-binary"
    assert built.viewer["size_bytes"] == glb.stat().st_size and built.viewer["digest"].startswith("sha256:")
    too_large = _build(tmp_path, scene_glb=glb, max_viewer_bytes=10)
    assert too_large.viewer is None and "viewer_too_large" in too_large.flags
    assert "viewer_too_large" in _build(tmp_path, viewer_too_large=True).flags


def test_only_the_allowed_flags_are_ever_set(tmp_path):
    built = _build(tmp_path, bundle_flags=["intrinsics_estimated", "something_else"])
    assert set(built.flags) <= set(package.FLAGS) and "intrinsics_estimated" in built.flags


def test_the_success_rule_holds_numbers_only():
    rule = package.success_rule({"successRate": 95, "cycleTimeSeconds": "fast", "unknown": "yes",
                                 "successDefinition": "Pick the mug at 12 Main Street", "extra": "x"},
                                "Pick and place; call me")
    assert rule["criteria"] == {"success_rate_percent": 95, "cycle_time_seconds": None, "unknown": True}
    assert rule["task_family"] is None
    assert "Main Street" not in json.dumps(rule)
    assert package.success_rule({"successRate": True}, None)["criteria"]["success_rate_percent"] is None
    assert package.success_rule({"successRate": float("nan")}, None)["criteria"]["success_rate_percent"] is None


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "a/../../b.txt", "a\\b.txt"])
def test_an_unsafe_member_name_refuses_the_package(tmp_path, name):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(zipfile.ZipInfo(name), b"x")
    with pytest.raises(package.PackageRefused):
        package.unpack_export(path, tmp_path / "out")


def test_a_link_inside_an_export_refuses_the_package(tmp_path):
    path = tmp_path / "link.zip"
    with zipfile.ZipFile(path, "w") as archive:
        info = zipfile.ZipInfo("link")
        info.external_attr = 0o120777 << 16
        archive.writestr(info, "/etc/passwd")
    with pytest.raises(package.PackageRefused):
        package.unpack_export(path, tmp_path / "out")


def test_a_file_that_names_the_site_refuses_the_package(tmp_path):
    root = _capture(tmp_path)
    literals = package.scan_literals(root)
    exports = _exports(tmp_path)
    exports["mujoco"].write_bytes(_zip({"scene.xml": b"<mujoco><!-- walkthrough-req1 --></mujoco>"}))
    with pytest.raises(package.PackageRefused):
        _build(tmp_path, exports=exports, literals=literals)


# --- storing and delivering -------------------------------------------------------------------------------------

class Store:
    def __init__(self):
        self.archived, self.retracted, self.delivered = [], [], []
        self.error: Exception | None = None

    def archive(self, path, *, identity):
        digest = package.permission.sha256_file(path)
        self.archived.append(("package", digest))
        return {"uri": f"s3://b/{digest}", "digest": digest, "size_bytes": Path(path).stat().st_size, "filename": "p"}

    def archive_view(self, path, *, identity):
        digest = package.permission.sha256_file(path)
        self.archived.append(("viewer", digest))
        return {"uri": f"s3://b/v/{digest}", "digest": digest, "size_bytes": Path(path).stat().st_size, "filename": "v"}

    def deliver(self, record, *, identity):
        if self.error:
            raise self.error
        self.delivered.append(record)

    def publish(self, root, built, **options):
        return package.publish(root, built, world_request_id="req_1", basis={"permission_basis": "site_sharing_statement",
                                                                           "statement_version": SHARED},
                               archive=self.archive, archive_view=self.archive_view, retract=self.retracted.append,
                               deliver=self.deliver, now=lambda: 1_794_500_000, **options)


def _built_with_viewer(tmp_path):
    glb = tmp_path / "scene.glb"
    glb.write_bytes(_glb())
    return _build(tmp_path, scene_glb=glb)


def test_publish_stores_archives_and_delivers_once(tmp_path):
    root, store = _capture(tmp_path), Store()
    built = _built_with_viewer(tmp_path)
    assert store.publish(root, built)["status"] == "published"
    assert [kind for kind, _ in store.archived] == ["package", "viewer"] and len(store.delivered) == 1
    record = store.delivered[0]
    assert record["files"] == built.files and record["viewer"] == built.viewer
    assert record["size_bytes"] == built.size_bytes and record["digest"] == built.digest
    again = store.publish(root, built)
    assert again["status"] == "current" and len(store.delivered) == 1 and len(store.archived) == 2


def test_a_delivery_that_fails_is_retried_not_forgotten(tmp_path):
    root, store = _capture(tmp_path), Store()
    built = _built_with_viewer(tmp_path)
    store.error = RuntimeError("website_control_company-simulation_http_503")
    assert store.publish(root, built)["status"] == "failed"
    store.error = None
    assert store.publish(root, built)["status"] == "published"


def test_a_rights_refusal_from_the_webapp_takes_the_copies_back(tmp_path):
    root, store = _capture(tmp_path), Store()
    built = _built_with_viewer(tmp_path)
    store.error = RuntimeError("website_control_company-simulation_http_409:consent_revoked")
    assert store.publish(root, built)["status"] == "refused"
    assert len(store.retracted) == 2  # the package and the viewer


def test_a_withdrawn_capture_is_never_published(tmp_path):
    root, store = _capture(tmp_path), Store()
    result = store.publish(root, _built_with_viewer(tmp_path), withdrawn=lambda _root: True)
    assert result["status"] == "withdrawn" and store.delivered == []


def test_a_published_simulation_keeps_its_basis_or_is_taken_back(tmp_path):
    root, store = _capture(tmp_path), Store()
    store.publish(root, _built_with_viewer(tmp_path))
    assert package.keep_or_take_back(root, basis_holds=lambda: True, retract=store.retracted.append) == "kept"
    assert package.keep_or_take_back(root, basis_holds=lambda: False, retract=store.retracted.append) == "taken_back"
    assert len(store.retracted) == 2
    assert package.keep_or_take_back(root, basis_holds=lambda: True, retract=store.retracted.append) == "none"


# --- provider copies on withdrawal ------------------------------------------------------------------------------

def test_the_ledger_names_every_spaitial_world_and_file(tmp_path):
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as copies
    root = _capture(tmp_path)
    site = root.parents[1]
    _write(root / "pipeline/simulation/state.json", {
        "schema_version": "website_simulation_state.v1", "provider_ids": ["file_abc", "req_1"], "deleted_ids": ["file_abc"],
        "create_intent": True, "world_request_id": "req_1"})
    plan = copies.plan_providers(site)
    found = {row["key"]: row for row in plan["copies"]}
    assert found["spaitial:req_1"]["status"] == "pending" and found["spaitial:file_abc"]["status"] == "deleted_by_job"
    assert "spaitial" in copies.DELETABLE_PROVIDERS


def test_a_create_without_a_recorded_world_is_an_unknown_copy(tmp_path):
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as copies
    root = _capture(tmp_path)
    _write(root / "pipeline/simulation/state.json", {"schema_version": "website_simulation_state.v1",
                                                      "provider_ids": ["file_abc"], "create_intent": True})
    plan = copies.plan_providers(root.parents[1])
    assert any(row["provider"] == "spaitial" for row in plan["unknown"])


def test_withdrawal_deletes_at_spaitial_and_a_409_is_retried(tmp_path):
    from blueprint_pipeline import website_capture_withdrawal_provider_copies as copies
    root = _capture(tmp_path)
    _write(root / "pipeline/simulation/state.json", {"schema_version": "website_simulation_state.v1",
                                                      "provider_ids": ["file_abc", "req_1", "req_2"]})
    section = copies.plan_providers(root.parents[1])
    answers = {"file_abc": None, "req_1": ProviderAnswer(404, "gone"), "req_2": ProviderAnswer(409, "busy")}
    seen = []

    def delete(copy_id):
        seen.append(copy_id)
        if answers[copy_id] is not None:
            raise answers[copy_id]
        return {"deleted": True}
    copies.apply_providers(section, {"spaitial": delete})
    status = {row["id"]: row["status"] for row in copies.plan_providers(root.parents[1])["copies"]
              if row["provider"] == "spaitial"}
    assert status == {"file_abc": "deleted_at_provider", "req_1": "absent_at_provider", "req_2": "delete_failed"}
    answers["req_2"] = ProviderAnswer(404, "gone")
    copies.apply_providers(copies.plan_providers(root.parents[1]), {"spaitial": delete})
    assert seen.count("req_2") == 2 and seen.count("file_abc") == 1


def test_the_production_deleter_cancels_a_world_then_deletes_it(monkeypatch):
    from blueprint_pipeline import provider_copy_deleters as deleters
    from blueprint_pipeline import spaitial_client
    urls, cancelled = [], []

    class Client:
        def __init__(self, key):
            assert key == "k"

        def cancel(self, rid):
            cancelled.append(rid)
            return True
    monkeypatch.setattr(spaitial_client, "load_api_key", lambda: "k")
    monkeypatch.setattr(spaitial_client, "SpaitialClient", Client)
    monkeypatch.setattr(deleters, "_delete", lambda url, headers, refused: urls.append((url, headers)) or {})
    assert "spaitial" in deleters.production_deleters()
    deleters.delete_spaitial("req_9")
    deleters.delete_spaitial("file_9")
    assert cancelled == ["req_9"]
    assert [url for url, _ in urls] == ["https://api.spaitial.ai/v1/worlds/requests/req_9",
                                         "https://api.spaitial.ai/v1/files/file_9"]
    assert urls[0][1] == {"Authorization": "Bearer k"}
    with pytest.raises(ProviderAnswer):
        deleters.delete_spaitial("../etc")


def test_withdrawal_finds_the_viewer_object_by_name():
    from blueprint_pipeline.website_company_simulation_store import (
        VIEWER_ARTIFACT_KIND,
        viewer_filename,
    )
    assert VIEWER_ARTIFACT_KIND == "website-company-simulation-viewer"
    assert viewer_filename(CAPTURE, "req1").endswith(".glb")
