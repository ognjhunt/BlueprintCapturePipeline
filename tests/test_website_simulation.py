"""The Proxima simulation state machine: gates, money, retries, publishing, withdrawal.

Hermetic: a fake SpAItial client, a fake WebApp transport and fake archive hooks. No network, no ffmpeg, no USD.
"""
# Covers: src/blueprint_pipeline/website_simulation.py
# Covers: src/blueprint_pipeline/website_simulation_package.py
from __future__ import annotations

import io
import json
import zipfile
from decimal import Decimal
from pathlib import Path

import pytest

from blueprint_pipeline import website_simulation as sim
from blueprint_pipeline.decision_evidence_contracts import canonical_digest
from blueprint_pipeline.spaitial_client import SpaitialError
from blueprint_pipeline.website_simulation_request import record_request

SHARED = "2026-11-12.v4"
NOW = 1_794_500_000
FREE_TEXT = "Pick the red mug off the shelf and place it on the tray without touching anything else"
CAPTURE = "walkthrough-req1"


def _write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _glb() -> bytes:
    """The smallest well-formed binary glTF: header and one JSON chunk."""
    import struct
    body = json.dumps({"asset": {"version": "2.0"}}).encode()
    body += b" " * (-len(body) % 4)
    return b"glTF" + struct.pack("<II", 2, 20 + len(body)) + struct.pack("<I", len(body)) + b"JSON" + body


EXPORTS = {
    "mujoco": _zip({"scene.xml": b"<mujoco/>", "meshes/a.obj": b"v 0 0 0\n"}),
    "isaac-usd": _zip({"stage/layout.txt": b"isaac"}),
    "urdf": _zip({"scene_layout.json": b"{}", "obj1.urdf": b"<robot/>"}),
    "segmented-glb": _zip({"background.glb": _glb(), "obj1.glb": _glb()}),
}
ARTIFACTS = {"scene": _glb(), "properties": json.dumps({"objects": [{"id": 1, "mass_kg": 0.3}]}).encode(),
             "curation": json.dumps({"objects": [{"id": 1, "role": "item"}]}).encode()}


def _config(tmp_path: Path, **over) -> Path:
    value = {"schema_version": "blueprint.spaitial_provider.v1", "api_base_url": "https://api.spaitial.ai/v1",
             "model": "proxima-1", "max_frames": 1500, "frames_per_second": 4, "fixed_credits": 5000,
             "credits_per_frame": 1, "usd_per_credit": "0.01", "exports": ["mujoco", "isaac-usd", "urdf", "segmented-glb"],
             "simulation_artifacts": ["scene", "properties", "curation"], "commercial_use_confirmed": True,
             "training_opt_out_confirmed": True, "covered_privacy_versions": ["2026-12-15.1"]}
    value.update(over)
    return _write(tmp_path / "spaitial_provider.json", value)


def _capture(tmp_path: Path, *, privacy: str | None = "2026-12-15.1") -> Path:
    root = tmp_path / f"storage/source-bucket/scenes/site-req1/captures/{CAPTURE}"
    _write(root / "raw/manifest.json", {
        "site_submission_id": "req1", "scene_id": "site-req1", "capture_id": CAPTURE,
        "capture_rights": {"derived_scene_generation_allowed": True, "consent_status": "granted",
                           "consent_revoked": False, "statement_version": SHARED}})
    context = {"context_digest": "sha256:" + "a" * 64, "request_id": "req1", "scene_id": "site-req1",
               "capture_id": CAPTURE, "task_family": "pick_and_place",
               "success_criteria": {"successRate": 95, "cycleTimeSeconds": 12.5, "unknown": False,
                                    "successDefinition": FREE_TEXT}}
    if privacy is not None:
        context["privacy_policy_version"] = privacy
    _write(root / "pipeline/website_task_context.json", context)
    (root / "raw/walkthrough.mp4").write_bytes(b"not a real video")
    body = {"request_id": "req1", "scene_id": "site-req1", "request_digest": "sha256:" + "b" * 64,
            "source": "company", "requested_at_epoch": NOW - 10}
    assert record_request(capture_id=CAPTURE, body=body, storage_root=tmp_path / "storage", now=NOW - 10) == "recorded"
    return root


class Provider:
    """A fake SpAItial: counts the worlds it made, replays an Idempotency-Key, and answers statuses in order."""

    def __init__(self):
        self.worlds: dict[str, str] = {}
        self.created = 0
        self.statuses = ["PROCESSING", "COMPLETED"]
        self.error_code = ""
        self.calls: list[tuple] = []
        self.crash_after_create = False
        self.building = set()
        self.too_large: set[str] = set()
        self.delete_world_answer = True
        self.cancel_answer = True
        self.quote_credits: int | None = None
        self.next_files: list[str] = []
        self.upload_failures = 0

    def quote(self, frame_count):
        self.calls.append(("quote", frame_count))
        return {"required_credits": self.quote_credits or 5000 + frame_count}

    def upload_zip(self, path, *, frame_count):
        self.calls.append(("upload", frame_count))
        if self.upload_failures:
            self.upload_failures -= 1
            raise SpaitialError("spaitial_transport", retryable=True)
        return self.next_files.pop(0) if self.next_files else "file_abc"

    def create_world(self, *, file_id, title, idempotency_key, admission):
        self.calls.append(("create", idempotency_key))
        if idempotency_key not in self.worlds:
            self.created += 1
            self.worlds[idempotency_key] = f"req_{self.created}"
        if self.crash_after_create:
            self.crash_after_create = False
            raise SpaitialError("spaitial_transport", retryable=True)
        return self.worlds[idempotency_key]

    def status(self, rid):
        self.calls.append(("status", rid))
        name = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        out = {"status": name}
        if name == "FAILED":
            out["error"] = {"code": self.error_code}
        return out

    def request_export(self, rid, kind):
        self.calls.append(("export", kind))
        if kind in self.building:
            self.building.discard(kind)
            return "building"
        return "ready"

    def download_export(self, rid, kind, dest, *, max_bytes):
        if kind in self.too_large:
            raise SpaitialError("spaitial_download_too_large")
        Path(dest).write_bytes(EXPORTS[kind])
        return dest

    def download_simulation_artifact(self, rid, name, dest, *, max_bytes):
        if name in self.too_large:
            raise SpaitialError("spaitial_download_too_large")
        Path(dest).write_bytes(ARTIFACTS[name])
        return dest

    def cancel(self, rid):
        self.calls.append(("cancel", rid))
        return self.cancel_answer

    def delete_world(self, rid):
        self.calls.append(("delete_world", rid))
        return self.delete_world_answer

    def delete_file(self, fid):
        self.calls.append(("delete_file", fid))
        return True


class Env:
    def __init__(self, tmp_path: Path, **config):
        self.tmp_path = tmp_path
        self.provider = Provider()
        self.clock = [NOW]
        self.webapp_calls: list[tuple[str, dict]] = []
        self.reserved: list[dict] = []
        self.delivered: list[dict] = []
        self.retracted: list[str] = []
        self.rights = {"derived_scene_generation_allowed": True, "consent_status": "granted",
                       "consent_revoked": False, "statement_version": SHARED}
        self.reserve_error: Exception | None = None
        self.config = _config(tmp_path, **config)
        self.hooks = sim.Hooks(
            now=lambda: self.clock[0], config_path=self.config, client=lambda: self.provider, webapp=self.webapp,
            reserve=self.reserve, admit=lambda *a, **k: None, check_rights=lambda identity: dict(self.rights),
            build_bundle=self.bundle, clip_source=lambda root: {"path": root / "raw/walkthrough.mp4",
                                                                "digest": "sha256:" + "c" * 64},
            archive=self.archive, archive_view=self.archive_view, retract=self.retracted.append, deliver=self.deliver,
            needs_binaries=False)

    def webapp(self, *, capture_id, operation, payload):
        self.webapp_calls.append((operation, payload))
        return {}

    def reserve(self, *, task_context, binding_digest, maximum_cost_usd, request_count, resource_class, provider,
                source_video_digest, retain_admission):
        if self.reserve_error:
            raise self.reserve_error
        self.reserved.append({"binding": binding_digest, "usd": maximum_cost_usd, "count": request_count,
                              "resource_class": resource_class, "provider": provider})
        retain_admission({"schema_version": "paid_lane_admission.v1", "status": "admitted"})

    def bundle(self, video, out_zip, *, workdir, max_frames, frames_per_second):
        Path(out_zip).write_bytes(b"bundle")
        return {"frame_count": 100, "zip_sha256": "sha256:" + "d" * 64, "zip_bytes": 6, "flags": ["intrinsics_estimated"]}

    def archive(self, path, *, identity):
        digest = "sha256:" + __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest()
        return {"uri": "s3://b/package", "digest": digest, "size_bytes": Path(path).stat().st_size, "filename": "p.zip"}

    def archive_view(self, path, *, identity):
        digest = "sha256:" + __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest()
        return {"uri": "s3://b/viewer", "digest": digest, "size_bytes": Path(path).stat().st_size, "filename": "s.glb"}

    def deliver(self, record, *, identity):
        self.delivered.append(record)

    def step(self, root: Path, *, advance_seconds: int = 120) -> str:
        self.clock[0] += advance_seconds
        return sim.advance(root, self.hooks)

    def run(self, root: Path, *, until: str, limit: int = 40, advance_seconds: int = 120) -> dict:
        for _ in range(limit):
            self.step(root, advance_seconds=advance_seconds)
            state = sim.read_state(root) or {}
            if state.get("phase") == until:
                return state
        raise AssertionError(f"never reached {until}: {sim.read_state(root)}")

    def ops(self, name: str) -> list[dict]:
        return [payload for operation, payload in self.webapp_calls if operation == name]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("SPAITIAL_API_KEY_FILE", raising=False)
    monkeypatch.delenv("BLUEPRINT_GPU_PROVIDER_SECRETS_DIR", raising=False)
    return Env(tmp_path)


def test_no_request_no_state(tmp_path, env):
    root = _capture(tmp_path)
    (root / "pipeline/simulation_request/request.json").unlink()
    assert sim.advance(root, env.hooks) == "no_request"
    assert sim.read_state(root) is None


@pytest.mark.parametrize("config,privacy", [
    ({"commercial_use_confirmed": False}, "2026-12-15.1"),
    ({"training_opt_out_confirmed": False}, "2026-12-15.1"),
    ({"covered_privacy_versions": []}, "2026-12-15.1"),
    ({}, "2026-01-01.9"),
    ({}, None),
])
def test_each_gate_holds_and_nothing_is_spent(tmp_path, monkeypatch, config, privacy):
    monkeypatch.delenv("SPAITIAL_API_KEY_FILE", raising=False)
    env = Env(tmp_path, **config)
    root = _capture(tmp_path, privacy=privacy)
    assert env.step(root) == "held"
    assert env.provider.calls == [] and env.reserved == [] and env.ops("preparation-settlement") == []
    state, terminal, outcome = sim.status_for(root, __import__("blueprint_pipeline.website_simulation_request",
                                                               fromlist=["x"]).read_request(root))
    assert (state, terminal) == ("awaiting_inputs", None)
    assert outcome["reason"] == "simulation_provider_not_cleared" and outcome["category"] == "held"


def test_a_missing_api_key_holds_without_a_crash(tmp_path, monkeypatch):
    monkeypatch.delenv("SPAITIAL_API_KEY_FILE", raising=False)
    monkeypatch.delenv("BLUEPRINT_GPU_PROVIDER_SECRETS_DIR", raising=False)
    env = Env(tmp_path)
    env.hooks.client = None
    root = _capture(tmp_path)
    assert env.step(root) == "held"
    assert sim.read_state(root)["held"] == "api_key_missing"
    assert env.reserved == []


def test_rights_not_given_holds(tmp_path, env):
    root = _capture(tmp_path)
    env.rights = {"derived_scene_generation_allowed": False, "consent_status": "revoked", "consent_revoked": True,
                  "statement_version": SHARED}
    (root / "raw/manifest.json").unlink()
    _write(root / "raw/manifest.json", {"site_submission_id": "req1", "scene_id": "site-req1", "capture_id": CAPTURE})
    assert env.step(root) == "held"
    assert env.reserved == []


def test_when_every_gate_holds_it_goes_ahead(tmp_path, env):
    root = _capture(tmp_path)
    assert env.step(root) == "created"
    assert env.reserved and env.provider.created == 1


def test_happy_path_to_published_and_settled_once(tmp_path, env):
    root = _capture(tmp_path)
    state = env.run(root, until="published")
    # money: one reservation, one settlement, the quoted credits, the world's id
    assert len(env.reserved) == 1 and env.reserved[0]["provider"] == "spaitial"
    assert env.reserved[0]["resource_class"] == "provider_reconstruction_api" and env.reserved[0]["count"] == 1
    assert env.reserved[0]["usd"] == pytest.approx(51.0)  # 5000 + 100 frames at $0.01
    settlements = env.ops("preparation-settlement")
    assert len(settlements) == 1
    settled = settlements[0]["settlement"]
    assert settled["outcome"] == "completed" and settled["credits_charged"] == 5100
    assert settled["world_request_id"] == "req_1" and settled["provider"] == "spaitial"
    assert settled["allocation_binding_digest"] == env.reserved[0]["binding"]
    assert settled["outcome_receipt_digest"].startswith("sha256:")
    # the record
    assert len(env.delivered) == 1
    record = env.delivered[0]
    assert record["schema_version"] == "website_company_simulation.v2" and record["object_included"] is False
    assert record["format"] == "zip_spaitial_mujoco_isaac_urdf_glb_success_rule"
    assert record["files"] == ["README.txt", "success_rule.json", "objects.json", "mujoco/", "isaac_sim/", "urdf/", "glb/"]
    assert record["flags"] == ["intrinsics_estimated", "job_object_not_identified"]
    assert record["viewer"]["format"] == "glb" and record["viewer"]["content_type"] == "model/gltf-binary"
    assert record["capture_id"] == CAPTURE and record["state"] == "ready"
    assert record["permission_basis"] == "site_sharing_statement"
    assert state["published"]["simulation_digest"] == record["simulation_digest"]
    # the package
    kept = root / "pipeline/company_simulation/simulation.zip"
    with zipfile.ZipFile(kept) as archive:
        names = set(archive.namelist())
        assert {"README.txt", "success_rule.json", "objects.json", "mujoco/scene.xml", "isaac_sim/stage/layout.txt",
                "urdf/obj1.urdf", "glb/background.glb"} <= names
        rule = json.loads(archive.read("success_rule.json"))
        objects = json.loads(archive.read("objects.json"))
        every = b"".join(archive.read(name) for name in names)
    assert rule["criteria"] == {"success_rate_percent": 95, "cycle_time_seconds": 12.5, "unknown": False}
    assert rule["task_family"] == "pick_and_place"
    assert objects["properties"] == {"objects": [{"id": 1, "mass_kg": 0.3}]}
    assert FREE_TEXT.encode() not in every and b"red mug" not in every and b"successDefinition" not in every
    # a published job reads handed_off, and a later tick changes nothing
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    assert sim.status_for(root, request)[0] == "handed_off"
    assert env.step(root) == "published"
    assert len(env.ops("preparation-settlement")) == 1 and len(env.delivered) == 1


def test_exports_still_building_are_waited_for_across_ticks(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.building = {"mujoco", "urdf"}
    state = env.run(root, until="published")
    assert state["exports"]["mujoco"]["state"] == "downloaded"
    assert [call for call in env.provider.calls if call[0] == "export"].count(("export", "mujoco")) == 2


def test_the_quote_is_the_larger_of_the_formula_and_the_api(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.quote = lambda frame_count: {"required_credits": 9000}
    env.step(root)
    assert sim.read_state(root)["quote"] == {"credits": 9000, "usd": "90.00"}
    # over the $75 cap: ended, nothing reserved, nothing to settle
    assert sim.read_state(root)["phase"] == "ended" and sim.read_state(root)["ended"] == "spending_cap"
    assert env.reserved == [] and env.ops("preparation-settlement") == []


def test_the_webapp_cap_refusal_ends_the_job_without_a_world(tmp_path, env):
    root = _capture(tmp_path)
    env.reserve_error = RuntimeError("website_control_preparation-spend_http_409:website_scene_preparation_budget_exhausted")
    assert env.step(root) == "ended_spending_cap"
    assert env.provider.created == 0 and ("upload", 100) not in env.provider.calls
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    state, terminal, outcome = sim.status_for(root, request)
    assert (state, terminal, outcome["reason"]) == ("failed_terminal", "budget_exhausted", "spending_cap_reached")


def test_a_crash_between_create_and_persist_replays_the_same_key(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.crash_after_create = True
    env.step(root)
    assert env.provider.created == 1
    state = sim.read_state(root)
    assert state["create_intent"] is True and "world_request_id" not in state
    env.step(root, advance_seconds=3600)
    assert env.provider.created == 1  # the replay returned the same world
    assert sim.read_state(root)["world_request_id"] == "req_1"
    keys = {call[1] for call in env.provider.calls if call[0] == "create"}
    assert len(keys) == 1


def test_a_failed_world_is_settled_deleted_and_retried_as_a_new_attempt(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.statuses = ["FAILED"]
    env.provider.error_code = "WORLD_GENERATION_FAILED"
    env.step(root)  # created
    env.step(root)  # polled: failed
    state = sim.read_state(root)
    assert state["phase"] == "waiting_retry" and state["attempt"] == 2 and state["failure_retries"] == 1
    first = env.ops("preparation-settlement")[0]["settlement"]
    assert first["outcome"] == "failed" and first["credits_charged"] == 0 and first["world_request_id"] == "req_1"
    assert ("delete_world", "req_1") in env.provider.calls and ("delete_file", "file_abc") in env.provider.calls
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    shown = sim.status_for(root, request)
    assert shown[0] == "failed_retryable" and shown[2]["reason"] == "simulation_provider_failed"
    # 15 minutes later it tries again, with a new binding and a new key
    env.provider.statuses = ["PROCESSING", "COMPLETED"]
    env.step(root, advance_seconds=14 * 60)
    assert env.provider.created == 1
    env.run(root, until="published", advance_seconds=900)
    assert env.provider.created == 2
    assert len(env.reserved) == 2 and env.reserved[0]["binding"] != env.reserved[1]["binding"]
    assert [call["settlement"]["outcome"] for call in env.ops("preparation-settlement")] == ["failed", "completed"]


def test_every_retry_is_spent_then_the_job_ends(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.statuses = ["FAILED"]
    env.provider.error_code = "WORLD_GENERATION_FAILED"
    for _ in range(80):
        env.step(root, advance_seconds=25 * 3600 // 4)
        if (sim.read_state(root) or {}).get("phase") == "ended":
            break
    state = sim.read_state(root)
    assert state["phase"] == "ended" and state["ended"] == "retries_spent"
    assert state["attempt"] <= 7


@pytest.mark.parametrize("code,ended", [("SCENE_TOO_LARGE", "scene_too_large"), ("INVALID_INPUT", "rejected_input")])
def test_failures_that_cannot_succeed_end_the_job(tmp_path, env, code, ended):
    root = _capture(tmp_path)
    env.provider.statuses = ["FAILED"]
    env.provider.error_code = code
    env.step(root)
    env.step(root)
    assert sim.read_state(root)["ended"] == ended
    assert env.ops("preparation-settlement")[0]["settlement"]["outcome"] == "failed"
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    reason = {"scene_too_large": "simulation_scene_too_large", "rejected_input": "simulation_provider_rejected_input"}[ended]
    assert sim.status_for(root, request)[2]["reason"] == reason


def test_the_provider_refusing_the_input_at_create_ends_the_job_unsettled_as_refused(tmp_path, env):
    root = _capture(tmp_path)

    def refuse(**kwargs):
        raise SpaitialError("MODERATION_REJECTED", http_status=403)
    env.provider.create_world = refuse
    env.step(root)
    assert sim.read_state(root)["ended"] == "rejected_input"
    settled = env.ops("preparation-settlement")[0]["settlement"]
    assert settled["outcome"] == "refused" and settled["world_request_id"] is None
    assert ("delete_file", "file_abc") in env.provider.calls


def test_the_processing_deadline_cancels_and_counts_as_a_failure(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.statuses = ["PROCESSING"]
    env.step(root)
    env.step(root, advance_seconds=sim.PROCESSING_DEADLINE_SECONDS - 600)
    assert sim.read_state(root)["phase"] == "processing"
    env.step(root, advance_seconds=1200)
    state = sim.read_state(root)
    assert ("cancel", "req_1") in env.provider.calls
    assert state["phase"] == "waiting_retry" and env.ops("preparation-settlement")[0]["settlement"]["outcome"] == "cancelled"


def test_an_unreadable_video_ends_the_job(tmp_path, env):
    from blueprint_pipeline.spaitial_capture_bundle import BundleError
    root = _capture(tmp_path)

    def bad(*args, **kwargs):
        raise BundleError("video_resolution_too_low")
    env.hooks.build_bundle = bad
    assert env.step(root) == "ended_video_unusable"
    assert env.reserved == []
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    assert sim.status_for(root, request)[2]["reason"] == "simulation_video_unusable"


def test_an_outage_waits_and_backs_off(tmp_path, env):
    root = _capture(tmp_path)

    def down(frame_count):
        raise SpaitialError("INTERNAL_ERROR", http_status=503, retryable=True)
    env.provider.quote = down
    env.step(root)
    state = sim.read_state(root)
    assert state["outage_failures"] == 1 and state["wait_until_epoch"] > env.clock[0]
    assert env.step(root, advance_seconds=10) == "waiting"


def test_the_package_too_large_to_view_still_publishes_with_a_flag(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.too_large = {"scene"}
    env.run(root, until="published")
    record = env.delivered[0]
    assert record["viewer"] is None and "viewer_too_large" in record["flags"]


def test_an_isaac_export_too_large_to_fetch_is_dropped_and_flagged(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.too_large = {"isaac-usd"}
    env.run(root, until="published")
    record = env.delivered[0]
    assert "isaac_sim_dropped_for_size" in record["flags"] and "isaac_sim/" not in record["files"]


def test_a_mujoco_export_too_large_ends_the_job(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.too_large = {"mujoco"}
    env.run(root, until="ended")
    assert sim.read_state(root)["ended"] == "scene_too_large"


def test_a_withdrawal_while_processing_cancels_deletes_and_settles(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.statuses = ["PROCESSING"]
    env.step(root)
    value = {"schema_version": "website_capture_withdrawal_tombstone.v1", "scene_id": "site-req1",
             "request_id": "req1", "consent_revoked_at": "2026-11-12T12:00:00Z"}
    _write(root.parents[1] / "website_withdrawal/tombstone.json",
           {**value, "digest": canonical_digest(value, digest_field="digest")})
    assert env.step(root) == "withdrawn"
    assert ("cancel", "req_1") in env.provider.calls and ("delete_world", "req_1") in env.provider.calls
    assert ("delete_file", "file_abc") in env.provider.calls
    settled = env.ops("preparation-settlement")
    assert len(settled) == 1 and settled[0]["settlement"]["outcome"] == "cancelled"
    assert settled[0]["settlement"]["world_request_id"] == "req_1"
    state = sim.read_state(root)
    assert state["phase"] == "withdrawn" and state["wound_down"] is True
    assert env.step(root) == "withdrawn" and len(env.ops("preparation-settlement")) == 1


def test_a_settlement_that_fails_is_resent_unchanged(tmp_path, env):
    root = _capture(tmp_path)
    sent = []
    broken = [True]

    def webapp(*, capture_id, operation, payload):
        if operation == "preparation-settlement":
            sent.append(payload)
            if broken[0]:
                raise RuntimeError("website_control_preparation-settlement_http_503")
        return {}
    env.hooks.webapp = webapp
    env.provider.statuses = ["COMPLETED"]
    env.step(root)
    env.step(root)
    broken[0] = False
    env.step(root)
    env.step(root)
    assert len(sent) >= 2 and sent[0] == sent[-1]
    assert sim.read_state(root)["settled"] is True


def test_the_tick_walks_every_requested_capture(tmp_path, env):
    root = _capture(tmp_path)
    counts = sim.tick(tmp_path / "storage", hooks=env.hooks)
    assert counts == {"created": 1}
    assert sim.read_state(root)["phase"] == "processing"


def test_run_tick_counts_the_simulation_pass(tmp_path, monkeypatch):
    from blueprint_pipeline import website_tick
    monkeypatch.setattr(website_tick, "company_clip_tick", lambda *a, **k: {})
    monkeypatch.setattr("blueprint_pipeline.website_simulation.tick", lambda *a, **k: {"held": 2})
    assert website_tick.run_tick(tmp_path) == {"simulation_held": 2}


def _refuse_rights(env, root):
    env.rights = {"derived_scene_generation_allowed": False, "consent_status": "revoked", "consent_revoked": True,
                  "statement_version": SHARED}
    (root / "raw/manifest.json").unlink()
    _write(root / "raw/manifest.json", {"site_submission_id": "req1", "scene_id": "site-req1", "capture_id": CAPTURE})


def _clear_rights(env, root):
    env.rights = {"derived_scene_generation_allowed": True, "consent_status": "granted",
                  "consent_revoked": False, "statement_version": SHARED}
    _write(root / "raw/manifest.json", {
        "site_submission_id": "req1", "scene_id": "site-req1", "capture_id": CAPTURE, "capture_rights": dict(env.rights)})


def _unconfirm_commercial_use(env, root):
    _write(env.config, {**json.loads(env.config.read_text()), "commercial_use_confirmed": False})


def _reconfirm_commercial_use(env, root):
    _write(env.config, {**json.loads(env.config.read_text()), "commercial_use_confirmed": True})


@pytest.mark.parametrize("close,reopen", [
    (_refuse_rights, _clear_rights),
    (_unconfirm_commercial_use, _reconfirm_commercial_use),
])
def test_a_gate_that_starts_holding_after_the_upload_stops_create_world(tmp_path, env, close, reopen):
    root = _capture(tmp_path)
    env.provider.crash_after_create = True  # the upload happened, then create_world hit an outage
    env.step(root)
    state = sim.read_state(root)
    assert state["file_id"] == "file_abc" and "world_request_id" not in state
    key = state["idempotency_key"]
    creates = [call for call in env.provider.calls if call[0] == "create"]
    assert len(creates) == 1
    close(env, root)
    request = __import__("blueprint_pipeline.website_simulation_request", fromlist=["x"]).read_request(root)
    for _ in range(3):
        assert env.step(root, advance_seconds=3600) == "held"
        assert [call for call in env.provider.calls if call[0] == "create"] == creates
        status, terminal, outcome = sim.status_for(root, request)
        assert (status, terminal) == ("awaiting_inputs", None)
        assert outcome["reason"] == "simulation_provider_not_cleared"
    assert sim.read_state(root)["file_id"] == "file_abc"
    # the gate clears: the same Idempotency-Key is sent
    reopen(env, root)
    assert env.step(root, advance_seconds=3600) == "created"
    assert [call[1] for call in env.provider.calls if call[0] == "create"] == [key, key]
    assert env.provider.created == 1
    assert "held" not in sim.read_state(root)


def test_a_leftover_delete_retry_never_touches_the_live_attempt(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.next_files = ["file_one", "file_two"]
    env.provider.statuses = ["FAILED"]
    env.provider.error_code = "WORLD_GENERATION_FAILED"
    env.provider.delete_world_answer = False  # the first attempt's world cannot be deleted yet
    env.step(root)  # attempt 1: created req_1 from file_one
    env.step(root)  # polled: failed, req_1 stays
    state = sim.read_state(root)
    assert state["attempt"] == 2 and "req_1" not in state["deleted_ids"] and "file_one" in state["deleted_ids"]
    env.provider.statuses = ["PROCESSING", "COMPLETED"]
    env.step(root, advance_seconds=15 * 60)  # attempt 2 starts and creates req_2 from file_two
    state = sim.read_state(root)
    assert state["world_request_id"] == "req_2" and state["file_id"] == "file_two"
    env.provider.delete_world_answer = True  # the provider can delete now
    mark = len(env.provider.calls)
    env.step(root)  # next tick
    deletions = [call for call in env.provider.calls[mark:] if call[0] in ("delete_world", "delete_file", "cancel")]
    assert deletions == [("delete_world", "req_1")]
    state = sim.read_state(root)
    assert "req_1" in state["deleted_ids"]
    assert "req_2" not in state["deleted_ids"] and "file_two" not in state["deleted_ids"]
    env.run(root, until="published", advance_seconds=900)  # the live world carried on
    assert ("delete_world", "req_2") not in env.provider.calls


def test_the_quote_is_fixed_for_the_attempt_after_a_transient_failure(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.upload_failures = 1
    env.step(root)  # reserved at $51, then the upload fails
    state = sim.read_state(root)
    assert state["quote"]["credits"] == 5100 and state["reserved_usd"] == "51.00"
    assert len(env.reserved) == 1 and env.provider.created == 0
    env.provider.quote_credits = 7000  # SpAItial now asks for more
    env.step(root, advance_seconds=3600)
    assert env.provider.created == 1
    assert [call for call in env.provider.calls if call[0] == "quote"] == [("quote", 100)]  # asked once
    assert len(env.reserved) == 1 and env.reserved[0]["usd"] == pytest.approx(51.0)
    state = sim.read_state(root)
    assert state["quote"]["credits"] == 5100
    env.run(root, until="published")
    assert env.ops("preparation-settlement")[0]["settlement"]["credits_charged"] == 5100


def test_a_quote_above_the_reservation_is_reserved_again_before_create(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.upload_failures = 1
    env.step(root)
    first = env.reserved[0]["binding"]
    state = sim.read_state(root)
    state["quote"] = {"credits": 7000, "usd": "70.00"}  # a quote above what the job holds
    sim.write_json(sim.state_path(root), state)
    env.step(root, advance_seconds=3600)
    assert [row["usd"] for row in env.reserved] == [pytest.approx(51.0), pytest.approx(70.0)]
    assert env.reserved[1]["binding"] != first
    refused = env.ops("preparation-settlement")
    assert len(refused) == 1 and refused[0]["settlement"]["outcome"] == "refused"
    assert refused[0]["settlement"]["allocation_binding_digest"] == first
    assert env.provider.created == 1
    state = sim.read_state(root)
    assert state["generation"] == 2 and state["reserved_usd"] == "70.00" and state["phase"] == "processing"


def test_a_quote_not_above_the_reservation_goes_ahead_on_the_old_hold(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.upload_failures = 1
    env.step(root)
    for credits in (5100, 4000):  # equal, then lower
        state = sim.read_state(root)
        state["quote"] = {"credits": credits, "usd": str(Decimal(credits) / 100)}
        sim.write_json(sim.state_path(root), state)
        break
    env.step(root, advance_seconds=3600)
    assert len(env.reserved) == 1 and env.ops("preparation-settlement") == []
    assert env.provider.created == 1
    assert sim.read_state(root)["generation"] == 1


def test_a_hold_smaller_than_the_quote_never_reaches_create_world(tmp_path, env):
    root = _capture(tmp_path)
    env.provider.upload_failures = 1
    env.step(root)
    state = sim.read_state(root)
    state["quote"] = {"credits": 7000, "usd": "70.00"}
    sim.write_json(sim.state_path(root), state)
    env.reserve_error = RuntimeError("website_control_preparation-spend_http_409:website_scene_preparation_budget_exhausted")
    env.step(root, advance_seconds=3600)
    assert env.provider.created == 0 and not [c for c in env.provider.calls if c[0] == "create"]
    assert sim.read_state(root)["phase"] == "ended"


def _taken_back_then_basis_returns(env, root):
    env.run(root, until="published")
    manifest_path = root / "pipeline/company_simulation/company_simulation.json"
    assert json.loads(manifest_path.read_text())["archive"].get("retracted") is None
    _refuse_rights(env, root)
    # The grant lapses and the live read refuses: the published package is taken back.
    for _ in range(3):
        env.step(root, advance_seconds=7 * 24 * 3600)
        if sim.read_state(root)["phase"] != "published":
            break
    return manifest_path


def test_a_published_simulation_taken_back_is_published_again_when_its_basis_returns(tmp_path, env):
    root = _capture(tmp_path)
    manifest_path = _taken_back_then_basis_returns(env, root)
    state = sim.read_state(root)
    assert state["phase"] == "publishing" and "published" not in state
    assert json.loads(manifest_path.read_text())["archive"]["retracted"] is True
    assert env.retracted
    assert not (root / "pipeline/simulation/work/simulation.zip").exists()  # the work directory is gone
    assert env.step(root, advance_seconds=3600) == "held"  # the basis has not come back
    delivered = len(env.delivered)
    _clear_rights(env, root)
    for _ in range(4):
        env.step(root, advance_seconds=7 * 3600)  # past the live recheck window
        if sim.read_state(root)["phase"] == "published":
            break
    state = sim.read_state(root)
    assert state["phase"] == "published", {k: state.get(k) for k in ("held", "publish_refused", "last_error", "phase")}
    assert len(env.delivered) == delivered + 1
    manifest = json.loads(manifest_path.read_text())
    assert manifest["archive"].get("retracted") is None and manifest["delivered"]["simulation_digest"]
    assert env.provider.created == 1 and len(env.ops("preparation-settlement")) == 1  # nothing was bought again
    assert sim.status_for(root, __import__("blueprint_pipeline.website_simulation_request",
                                           fromlist=["x"]).read_request(root))[0] == "handed_off"


def test_a_taken_back_simulation_whose_kept_package_is_gone_is_fetched_again(tmp_path, env):
    root = _capture(tmp_path)
    _taken_back_then_basis_returns(env, root)
    (root / "pipeline/company_simulation/simulation.zip").unlink()
    _clear_rights(env, root)
    exports_before = len([c for c in env.provider.calls if c[0] == "export"])
    for _ in range(8):
        env.step(root, advance_seconds=7 * 3600)
        if sim.read_state(root)["phase"] == "published":
            break
    assert sim.read_state(root)["phase"] == "published"
    assert len([c for c in env.provider.calls if c[0] == "export"]) > exports_before
    assert env.provider.created == 1
