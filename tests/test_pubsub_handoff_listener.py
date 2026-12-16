"""The intake listener: a website capture is staged, kept, and ends as the stage that waits for a request."""
import hashlib
import json
import types
from pathlib import Path

import google.cloud
import pytest

import blueprint_pipeline.pubsub_handoff_disk_admission as disk_admission
import blueprint_pipeline.pubsub_handoff_listener as listener
import blueprint_pipeline.website_task_context as task_context_module
from blueprint_pipeline.common import PipelineError
from blueprint_pipeline.pubsub_handoff_listener import (
    HandoffMessage,
    parse_handoff_payload,
    process_handoff_payload,
    pull_and_process,
)

BUCKET = "capture-bucket"
SCENE = "site-1"
CAPTURE = "walkthrough-1"
PREFIX = f"scenes/{SCENE}/captures/{CAPTURE}"
MARKER = f"{PREFIX}/raw/capture_upload_complete.json"
DELIVERY_KEY = hashlib.sha256(
    json.dumps([BUCKET, MARKER, "7"], separators=(",", ":"), ensure_ascii=False).encode()
).hexdigest()
PAYLOAD = {
    "bucket": BUCKET, "scene_id": SCENE, "capture_id": CAPTURE,
    "raw_prefix_uri": f"gs://{BUCKET}/{PREFIX}/raw",
    "source_finalize": {"bucket": BUCKET, "object_name": MARKER, "generation": "7",
                        "event_id": "evt-1", "event_source": "gcs"},
    "source_membership_selector": {
        "object_name": f"{PREFIX}/deliveries/{DELIVERY_KEY}/capture_delivery_membership.json",
        "generation": "3", "size_bytes": 100, "sha256": "sha256:" + "a" * 64},
}
PAYLOAD_BYTES = json.dumps(PAYLOAD).encode()
PRODUCER_KEY = "sha256:" + "e" * 64
CONTEXT = {"scene_id": SCENE, "capture_id": CAPTURE, "context_digest": "sha256:" + "c" * 64}


@pytest.fixture(autouse=True)
def _local_disk_reservation_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_DISK_RESERVATION_ROOT", str(tmp_path / "disk-reservations"))
    actual = disk_admission.reserve_control_plane_disk

    def roomy(role, **kwargs):
        return actual(role, disk_usage=lambda _p: types.SimpleNamespace(
            total=200 * 1024**3, used=100 * 1024**3, free=100 * 1024**3), **kwargs)

    monkeypatch.setattr(disk_admission, "reserve_control_plane_disk", roomy)


def _capture_root(tmp_path: Path) -> Path:
    return tmp_path / BUCKET / "scenes" / SCENE / "captures" / CAPTURE


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def seams(monkeypatch):
    """The outside world: owner observation, the raw staging, and the task context read."""
    calls = {"stage": 0, "context": 0}
    observation = {"observation_digest": "sha256:" + "d" * 64, "request_id": "req-site-1",
                   "producer_delivery": {"delivery_key": PRODUCER_KEY}}
    monkeypatch.setattr(listener, "_observe_owner", lambda handoff, root: (observation, None, None))

    def stage(handoff, *, storage_root, storage_client=None, expected_purpose=None):
        calls["stage"] += 1
        root = listener._handoff_capture_root(handoff, storage_root=storage_root)
        (root / "raw").mkdir(parents=True, exist_ok=True)
        (root / "raw" / "walkthrough.mp4").write_bytes(b"video")
        return root

    monkeypatch.setattr(listener, "stage_handoff_capture", stage)

    def load(**kwargs):
        calls["context"] += 1
        return dict(CONTEXT)

    monkeypatch.setattr(task_context_module, "load_current_website_task_context", load)
    return calls


def test_parse_requires_identity_consistency() -> None:
    handoff = parse_handoff_payload(PAYLOAD_BYTES)
    assert handoff == HandoffMessage(
        bucket=BUCKET, scene_id=SCENE, capture_id=CAPTURE, raw_prefix_uri=f"gs://{BUCKET}/{PREFIX}/raw",
        pipeline_handoff_uri=None, source_finalize=PAYLOAD["source_finalize"],
        source_membership_selector=PAYLOAD["source_membership_selector"])


def test_parse_blocks_a_mismatched_raw_prefix() -> None:
    with pytest.raises(PipelineError, match="raw_prefix_uri does not match"):
        parse_handoff_payload({**PAYLOAD, "raw_prefix_uri": f"gs://{BUCKET}/scenes/other/captures/{CAPTURE}/raw"})


def test_parse_rejects_invalid_utf8_and_json() -> None:
    with pytest.raises(PipelineError, match="not valid UTF-8"):
        parse_handoff_payload(b"\xff\xfe")
    with pytest.raises(PipelineError, match="not valid JSON"):
        parse_handoff_payload(b"{not-json")


def test_parse_rejects_a_finalize_that_names_another_marker() -> None:
    bad = {**PAYLOAD, "source_finalize": {**PAYLOAD["source_finalize"], "object_name": "scenes/x/raw/other.json"}}
    with pytest.raises(PipelineError, match="finalize identity invalid"):
        parse_handoff_payload(bad)


def test_a_device_format_capture_ends_as_removed_and_stages_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(listener, "stage_handoff_capture", lambda *a, **k: pytest.fail("must not stage"))
    payload = {"bucket": BUCKET, "scene_id": "scene-9", "capture_id": "capture-9",
               "raw_prefix_uri": f"gs://{BUCKET}/scenes/scene-9/captures/capture-9/raw"}
    result = process_handoff_payload(payload, storage_root=tmp_path)
    assert result["status"] == "device_capture_pipeline_removed"
    assert result["queue_disposition"] == "permanent_invalid"
    assert not (tmp_path / BUCKET).exists()


def test_a_handoff_without_a_selected_delivery_is_retryable(tmp_path) -> None:
    bare = {k: v for k, v in PAYLOAD.items() if not k.startswith("source_")}
    result = process_handoff_payload(bare, storage_root=tmp_path)
    assert result["status"] == "capture_original_birth_unavailable"
    assert result["queue_disposition"] == "retryable"


def test_a_website_capture_is_staged_kept_and_ends_waiting_for_a_request(tmp_path, seams) -> None:
    result = process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker-one")

    root = _capture_root(tmp_path)
    assert result["status"] == "processed" and result["queue_disposition"] == "terminal_success"
    assert (root / "raw" / "walkthrough.mp4").read_bytes() == b"video"
    assert _read(root.joinpath(*listener.TASK_CONTEXT_FILE)) == CONTEXT
    waiting = _read(root / "pipeline" / "website_scene_preparation" / "handoff.json")
    assert waiting["status"] == "awaiting_simulation_request"
    assert waiting["provider_mutation_performed"] is False and waiting["simulator_ready"] is False
    ledger = _read(root / "pipeline_job_ledger.json")
    assert ledger["status"] == "completed" and ledger["attempt_count"] == 1
    assert ledger["attempt_history"][-1]["stage"] == "awaiting_simulation_request"
    assert (root / listener.JOB_OUTPUT_COMMIT_FILENAME).is_file()
    assert result["result"]["website_scene_preparation"]["status"] == "awaiting_simulation_request"


def test_a_redelivery_of_a_completed_capture_is_skipped(tmp_path, seams) -> None:
    process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker-one")
    again = process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker-two")
    assert again["status"] == "skipped_already_processed"
    assert again["queue_disposition"] == "terminal_success"
    assert seams["context"] == 1


def test_an_active_lease_defers_a_duplicate_delivery(tmp_path, seams) -> None:
    root = _capture_root(tmp_path)
    root.mkdir(parents=True)
    status, _ = listener._claim_job_lease(root, scene_id=SCENE, capture_id=CAPTURE, owner="worker-one",
                                          lease_seconds=600, payload_sha256="a" * 64,
                                          producer_delivery_key=PRODUCER_KEY)
    assert status == "claimed"
    duplicate = process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker-two")
    assert duplicate["status"] == "lease_active_retryable"
    assert duplicate["queue_disposition"] == "retryable"
    assert seams["context"] == 0


def test_a_context_failure_keeps_the_job_retryable(tmp_path, seams, monkeypatch) -> None:
    def refuse(**_kwargs):
        raise PipelineError("website_control_task-context_http_409:task_brief_missing")

    monkeypatch.setattr(task_context_module, "load_current_website_task_context", refuse)
    with pytest.raises(PipelineError):
        process_handoff_payload(PAYLOAD, storage_root=tmp_path, lease_owner="worker-one")
    ledger = _read(_capture_root(tmp_path) / "pipeline_job_ledger.json")
    assert ledger["status"] == "failed_retryable"
    assert ledger["attempt_history"][-1]["stage"] == "website_task_context"


def test_a_terminal_ledger_is_not_reopened_by_its_own_payload(tmp_path) -> None:
    root = tmp_path / "capture"
    root.mkdir()
    (root / "pipeline_job_ledger.json").write_text(json.dumps({
        "status": "terminal_authority_ended", "terminal_code": "source_revoked",
        "terminal_payload_sha256": "a" * 64, "attempt_count": 1}), encoding="utf-8")
    claim = listener._claim_job_lease
    same, _ = claim(root, scene_id="s", capture_id="c", owner="w", lease_seconds=60, payload_sha256="a" * 64)
    unknown, _ = claim(root, scene_id="s", capture_id="c", owner="w", lease_seconds=60)
    assert (same, unknown) == ("terminal", "terminal")
    reopened, ledger = claim(root, scene_id="s", capture_id="c", owner="w", lease_seconds=60,
                             payload_sha256="b" * 64)
    assert reopened == "claimed" and ledger["attempt_count"] == 2
    assert ledger["attempt_history"][-1]["status"] == "reopened_after_terminal_authority"


class FakeSubscriber:
    def __init__(self, messages):
        self.waiting = list(messages)
        self.acknowledged: list[str] = []
        self.deadlines: list[dict] = []

    def pull(self, *, request, timeout):
        batch = self.waiting[: request["max_messages"]]
        del self.waiting[: len(batch)]
        return types.SimpleNamespace(received_messages=batch)

    def acknowledge(self, *, request):
        self.acknowledged.extend(request["ack_ids"])

    def modify_ack_deadline(self, *, request):
        self.deadlines.append(request)

    def get_subscription(self, *a, **k):  # pragma: no cover - not needed by the pull path
        raise AssertionError("unexpected")


def _received(ack_id: str, data: bytes):
    return types.SimpleNamespace(ack_id=ack_id, message=types.SimpleNamespace(
        message_id=f"msg-{ack_id}", data=data, attributes={}, delivery_attempt=1), delivery_attempt=1)


def _install(monkeypatch, subscriber, process):
    pubsub_v1 = types.SimpleNamespace(SubscriberClient=lambda: subscriber)
    monkeypatch.setattr(google.cloud, "pubsub_v1", pubsub_v1, raising=False)
    monkeypatch.setattr(listener, "process_handoff_payload", process)
    import blueprint_pipeline.pubsub_retry_deferrals as deferrals
    monkeypatch.setattr(deferrals, "wake_older_release_deferrals", lambda **_k: None)


def test_pull_acknowledges_ended_jobs_and_permanent_invalid_and_defers_retryable(tmp_path, monkeypatch) -> None:
    good = _received("ack-good", PAYLOAD_BYTES)
    poison = _received("ack-poison", b"{not-json")
    retry = _received("ack-retry", PAYLOAD_BYTES)
    outcomes = iter([{"status": "processed", "queue_disposition": "terminal_success"},
                     {"status": "lease_active_retryable", "queue_disposition": "retryable",
                      "blockers": ["handoff_job_active_lease"]}])
    subscriber = FakeSubscriber([good, poison, retry])
    _install(monkeypatch, subscriber, lambda payload, **_k: next(outcomes))

    acknowledged = pull_and_process(subscription="projects/p/subscriptions/s", storage_root=tmp_path,
                                    max_messages=3)

    assert acknowledged == 2
    assert subscriber.acknowledged == ["ack-good", "ack-poison"]
    invalid = list((tmp_path / ".pubsub_delivery_evidence" / "permanent_invalid").glob("*.json"))
    assert len(invalid) == 1
    record = _read(invalid[0])
    assert record["raw_payload_stored"] is False and record["payload_sha256"]


def test_pull_acknowledges_a_device_capture_once_with_evidence(tmp_path, monkeypatch) -> None:
    device = json.dumps({"bucket": BUCKET, "scene_id": "scene-9", "capture_id": "capture-9",
                         "raw_prefix_uri": f"gs://{BUCKET}/scenes/scene-9/captures/capture-9/raw"}).encode()
    subscriber = FakeSubscriber([_received("ack-device", device)])
    _install(monkeypatch, subscriber, lambda *a, **k: pytest.fail("a device capture is never processed"))

    assert pull_and_process(subscription="projects/p/subscriptions/s", storage_root=tmp_path,
                            max_messages=1) == 1
    assert subscriber.acknowledged == ["ack-device"]
    assert list((tmp_path / ".pubsub_delivery_evidence" / "permanent_invalid").glob("*.json"))


def test_pull_expands_a_short_subscription_with_the_adc_project(tmp_path, monkeypatch) -> None:
    requests = []
    subscriber = FakeSubscriber([])
    original = subscriber.pull
    subscriber.pull = lambda *, request, timeout: (requests.append(request), original(request=request, timeout=timeout))[1]
    _install(monkeypatch, subscriber, lambda *a, **k: None)
    monkeypatch.setattr(listener.google.auth, "default", lambda: (object(), "blueprint-8c1ca"))

    assert pull_and_process(subscription="blueprint-pipeline-handoff-listener", storage_root=tmp_path,
                            max_messages=1) == 0
    assert requests[0]["subscription"] == "projects/blueprint-8c1ca/subscriptions/blueprint-pipeline-handoff-listener"
