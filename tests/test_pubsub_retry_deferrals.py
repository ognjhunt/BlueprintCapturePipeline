"""A deploy wakes Pub/Sub handoffs that an older release deferred.

A retryable handoff is deferred by holding its Pub/Sub lease for
``RETRY_DEFER_SECONDS``; only Pub/Sub knows it is waiting. After a deploy that
fixed the cause, the first listener tick under the new release releases those
leases so Pub/Sub redelivers them now (still through its retry policy and its
dead-letter cap) instead of after the remaining lease.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import google.cloud
import pytest

import blueprint_pipeline.pubsub_handoff_listener as listener_module
import blueprint_pipeline.pubsub_retry_deferrals as deferrals
from blueprint_pipeline.pubsub_handoff_listener import pull_and_process

OLD_RELEASE = "1" * 40
NEW_RELEASE = "2" * 40
SUBSCRIPTION = "projects/p/subscriptions/s"
PAYLOAD = json.dumps(
    {
        "bucket": "capture-bucket",
        "scene_id": "site-1",
        "capture_id": "walkthrough-1",
        "raw_prefix_uri": "gs://capture-bucket/scenes/site-1/captures/walkthrough-1/raw",
    }
).encode()


class FakeSubscriber:
    def __init__(self, received_messages: list[object]) -> None:
        self.received_messages = list(received_messages)
        self.acknowledged: list[str] = []
        self.ack_deadline_requests: list[dict] = []
        self.events: list[str] = []

    def pull(self, *, request: dict, timeout: int) -> object:
        self.events.append("pull")
        batch = self.received_messages[: request["max_messages"]]
        del self.received_messages[: len(batch)]
        return types.SimpleNamespace(received_messages=batch)

    def acknowledge(self, *, request: dict) -> None:
        self.acknowledged.extend(request["ack_ids"])

    def modify_ack_deadline(self, *, request: dict) -> None:
        self.events.append(f"modify:{request['ack_deadline_seconds']}")
        self.ack_deadline_requests.append(request)


def _received(ack_id: str, *, attempt: int = 1, message_id: str = "msg-1") -> object:
    return types.SimpleNamespace(
        ack_id=ack_id,
        delivery_attempt=attempt,
        message=types.SimpleNamespace(message_id=message_id, data=PAYLOAD, attributes={}),
    )


def _tick(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    release: str,
    received: list[object],
    outcome: dict,
) -> FakeSubscriber:
    subscriber = FakeSubscriber(received)
    pubsub_v1 = types.SimpleNamespace(SubscriberClient=lambda: subscriber)
    monkeypatch.setattr(google.cloud, "pubsub_v1", pubsub_v1, raising=False)
    monkeypatch.setattr(deferrals, "running_release_commit", lambda: release)
    monkeypatch.setattr(
        listener_module, "process_handoff_payload", lambda *_args, **_kwargs: dict(outcome)
    )
    pull_and_process(
        subscription=SUBSCRIPTION, storage_root=tmp_path, provider="openai", max_messages=1
    )
    return subscriber


RETRYABLE = {"status": "retryable_blocked", "queue_disposition": "retryable", "blockers": ["fix_me"]}


def _records(tmp_path: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((tmp_path / deferrals.DEFERRALS_DIRNAME).glob("*.json"))
    ]
















