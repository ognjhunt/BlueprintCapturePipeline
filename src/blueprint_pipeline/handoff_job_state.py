"""ADP-010/day14: local handoff durability reads shared by intake and workers.

This boundary intentionally imports no execution, provider or orchestration
modules. The worker keeps its public helper names through direct reexports.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
from hashlib import sha256
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

JOB_LEDGER_FILENAME = "pipeline_job_ledger.json"
JOB_OUTPUT_COMMIT_FILENAME = "pipeline_job_output_commit.json"
JOB_LEDGER_SCHEMA_VERSION = "pipeline_job_ledger.v1"
JOB_OUTPUT_COMMIT_SCHEMA_VERSION = "pipeline_job_output_commit.v1"


def _read_optional_json_object(path: Path) -> dict[str, Any]:
    """The JSON object at path, or {} when it is missing or unreadable.

    ValueError covers both invalid JSON and bytes that are not UTF-8.
    """

    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}






def _read_job_ledger(capture_root: Path) -> dict[str, Any]:
    ledger_path = capture_root / JOB_LEDGER_FILENAME
    if not ledger_path.is_file():
        return {}
    try:
        loaded = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # ValueError: invalid JSON or not UTF-8
        return {
            "schema_version": JOB_LEDGER_SCHEMA_VERSION,
            "status": "corrupt",
            "ledger_read_error": type(exc).__name__,
        }
    if not isinstance(loaded, dict):
        return {
            "schema_version": JOB_LEDGER_SCHEMA_VERSION,
            "status": "corrupt",
            "ledger_read_error": "not_mapping",
        }
    return loaded


@contextmanager
def _existing_job_ledger_lock(capture_root: Path) -> Iterator[str]:
    """Hold the ledger lock of a capture that already exists, creating nothing.

    Yields "ledger_present" while the lock is held and the ledger exists,
    otherwise "capture_absent" or "ledger_absent". A capture whose workspace was
    retired (or never staged) must not be brought back by recording something
    about it.

    Contract: anything that deletes a capture root (scene workspace retirement)
    must hold this same flock, on the capture's .pipeline_job_ledger.json.lock,
    for the whole deletion. A writer here then either finishes before the
    deletion starts or finds the ledger gone once it gets the lock.
    """

    def absence() -> str:
        return "ledger_absent" if capture_root.is_dir() else "capture_absent"

    try:
        descriptor: int | None = os.open(capture_root / f".{JOB_LEDGER_FILENAME}.lock", os.O_RDONLY)
    except (FileNotFoundError, NotADirectoryError):
        descriptor = None
    if descriptor is None:
        yield absence()
        return
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            yield "ledger_present" if (capture_root / JOB_LEDGER_FILENAME).is_file() else absence()
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)




def _output_commit(
    capture_root: Path,
    *,
    scene_id: str,
    capture_id: str,
) -> dict[str, Any]:
    ledger = _read_job_ledger(capture_root)
    expected = _string(ledger.get("output_result_sha256"))

    def valid(commit: Mapping[str, Any]) -> bool:
        return bool(
            commit.get("schema_version") == JOB_OUTPUT_COMMIT_SCHEMA_VERSION
            and commit.get("status") == "committed"
            and commit.get("scene_id") == scene_id
            and commit.get("capture_id") == capture_id
            and _string(commit.get("result_sha256"))
            and (not expected or commit.get("result_sha256") == expected)
        )

    commit = _read_optional_json_object(capture_root / JOB_OUTPUT_COMMIT_FILENAME)
    if valid(commit):
        return commit
    # The ledger is the commit point. A failed live-pointer replace is repaired
    # only from the immutable attempt record named by that completed ledger.
    staged = _string(ledger.get("output_commit_attempt_path"))
    if (ledger.get("status") == "completed" and expected
            and re.fullmatch(r"pipeline/job_output_commits/[1-9][0-9]*-[0-9a-f]{64}\.json", staged)):
        path = capture_root / staged
        if (not path.is_symlink() and path.resolve().is_relative_to(capture_root.resolve())):
            try:
                matches = sha256(path.read_bytes()).hexdigest() == ledger.get("output_commit_attempt_sha256")
            except OSError:
                return {}
            if not matches:
                return {}
            retained = _read_optional_json_object(path)
            if valid(retained):
                return retained
    return {}

