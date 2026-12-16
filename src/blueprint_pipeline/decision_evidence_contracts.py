"""Canonical JSON and the digests that seal Pipeline records.

``canonical_digest`` is the long-standing Python canonical form; ``cross_runtime_canonical_digest`` is
RFC 8785 for the records the WebApp also computes (status receipts, task contexts, the withdrawal vector).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


def canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_digest(value: Mapping[str, Any], *, digest_field: str | None = None) -> str:
    normalized = dict(value)
    if digest_field:
        normalized.pop(digest_field, None)
    return f"sha256:{hashlib.sha256(canonical_json(normalized).encode('utf-8')).hexdigest()}"


def cross_runtime_canonical_json(value: Mapping[str, Any]) -> str:
    """Canonicalize producer-owned JSON with ECMAScript number semantics.

    Raw V3.2 candidate manifests cross Swift, Node.js, and Python. RFC 8785 is
    the shared byte contract for that boundary; the broader Pipeline evidence
    contracts retain their existing Python-owned canonicalization.
    """

    # This dependency belongs only to the Raw V3.2 cross-runtime boundary.
    # Keep it out of module initialization so isolated native-task runtimes
    # that use the long-standing Python canonical digest do not need to carry
    # an unrelated phone-capture package before dependency provisioning runs.
    import rfc8785

    return rfc8785.dumps(dict(value)).decode("utf-8")


def cross_runtime_canonical_digest(
    value: Mapping[str, Any], *, digest_field: str | None = None
) -> str:
    normalized = dict(value)
    if digest_field:
        normalized.pop(digest_field, None)
    return (
        "sha256:"
        + hashlib.sha256(cross_runtime_canonical_json(normalized).encode("utf-8")).hexdigest()
    )
