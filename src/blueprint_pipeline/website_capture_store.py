"""What any reader of a website capture may know about its name and its consent, with nothing else in reach."""
from __future__ import annotations

import os
import re
from pathlib import Path

#: The listener's tree, from the shared control-plane environment file.
HANDOFF_STORAGE_ROOT_ENV = "BLUEPRINT_PUBSUB_HANDOFF_STORAGE_ROOT"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")


def capture_name_matches_request(request_id: str | None, capture_id: str) -> bool:
    """Recognize website source names; lineage and rights are checked by callers."""
    return bool(isinstance(request_id, str) and _ID.fullmatch(request_id)
                and isinstance(capture_id, str)
                and (capture_id == f"walkthrough-{request_id}"
                     or re.fullmatch(r"supplement-[a-f0-9]{40}", capture_id)))


def capture_withdrawn(capture_root: Path) -> bool:
    """The site withdrew this capture (consent revoked, or a withdrawal tombstone is its consent source)."""
    from .consent_takedown import read_consent_state
    consent = read_consent_state(capture_root)
    return consent["state"] == "revoked" or "website_withdrawal/tombstone.json" in (consent.get("source_path") or "")


def handoff_storage_root() -> Path | None:
    """The listener's tree, or None when it is unset or not an absolute path."""
    configured = os.getenv(HANDOFF_STORAGE_ROOT_ENV, "").strip()
    return Path(configured) if configured and Path(configured).is_absolute() else None
