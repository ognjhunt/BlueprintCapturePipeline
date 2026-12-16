"""Signed readback of a job's preparation status; callers cannot select local paths."""
from collections.abc import Callable, Mapping
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .website_capture_store import HANDOFF_STORAGE_ROOT_ENV, handoff_storage_root
from .website_preparation_status import (
    VERSION_HEADER, PreparationStatusUnavailable, read_preparation_status, requested_status_version,
    validate_selectors,
)

__all__ = ["HANDOFF_STORAGE_ROOT_ENV", "register_website_preparation_status_routes", "website_capture_root"]


def website_capture_root(selected: Mapping[str, str]) -> Path | None:
    """The listener's own workspace for these validated selectors, or None.

    Server-owned: the storage root comes from this service's environment and the names from
    ``validate_selectors``, which admits no path syntax. Exactly one bucket may hold the capture;
    ``read_preparation_status`` still proves the ledger, birth, owner and context before anything is returned.
    """
    storage = handoff_storage_root()
    if storage is None:
        return None
    matches = [path for path in storage.glob(f"*/scenes/{selected['scene_id']}/captures/{selected['capture_id']}")
               if path.is_dir()]
    return matches[0] if len(matches) == 1 else None


def register_website_preparation_status_routes(app: FastAPI, *, require_admission: Callable) -> None:
    @app.post("/api/live-pipeline/website-preparation-status", dependencies=[Depends(require_admission)])
    async def read_status(request: Request) -> JSONResponse:
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website preparation status issuer not authorized")
        try:
            selected = validate_selectors(await request.json())
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="website_preparation_status_selectors_invalid") from exc
        try:
            schema_version = requested_status_version(request.headers.get(VERSION_HEADER))
            root = website_capture_root(selected)
            if root is None:
                raise PreparationStatusUnavailable("website_preparation_status_unavailable")
            result = await run_in_threadpool(read_preparation_status, capture_root=root, selectors=selected,
                                             schema_version=schema_version)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="website_preparation_status_unavailable") from exc
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
