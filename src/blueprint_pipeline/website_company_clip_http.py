"""The silent company clip the WebApp reads for an approved deployment company, and its permission recheck.

Signed and WebApp-only; callers name a capture and a digest, never a path or an object key.
"""
import logging
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .website_capture_store import handoff_storage_root

logger = logging.getLogger(__name__)
CHUNK_BYTES = 1024 * 1024


def register_website_company_clip_routes(app: FastAPI, *, require_admission: Callable) -> None:
    @app.get("/api/live-pipeline/website-company-clips/{capture_id}/clip.mp4",
             dependencies=[Depends(require_admission)])
    async def read_company_clip(request: Request, capture_id: str, request_id: str = "",
                                digest: str = "") -> StreamingResponse:
        """The silent company clip (``website_company_clip``), read like the scene preview, by range."""
        from fastapi.responses import JSONResponse

        from .website_company_clip import CompanyClipUnavailable, RangeNotSatisfiable, open_company_clip
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website company clip issuer not authorized")
        try:
            body, size, served = await run_in_threadpool(
                open_company_clip, request_id=request_id, capture_id=capture_id, digest=digest,
                storage_root=handoff_storage_root(), range_header=request.headers.get("range"))
        except CompanyClipUnavailable:
            raise HTTPException(status_code=404, detail="website_company_clip_unavailable") from None
        except RangeNotSatisfiable as exc:
            return JSONResponse({"detail": "website_company_clip_range_not_satisfiable"}, status_code=416, headers={
                "Content-Range": f"bytes */{exc.size}", "Cache-Control": "private, no-store"})
        except Exception as exc:  # noqa: BLE001 - storage errors can carry signed URLs; name only the class
            logger.warning("website_company_clip_read_unavailable type=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="website_company_clip_storage_unavailable") from None

        def chunks():
            try:
                yield from body.iter_chunks(CHUNK_BYTES)
            finally:
                body.close()
        headers = {"Accept-Ranges": "bytes", "X-Blueprint-Artifact-SHA256": digest, "Content-Disposition": "inline",
                   "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
        if served is None:
            return StreamingResponse(chunks(), media_type="video/mp4", headers={**headers, "Content-Length": str(size)})
        first, last = served
        return StreamingResponse(chunks(), status_code=206, media_type="video/mp4", headers={
            **headers, "Content-Length": str(last - first + 1), "Content-Range": f"bytes {first}-{last}/{size}"})

    @app.post("/api/live-pipeline/website-company-clips/{capture_id}/recheck",
              dependencies=[Depends(require_admission)])
    async def recheck_company_clip(request: Request, capture_id: str, request_id: str = ""):
        """A job's permission changed: the next clip pass reads the live rights again (``permission_recheck``).
        It only marks; it tells the caller nothing about the capture."""
        from fastapi.responses import JSONResponse

        from .website_company_clip import RECHECK_SCHEMA, request_company_clip_recheck
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website company clip issuer not authorized")
        outcome = await run_in_threadpool(request_company_clip_recheck, request_id=request_id,
                                          capture_id=capture_id, storage_root=handoff_storage_root())
        if outcome == "too_soon":
            return JSONResponse({"detail": "website_company_clip_recheck_too_soon"}, status_code=429,
                                headers={"Retry-After": "60", "Cache-Control": "private, no-store"})
        if outcome != "accepted":
            raise HTTPException(status_code=404, detail="website_company_clip_unavailable")
        return JSONResponse({"schema_version": RECHECK_SCHEMA, "accepted": True}, status_code=202,
                            headers={"Cache-Control": "private, no-store"})
