"""A company's request for a job's simulation, and the simulation package the WebApp streams on.

Signed and WebApp-only. The request is kept once (``website_simulation_request``); the tick that builds
the simulation reads it from the capture's own record.
"""
import logging
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .website_capture_store import handoff_storage_root

logger = logging.getLogger(__name__)
CHUNK_BYTES = 1024 * 1024


def register_website_simulation_routes(app: FastAPI, *, require_admission: Callable) -> None:
    @app.post("/api/live-pipeline/website-simulation-requests/{capture_id}",
              dependencies=[Depends(require_admission)])
    async def request_simulation(request: Request, capture_id: str):
        """An approved company asked for this job's simulation: keep the request once
        (``website_simulation_request``); the website tick reads the record on its next pass."""
        import json

        from fastapi.responses import JSONResponse

        from .website_simulation_request import (
            ALREADY_RECORDED,
            CAPTURE_UNKNOWN,
            CAPTURE_WITHDRAWN,
            RECORDED,
            record_request,
        )
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website simulation request issuer not authorized")
        raw = await request.body()
        try:
            body = json.loads(raw) if len(raw) <= 4096 else None
        except ValueError:
            body = None
        outcome = await run_in_threadpool(record_request, capture_id=capture_id, body=body,
                                          storage_root=handoff_storage_root())
        headers = {"Cache-Control": "private, no-store"}
        if outcome in (RECORDED, ALREADY_RECORDED):
            return JSONResponse({"status": outcome}, status_code=202, headers=headers)
        if outcome in (CAPTURE_UNKNOWN, CAPTURE_WITHDRAWN):
            return JSONResponse({"detail": outcome}, status_code=404, headers=headers)
        return JSONResponse({"detail": "website_simulation_request_invalid"}, status_code=400, headers=headers)

    @app.get("/api/live-pipeline/website-company-simulations/{capture_id}/simulation.zip",
             dependencies=[Depends(require_admission)])
    async def read_company_simulation(request: Request, capture_id: str, request_id: str = "",
                                      digest: str = "") -> StreamingResponse:
        """The simulation package (``website_company_simulation``), read like the company clip, by range."""
        from fastapi.responses import JSONResponse

        from .website_company_clip import RangeNotSatisfiable
        from .website_company_simulation_store import (
            CompanySimulationUnavailable,
            open_company_simulation,
        )
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website company simulation issuer not authorized")
        try:
            body, size, served = await run_in_threadpool(
                open_company_simulation, request_id=request_id, capture_id=capture_id, digest=digest,
                storage_root=handoff_storage_root(), range_header=request.headers.get("range"))
        except CompanySimulationUnavailable:
            raise HTTPException(status_code=404, detail="website_company_simulation_unavailable") from None
        except RangeNotSatisfiable as exc:
            return JSONResponse({"detail": "website_company_simulation_range_not_satisfiable"}, status_code=416,
                                headers={"Content-Range": f"bytes */{exc.size}", "Cache-Control": "private, no-store"})
        except Exception as exc:  # noqa: BLE001 - storage errors can carry signed URLs; name only the class
            logger.warning("website_company_simulation_read_unavailable type=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="website_company_simulation_storage_unavailable") from None

        def chunks():
            try:
                yield from body.iter_chunks(CHUNK_BYTES)
            finally:
                body.close()
        headers = {"Accept-Ranges": "bytes", "X-Blueprint-Artifact-SHA256": digest,
                   "Content-Disposition": 'attachment; filename="simulation.zip"',
                   "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
        if served is None:
            return StreamingResponse(chunks(), media_type="application/zip",
                                     headers={**headers, "Content-Length": str(size)})
        first, last = served
        return StreamingResponse(chunks(), status_code=206, media_type="application/zip", headers={
            **headers, "Content-Length": str(last - first + 1), "Content-Range": f"bytes {first}-{last}/{size}"})


    @app.get("/api/live-pipeline/website-company-simulations/{capture_id}/scene.glb",
             dependencies=[Depends(require_admission)])
    async def read_company_simulation_viewer(request: Request, capture_id: str, request_id: str = "",
                                             digest: str = "") -> StreamingResponse:
        """The simulation's 3D view as one GLB, whole (the WebApp pulls it and checks its digest and size)."""
        from .website_company_simulation_store import (
            VIEWER_CONTENT_TYPE,
            CompanySimulationUnavailable,
            open_company_simulation_viewer,
        )
        if (not request.headers.get("x-blueprint-pipeline-signature")
                or getattr(request.state, "intake_client_id", "") != "blueprint-webapp"):
            raise HTTPException(status_code=403, detail="website company simulation issuer not authorized")
        try:
            body, size = await run_in_threadpool(
                open_company_simulation_viewer, request_id=request_id, capture_id=capture_id, digest=digest,
                storage_root=handoff_storage_root())
        except CompanySimulationUnavailable:
            raise HTTPException(status_code=404, detail="website_company_simulation_unavailable") from None
        except Exception as exc:  # noqa: BLE001 - storage errors can carry signed URLs; name only the class
            logger.warning("website_company_simulation_viewer_unavailable type=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="website_company_simulation_storage_unavailable") from None

        def chunks():
            try:
                yield from body.iter_chunks(CHUNK_BYTES)
            finally:
                body.close()
        return StreamingResponse(chunks(), media_type=VIEWER_CONTENT_TYPE, headers={
            "X-Blueprint-Artifact-SHA256": digest, "Content-Length": str(size),
            "Content-Disposition": 'inline; filename="scene.glb"', "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff"})
