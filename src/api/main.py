"""ASGI entry point; optionally serve the built frontend from the same origin."""
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from ..config import ROOT, MAX_BYTES
from .routes import router

app = FastAPI(title="Kidney CT Research Workbench", version="1.0.0")
app.include_router(router)


@app.middleware("http")
async def privacy_headers(request: Request, call_next):
    length = request.headers.get("content-length")
    if request.url.path.startswith("/api/") and length and length.isdigit() and int(length) > MAX_BYTES + 65536:
        return JSONResponse({"detail": "Maximum upload size is 12 MiB."}, status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


dist = ROOT / "ui" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
