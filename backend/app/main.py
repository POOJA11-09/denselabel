"""DenseLabel API."""
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DBAPIError, OperationalError

from .config import get_settings
from .routers import ai, annotations, images, projects, provenance, telemetry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.preload_models and not settings.disable_ml:
        from .ml.registry import get_registry

        # load in the background so the API is reachable immediately
        threading.Thread(target=get_registry().warmup, daemon=True).start()
    yield


app = FastAPI(title="DenseLabel API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(OperationalError)
@app.exception_handler(DBAPIError)
async def database_error(request: Request, exc: Exception):
    """Never fail silently: the editor shows this message and keeps the unsaved state."""
    logging.getLogger("app.db").error("Database error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Database busy or unavailable - this change was NOT saved. Please try again."},
    )


for r in (projects.router, images.router, annotations.router, ai.router, telemetry.router, provenance.router):
    app.include_router(r)


@app.get("/api/health")
def health():
    return {"status": "ok"}


_static = get_settings().static_dir
if _static and (_static / "index.html").exists():
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app.mount("/assets", StaticFiles(directory=_static / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        target = _static / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(_static / "index.html")  # client-side routing
