"""SignBridge AI backend (FastAPI).

Run from the backend/ folder:
    ../.venv/bin/uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api import ai, auth, calls, preferences, rooms
from app.core.config import get_settings
from app.database.session import SessionLocal, init_db
from app.services import model_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("signbridge")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with SessionLocal() as db:
        models = model_registry.sync_models(db)
        active = model_registry.active_model(db, sync=False)
        log.info("model registry: %d model(s), active=%s", len(models), active.version if active else None)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title=s.app_name, version=s.version, lifespan=lifespan,
                  docs_url=None if s.is_production else "/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origin_list, allow_credentials=False,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # noqa: ANN001
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    for r in (auth.router, preferences.router, rooms.router, calls.router, ai.router):
        app.include_router(r)

    @app.get("/api/health", tags=["health"])
    def health() -> dict:
        db_ok = True
        active = None
        try:
            with SessionLocal() as db:
                db.execute(text("SELECT 1"))
                m = model_registry.active_model(db)
                active = m.version if m else None
        except Exception:  # noqa: BLE001
            db_ok = False
        return {"status": "ok" if db_ok else "degraded", "version": s.version, "database": "ok" if db_ok else "error",
                "active_model": active, "llm_configured": bool(s.ollama_url)}

    return app


app = create_app()
