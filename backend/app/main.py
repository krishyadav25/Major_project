"""FastAPI application entry point for Adapted Reasoning RAG."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_v1_router
from app.api.service import BackendRuntime
from app.core.config import Settings, get_settings, settings
from app.core.logging import configure_logging, get_logger
from app.core.routes import router as core_router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycle events."""
    runtime: BackendRuntime = app.state.runtime
    configure_logging()
    logger.info(
        "Starting %s (v%s) in '%s' environment",
        runtime.settings.app_name,
        runtime.settings.app_version,
        runtime.settings.app_env,
    )
    runtime.startup()
    try:
        yield
    finally:
        logger.info("Shutting down %s", runtime.settings.app_name)
        runtime.shutdown()


def create_app(
    *,
    runtime: BackendRuntime | None = None,
    app_settings: Settings | None = None,
) -> FastAPI:
    """Application factory for the FastAPI backend."""
    cfg = app_settings or (runtime.settings if runtime is not None else get_settings())
    active_runtime = runtime or BackendRuntime(
        settings=cfg,
        eager_load_kb=cfg.eager_load_kb,
    )

    app = FastAPI(
        title="Adapted Reasoning RAG API",
        description=(
            "Bilingual welfare scheme eligibility assistant with claim-level "
            "evidence sufficiency checking, deterministic rules, and citation verification."
        ),
        version=cfg.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.runtime = active_runtime

    # Restricted CORS origins for local frontend development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def safe_unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("Unhandled backend error (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    # Register root health probe + versioned v1 routers
    app.include_router(core_router)
    app.include_router(api_v1_router, prefix=cfg.api_v1_prefix)

    return app


# Application instance for ASGI servers (e.g., uvicorn app.main:app)
app = create_app()

if __name__ == "__main__":
    import uvicorn

    bind_host = os.getenv("BACKEND_HOST") or (
        "127.0.0.1" if settings.app_env.lower() == "development" else settings.backend_host
    )
    uvicorn.run(
        "app.main:app",
        host=bind_host,
        port=settings.backend_port,
        reload=settings.debug,
    )
