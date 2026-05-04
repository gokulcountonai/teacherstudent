"""FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from ..logging_setup import setup_logging
from .deps import AppState
from .routers import health, inference, models, stats, training
from .ws import register_ws_routes


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    log = logging.getLogger("fabric_defect.api")
    log.info(f"Booting Fabric Defect API v{__version__}")
    app.state.app_state = AppState()
    yield
    log.info("Shutting down API")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Fabric Defect Detection API",
        version=__version__,
        description="Control plane for the real-time fabric defect detection service.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — allow the dev UI to call us
    @app.on_event("startup")
    async def _attach_cors():
        # Origins come from settings, attached after AppState is built.
        origins = app.state.app_state.settings.cors_origin_list
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # REST routers
    app.include_router(health.router,    prefix="/api",            tags=["health"])
    app.include_router(stats.router,     prefix="/api/stats",      tags=["stats"])
    app.include_router(inference.router, prefix="/api/inference",  tags=["inference"])
    app.include_router(training.router,  prefix="/api/training",   tags=["training"])
    app.include_router(models.router,    prefix="/api/models",     tags=["models"])

    # WebSockets
    register_ws_routes(app)

    return app
