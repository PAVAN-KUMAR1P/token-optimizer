"""FastAPI application.

Run from the backend folder:
    uvicorn app.main:app --host 127.0.0.1 --port 8000

Model A, Model B and the semantic model are loaded once at startup (lifespan) and shared
by all requests. If one of A or B fails to load, the other is used. If neither loads, or
the semantic model fails, /api/health reports it and /api/optimize returns 503.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings

logger = logging.getLogger("tepo")


def _load_models(app: FastAPI) -> None:
    from app.models.generator import ModelLoadError, PromptCompressor, load_model_b
    from app.models.semantic_evaluator import SemanticEvaluator, SemanticModelError

    s: Settings = app.state.settings
    if app.state.compressor is None:
        try:
            app.state.compressor = PromptCompressor(s.model_dir, s.device, s.num_beams, s.num_candidates,
                                                    s.repetition_penalty, s.no_repeat_ngram_size).load()
        except ModelLoadError as exc:
            logger.error("Model A not loaded: %s", exc)
            app.state.load_errors.append(str(exc))
    if app.state.compressor_b is None and s.model_b_dir:
        try:
            app.state.compressor_b = load_model_b(s.model_b_dir, s.device, s.num_beams, s.num_candidates)
        except ModelLoadError as exc:
            logger.error("Model B not loaded: %s", exc)
            app.state.load_errors.append(f"Model B: {exc}")
    if app.state.evaluator is None:
        try:
            app.state.evaluator = SemanticEvaluator(s.semantic_model, s.device).load()
        except SemanticModelError as exc:
            logger.error("Semantic model not loaded: %s", exc)
            app.state.load_errors.append(str(exc))


def create_app(settings: Settings | None = None, compressor=None, evaluator=None,
               compressor_b=None) -> FastAPI:
    """Build the app. Tests pass fake compressor/evaluator objects instead of real models."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.load_models_on_startup:
            _load_models(app)
        yield

    app = FastAPI(title="Token-Efficient Prompt Optimizer", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.compressor = compressor
    app.state.compressor_b = compressor_b
    app.state.evaluator = evaluator
    app.state.load_errors = []

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_origin_regex=r"chrome-extension://[a-p]{32}",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        logger.info("%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code,
                    (time.perf_counter() - start) * 1000)
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(router)
    return app


app = create_app()
