"""FastAPI application.

Run from the backend folder:
    uvicorn app.main:app --host 127.0.0.1 --port 8000

At startup the compress model, the semantic model and the role classifier are loaded once and
shared by all requests. The enhance model (Performance mode) is loaded on its first request.
Load failures are reported by /api/health; modes whose model is missing return 503.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings

logger = logging.getLogger("tepo")


def _load_models(app: FastAPI) -> None:
    from app.models.generator import ModelLoadError, PromptCompressor
    from app.models.role_classifier import RoleClassifier, RoleClassifierError
    from app.models.semantic_evaluator import SemanticEvaluator, SemanticModelError

    s: Settings = app.state.settings
    if app.state.compressor is None:
        try:
            app.state.compressor = PromptCompressor(s.compress_dir, s.device, s.num_beams, s.num_candidates).load()
        except ModelLoadError as exc:
            logger.error("Compress model not loaded: %s", exc)
            app.state.load_errors.append(f"Compress model: {exc}")
    if app.state.evaluator is None:
        try:
            app.state.evaluator = SemanticEvaluator(s.semantic_model, s.device).load()
        except SemanticModelError as exc:
            logger.error("Semantic model not loaded: %s", exc)
            app.state.load_errors.append(str(exc))
    if app.state.classifier is None:
        try:
            app.state.classifier = RoleClassifier(s.classifier_path, app.state.evaluator).load()
        except RoleClassifierError as exc:
            logger.error("Role classifier not loaded: %s", exc)
            app.state.load_errors.append(f"Role classifier: {exc}")


def _enhancer_getter(app: FastAPI):
    """Returns a function that loads the enhance model on first use (once) and then reuses it."""
    lock = threading.Lock()

    def get():
        if app.state.enhancer is not None and app.state.enhancer.is_loaded:
            return app.state.enhancer
        if not app.state.settings.load_models_on_startup and app.state.enhancer is None:
            return None                      # tests: no real model loading
        with lock:
            if app.state.enhancer is None or not app.state.enhancer.is_loaded:
                from app.models.generator import ModelLoadError, PromptEnhancer

                s: Settings = app.state.settings
                try:
                    app.state.enhancer = PromptEnhancer(s.enhance_dir, s.device, s.num_beams, s.num_candidates).load()
                except ModelLoadError as exc:
                    logger.error("Enhance model not loaded: %s", exc)
                    msg = f"Enhance model: {exc}"
                    if msg not in app.state.load_errors:
                        app.state.load_errors.append(msg)
                    return None
        return app.state.enhancer

    return get


def create_app(settings: Settings | None = None, compressor=None, evaluator=None,
               enhancer=None, classifier=None) -> FastAPI:
    """Build the app. Tests pass fake models instead of real ones."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.load_models_on_startup:
            _load_models(app)
        yield

    app = FastAPI(title="Token-Efficient Prompt Optimizer", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.compressor = compressor
    app.state.evaluator = evaluator
    app.state.enhancer = enhancer
    app.state.classifier = classifier
    app.state.load_errors = []
    app.state.get_enhancer = _enhancer_getter(app)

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
