import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import OptimizeRequest
from app.schemas.response import HealthResponse, OptimizeResponse
from app.services.prompt_optimizer import MODES, InvalidPromptError, ModelUnavailableError, PromptOptimizer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _loaded(model):
    return model if model is not None and model.is_loaded else None


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    st = request.app.state
    c, e, clf, ev = _loaded(st.compressor), _loaded(st.enhancer), _loaded(st.classifier), st.evaluator
    sem_loaded = bool(ev and ev.is_loaded)
    enhance_available = e is not None or st.settings.enhance_dir.is_dir()
    modes = [m for m in MODES if (c if m != "performance" else enhance_available)] if sem_loaded else []
    return HealthResponse(
        status="ok" if c is not None and sem_loaded else "degraded",
        model_loaded=c is not None, semantic_model_loaded=sem_loaded,
        device=c.device if c is not None else "none",
        semantic_device=ev.device if sem_loaded else "none",
        compress_loaded=c is not None, enhance_loaded=e is not None, enhance_available=enhance_available,
        classifier_loaded=clf is not None, classifier_version=clf.version if clf is not None else 0,
        modes=modes, token_encoding=st.settings.token_encoding, errors=list(st.load_errors))


@router.post("/optimize", response_model=OptimizeResponse)
def optimize(body: OptimizeRequest, request: Request) -> OptimizeResponse:
    # A plain def runs in FastAPI's thread pool, so model inference does not block the event loop.
    st = request.app.state
    if not (st.evaluator and st.evaluator.is_loaded):
        raise HTTPException(503, "The semantic model is not loaded. Check GET /api/health for details.")
    if len(body.prompt) > st.settings.max_input_chars:
        raise HTTPException(413, f"Prompt is longer than {st.settings.max_input_chars} characters.")
    optimizer = PromptOptimizer(_loaded(st.compressor), st.evaluator, st.settings,
                                enhancer=request.app.state.get_enhancer, classifier=_loaded(st.classifier))
    try:
        outcome = optimizer.optimize(body.prompt, body.mode, body.role)
    except InvalidPromptError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(503, f"{exc} Check GET /api/health for details.") from exc
    return OptimizeResponse.from_outcome(outcome)
